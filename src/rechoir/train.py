import argparse, sys, yaml, gc, shutil
from tqdm import tqdm
import numpy as np

from mypath import *
from utils import file_io, tensor_utils, network_utils
from pame.model           import out_post_fwd_w_src
from pame.skel_pose_graph import SkelPoseGraph

from rechoir.dataset_hoi   import HOIDataset, get_paired_data_loader, get_obj_input_batch, out_post_fwd_obj
from rechoir.controlnet    import initialize_controlnet
from rechoir.loss          import compute_loss
from rechoir.metric        import compute_metric

import warnings
warnings.filterwarnings("ignore")

def load_trainer(load_cfg, model, optimizer, scheduler, device, log_path):
    if (load_cfg is None) or (load_cfg["dir"] is None):
        return

    load_dir, load_epoch = load_cfg["dir"], load_cfg["epoch"]
    load_model_name = (
        "last_model.pt" if load_epoch is None else "model_{}.pt".format(load_epoch)
    )
    load_abs_dir = os.path.join(RESULT_DIR, load_dir)
    load_path = os.path.join(load_abs_dir, load_model_name)

    saved = torch.load(load_path, map_location=device)

    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    if "scheduler" in saved and scheduler:
        scheduler.load_state_dict(saved["scheduler"])
    epoch_cnt = saved["epoch"]

    prev_log_path = os.path.join(load_abs_dir, "logs")
    if not os.path.samefile(prev_log_path, log_path):
        import shutil

        shutil.rmtree(log_path)
        shutil.copytree(prev_log_path, log_path)
    print("continue training from ", prev_log_path)
    return epoch_cnt


def get_contact_parent_ids(batch, consq_n):
    contact_ids = batch.contact_joints.reshape(-1, 8)
    ptr = batch.ptr[:-1]
    parent_ids = []
    for contact_i, ptr_i in zip(contact_ids, ptr):
        parent_global = batch.edge_index[0, ptr_i + contact_i]
        parent_ids.append(parent_global - ptr_i)
    return torch.stack(parent_ids, dim=0).reshape(consq_n, -1, 8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, required=True)
    parser.add_argument("--cfg", type=str, default="cfg_rechoir")
    parser.add_argument("--pame", type=str, default="pame")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    cfg = file_io.load_cfg(args.cfg)
    cfg_train = cfg["train"]
    cfg_model = cfg["model"]

    ## seed, device, printoptions
    import torch
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    tensor_utils.set_device(args.device)
    np.set_printoptions(precision=5, suppress=True)
    torch.set_printoptions(precision=5, sci_mode=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    
    pame_dir = os.path.join(RESULT_DIR, args.pame)
    pame_cfg = file_io.load_yaml_file(os.path.join(pame_dir, 'config.yaml'))
    part_num = pame_cfg['model'].get('part_num', 6)
    HOIDataset.part_num = part_num    
    cfg["model"].update(pame_cfg["model"])


    ## Dataset
    data_dir = os.path.join(DATA_DIR, cfg["train_data"]["dir"])
    dl = get_paired_data_loader(
        data_dir,
        cfg_train["batch_size"],
        cfg_train["consq_n"],
        shuffle=True,
        train=True,
        device=args.device,
    )


    ## Model, Optimizer, Scheduler
    model = initialize_controlnet(os.path.join(RESULT_DIR, args.pame), cfg).to(device=args.device)
    optimizer = torch.optim.Adam(model.get_trainable_params(), lr=cfg_train["learning_rate"])
    scheduler = network_utils.get_scheduler(
        optimizer, cfg_train["lr_schedule"], cfg_train["epoch_num"]
    )


    ## Log setup
    from torch.utils.tensorboard import SummaryWriter
    save_dir = os.path.join(RESULT_DIR, args.exp)
    log_path = os.path.join(save_dir, "logs")
    writer = SummaryWriter(log_path)

    with open(os.path.join(save_dir, "para.txt"), "w") as para_file:
        para_file.write(" ".join(sys.argv))
    with open(os.path.join(save_dir, "config.yaml"), "w") as config_file:
        yaml.dump(cfg, config_file)  # save all cfg (not only cfg(==cfg['train]))
    print("SAVE DIR: ", save_dir)

    # copy training ms_dict to model directory (so that it loads correctly during test time)
    pame_ms_dict_fp = os.path.join(pame_dir, "ms_dict.pt")
    obj_motion_dir  = os.path.join(data_dir.replace("/motion", "/obj/motion"))
    obj_ms_dict_fp  = os.path.join(obj_motion_dir, "obj_ms_dict.pt")
    shutil.copyfile(pame_ms_dict_fp, os.path.join(save_dir, "ms_dict.pt"))
    shutil.copyfile(obj_ms_dict_fp,  os.path.join(save_dir, "obj_ms_dict.pt"))
    hm_ms_dict    = torch.load(pame_ms_dict_fp)
    obj_ms_dict   = torch.load(obj_ms_dict_fp)
    
    # set SkelPoseGraph class variables
    SkelPoseGraph.skel_cfg = cfg["representation"]["skel"]
    SkelPoseGraph.pose_cfg = cfg["representation"]["pose"]
    SkelPoseGraph.ms_dict  = hm_ms_dict
    SkelPoseGraph.part_num = int(part_num)

    epoch_init = 0
    # if "load" in train_cfg:
    #     epoch_init = load_trainer(
    #         train_cfg["load"], model, optimizer, scheduler, args.device, log_path
    #     )

    ## debugging
    # torch.autograd.set_detect_anomaly(True)


    print("======================= READY TO TRAIN ===================== ")
    ## Train Loop
    device     = args.device
    batch_size = cfg_train["batch_size"]
    consq_n    = cfg_train["consq_n"]
    # model.train()  # set train mode
    
    for epoch_cnt in tqdm(range(epoch_init, cfg_train["epoch_num"])):
        epoch_loss = {loss: 0 for loss in list(cfg_train["loss"].keys()) + ["total"]}
        epoch_metric = {metric: 0 for metric in cfg_train["metric"]}
        
        for bi, (src_batch, tgt_batch, obj_batch, data_info_batch) in tqdm(enumerate(dl), total=len(dl)):                        
            optimizer.zero_grad()
            
            # compute affordance and om_hT
            # obj_batch: "om", "pcd", "dsp", "cp_m", "cp_hp", "cp_lp"
            # [om_hT (B,9), pcd (B,P,3), cp_hp (B,iJ,3), cp_m (B,iJ,1)]
            obj_input_batch = get_obj_input_batch(src_batch, obj_batch, obj_ms_dict, device=device)
                        
            ## forward
            z_part, hatD_pws, hatD_choir, hatO = model(src_batch, tgt_batch, obj_input_batch)
            z_set_tgt = model.encoder[0](tgt_batch)
            hatO = torch.cat((hatO, obj_input_batch[0][..., 3:]), dim=-1)
            out = {
                "hatD":  hatD_choir,
                "hatO":  hatO,
                "z_g":   z_part["global"],
                "z_p":   z_part["parts"],
                "z_g_tgt": z_set_tgt["global"],
                "z_p_tgt": z_set_tgt["parts"],
            }
            out, gt, src_gt = out_post_fwd_w_src(
                out,
                tgt_batch,
                src_batch,
                hm_ms_dict,
                cfg["representation"]["out"],
                cfg_train["consq_n"],
            )
            
            # post processing
            out, src_gt = out_post_fwd_obj(out, src_gt,
                                           src_batch, tgt_batch, obj_batch,
                                           obj_ms_dict)
            gt["cp_pids"] = get_contact_parent_ids(tgt_batch, consq_n)
            
            
            # loss
            loss   = compute_loss(cfg_train["loss"], out, gt, src_gt)
            metric = compute_metric(cfg_train["metric"], out, gt)

            ## backward
            loss["total"].backward()
            torch.nn.utils.clip_grad_norm_(
                model.get_trainable_params(), cfg_train["grad_max_norm"]
            )
            optimizer.step()

            ## sanity check / debugging
            # for name, param in model.named_parameters():
            #     if not param.requires_grad: continue
            #     elif torch.isnan(param).any() or not torch.isfinite(param).any():
            #         print(name, param); embed()
            #     else:
            #         grad_norm = param.grad.norm()
            #         if torch.isnan(grad_norm).any() or not torch.isfinite(grad_norm).any():
            #             print(name, param); embed()

            ## log
            for k, v in loss.items():
                epoch_loss[k] += tensor_utils.cdn(v)
            for k, v in metric.items():
                epoch_metric[k] += tensor_utils.cdn(v)

            del src_batch, tgt_batch, obj_batch, obj_input_batch, data_info_batch, \
                out, loss, metric

        ## Write Log
        for k, v in epoch_loss.items():
            writer.add_scalar("loss/" + k, v / len(dl), epoch_cnt)
        for k, v in epoch_metric.items():
            writer.add_scalar("metric/" + k, v / len(dl), epoch_cnt)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch_cnt)

        ## Save
        if (epoch_cnt % cfg_train["save_per"] == 0) or (
            epoch_cnt + 1 == cfg_train["epoch_num"]
        ):
            save_state = {
                "epoch": epoch_cnt,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            }
            torch.save(
                save_state, os.path.join(save_dir, "model_{}.pt".format(epoch_cnt))
            )
            torch.save(save_state, os.path.join(save_dir, "last_model.pt"))
            print("save done: ", epoch_cnt)

        if scheduler is not None:
            scheduler.step()
        gc.collect()
        torch.cuda.empty_cache()
