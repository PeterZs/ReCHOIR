import os, argparse, tqdm, torch, gc
from mypath import *
from inference.model_loader import HMModel
from conversions.graph_to_motion import gt_recon_motion, hatD_recon_motion

from pame.dataset import PairedDataset, get_mi_src_tgt_all_graph
from pame.model import out_post_fwd
from pame.metric import compute_metric

def compute_err(tgt_batch, tgt_motion, out_motion):
    # character height: Max(joints' height at t-pose)
    height = tgt_batch.go[:, 1].max().item()
    pos_ref = tgt_motion.positions(local=False)
    pos = out_motion.positions(local=False)
    err = (pos - pos_ref) * (pos - pos_ref)
    err /= height**2
    return err.mean().item() * 1000

def safe_mean(total, count):
    if count == 0:
        return float("nan")
    return total / count

def write_metric_header_if_needed(metric_fp, metric_key):
    header = "dataset,\tmodel_epoch,\t"
    for key in metric_key:
        header += f"{key},\t"
    header += "cross_err,\tintra_err\t"

    if not os.path.exists(metric_fp):
        with open(metric_fp, "w") as f:
            f.write(header + "\n")
        return

    with open(metric_fp, "r") as f:
        lines = f.readlines()

    if not lines:
        lines = [header + "\n"]
    elif "intra_err" not in lines[0]:
        lines[0] = header + "\n"

    with open(metric_fp, "w") as f:
        f.writelines(lines)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="pame")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dataset", type=str, default="ReCHOIR/test/SAME")
    args = parser.parse_args()

    # Model
    model = HMModel(args.model, args.device)

    # Dataset
    ds = PairedDataset()
    ds.part_num = model.cfg["model"].get("part_num", 6)
    data_dir = os.path.join(DATA_DIR, args.dataset, "motion/processed")
    ds.load_data_dir_pairs(data_dir)
    
    metric_key = ["qR", "ra_xz", "pa", "slide", "pen"]
    metric = {key: 0.0 for key in metric_key}
    N = len(ds.mi_ri_2_fi)
    cross_cnt = 0
    intra_cnt = 0
    cross_err = 0.0
    intra_err = 0.0
    
    # compute each for debugging
    R = max([len(ds.mi_ri_2_fi[mi]) for mi in range(N)])-1
    metric_each = [{key: 0.0 for key in metric_key} for _ in range(R)]
    N_each      = [0 for _ in range(R)]

    def run_retarget(mi, src_ri, tgt_ri, compute_common_metric=False):
        (src_batch, tgt_batch), consq_n = get_mi_src_tgt_all_graph(
            ds, mi, src_ri, tgt_ri, args.device
        )

        with torch.no_grad():
            z, hatD = model.model(src_batch, tgt_batch)
            if isinstance(z, dict):
                z = z["global"]

            mi_metric = None
            if compute_common_metric:
                out, gt = out_post_fwd(
                    {"hatD": hatD, "z": z},
                    tgt_batch,
                    model.ms_dict,
                    model.out_rep_cfg,
                    consq_n,
                )
                mi_metric = compute_metric(metric_key, out, gt)

            tgt_motion_list, _ = gt_recon_motion(tgt_batch, consq_n)
            out_motion_list, _ = hatD_recon_motion(
                hatD, tgt_batch, model.out_rep_cfg, model.ms_dict, consq_n
            )
            retarget_err = compute_err(
                tgt_batch, tgt_motion_list[0], out_motion_list[0]
            )

        del src_batch, tgt_batch, z, hatD
        gc.collect()
        torch.cuda.empty_cache()

        return mi_metric, retarget_err

    for mi in tqdm.tqdm(range(N)):
        R_mi = len(ds.mi_ri_2_fi[mi])

        # cross: original character (ri=0) -> retargeted characters (ri>0)
        for ri in range(1, R_mi):
            N_each[ri-1] += 1
            mi_metric, retarget_err = run_retarget(
                mi, 0, ri, compute_common_metric=True
            )

            for key in metric_key:
                metric[key] += mi_metric[key].detach().item()
                metric_each[ri-1][key] += mi_metric[key].detach().item()

            cross_err += retarget_err
            cross_cnt += 1

        # intra: retargeted characters (ri>0) <-> retargeted characters (ri>0)
        for src_ri in range(1, R_mi):
            for tgt_ri in range(1, R_mi):
                _, retarget_err = run_retarget(mi, src_ri, tgt_ri)
                intra_err += retarget_err
                intra_cnt += 1

    # print all metrics
    print("===== Overall =====")
    for key in metric_key:
        print(f"{key}: {safe_mean(metric[key], cross_cnt):.4f}", end="\t")
    print(f"intra: {safe_mean(intra_err, intra_cnt):.4f}", end="\t")
    print(f"cross: {safe_mean(cross_err, cross_cnt):.4f}", end="\t")
    print("\n")