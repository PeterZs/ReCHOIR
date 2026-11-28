import os, tqdm
import numpy as np
import torch
from bisect import bisect_right
from functools import partial

from torch.utils.data import Dataset, DataLoader, Sampler
from torch_geometric.data import Batch
from utils import tensor_utils

from pame.skel_pose_graph import SkelPoseGraph
from pame.model import accum_root, reshape_dict_consq
from rechoir.dataclass import HOIData, npz_2_hmdata, npz_2_odata, npz_2_omdata


class HOIDataset(Dataset):
    hm_ms_dict    = {}
    om_ms_dict    = {}
    ocond_ms_dict = {}
    
    part_num = 5
    
    def __init__(self, consq_n=-1, train=True):
        self.items = []
        self.obj_meshes = {}
        self.consq_n = consq_n
        self.train = train
    
    def add_human_data(self, lo, go, qb, edges, links,
                       q, p, qv, pv, pprev, c, r, filepath, mi):
        sd, hmd = npz_2_hmdata(lo, go, qb, edges, links,
                              q, p, qv, pv, pprev, c, r,
                              part_num=self.part_num)
        return sd, hmd        
        
    # def add_om_data(self, motion_name, mesh_path, mesh_name,
    #                 state, gp, gq, hp, hq,
    #                 cp_type, cp_names, cp_thres, cp_mask, cp_hp, cp_lp):
    #     motion_name = str(motion_name)
    #     mesh_name   = str(mesh_name).split(".")[0]  # remove .obj/.npz extension if exists
    #     omd = npz_2_omdata(motion_name, mesh_name, state, gp, gq, hp, hq, 
    #                        cp_type, cp_names, cp_thres, cp_mask, cp_hp, cp_lp)
    #     return omd
    
    def add_om_data(self, motion_name, mesh_path, mesh_name,
                    state, gp, gq, hp, hq,
                    cp_type, cp_names, cp_thres, cp_mask, cp_hp, cp_lp,
                    mesh_key=None, dataset_family=None):
        motion_name = str(motion_name)
        if mesh_key is not None:
            mesh_name = str(mesh_key).split(".")[0]
        else:
            mesh_name = str(mesh_name).split(".")[0]
        omd = npz_2_omdata(motion_name, mesh_name, state, gp, gq, hp, hq,
                        cp_type, cp_names, cp_thres, cp_mask, cp_hp, cp_lp)
        return omd

    
    def add_obj_data(self, name, vertices, fps_points, ds_points):
        od = npz_2_odata(name, vertices, fps_points, ds_points)
        return od
        
    def add_data_from_npz(self, mi, rname, hm_npz_fp, om_npz_fp=None):
        # load human data
        hdata   = np.load(hm_npz_fp, allow_pickle=True)        
        sd, hmd = self.add_human_data(**hdata, filepath=hm_npz_fp, mi=mi)
        
        nframes = hmd.q.shape[0]
        assert len(self.items) >= mi
        if len(self.items) == mi:
            motion_name = os.path.basename(hm_npz_fp).replace(".npz", "")
            self.items.append(HOIData(motion_name=motion_name,
                                      nframes=nframes,
                                      hm_data=[[rname, sd, hmd]],
                                      om_data=[],
                                      h_filepath=[hm_npz_fp],
                                      o_filepath=[None, None]))
        else:
            assert nframes == self.items[mi].nframes, f"human frames {nframes} != existing frames {self.items[mi].nframes}"
            self.items[mi].hm_data.append([rname, sd, hmd])
            self.items[mi].h_filepath.append(hm_npz_fp)
            
        # load object data if npz data is source
        if om_npz_fp != None:
            # obj/motion/processed
            odata = np.load(om_npz_fp, allow_pickle=True)
            omd = self.add_om_data(**odata)

            assert nframes == omd.gq.shape[0], f"human frames {nframes} != object frames {omd.gq.shape[0]}"
            mesh_path = str(odata["mesh_path"])
            self.items[mi].om_data    = omd
            self.items[mi].o_filepath = [mesh_path, om_npz_fp]
                        

    def load_data_dir_pairs(self, data_dir):
        pair_path = os.path.join(data_dir, "pair.txt")
        assert os.path.exists(pair_path), pair_path + " does not exist"
        
        # mapping motion name to character name (results folder)
        char_txt = os.path.join(data_dir.replace("processed", "bvh"), "character.txt")
        assert os.path.exists(char_txt), char_txt + " does not exist"
        with open(char_txt, "r") as f:
            char_list = [[int(parts[0].strip()), parts[1].strip().split(".txt")[0]]
                        for line in f if (parts := line.split(",")) ]
        char_list = sorted(char_list, key=lambda x: x[0])  # sort by motion id
        tgt_char_start_ids = [cid for cid, _ in char_list]
        tgt_char_names = [char for _, char in char_list]
        
        # load object mesh data
        # obj_data_path = os.path.join(data_dir.split("motion")[0], "obj/mesh")
        # for obj_file in os.listdir(obj_data_path):
        #     if obj_file.endswith(".npz"):
        #         obj_data = np.load(os.path.join(obj_data_path, obj_file), allow_pickle=True)
        #         obj_name = str(obj_data['name'])
        #         od = self.add_obj_data(**obj_data)
        #         self.obj_meshes[obj_name] = od
                
        obj_data_path = os.path.join(data_dir.split("motion")[0], "obj/mesh")
        for root, dirs, files in os.walk(obj_data_path):
            for obj_file in files:
                if obj_file.endswith(".npz"):
                    obj_data = np.load(os.path.join(root, obj_file), allow_pickle=True)
                    obj_name = str(obj_data["name"])
                    od = self.add_obj_data(**obj_data)
                    self.obj_meshes[obj_name] = od


        
        # load human and object motion data
        debug = 0
        src_id_map = {}
        with open(pair_path, "r") as pair_file:
            line_len = len(pair_file.readlines())
            pair_file.seek(0)
            for line in tqdm.tqdm(pair_file, total=line_len, desc="Loading data..."):
                if line.strip() == "": continue
                
                src_rel_path, dst_rel_path = line.strip().split()
                
                # source and target character names
                src_char, src_motion = src_rel_path.split("/")
                dst_mo_id = int(dst_rel_path.split("/")[-1].split(".")[0])
                tgt_char_idx = bisect_right(tgt_char_start_ids, dst_mo_id) - 1
                tgt_char = tgt_char_names[tgt_char_idx]
                
                # source data
                if src_rel_path in src_id_map:
                    src_id = src_id_map[src_rel_path]                
                else:   # new source
                    src_id = len(self.items)
                    src_id_map[src_rel_path] = src_id
                    hm_npz_fp = os.path.join(data_dir, src_rel_path)
                    om_npz_fp = os.path.join(
                        data_dir.replace("/motion", "/obj/motion"),
                        src_rel_path
                    )
                    
                    self.add_data_from_npz(src_id, src_char, hm_npz_fp, om_npz_fp)
                
                # target data
                if dst_rel_path in src_id_map:
                    continue
                else:
                    hm_npz_fp = os.path.join(data_dir, dst_rel_path)
                    self.add_data_from_npz(src_id, tgt_char, hm_npz_fp)

                # debug += 1
                # if debug > 100:
                #     break
        
        # compute mean and std of ocond dsp_hp
        # device = self.items[0].ocond_data[0].dsp_hp.device
        # mean = torch.zeros(3, device=device)
        # var   = torch.zeros(3, device=device)
        
        # cnt = 0
        # for mi in range(len(self.items)):
        #     hoi_data = self.items[mi]
        #     for ri_ocond in hoi_data.ocond_data:
        #         x = ri_ocond.dsp_hp
        #         n = x.shape[0] * x.shape[1]
                
        #         x_mean = x.mean(dim=(0,1))
        #         x_var  = ((x-x_mean)**2).sum(dim=(0,1))
                
        #         delta = x_mean - mean
        #         total = cnt + n
                
        #         mean = mean + delta * n / total
        #         var  = var + x_var + delta**2 * cnt * n / total

        #         cnt = total
        
        # self.ocond_ms_dict['dsp_hp_m'] = mean
        # self.ocond_ms_dict['dsp_hp_s'] = torch.sqrt(var / cnt)
                

    def get_mi_ri_hdata(self, mi, ri, fi):
        hoi_data = self.items[mi]
        skel    = hoi_data.hm_data[ri][1]
        hmotion = hoi_data.hm_data[ri][2].return_pose(fi)
        return SkelPoseGraph(skel, hmotion)    
                        
    def __getitem__(self, index):
        mi, src_ri, tgt_ri, fi = index

        # human data
        src_graph = self.get_mi_ri_hdata(mi, src_ri, fi)
        tgt_graph = self.get_mi_ri_hdata(mi, tgt_ri, fi)
        
        # object data
        om_data    = self.items[mi].om_data
        obj_name   = om_data.mesh_name
        obj_motion = torch.cat([om_data.hp[fi], om_data.hq[fi]], dim=-1)
        cp_m  = om_data.cp_mask[fi]
        cp_hp = om_data.cp_hp[fi]
        cp_lp = om_data.cp_lp[fi]
        
        fps_points = self.obj_meshes[obj_name].fps_points
        ds_points  = self.obj_meshes[obj_name].ds_points

        data_info = [mi,
                     fi,
                     self.items[mi].motion_name,
                     self.items[mi].om_data.mesh_name,
                     self.items[mi].hm_data[0][0],
                     self.items[mi].hm_data[tgt_ri][0]]

        return src_graph, tgt_graph, obj_motion, cp_m, cp_hp, cp_lp, \
               fps_points, ds_points, data_info

    def get_mi_src_tgt_all(self, mi, src_ri, tgt_ri):
        hoi_data = self.items[mi]
        nframes = hoi_data.nframes
        batch = [self[mi, src_ri, tgt_ri, frame]
                 for frame in range(nframes)]
            
        return batch
        


class PairSampler(Sampler):
    def __init__(self, dataset, batch_size, consq_n, shuffle):
        self.dataset     = dataset
        self.batch_size  = batch_size
        self.consq_n     = consq_n
        self.shuffle     = shuffle
        
        # valid frames(considering consq_n)
        self.valid_mi_frames = np.zeros((0, 2), dtype=int)
        for mi in range(len(self.dataset.items)):
            nFrame = self.dataset.items[mi].nframes
            valid_nF = nFrame - self.consq_n + 1
            new_mi = np.array([mi]*valid_nF, dtype=int)
            new_frames = np.arange(0, valid_nF, dtype=int)
            new_mi_frames = np.column_stack((new_mi, new_frames))
            self.valid_mi_frames = np.vstack((self.valid_mi_frames, new_mi_frames))
            
        # assign it when you want to specify specific src/tgt ri  
        self.src_ri = None
        self.tgt_ri = None
        
    def __iter__(self):
        if self.shuffle:
            np.random.shuffle(self.valid_mi_frames)
            
        try:
            NCHAR   = len(self.dataset.items[0].hm_data)
            src_ids = np.zeros(shape=(len(self.valid_mi_frames), 1), dtype=int)
            tgt_ids = np.random.randint(0, NCHAR, size=(len(self.valid_mi_frames), 1))
            ris = np.concatenate([src_ids, tgt_ids], axis=1)
        except:
            print("All retargeted motions have the same number of frames")
            breakpoint()
            
        batch = []
        n_iter = 0
        for (mi, fi), (src_ri, tgt_ri) in zip(self.valid_mi_frames, ris):
            # override if src/tgt ri is specified
            if self.src_ri is not None:
                src_ri = self.src_ri
            if self.tgt_ri is not None:
                tgt_ri = self.tgt_ri
                
            batch.append((mi, src_ri, tgt_ri, fi))
            
            # when batch is full, yield the batch (with consq_n frames each)
            if len(batch) == self.batch_size:
                consq_batch = []
                for offset in range(self.consq_n):
                    for mi, src_ri, tgt_ri, frame in batch:
                        consq_batch.append((mi, src_ri, tgt_ri, frame + offset))
                yield consq_batch
                batch = []
                n_iter += 1

                if n_iter >= len(self):
                    break
        
    def __len__(self):
        return len(self.valid_mi_frames) // self.batch_size // self.consq_n

def paired_collate_fn(batch_items, device="cpu"):
    (src_batch, tgt_batch, obj_motion, cp_m, cp_hp, cp_lp,
     fps_points, ds_points, data_info) = zip(*batch_items)
        
    # human motion
    src_batch = Batch.from_data_list(list(src_batch))
    tgt_batch = Batch.from_data_list(list(tgt_batch))

    # object condition
    om_batch = torch.stack(obj_motion).to(device)
    cp_m_batch  = torch.stack(cp_m).to(device)
    cp_hp_batch = torch.stack(cp_hp).to(device)
    cp_lp_batch = torch.stack(cp_lp).to(device)
    
    pcd_batch   = torch.stack(fps_points).to(device)
    dsp_batch   = torch.stack(ds_points).to(device)
    
    obj_batch = {
        "om": om_batch,
        "cp_m": cp_m_batch,
        "cp_hp": cp_hp_batch,
        "cp_lp": cp_lp_batch,
        "pcd": pcd_batch,
        "dsp": dsp_batch,
    }

    return src_batch.to(device), tgt_batch.to(device), obj_batch, \
           list(data_info)  
    
       
def get_paired_data_loader(data_dir, batch_size, consq_n, shuffle, train=True, device="gpu"):
    ds = HOIDataset(consq_n, train=train)
    ds.load_data_dir_pairs(data_dir)
    sampler = PairSampler(
        ds, batch_size=batch_size, consq_n=consq_n, shuffle=shuffle
    )
    
    dl = DataLoader(
        ds,
        batch_sampler=sampler,
        collate_fn=partial(paired_collate_fn, device=device),
    )
    
    return dl

def get_mi_src_tgt_all_frames(dataset, mi, src_ri, tgt_ri, device):
    all_batch_idx = dataset.get_mi_src_tgt_all(mi, src_ri, tgt_ri)
    return paired_collate_fn(all_batch_idx, device=device)


def get_obj_input_batch(src_batch, obj_batch, obj_ms_dict, device):
    # object motion
    om_hp = normalize_ofeats(obj_batch["om"][:, :3], "hp", obj_ms_dict, device=device)
    om_hq = normalize_ofeats(obj_batch["om"][:, 3:], "hq", obj_ms_dict, device=device)
    om = torch.cat([om_hp, om_hq], dim=-1)
    
    # object mesh (fps point cloud)
    pcd = obj_batch["pcd"]
    
    # contact points
    # om_hT = tensor_utils.tensor_p2T(obj_batch["om"][:, :3])
    # om_hT[..., :3, :3] = tensor_utils.tensor_q2qR(obj_batch["om"][:, 3:]) # [B,4,4]
    # cp_hpT = tensor_utils.tensor_p2T(obj_batch["cp_lp"]) # [B, iJ, 4, 4]
    # cp_hp = (om_hT.unsqueeze(1) @ cp_hpT)[..., :3, 3]  # [B, iJ, 4, 4]
    
    # cp_hp = normalize_ofeats(obj_batch["cp_hp"], "cp_hp", obj_ms_dict, device=device)
    # cp_m  = obj_batch["cp_m"][..., None]
    # cp_hp = cp_m * cp_hp  # mask non-contact points
    
    # return [om, pcd, cp_hp, cp_m]
    
    cp_lp = normalize_ofeats(obj_batch["cp_lp"], "cp_lp", obj_ms_dict, device=device)
    cp_m  = obj_batch["cp_m"][..., None]
    cp_lp = cp_m * cp_lp  # mask non-contact points

    return [om, pcd, cp_lp, cp_m]

def _transform_points(R, t, points):
    return points @ R.transpose(-1, -2) + t.unsqueeze(-2)

def out_post_fwd_obj(out, src_gt, src_batch, tgt_batch, obj_batch, obj_ms_dict):
    # out: ['hatD', 'hatO', 'z', 'z_tgt', 'r_n', 'r',
    #       'q_n', 'q', 'c', 'qR', 'fk_T', 'p', 'pa', 'pv', 'ra', 'gq']
    # obj_batch: ['om', 'pcd', 'dsp', 'cp_m', 'cp_hp', 'cp_lp']
    
    out_om = out['hatO']
    consq_n, B, _ = out_om.shape
    device        = out_om.device
    
    reshape_dict_consq(obj_batch, consq_n)
    src_gt['cp_ids'] = src_batch.contact_joints.reshape(consq_n, -1, 8)
    out['cp_ids']    = tgt_batch.contact_joints.reshape(consq_n, -1, 8)
    
    # object motion relative to human root    
    out_om_hp  = denormalize_ofeats(out_om[..., :3], "hp", obj_ms_dict, device=device)
    out_om_hq  = denormalize_ofeats(out_om[..., 3:], "hq", obj_ms_dict, device=device)
    out_om_hqR = tensor_utils.tensor_q2qR(out_om_hq)
    out['om_hp']  = out_om_hp
    out['om_hq']  = out_om_hq
    out['om_hqR'] = out_om_hqR
    
    src_om = obj_batch['om']  # [consq_n, B, 9]
    src_om_hp  = src_om[..., :3]
    src_om_hq  = src_om[..., 3:]
    src_om_hqR = tensor_utils.tensor_q2qR(src_om_hq)    
    src_gt['om_hp']  = src_om_hp
    src_gt['om_hqR'] = src_om_hqR
        
    out_hm_rT = accum_root(out['r'], consq_n, apply_height=False)
    out_hm_qR = out_hm_rT[..., :3, :3]
    out_hm_p  = out_hm_rT[..., :3, 3]
    out["om_pa"] = (out_hm_qR @ out_om_hp.unsqueeze(-1)).squeeze(-1) + out_hm_p
    
    gt_hm_rT = accum_root(src_gt['r'], consq_n, apply_height=False)
    gt_hm_qR = gt_hm_rT[..., :3, :3]
    gt_hm_p  = gt_hm_rT[..., :3, 3]
    src_gt["om_pa"] = (gt_hm_qR @ src_om_hp.unsqueeze(-1)).squeeze(-1) + gt_hm_p
    
    # contact points
    src_gt['cp_m'] = obj_batch['cp_m']
    
    cp_lp = obj_batch['cp_lp']  # [consq_n, B, iJ, 3]    
    pcd   = obj_batch["pcd"]
    dsp   = obj_batch["dsp"]
    
    split_sizes = [cp_lp.shape[-2], pcd.shape[-2], dsp.shape[-2]]
    
    pts = torch.cat((cp_lp, pcd, dsp), dim=-2)
    
    out_pts_hp = _transform_points(out_om_hqR, out_om_hp, pts)
    src_pts_hp = _transform_points(src_om_hqR, src_om_hp, pts)

    out_cp_hp, out_pcd_hp, out_dsp_hp = torch.split(out_pts_hp, split_sizes, dim=-2)
    src_cp_hp, src_pcd_hp, src_dsp_hp = torch.split(src_pts_hp, split_sizes, dim=-2)

    out["cp_hp"]     = out_cp_hp
    out["dsp_hp"]    = out_dsp_hp
    out["pcd_hp"]    = out_pcd_hp
    src_gt["cp_hp"]  = src_cp_hp
    src_gt["dsp_hp"] = src_dsp_hp
    src_gt["pcd_hp"] = src_pcd_hp
    
    
    # vectors between sample points and interaction joints
    # src_ij = src_batch.contact_joints.reshape(consq_n, -1, 8)
    # tgt_ij = tgt_batch.contact_joints.reshape(consq_n, -1, 8)
    src_ij = (
        src_batch.contact_joints.reshape(-1, 8) + src_batch.ptr[:-1].unsqueeze(1)
    ).reshape(-1)
    tgt_ij = (
        tgt_batch.contact_joints.reshape(-1, 8) + tgt_batch.ptr[:-1].unsqueeze(1)
    ).reshape(-1)
    
    out_hp_flat = out['p'].reshape(-1, 3)
    src_hp_flat = src_gt['p'].reshape(-1, 3)
    
    out_ij_hp = out_hp_flat.index_select(0, tgt_ij).reshape(consq_n, -1, 8, 3)
    src_ij_hp = src_hp_flat.index_select(0, src_ij).reshape(consq_n, -1, 8, 3)
    
    out["ij_hp"] = out_ij_hp
    
    vec_out = out_dsp_hp[:, :, None] - out_ij_hp[..., None, :]
    vec_gt  = src_dsp_hp[:, :, None] - src_ij_hp[..., None, :]
    
    dist_out = vec_out.norm(dim=-1)
    dist_gt  = vec_gt.norm(dim=-1)
    nvec_out = vec_out / (dist_out[..., None] + 1e-8)
    nvec_gt  = vec_gt  / (dist_gt[..., None] + 1e-8)
    
    out["dist_dsp"]    = dist_out
    src_gt["dist_dsp"] = dist_gt
    
    out["vec_dsp"]     = nvec_out
    src_gt["vec_dsp"]  = nvec_gt

    # interaction weight based on distance (ReConForM)
    src_height = src_batch.go[..., 1].reshape(consq_n, B, -1).amax(dim=-1)  # [T, B]
    
    d_min = (0.05 * src_height)[..., None, None]
    d_max = (0.15 * src_height)[..., None, None]
    weight_interact = (1.0 - (dist_gt - d_min) / (d_max - d_min + 1e-8)).clamp(0.0, 1.0)
    src_gt["w_int"] = weight_interact
    # contact_boost = 0.1 + 0.9 * src_gt["cp_m"][..., None]
    # src_gt["w_int"] = weight_interact * contact_boost
    
    return out, src_gt


def normalize_ofeats(val, name, ms_dict, device):
    if name + "_m" in ms_dict:
        m = ms_dict[f"{name}_m"].to(device)
        s = ms_dict[f"{name}_s"].to(device)
        val = (val - m) / s
    return val

def denormalize_ofeats(val, name, ms_dict, device):
    if name + "_m" in ms_dict:
        m = ms_dict[f"{name}_m"].to(device)
        s = ms_dict[f"{name}_s"].to(device)
        val = val * s + m
    return val





# def out_post_fwd_obj_(out, gt, src_gt, src_batch, tgt_batch, obj_batch, obj_ms_dict):
#     # out: ['hatD', 'hatO', 'z', 'z_tgt', 'r_n', 'r',
#     #       'q_n', 'q', 'c', 'qR', 'fk_T', 'p', 'pa', 'pv', 'ra', 'gq']
#     # obj_batch: ['om', 'pcd', 'dsp', 'cp_m', 'cp_hp', 'cp_lp']
    
#     consq_n, B, _ = out['hatO'].shape
#     reshape_dict_consq(obj_batch, consq_n)
    
#     src_gt['cp_ids'] = src_batch.contact_joints.reshape(consq_n, -1, 8)
#     out['cp_ids']    = tgt_batch.contact_joints.reshape(consq_n, -1, 8)
    
#     # object motion relative to human root
#     gt_om = obj_batch['om']  # [consq_n, B, 9]
#     gt['om_hp'] = gt_om[..., :3]
#     gt['om_hqR'] = tensor_utils.tensor_q2qR(gt_om[..., 3:])
    
#     out_om = out['hatO']
#     out_om_hp = denormalize_ofeats(out_om[..., :3], "hp", obj_ms_dict, device=out_om.device)
#     out_om_hq = denormalize_ofeats(out_om[..., 3:], "hq", obj_ms_dict, device=out_om.device)
#     out['om_hp'] = out_om_hp
#     out['om_hqR'] = tensor_utils.tensor_q2qR(out_om_hq)
    
#     out_om_hT = tensor_utils.tensor_p2T(out_om_hp)
#     out_om_hT[..., :3, :3] = tensor_utils.tensor_q2qR(out_om_hq)
#     gt_om_hT = tensor_utils.tensor_p2T(gt_om[..., :3])
#     gt_om_hT[..., :3, :3] = tensor_utils.tensor_q2qR(gt_om[..., 3:])
    
#     src_hm_rT = accum_root(src_gt['r'], consq_n, apply_height=False)
#     src_hm_qR = src_hm_rT[..., :3, :3]
#     src_hm_p  = src_hm_rT[..., :3, 3]
#     out["om_p"] = (src_hm_qR @ out_om_hp.unsqueeze(-1)).squeeze(-1) + src_hm_p
    
#     # contact points
#     gt['cp_m'] = obj_batch['cp_m']
#     cp_lp = obj_batch['cp_lp']  # [consq_n, B, iJ, 3]
#     out_cp_hp = tensor_utils.tensor_p2T(cp_lp)
#     out_cp_hp = (out_om_hT.unsqueeze(2) @ out_cp_hp)[..., :3, 3]
#     out['cp_hp'] = out_cp_hp
    
#     gt_cp_hp = tensor_utils.tensor_p2T(cp_lp)
#     gt_cp_hp = (gt_om_hT.unsqueeze(2) @ gt_cp_hp)[..., :3, 3]
#     gt['cp_hp'] = gt_cp_hp
    
    
#     # point cloud and sample points
#     out_pcd_hp = tensor_utils.tensor_p2T(obj_batch['pcd'])
#     out_pcd_hp = (out_om_hT.unsqueeze(2) @ out_pcd_hp)[..., :3, 3]
#     out["pcd_hp"] = out_pcd_hp

#     dsp_hp     = tensor_utils.tensor_p2T(obj_batch['dsp'])
#     out_dsp_hp = (out_om_hT.unsqueeze(2) @ dsp_hp)[..., :3, 3]
#     gt_dsp_hp  = (gt_om_hT.unsqueeze(2) @ dsp_hp)[..., :3, 3]
#     out["dsp_hp"]    = out_dsp_hp
#     src_gt["dsp_hp"] = gt_dsp_hp
    
#     # vectors between sample points and interaction joints
#     # src_ij = src_batch.contact_joints.reshape(consq_n, -1, 8)
#     # tgt_ij = tgt_batch.contact_joints.reshape(consq_n, -1, 8)
#     src_ij = src_batch.contact_joints.reshape(-1, 8) + src_batch.ptr[:-1].unsqueeze(1)
#     tgt_ij = tgt_batch.contact_joints.reshape(-1, 8) + tgt_batch.ptr[:-1].unsqueeze(1)
    
#     out_ij_hp = out['p'].reshape(-1, 3)[tgt_ij.reshape(-1)]
#     out_ij_hp = out_ij_hp.reshape(consq_n, -1, 8, 3)
#     out["ij_hp"] = out_ij_hp
#     src_ij_hp = src_gt['p'].reshape(-1, 3)[src_ij.reshape(-1)]
#     src_ij_hp = src_ij_hp.reshape(consq_n, -1, 8, 3)
    
#     vec_out = out_dsp_hp[:, :, None] - out_ij_hp[..., None, :]
#     vec_gt  = gt_dsp_hp[:, :, None] - src_ij_hp[..., None, :]
    
#     dist_out = vec_out.norm(dim=-1)
#     dist_gt  = vec_gt.norm(dim=-1)
#     nvec_out = vec_out / (dist_out[..., None] + 1e-8)
#     nvec_gt  = vec_gt  / (dist_gt[..., None] + 1e-8)
    
#     out["dist_dsp"]    = dist_out
#     src_gt["dist_dsp"] = dist_gt
#     out["vec_dsp"]     = nvec_out
#     src_gt["vec_dsp"]  = nvec_gt

#     # interaction weight based on distance (ReConForM)
#     src_height = src_batch.go.reshape(consq_n*B, -1, 3)
#     src_height = torch.max(src_height[..., 1], dim=1).values
#     src_height = src_height.reshape(consq_n, B)
#     d_min = (0.05 * src_height)[..., None, None]
#     d_max = (0.15 * src_height)[..., None, None]
#     weight_interact = torch.clamp(1.0 - (dist_gt - d_min) / (d_max - d_min), min=0.0, max=1.0)
#     src_gt["w_int"] = weight_interact
    
#     return out, gt, src_gt
