from mypath import *

import torch
import numpy as np

from pame.skel_pose_graph import SkelPoseGraph
from pame.model import out_post_fwd_w_src, out_post_fwd
from rechoir.dataset_hoi import out_post_fwd_obj
from utils import tensor_utils

import warnings
warnings.filterwarnings("ignore")
    

""" ========================= HOI Models ========================= """
class HOIModel:
    def __init__(self, model_epoch, device):
        super().__init__()
        self.device = device
        
        # load model
        (self.model,
         self.cfg,
         self.ms_dict,
         self.obj_ms_dict) = prepare_hoi_model_test(model_epoch=model_epoch,
                                                    device=self.device)
        self.out_rep_cfg = self.cfg["representation"]["out"]
    
    def run(self, src_batch, tgt_batch, obj_batch, obj_input_batch,
            post=False, only_pos=False, eval=True):
        SkelPoseGraph.ms_dict = self.ms_dict    # update for viz SAME and PWSAME simultaneously
        
        part_z, hatD_same, hatD_choir, hatO = self.model(src_batch, tgt_batch, obj_input_batch)
        
        if only_pos:
            hatO = torch.cat([hatO[..., :3], obj_input_batch[0][..., 3:]], dim=-1)
        
        if post:
            consq_n = len(tgt_batch.ptr)-1
            out_choir = {
                "hatD":  hatD_choir,
                "hatO":  hatO,
            }
            out_choir, gt, src_gt = out_post_fwd_w_src(
                out_choir,
                tgt_batch,
                src_batch,
                self.ms_dict,
                self.out_rep_cfg,
                consq_n              
            )
            if eval:
                out_choir, src_gt = out_post_fwd_obj(
                    out_choir, src_gt,
                    src_batch, tgt_batch, obj_batch, self.obj_ms_dict
                )
            else:
                out_choir, src_gt = self._out_post_fwd_obj(
                    out_choir, src_gt,
                    src_batch, tgt_batch, obj_batch, self.obj_ms_dict
                )
            
            out_pwsame = {
                "hatD": hatD_same,
            }
            out_pwsame, _ = out_post_fwd(
                out_pwsame,
                tgt_batch,
                self.ms_dict,
                self.out_rep_cfg,
                consq_n              
            )
            
            return out_choir, out_pwsame, gt, src_gt
        
        return part_z, hatD_same, hatD_choir, hatO
    
    def _out_post_fwd_obj(self, out, src_gt, src_batch, tgt_batch, obj_batch, obj_ms_dict):
        # out: ['hatD', 'hatO', 'z', 'z_tgt', 'r_n', 'r',
        #       'q_n', 'q', 'c', 'qR', 'fk_T', 'p', 'pa', 'pv', 'ra', 'gq']
        # obj_batch: ['om', 'pcd', 'dsp', 'cp_m', 'cp_hp', 'cp_lp']
        from rechoir.dataset_hoi import denormalize_ofeats, reshape_dict_consq, _transform_points, accum_root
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
        out_cp_hp = _transform_points(out_om_hqR, out_om_hp, obj_batch['cp_lp'])
        src_cp_hp = _transform_points(src_om_hqR, src_om_hp, obj_batch['cp_lp'])

        out["cp_hp"]     = out_cp_hp
        src_gt["cp_hp"]  = src_cp_hp
                
        return out, src_gt
        

""" ========================= Human Motion Retargeter ========================= """
class HMModel:
    def __init__(self, model_epoch, device):
        super().__init__()
        self.device = device
        
        # load model
        (self.model,
         self.cfg,
         self.ms_dict) = prepare_hm_model_test(model_epoch=model_epoch,
                                               device=self.device)
        self.out_rep_cfg = self.cfg["representation"]["out"]
            
    def run(self, src_batch, tgt_batch, post=False):
        SkelPoseGraph.ms_dict = self.ms_dict    # update for viz SAME and PWSAME simultaneously
        
        z, hatD = self.model(src_batch, tgt_batch)
        if type(z) == dict:
            out_dict = {"hatD": hatD}
        else:
            out_dict = {"z": z, "hatD": hatD}

        if post:
            consq_n = len(tgt_batch.ptr)-1
            out, gt = out_post_fwd(
                out_dict,
                tgt_batch,
                self.ms_dict,
                self.out_rep_cfg,
                consq_n=consq_n                
            )
            return out, gt

        return z, hatD
    
    

""" ========================= HOI Models ========================= """
def prepare_hoi_model_test(model_epoch, device):
    tensor_utils.set_device(device)
    np.set_printoptions(precision=5, suppress=True)
    torch.set_printoptions(precision=5, sci_mode=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # load ms_dict
    if model_epoch.split("/")[-1].isdigit():
        result_dir = "/".join(model_epoch.split("/")[:-1])
    else:
        result_dir = model_epoch
    ms_dict       = torch.load(os.path.join(RESULT_DIR, result_dir, "ms_dict.pt"))
    obj_ms_dict   = torch.load(os.path.join(RESULT_DIR, result_dir, "obj_ms_dict.pt"))
    
    model, cfg = load_rechoir(model_epoch, ms_dict, device)

    model.eval()
    
    return model, cfg, ms_dict, obj_ms_dict


def load_rechoir(model_epoch, ms_dict, device):
    from rechoir.controlnet import load_trained_controlnet
    from pame.skel_pose_graph import SkelPoseGraph

    model, cfg = load_trained_controlnet(model_epoch, device)
    SkelPoseGraph.skel_cfg = cfg["representation"]["skel"]
    SkelPoseGraph.pose_cfg = cfg["representation"]["pose"]
    SkelPoseGraph.ms_dict  = ms_dict
    SkelPoseGraph.part_num = int(cfg["model"].get("part_num", 6))
    
    return model, cfg


""" ========================= SAME Models ========================= """
def prepare_hm_model_test(model_epoch, device):
    # device, printoptions
    tensor_utils.set_device(device)
    np.set_printoptions(precision=5, suppress=True)
    torch.set_printoptions(precision=5, sci_mode=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # load ms_dict
    if model_epoch.split("/")[-1].isdigit():
        result_dir = "/".join(model_epoch.split("/")[:-1])
    else:
        result_dir = model_epoch
    ms_dict = torch.load(os.path.join(RESULT_DIR, result_dir, "ms_dict.pt"))

    # Model
    model, cfg = load_pame(model_epoch, ms_dict, device)
    model.eval()
    
    return model, cfg, ms_dict


def load_pame(model_epoch, ms_dict, device):
    from pame.model import make_load_model    
    from pame.skel_pose_graph import SkelPoseGraph

    model, cfg = make_load_model(model_epoch, device)
    SkelPoseGraph.skel_cfg = cfg["representation"]["skel"]
    SkelPoseGraph.pose_cfg = cfg["representation"]["pose"]
    SkelPoseGraph.ms_dict  = ms_dict
    SkelPoseGraph.part_num = int(cfg["model"].get("part_num", 6))
    
    return model, cfg