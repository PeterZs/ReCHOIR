import torch
import torch.nn.functional as F
from functools import partial
from utils import tensor_utils


def _safe_mean(loss, mask=None, eps=1e-8):
    if mask is None:
        return loss.mean()
    while mask.dim() < loss.dim():
        mask = mask.unsqueeze(-1)
    return (loss * mask).sum() / (mask.sum() + eps)


def _xz(x):
    return x[..., [0, 2]]


def _velocity(x):
    return x[1:] - x[:-1]


def _huber(x, beta=1.0):
    return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none", beta=beta)


### Loss functions for (PW)SAME ###
def default_mse_loss(loss_key, out, gt):
    y_gt, y_out = gt[loss_key], out[loss_key]

    if ("mask" in gt) and (loss_key != "r") and (loss_key != "ra"):
        mask = gt["mask"].reshape(-1, y_gt.shape[1])[0]
        y_gt, y_out = y_gt[:, ~mask], y_out[:, ~mask]
        
    if y_gt.dtype == torch.bool:
        y_gt = y_gt.float()
    if y_out.dtype == torch.bool:
        y_out = y_out.float()

    return torch.nn.MSELoss()(y_gt, y_out)


def compute_q_loss(out, gt):
    qbi = gt["qbi"]
    return torch.nn.MSELoss()(gt["qR"][:, qbi], out["qR"][:, qbi])

def compute_geo_loss(out, gt):
    qbi = gt["qbi"]
    
    out_qR = out["qR"][:, qbi]
    gt_qR  = gt["qR"][:, qbi]
    
    R_rel = out_qR @ gt_qR.transpose(-1, -2)
    tr = R_rel.diagonal(dim1=-2, dim2=-1).sum(-1)
    cos = (tr - 1.0) * 0.5
    cos = cos.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    theta = (1.0 - cos)
    
    return theta.mean()

def compute_gq_loss(out, gt):
    qbi = gt["qbi"]
    return torch.nn.MSELoss()(gt["gq"][:, qbi], out["gq"][:, qbi])


def compute_cv_loss(out, gt):
    gt_c = gt["c"][:, :, 0]
    pv_norm = torch.norm(out["pv"], dim=-1)
    return torch.mean(gt_c[1:] * pv_norm)


def compute_pen_loss(out, gt):
    out_pa = out["pa"] 
    if "mask" in gt:
        mask = gt["mask"].reshape(out_pa.shape[0], -1)[0]
        out_pa = out_pa[:, ~mask]
    return torch.mean(torch.min(out_pa[..., 1], tensor_utils.Tensor([0])) ** 2)


def compute_jerk_loss(out, gt, fps=30):
    CM2KM = 0.01 * 0.001
    out_pa = out["pa"]

    if "mask" in gt:
        mask = gt["mask"].reshape(out_pa.shape[0], -1)[0]
        out_pa = out_pa[:, ~mask]

    jerk = (out_pa[3:] - 3 * out_pa[2:-1] + 3 * out_pa[1:-2] - out_pa[:-3]) * (fps**3)
    jerk = jerk.norm(dim=-1) * CM2KM
    jerk_loss = (jerk**2).mean()
    return jerk_loss


def compute_slide_loss(out, gt):
    H = 3  # 2.5 TODO change it as a parameter
    out_pa = out["pa"]
    if "mask" in gt:
        mask = gt["mask"].reshape(out_pa.shape[0], -1)[0]
        out_pa = out_pa[:, ~mask]

    pv = out_pa[1:] - out_pa[:-1]
    h = out_pa[1:, :, 1]
    
    contact = torch.clamp(1 - h / H, 0, 1).unsqueeze(-1)
    slide = (pv * contact).norm(dim=-1)
    slide_loss = (slide**2).mean()
    return slide_loss


def compute_z_loss(out, gt):
    z_loss = torch.nn.MSELoss()(out["z"], out["z_tgt"])
    return z_loss

def compute_z_g_loss(out, gt):
    z_loss = torch.nn.MSELoss()(out["z_g"], out["z_g_tgt"])
    return z_loss

def compute_z_p_loss(out, gt):
    z_loss = torch.nn.MSELoss()(out["z_p"], out["z_p_tgt"])
    return z_loss

# def compute_kernel(x, y):
#     x_size = x.size(0)
#     y_size = y.size(0)
#     dim = x.size(1)
#     tiled_x = x.unsqueeze(1).expand(x_size, y_size, dim)
#     tiled_y = y.unsqueeze(0).expand(x_size, y_size, dim)
#     kernel_input = (tiled_x - tiled_y).pow(2).mean(2)/float(dim)
#     return torch.exp(-kernel_input) # (x_size, y_size)

# def compute_mmd(x, y):
#     x_kernel = compute_kernel(x, x)
#     y_kernel = compute_kernel(y, y)
#     xy_kernel = compute_kernel(x, y)
#     mmd = x_kernel.mean() + y_kernel.mean() - 2*xy_kernel.mean()
#     return mmd

# def mmd_loss(z):
#     prior_samples = torch.randn_like(z)
#     return compute_mmd(z, prior_samples)



### Loss functions for ReCHOIR ###
def compute_contact_dist_loss(out, src_gt):
    cp_m = src_gt["cp_m"]
    out_cp_hp = out["cp_hp"]
    out_ij_hp = out["ij_hp"]
    
    dist = torch.norm(out_cp_hp - out_ij_hp, dim=-1)
    loss = (cp_m * dist.pow(2)).sum() / (cp_m.sum() + 1e-8)
    return loss

def compute_joint_2_dsp_dist_loss(out, src_gt):
    dist_out = out["dist_dsp"]
    dist_src = src_gt["dist_dsp"]
    
    w_mat = src_gt["w_int"]
        
    err = (dist_out - dist_src).pow(2)
    loss = (w_mat * err).sum() / (w_mat.sum() + 1e-8)    
    return loss

def compute_joint_2_dsp_dir_loss(out, src_gt):
    nvec_out = out["vec_dsp"]
    nvec_gt  = src_gt["vec_dsp"]
    dot = (nvec_out * nvec_gt).sum(dim=-1).clamp(-1.0, 1.0)
    
    w_mat = src_gt["w_int"]
        
    err = (1.0 - dot).pow(2)
    loss = (w_mat * err).sum() / (w_mat.sum() + 1e-8)
    return loss


def pcd_bottom_mean_y(pcd, k=16):
    y = pcd[..., 1]
    k = min(k, y.shape[-1])
    topk = torch.topk(y, k=k, dim=-1, largest=False).values
    return topk.mean(dim=-1)

def pcd_ground_contact_mask(pcd, k=16, h_eps=2.0):
    src_bottom_y = pcd_bottom_mean_y(pcd, k)
    return (src_bottom_y < h_eps).float()

def get_topk_indices(pcd, k=16):
    y = pcd[..., 1]
    k = min(k, y.shape[-1])
    topk_indices = torch.topk(y, k=k, dim=-1, largest=False).indices
    return topk_indices

def gather_points_by_idx(pcd, idx):
    idx_expand = idx.unsqueeze(-1).expand(*idx.shape, pcd.shape[-1])
    return torch.gather(pcd, dim=-2, index=idx_expand)


def compute_pen_obj_loss(out, src_gt):
    out_pcd_hp = out["pcd_hp"]    
    out_pcd_mean_y = pcd_bottom_mean_y(out_pcd_hp)
    pen_err = F.relu(-out_pcd_mean_y)
    
    return (pen_err ** 2).mean()


def compute_topk_float_obj_loss(out, src_gt):
    out_pcd_hp = out["pcd_hp"]
    src_pcd_hp = src_gt["pcd_hp"]
    
    topk_idx = get_topk_indices(src_pcd_hp)
    out_support = gather_points_by_idx(out_pcd_hp, topk_idx)
    out_support_y = out_support[..., 1].mean(dim=-1)
    
    gt_gc_m    = pcd_ground_contact_mask(src_pcd_hp)

    return (gt_gc_m * (out_support_y ** 2)).sum() / (gt_gc_m.sum() + 1e-8)


def compute_obj_static_loss(out, src_gt, k=16, ground_eps=2.0,
                            static_vel_eps=1.0, beta=1.0):
    out_v = _velocity(_xz(out["om_pa"]))
    src_v = _velocity(_xz(src_gt["om_pa"]))
    src_speed = src_v.norm(dim=-1)

    src_ground = pcd_ground_contact_mask(src_gt["pcd_hp"], k=k, h_eps=ground_eps)
    ground_pair = src_ground[1:] * src_ground[:-1]
    static = ground_pair * (src_speed < static_vel_eps).float()

    return _safe_mean(_huber(out_v, beta=beta).sum(dim=-1), static)

def compute_om_traj_shape_loss(out, src_gt):
    out_pa = out["om_pa"]
    src_pa = src_gt["om_pa"]

    out_rel = out_pa - out_pa[:1]
    src_rel = src_pa - src_pa[:1]

    out_len = (out_pa[1:] - out_pa[:-1]).norm(dim=-1).sum(dim=0)
    src_len = (src_pa[1:] - src_pa[:-1]).norm(dim=-1).sum(dim=0)

    out_len = out_len.clamp_min(1e-6)[None, :, None]
    src_len = src_len.clamp_min(1e-6)[None, :, None]

    out_shape = out_rel / out_len
    src_shape = src_rel / src_len

    return torch.nn.MSELoss()(src_shape, out_shape)




_loss_matching_ = {
    # PAME
    "p": partial(default_mse_loss, "p"),
    "r": partial(default_mse_loss, "r_n"),
    "c": partial(default_mse_loss, "c"),
    "pv": partial(default_mse_loss, "pv"),
    "z": compute_z_loss,
    "z_g": compute_z_g_loss,
    "z_p": compute_z_p_loss,
    "q": compute_q_loss,
    "cv": compute_cv_loss,
    "pen": compute_pen_loss,
    "jerk": compute_jerk_loss,
    "slide": compute_slide_loss,
        
    # CHOIR
    "o_con_dist": compute_contact_dist_loss,
    "o_dsp_dist": compute_joint_2_dsp_dist_loss,
    "o_dsp_dir": compute_joint_2_dsp_dir_loss,
    
    "o_pen": compute_pen_obj_loss,
    "o_topk_float": compute_topk_float_obj_loss,
    "o_static": compute_obj_static_loss,
    "o_traj": compute_om_traj_shape_loss,
}


def get_loss_function(ltype):
    return _loss_matching_[ltype]


def get_loss_names():
    return list(_loss_matching_.keys())

# cond_batch
# [0]: cp position (target position)
# [1]: cp mask
# [2]: scaled char r
def compute_loss(loss_cfg, out, gt, src_gt, out_pame=None):
    # ocond: hp, hq, cp_m, cp_hp, cp_ids, cpart_m
    # input_cond: om_hT, obj_pcd, tgt_ocond_batch["affordance"], tgt_afford_mask
    losses = dict()
    loss_sum = 0.0
    for key, weight in loss_cfg.items():
        if weight > 1e-8:
            ftn = get_loss_function(key)
            try:
                if "o_" in key:
                    loss = ftn(out, src_gt)
                else:
                    if out_pame is not None:
                        loss = ftn(out, out_pame)
                    else:
                        loss = ftn(out, gt)
            except:
                # from IPython import embed
                # embed()
                # exit()
                breakpoint()
            if torch.isnan(loss):
                print(key, "NaN occured")
                # from IPython import embed
                # embed()
                # exit()
                breakpoint()
            weighted_loss = loss * weight
            losses[key] = weighted_loss
            loss_sum += weighted_loss
    losses["total"] = loss_sum
    return losses
