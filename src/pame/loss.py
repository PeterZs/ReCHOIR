import torch
from functools import partial
from utils import tensor_utils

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
    return torch.nn.MSELoss()(gt["gqR"][:, qbi], out["gqR"][:, qbi])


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
    # contact = torch.clamp(2- 2**(h/H), 0, 1).unsqueeze(-1)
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


def compute_z_gauss_loss(out, gt):
    z = out["z"]
    mu = z.mean(dim=0)
    std = z.std(dim=0)
    return torch.mean(mu**2 + (std - 1) ** 2)



### Loss functions for CHOIR ###
def compute_relative_jnt_and_cp_loss(out):
    consq_n = out["p"].shape[0]
    mask = out["cp_m"].reshape(consq_n, -1)
    
    out_cp_hp  = out["cp_hp"].reshape(consq_n, -1, 3)
    out_jnt_hp = out["p"]

    out_cp_hp  = out_cp_hp[mask]
    out_jnt_hp = out_jnt_hp[mask]

    return torch.nn.MSELoss()(out_cp_hp, out_jnt_hp)

def compute_global_jnt_and_cp_loss(out):
    consq_n = out["pa"].shape[0]
    mask = out["cp_m"].reshape(consq_n, -1)
    
    out_cp_gp  = out["cp_gp"].reshape(consq_n, -1, 3)
    out_jnt_gp = out["pa"]
    
    out_cp_gp  = out_cp_gp[mask]
    out_jnt_gp = out_jnt_gp[mask]
    
    return torch.nn.MSELoss()(out_cp_gp, out_jnt_gp)

def compute_mask_p_loss(out, gt, part_m):
    consq_n = part_m.shape[0]
    part_m = part_m.reshape(consq_n, -1)
    
    out_p = out["p"][~part_m]
    gt_p  = gt["p"][~part_m]
    
    return torch.nn.MSELoss()(out_p, gt_p)

def compute_mask_q_loss(out, gt, part_m):
    consq_n = part_m.shape[0]    
    part_m = part_m.reshape(consq_n, -1)
    
    qbi = gt["qbi"]
    mask = ~part_m & qbi.unsqueeze(0)
    
    return torch.nn.MSELoss()(gt["qR"][mask], out["qR"][mask])

def compute_affordance_loss(out, gt_afford):
    out_afford = out["affordance"]
    
    # return torch.nn.BCELoss()(out_afford, gt_afford)
    return torch.nn.MSELoss()(out_afford, gt_afford)

def compute_aff_contact_loss(out, gt, input_cond, ocond):
    eps = 1e-8
    sigma = 2.0 # cm
    
    _, pcd, gt_dists, aff_m = input_cond
    
    gt_ndist  = torch.exp(-0.5*((gt_dists  / sigma) ** 2))    
    w = gt_ndist * aff_m
    w = w / (w.sum(dim=-1, keepdim=True) + eps)
    
    # soft contact point
    om_hT = tensor_utils.tensor_p2T(ocond['hp'])
    om_hT[..., :3, :3] = tensor_utils.tensor_q2qR(ocond['hq'])
    pcd_hp = torch.cat([pcd, torch.ones_like(pcd[..., :1])], dim=-1)
    pcd_hp = torch.bmm(om_hT, pcd_hp.transpose(1,2)).transpose(1,2)[...,:3]
    
    p_contact = torch.einsum("bjv,bvc->bjc", w, pcd_hp)
    
    out_p = out['p'].reshape(p_contact.shape)
    loss = torch.nn.SmoothL1Loss(beta=0.02, reduction='none')(out_p, p_contact).sum(dim=-1)
    loss = (loss * aff_m.squeeze(-1)).sum() / (aff_m.sum() + eps)
    
    return loss
    
def compute_aff_kl_loss(out, gt, input_cond, ocond):
    eps=1e-8
    sigma = 2.0 # cm
    
    _, _, gt_dists, aff_m = input_cond
    
    out_dists = out["affordance"]  # dists
    out_ndist = torch.exp(-0.5*((out_dists / sigma) ** 2))
    gt_ndist  = torch.exp(-0.5*((gt_dists  / sigma) ** 2))
    
    gt_w = gt_ndist * aff_m
    gt_w = gt_w / (gt_w.sum(dim=-1, keepdim=True) + eps)
    
    out_w = out_ndist * aff_m
    out_w = out_w / (out_w.sum(dim=-1, keepdim=True) + eps)
        
    loss = (gt_w * (torch.log(gt_w + eps) - torch.log(out_w + eps))).sum(dim=-1)
    loss = (loss * aff_m.squeeze(-1)).sum() / (aff_m.sum() + eps)
    
    return loss

def softmin(x, dim, tau=2.0):
    # tau 2 cm
    return -tau * torch.logsumexp(-x / tau, dim=dim)

def compute_aff_dist_loss(out, gt, input_cond, ocond):
    eps = 1e-8
    sigma = 2.0 # cm
    
    out_dists = out["affordance"]  # dists
    _, _, gt_dists, aff_m = input_cond
    
    # out_softmin = softmin(out_dists, dim=-1)
    # gt_softmin = softmin(gt_dists, dim=-1)
    out_softmin = torch.exp(-0.5*((out_dists / sigma) ** 2))
    gt_softmin  = torch.exp(-0.5*((gt_dists / sigma) ** 2))

    loss = (out_softmin - gt_softmin).abs()
    # loss = (loss * aff_m.squeeze(-1)).sum() / (aff_m.sum() + eps)
    loss = (loss * aff_m).sum() / (aff_m.sum() + eps)
    
    return loss

def compute_aff_mask_p_loss(out, gt, input_cond, ocond):
    eps = 1e-8
    consq_n, _, _, _ = out['qR'].shape
    
    # combine affordance mask and ee mask
    aff_m = ~input_cond[-1]
    _, J, _ = aff_m.shape
    qbi = gt['qbi'].expand(consq_n, -1)
    qbi = qbi.reshape(-1,J)
    mask = aff_m.squeeze(-1) & qbi
    
    out_p = out["p"].reshape(-1, J, 3)
    gt_p  = gt["p"].reshape(-1, J, 3)
    
    loss = torch.nn.SmoothL1Loss(beta=0.02, reduction='none')(out_p, gt_p).sum(dim=-1)
    loss = (loss * mask.float()).sum() / (mask.float().sum() + eps)
    
    return loss

def compute_aff_mask_q_loss(out, gt, input_cond, ocond):
    eps = 1e-8
    consq_n, _, _, _ = out['qR'].shape
    
    # combine affordance mask and ee mask
    aff_m = ~input_cond[-1]
    _, J, _ = aff_m.shape
    qbi = gt['qbi'].expand(consq_n, -1)
    qbi = qbi.reshape(-1,J)
    mask = aff_m.squeeze(-1) & qbi
    
    # geodesic loss
    out_qR = out['qR'].reshape(-1, J, 3, 3)
    gt_qR  = gt['qR'].reshape(-1, J, 3, 3)
    R_rel = out_qR @ gt_qR.transpose(-1, -2)
    tr = R_rel.diagonal(dim1=-2, dim2=-1).sum(-1)
    cos = (tr - 1.0) * 0.5
    cos = torch.clamp(cos, -1.0 + 1e-6, 1.0 - 1e-6)
    loss = torch.acos(cos)
    
    # masked mean
    loss = (loss * mask.float()).sum() / (mask.float().sum() + eps)
        
    return loss


def compute_obj2ijnts_vec_loss(out, src_gt):
    out_com2jnts = out["obj2ijnt"]
    out_vec_dir = out_com2jnts / (out_com2jnts.norm(dim=-1, keepdim=True) + 1e-8)
    
    src_com2jnts = src_gt["obj2ijnt"]
    src_vec_dir = src_com2jnts / (src_com2jnts.norm(dim=-1, keepdim=True) + 1e-8)

    cos_sim = (out_vec_dir * src_vec_dir).sum(dim=-1)
    
    return torch.mean(1.0 - cos_sim)

def compute_obj2ints_vec_loss(out, src_gt):
    out_com2jnts = out["obj2jnt"]
    out_vec_dir = out_com2jnts / (out_com2jnts.norm(dim=-1, keepdim=True) + 1e-8)
    
    src_com2jnts = src_gt["obj2jnt"]
    src_vec_dir = src_com2jnts / (src_com2jnts.norm(dim=-1, keepdim=True) + 1e-8)

    # cosine similarity loss
    cos_sim = torch.nn.functional.cosine_similarity(out_vec_dir, src_vec_dir, dim=-1)
    # cos_sim = (out_vec_dir * src_vec_dir).sum(dim=-1)
    
    return torch.mean(1.0 - cos_sim)
    
    

def compute_geodesic_loss(out, gt):
    consq_n = out["qR"].shape[0]
    
    out_q = out["qR"]
    out_q = out_q.reshape(-1, out_q.shape[-2], out_q.shape[-1])
    gt_q  = gt["qR"]
    gt_q  = gt_q.reshape(-1, gt_q.shape[-2], gt_q.shape[-1])
    
    qbi = gt["qbi"]
    qbi = torch.concat([qbi] * consq_n)
    out_q = out_q[~qbi]
    gt_q  = gt_q[~qbi]
        
    # Compute the geodesic distance between the two rotation matrices
    m = torch.bmm(gt_q, out_q.transpose(1, 2))
    trace = (m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2] - 1) / 2.0
    trace = torch.clamp(trace, -1.0, 1.0)
    
    # theta = torch.acos(trace)
    sin = torch.sqrt(torch.clamp(1-trace**2, min=1e-6))
    theta = torch.atan2(sin, trace)
        
    return theta.mean()

def compute_scaled_r_loss(out, gt):
    out_r = out["r"]
    gt_r  = gt.reshape(*out_r.shape)
    
    return torch.nn.MSELoss()(out_r, gt_r)

_loss_matching_ = {
    "p": partial(default_mse_loss, "p"),
    "r": partial(default_mse_loss, "r_n"),
    "c": partial(default_mse_loss, "c"),
    "pv": partial(default_mse_loss, "pv"),
    "ra": partial(default_mse_loss, "ra"),
    "z": compute_z_loss,
    "q": compute_q_loss,
    "cv": compute_cv_loss,
    "pen": compute_pen_loss,
    "jerk": compute_jerk_loss,
    "slide": compute_slide_loss,
    "z_gauss": compute_z_gauss_loss,
    # PWSAME
    "gq": compute_gq_loss,
    "z_g": compute_z_g_loss,
    "z_p": compute_z_p_loss,



    # CHOIR
    "cp_hp": compute_relative_jnt_and_cp_loss,
    "cp_gp": compute_global_jnt_and_cp_loss,
    "mask_p": compute_mask_p_loss,
    "mask_q": compute_mask_q_loss,
    
    "affordance": compute_affordance_loss,
    "aff_contact": compute_aff_contact_loss,
    "aff_kl": compute_aff_kl_loss,
    "aff_dist": compute_aff_dist_loss,
    "aff_mask_p": compute_aff_mask_p_loss,
    "aff_mask_q": compute_aff_mask_q_loss,
    
    "geo": compute_geodesic_loss,
    "scaled_r": compute_scaled_r_loss,
    
    "obj2ijnts_vec": compute_obj2ijnts_vec_loss,
    "obj2jnts_vec": compute_obj2ints_vec_loss,
}


def get_loss_function(ltype):
    return _loss_matching_[ltype]


def get_loss_names():
    return list(_loss_matching_.keys())

# cond_batch
# [0]: cp position (target position)
# [1]: cp mask
# [2]: scaled char r
def compute_loss(loss_cfg, out, gt, ocond=None, input_cond=None):
    # ocond: hp, hq, cp_m, cp_hp, cp_ids, cpart_m
    # input_cond: om_hT, obj_pcd, tgt_ocond_batch["affordance"], tgt_afford_mask
    losses = dict()
    loss_sum = 0.0
    for key, weight in loss_cfg.items():
        if weight > 1e-8:
            ftn = get_loss_function(key)
            try:
                if "cp" in key:
                    loss = ftn(out)
                elif "aff" in key:
                    loss = ftn(out, gt, input_cond, ocond)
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

