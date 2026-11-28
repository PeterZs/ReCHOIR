import torch
from torch_scatter import scatter
from utils import tensor_utils


def _require_shape(name, tensor, ndim, last_dim=None):
    if tensor.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {tuple(tensor.shape)}")
    if last_dim is not None and tensor.shape[-1] != last_dim:
        raise ValueError(
            f"{name} must have last dim {last_dim}, got shape {tuple(tensor.shape)}"
        )


def _require_same_shape(name, a, b):
    if a.shape != b.shape:
        raise ValueError(
            f"{name} shape mismatch: out={tuple(a.shape)}, gt={tuple(b.shape)}"
        )


def compute_p_metric(out, gt):
    gt_p, out_p = gt["p"], out["p"]
    _require_same_shape("p", out_p, gt_p)
    _require_shape("p", out_p, 3, last_dim=3)
    p_dist = torch.linalg.norm((out_p - gt_p), axis=-1)  # [T, sumJ]

    sumJ = gt_p.shape[1]
    b_single_frame = gt["batch"][:sumJ]

    if "mask" in gt:
        mask = gt["mask"].reshape(gt_p.shape[0], -1)[0]
        p_dist = p_dist[:, ~mask]
        b_single_frame = b_single_frame[~mask]

    mean_p_dist = scatter(torch.mean(p_dist, 0), b_single_frame, reduce="mean")  # [B]
    mean_p_dist = torch.mean(mean_p_dist)
    return mean_p_dist


def compute_pa_metric(out, gt):
    gt_pa, out_pa = gt["pa"], out["pa"]
    _require_same_shape("pa", out_pa, gt_pa)
    _require_shape("pa", out_pa, 3, last_dim=3)
    pa_diff = (out_pa - gt_pa) ** 2  # [T, sumJ, 3]
    pa_dist = torch.sqrt(torch.sum(pa_diff, axis=-1))  # [T, sumJ]

    sumJ = gt_pa.shape[1]
    b_single_frame = gt["batch"][:sumJ]

    if "mask" in gt:
        mask = gt["mask"].reshape(out_pa.shape[0], -1)[0]
        pa_dist = pa_dist[:, ~mask]
        b_single_frame = b_single_frame[~mask]

    mean_pa_dist = scatter(torch.mean(pa_dist, 0), b_single_frame, reduce="mean")
    mean_pa_dist = torch.mean(mean_pa_dist)
    return mean_pa_dist


def compute_ra_xz_metric(out, gt):
    gt_ra_xz, out_ra_xz = gt["ra"][..., [2, 3]], out["ra"][..., [2, 3]]
    _require_same_shape("ra", out["ra"], gt["ra"])
    _require_shape("ra", out["ra"], 3, last_dim=4)
    ra_xz_dist = torch.linalg.norm((gt_ra_xz - out_ra_xz), axis=-1)
    return torch.mean(ra_xz_dist)


def compute_ra_theta_metric(out, gt):
    gt_ra_dt, out_ra_dt = gt["ra"][..., [0, 1]], out["ra"][..., [0, 1]]
    ra_dt_dist = torch.linalg.norm((gt_ra_dt - out_ra_dt), axis=-1)
    return torch.mean(ra_dt_dist)


def compute_rtheta_metric(out, gt):
    gt_r_theta, out_r_theta = gt["r"][..., 0], out["r"][..., 0]
    r_theta_diff = torch.abs(gt_r_theta - out_r_theta).mean()
    return r_theta_diff


def compute_rdx_metric(out, gt):
    gt_r_dx, out_r_dx = gt["r"][..., 1], out["r"][..., 1]
    r_dx_diff = torch.abs(gt_r_dx - out_r_dx).mean()
    return r_dx_diff


def compute_rdz_metric(out, gt):
    gt_r_dz, out_r_dz = gt["r"][..., 2], out["r"][..., 2]
    r_dz_diff = torch.abs(gt_r_dz - out_r_dz).mean()
    return r_dz_diff


def compute_rh_metric(out, gt):
    gt_r_h, out_r_h = gt["r"][..., 3], out["r"][..., 3]
    r_h_diff = torch.abs(gt_r_h - out_r_h).mean()
    return r_h_diff


def compute_pen_metric(out, gt):
    out_pa = out["pa"]
    _require_shape("pa", out_pa, 3, last_dim=3)

    if "mask" in gt:
        mask = gt["mask"].reshape(out_pa.shape[0], -1)[0]
        out_pa = out_pa[:, ~mask]

    penetration = torch.mean(torch.min(out_pa[..., 1], tensor_utils.Tensor([0])))
    return penetration


def compute_jerk_metric(out, gt, fps=30):
    """positional jitter (3rd derivative): smootheness of motion.
    https://en.wikipedia.org/wiki/Finite_difference_coefficient
    https://github.com/Xinyu-Yi/TransPose/blob/main/articulate/evaluator.py#L327
    """
    CM2KM = 0.01 * 0.001
    out_pa = out["pa"]  # [T, sumJ, 3]
    if "mask" in gt:
        mask = gt["mask"].reshape(out_pa.shape[0], -1)[0]
        out_pa = out_pa[:, ~mask]

    jerk = (out_pa[3:] - 3 * out_pa[2:-1] + 3 * out_pa[1:-2] - out_pa[:-3]) * (fps**3)
    jerk = jerk.norm(dim=-1).mean() * CM2KM
    return jerk


def compute_slide_metric(out, gt):
    """foot skating
    Mode-Adaptive Neural Networks for Quadruped Motion Control [https://homepages.inf.ed.ac.uk/tkomura/dog.pdf]
    """
    H = 3  # 2.5 TODO change it as a parameter
    out_pa = out["pa"]
    _require_shape("pa", out_pa, 3, last_dim=3)
    if "mask" in gt:
        mask = gt["mask"].reshape(out_pa.shape[0], -1)[0]
        out_pa = out_pa[:, ~mask]

    pv = out_pa[1:] - out_pa[:-1]
    h = out_pa[1:, :, 1]
    contact = torch.clamp(2 - 2 ** (h / H), 0, 1).unsqueeze(-1)
    slide = (pv * contact).norm(dim=-1).mean()
    return slide


def compute_pa_metric_skel_aware_version(out, gt):
    gt_pa, out_pa = gt["pa"], out["pa"]
    err = (gt_pa - out_pa) * (gt_pa - out_pa)
    err /= (gt["height"] ** 2)[..., None, None]
    err = err.mean() * 1000
    return err


def compute_p_metric_skel_aware_version(out, gt):
    gt_pa, out_pa = gt["p"], out["p"]
    err = (gt_pa - out_pa) * (gt_pa - out_pa)
    err /= (gt["height"] ** 2)[..., None, None]
    err = err.mean() * 1000
    return err


def compute_ra_metric_skel_aware_version(out, gt):
    gt_ra_xz, out_ra_xz = gt["ra"][..., [2, 3]], out["ra"][..., [2, 3]]
    err = (gt_ra_xz - out_ra_xz) * (gt_ra_xz - out_ra_xz)
    err /= (gt["height"] ** 2)[..., None]
    err = err.mean() * 1000
    return err


def compute_qR_metric(out, gt):
    gt_qR, out_qR = gt["qR"], out["qR"]
    _require_same_shape("qR", out_qR, gt_qR)
    _require_shape("qR", out_qR, 4)
    qbi = gt["qbi"]
    qR_diff = gt_qR[:, qbi].transpose(2, 3) @ out_qR[:, qbi]
    qR_diff_aa = tensor_utils.matrix_to_axis_angle(qR_diff)
    qR_diff_aa_norm = torch.linalg.norm(qR_diff_aa, dim=-1)
    return qR_diff_aa_norm.mean()


def compute_contact_metrics(out, src_gt, obj_vertices, cp_thres, cp_type,
                            same_out=None):
    if out["cp_ids"].ndim != 3 or out["cp_ids"].shape[1] != 1:
        raise ValueError(
            "compute_contact_metrics expects one target character per call, "
            f"got cp_ids shape {tuple(out['cp_ids'].shape)}"
        )
    if src_gt["cp_ids"].ndim != 3 or src_gt["cp_ids"].shape[1] != 1:
        raise ValueError(
            "compute_contact_metrics expects one source character per call, "
            f"got cp_ids shape {tuple(src_gt['cp_ids'].shape)}"
        )
    _require_shape("out p", out["p"], 3, last_dim=3)
    _require_shape("src p", src_gt["p"], 3, last_dim=3)
    _require_shape("out cp_hp", out["cp_hp"], 4, last_dim=3)
    _require_shape("src cp_hp", src_gt["cp_hp"], 4, last_dim=3)
    _require_shape("out om_hp", out["om_hp"], 3, last_dim=3)
    _require_shape("out om_hqR", out["om_hqR"], 4)
    _require_shape("src cp_m", src_gt["cp_m"], 3)
    if same_out is not None:
        _require_shape("same_out p", same_out["p"], 3, last_dim=3)
    if out["cp_hp"].shape[:2] != out["om_hp"].shape[:2]:
        raise ValueError(
            "out cp_hp and om_hp must share [T, B], "
            f"got cp_hp={tuple(out['cp_hp'].shape[:2])}, om_hp={tuple(out['om_hp'].shape[:2])}"
        )
    if src_gt["cp_hp"].shape[:2] != src_gt["cp_m"].shape[:2]:
        raise ValueError(
            "src cp_hp and cp_m must share [T, B], "
            f"got cp_hp={tuple(src_gt['cp_hp'].shape[:2])}, cp_m={tuple(src_gt['cp_m'].shape[:2])}"
        )

    cp_m = src_gt["cp_m"].squeeze(1).bool()  # [T, sumCp]
    valid_cp = (cp_type == 1).to(cp_m.device).bool() # [sumCp]
    if valid_cp.ndim != 1:
        valid_cp = valid_cp.reshape(-1)
    
    def gather_contact_joints(p, cp_ids):
        # p: [T, J, 3], cp_ids: [T, 1, K] for the single-character eval path.
        cp_ids = cp_ids.squeeze(1).long()
        return torch.gather(
            p,
            dim=1,
            index=cp_ids[..., None].expand(-1, -1, p.shape[-1]),
        )

    # GT
    src_hm_hp = gather_contact_joints(src_gt['p'], src_gt['cp_ids'])
    # src_om_hp = src_gt['om_hp'].squeeze(1)
    src_om_cp_hp = src_gt['cp_hp'].squeeze(1)
    
    src_dists = torch.norm(src_hm_hp - src_om_cp_hp, dim=-1)  # [T, sumCp]
    
    # distance between joint and contact point
    if same_out is not None:
        out_hm_hp = gather_contact_joints(same_out['p'], out['cp_ids'])
    else:
        out_hm_hp = gather_contact_joints(out['p'], out['cp_ids'])
    out_om_cp_hp = out['cp_hp'].squeeze(1)
    
    out_dists = torch.norm(out_hm_hp - out_om_cp_hp, dim=-1)  # [T, sumCp]
    
    # distance between joint and mesh vertices
    verts  = obj_vertices.to(out_hm_hp.device)  # [V, 3]
    om_hp  = out['om_hp']               # [T, 1, 3]
    om_hqR = out['om_hqR'].squeeze(1)   # [T, 3, 3]
    trf_verts = torch.einsum('tij,vj->tvi', om_hqR, verts) + om_hp # [T, V, 3]
    
    verts_dists = torch.cdist(out_hm_hp, trf_verts)     # [T, sumCp, V]
    ck_contact = verts_dists < cp_thres[None, :, None]  # [T, sumCp, V]
    out_cp_m = torch.any(ck_contact, dim=-1)  # [T, sumCp]
    
    valid_cp      = valid_cp.unsqueeze(0).expand_as(cp_m)  # [T, sumCp]
    gt_cp_m_eval  = cp_m & valid_cp      # [T, sumCp]
    out_cp_m_eval = out_cp_m & valid_cp  # [T, sumCp]
    
    mask_TP = gt_cp_m_eval & out_cp_m_eval
    mask_FP = (~gt_cp_m_eval) & out_cp_m_eval
    mask_FN = gt_cp_m_eval & (~out_cp_m_eval)
    mask_TN = (~gt_cp_m_eval) & (~out_cp_m_eval) & valid_cp
    
    cp_dist_num = (gt_cp_m_eval.float() * out_dists).sum(dim=0)
    cp_dist_den = gt_cp_m_eval.float().sum(dim=0)

    # Compute metrics
    metrics = dict()
    metrics["TP"] = (mask_TP).sum(dim=0)
    metrics["FP"] = (mask_FP).sum(dim=0)
    metrics["FN"] = (mask_FN).sum(dim=0)
    metrics["TN"] = (mask_TN).sum(dim=0)
    metrics["cp_dist_num"] = cp_dist_num
    metrics["cp_dist_den"] = cp_dist_den
    
    metrics["TP_all"] = metrics["TP"].sum()
    metrics["FP_all"] = metrics["FP"].sum()
    metrics["FN_all"] = metrics["FN"].sum()
    metrics["TN_all"] = metrics["TN"].sum()
    metrics["cp_dist_num_all"] = cp_dist_num.sum()
    metrics["cp_dist_den_all"] = cp_dist_den.sum()

    return metrics


_metric_matching_ = {
    "p": compute_p_metric,
    "pa": compute_pa_metric,
    "ra_xz": compute_ra_xz_metric,
    "ra_theta": compute_ra_theta_metric,
    "r_theta": compute_rtheta_metric,
    "r_dx": compute_rdx_metric,
    "r_dz": compute_rdz_metric,
    "r_h": compute_rh_metric,
    "pen": compute_pen_metric,
    "jerk": compute_jerk_metric,
    "slide": compute_slide_metric,
    "pa_skel_aware": compute_pa_metric_skel_aware_version,
    "p_skel_aware": compute_p_metric_skel_aware_version,
    "ra_skel_aware": compute_ra_metric_skel_aware_version,
    "qR": compute_qR_metric,
    
    # ReCHOIR
    "o_contact": compute_contact_metrics,
}


def get_metric_function(ltype):
    return _metric_matching_[ltype]


def get_metric_names():
    return list(_metric_matching_.keys())


def compute_metric(metric_cfg, out, gt):
    metrics = dict()
    for key in metric_cfg:
        ftn = get_metric_function(key)
        metrics[key] = ftn(out, gt)
    return metrics

def compute_om_metric(metric_cfg, out, src_gt,
                      obj_vertices, cp_thres, cp_type, same_out=None):
    metrics = dict()
    metrics = compute_contact_metrics(out, src_gt, obj_vertices, cp_thres,
                                      cp_type=cp_type, same_out=same_out)
    # for key in metric_cfg:
    #     ftn = get_metric_function(key)
    #     metrics[key] = ftn(out, src_gt, obj_vertices, cp_thres)
    return metrics
