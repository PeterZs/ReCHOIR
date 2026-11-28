import argparse
import gc

import torch
import tqdm

from mypath import *
from rechoir.dataset_hoi import get_mi_src_tgt_all_frames, get_obj_input_batch
from rechoir.metric import compute_metric, compute_om_metric
from inference.data_loader import load_dataset
from inference.model_loader import HOIModel
from utils import tensor_utils


def sync_if_cuda(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)

def _xz(x):
    return x[..., [0, 2]]


def _velocity(x):
    return x[1:] - x[:-1]


def _accumulate_root_rT(root_r):
    """
    root_r: [T, B, ...] relative human-root motion
    returns accumulated SE(3): [T, B, 4, 4]
    """
    root_rT = tensor_utils.tensor_r_to_rT(root_r)
    root_rT_accum = root_rT.clone()
    for fi in range(1, root_rT_accum.shape[0]):
        root_rT_accum[fi] = root_rT_accum[fi - 1] @ root_rT_accum[fi]
    return root_rT_accum


def _apply_rT_to_points(points_hp, root_rT_accum):
    """
    points_hp: [T, B, P, 3] in human-root-relative frame
    returns   [T, B, P, 3] in pa/world-like frame
    """
    qR = root_rT_accum[..., :3, :3]
    p = root_rT_accum[..., :3, 3]
    return points_hp @ qR.transpose(-1, -2) + p.unsqueeze(-2)


def _apply_rT_to_centers(points_hp, root_rT_accum):
    """
    points_hp: [T, B, 3] in human-root-relative frame
    returns   [T, B, 3] in pa/world-like frame
    """
    qR = root_rT_accum[..., :3, :3]
    p = root_rT_accum[..., :3, 3]
    return (qR @ points_hp.unsqueeze(-1)).squeeze(-1) + p

def _bottom_indices(pcd, k=16):
    y = pcd[..., 1]
    k = min(k, y.shape[-1])
    return torch.topk(y, k=k, dim=-1, largest=False).indices


def _gather_points(x, idx):
    """
    x:   [T, B, P, C]
    idx: [T, B, K]
    """
    idx = idx.unsqueeze(-1).expand(*idx.shape, x.shape[-1])
    return torch.gather(x, dim=-2, index=idx)


def _stable_ground_masks(src_bottom, ground_eps=2.0, ground_v_eps=1.0):
    """
    src_bottom: [T, B] absolute/world bottom height
    """
    src_ground_by_height = src_bottom < ground_eps
    if src_bottom.shape[0] <= 1:
        return src_ground_by_height, src_ground_by_height.new_zeros(src_ground_by_height.shape)

    src_bottom_v = _velocity(src_bottom).abs()
    src_ground_pair = (
        src_ground_by_height[1:]
        & src_ground_by_height[:-1]
        & (src_bottom_v < ground_v_eps)
    )
    src_ground_frame = src_ground_by_height.clone()
    src_ground_frame[1:] = src_ground_frame[1:] & src_ground_pair
    src_ground_frame[:-1] = src_ground_frame[:-1] & src_ground_pair
    return src_ground_frame, src_ground_pair


def _zeros_like_count(device):
    return torch.tensor(0.0, device=device)


def _ensure_obj_metric_frames(x, name="obj"):
    """
    Ensures floor-related metric inputs exist in pa/world-like frame.

    Required after this function:
      - x["pcd_pa"]: [T, B, P, 3]
      - x["om_pa"] : [T, B, 3]

    If missing, they are synthesized from hp + r when possible.
    """
    y = dict(x)

    has_pcd_pa = "pcd_pa" in y
    has_om_pa = "om_pa" in y

    if has_pcd_pa and has_om_pa:
        return y

    if "r" not in y:
        missing = []
        if not has_pcd_pa:
            missing.append("pcd_pa")
        if not has_om_pa:
            missing.append("om_pa")
        raise ValueError(
            f"{name} is missing {missing}, and also has no `r` to synthesize them from hp."
        )

    root_rT_accum = _accumulate_root_rT(y["r"])

    if not has_pcd_pa:
        if "pcd_hp" not in y:
            raise ValueError(
                f"{name} is missing `pcd_pa`, and `pcd_hp` is not available for synthesis."
            )
        y["pcd_pa"] = _apply_rT_to_points(y["pcd_hp"], root_rT_accum)
        if "cp_hp" in y and "cp_pa" not in y:
            y["cp_pa"] = _apply_rT_to_points(y["cp_hp"], root_rT_accum)
        if "dsp_hp" in y and "dsp_pa" not in y:
            y["dsp_pa"] = _apply_rT_to_points(y["dsp_hp"], root_rT_accum)

    if not has_om_pa:
        if "om_hp" not in y:
            raise ValueError(
                f"{name} is missing `om_pa`, and `om_hp` is not available for synthesis."
            )
        y["om_pa"] = _apply_rT_to_centers(y["om_hp"], root_rT_accum)

    return y


def _check_obj_metric_shapes(out, src_gt):
    if out["pcd_pa"].ndim != 4 or src_gt["pcd_pa"].ndim != 4:
        raise ValueError(
            "Object metric expects pcd_pa shape [T, B, P, 3], "
            f"got out={tuple(out['pcd_pa'].shape)}, src={tuple(src_gt['pcd_pa'].shape)}"
        )
    if out["om_pa"].ndim != 3 or src_gt["om_pa"].ndim != 3:
        raise ValueError(
            "Object metric expects om_pa shape [T, B, 3], "
            f"got out={tuple(out['om_pa'].shape)}, src={tuple(src_gt['om_pa'].shape)}"
        )
    if out["pcd_pa"].shape[:2] != src_gt["pcd_pa"].shape[:2]:
        raise ValueError(
            "Object metric expects matching [T, B] for out/src pcd_pa, "
            f"got out={tuple(out['pcd_pa'].shape[:2])}, src={tuple(src_gt['pcd_pa'].shape[:2])}"
        )
    if out["om_pa"].shape[:2] != src_gt["om_pa"].shape[:2]:
        raise ValueError(
            "Object metric expects matching [T, B] for out/src om_pa, "
            f"got out={tuple(out['om_pa'].shape[:2])}, src={tuple(src_gt['om_pa'].shape[:2])}"
        )


def compute_obj_motion_items(
    out,
    src_gt,
    support_k=16,
    ground_eps=2.0,
    ground_v_eps=1.0,
    floating_eps=2.0,
    static_vel_eps=1.0,
    sliding_eps=1.0,
):
    out = _ensure_obj_metric_frames(out, name="out")
    src_gt = _ensure_obj_metric_frames(src_gt, name="src_gt")
    _check_obj_metric_shapes(out, src_gt)

    device = out["pcd_pa"].device
    dtype = torch.float32

    out_pcd_pa = out["pcd_pa"]   # [T, B, P, 3], absolute/world-like
    src_pcd_pa = src_gt["pcd_pa"]

    k = min(support_k, out_pcd_pa.shape[-2])

    # get target bottom points
    out_bottom_idx = _bottom_indices(out_pcd_pa, k=k)          # [T, B, K]
    out_bottom_pts = _gather_points(out_pcd_pa, out_bottom_idx)
    out_bottom_y = out_bottom_pts[..., 1]                      # [T, B, K]
    out_bottom_h = out_bottom_y.mean(dim=-1)                   # [T, B]
    out_bottom_min = out_bottom_y.min(dim=-1).values           # [T, B]

    # get source support-corresponding points
    src_support_idx = _bottom_indices(src_pcd_pa, k=k)         # [T, B, K]
    src_support_pts = _gather_points(src_pcd_pa, src_support_idx)
    out_support_pts = _gather_points(out_pcd_pa, src_support_idx)

    src_support_y = src_support_pts[..., 1]                    # [T, B, K]
    src_support_h = src_support_y.mean(dim=-1)                 # [T, B]

    # grounded/static mask
    src_ground, src_ground_pair = _stable_ground_masks(
        src_support_h,
        ground_eps=ground_eps,
        ground_v_eps=ground_v_eps,
    )

    # ------------------------------------------------------------------
    # Ground penetration artifacts
    # ------------------------------------------------------------------
    ground_pen_rate_num = (out_bottom_min < -ground_eps).float().sum()
    ground_pen_rate_den = torch.tensor(
        out_bottom_min.numel(), device=device, dtype=dtype
    )

    # ------------------------------------------------------------------
    # Floating artifacts
    # ------------------------------------------------------------------
    floating_delta = out_bottom_h - src_support_h              # [T, B]
    floating_height_den = src_ground.float().sum()

    floating_rate_num = (
        ((floating_delta > floating_eps) & src_ground).float().sum()
    )
    floating_rate_den = floating_height_den

    # ------------------------------------------------------------------
    # Sliding artifacts
    # ------------------------------------------------------------------
    if out_pcd_pa.shape[0] > 1:
        out_support_ctr_xz = _xz(out_support_pts).mean(dim=-2)   # [T, B, 2]
        src_support_ctr_xz = _xz(src_support_pts).mean(dim=-2)   # [T, B, 2]

        out_support_speed = _velocity(out_support_ctr_xz).norm(dim=-1)  # [T-1, B]
        src_support_speed = _velocity(src_support_ctr_xz).norm(dim=-1)  # [T-1, B]

        src_static = src_ground_pair & (src_support_speed < static_vel_eps)

        sliding_speed_den = src_static.float().sum()
        sliding_rate_num = (
            ((out_support_speed > sliding_eps) & src_static).float().sum()
        )
        sliding_rate_den = sliding_speed_den
    else:
        sliding_speed_den = _zeros_like_count(device)
        sliding_rate_num = _zeros_like_count(device)
        sliding_rate_den = _zeros_like_count(device)

    return {
        "ground_pen_rate_num": ground_pen_rate_num,
        "ground_pen_rate_den": ground_pen_rate_den,
        "floating_rate_num": floating_rate_num,
        "floating_rate_den": floating_rate_den,
        "sliding_rate_num": sliding_rate_num,
        "sliding_rate_den": sliding_rate_den,
    }


def finalize_obj_metrics(items):
    eps = 1e-8
    return {
        "ground_pen_rate": items["ground_pen_rate_num"] / (items["ground_pen_rate_den"] + eps),
        "floating_rate": items["floating_rate_num"] / (items["floating_rate_den"] + eps),
        "sliding_rate": items["sliding_rate_num"] / (items["sliding_rate_den"] + eps),
    }


def add_items(dst, src):
    for key, val in src.items():
        dst[key] += val.detach().cpu()


def make_source_obj_motion_out(hm_out, obj_batch, tgt_batch):
    consq_n = len(tgt_batch.ptr) - 1
    obj_out = {}

    obj_out["r"] = hm_out["r"]
    obj_out["om_hp"] = obj_batch["om"][..., :3]
    obj_out["om_hq"] = obj_batch["om"][..., 3:]
    obj_out["om_hqR"] = tensor_utils.tensor_q2qR(obj_batch["om"][..., 3:])
    obj_out["cp_ids"] = tgt_batch.contact_joints.reshape(consq_n, -1, 8)

    # Accumulated human-root transform: hp -> pa
    root_rT_accum = _accumulate_root_rT(hm_out["r"])

    # Object center in pa
    obj_out["om_pa"] = _apply_rT_to_centers(obj_out["om_hp"], root_rT_accum)

    # Object samples in hp
    pts = torch.cat((obj_batch["cp_lp"], obj_batch["pcd"], obj_batch["dsp"]), dim=-2)
    pts_hp = pts @ obj_out["om_hqR"].transpose(-1, -2) + obj_out["om_hp"].unsqueeze(-2)

    split_sizes = [
        obj_batch["cp_lp"].shape[-2],
        obj_batch["pcd"].shape[-2],
        obj_batch["dsp"].shape[-2],
    ]
    obj_out["cp_hp"], obj_out["pcd_hp"], obj_out["dsp_hp"] = torch.split(
        pts_hp, split_sizes, dim=-2
    )

    # Same samples in pa
    pts_pa = _apply_rT_to_points(pts_hp, root_rT_accum)
    obj_out["cp_pa"], obj_out["pcd_pa"], obj_out["dsp_pa"] = torch.split(
        pts_pa, split_sizes, dim=-2
    )

    return obj_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="rechoir")
    parser.add_argument("--dataset", type=str, default="ReCHOIR/test/OMOMO")
    # parser.add_argument("--dataset", type=str, default="ReCHOIR/test/BEHAVE")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--support_k", type=int, default=16)
    parser.add_argument("--ground_eps", type=float, default=2.0)
    parser.add_argument("--ground_v_eps", type=float, default=1.0)
    parser.add_argument("--floating_eps", type=float, default=2.0)
    parser.add_argument("--static_vel_eps", type=float, default=1.0)
    parser.add_argument("--sliding_eps", type=float, default=1.0)
    args = parser.parse_args()

    model = HOIModel(args.model, args.device)
    print(f"Model loaded: {args.model}")

    part_num = model.cfg["model"].get("part_num", 6)
    ds, ds_name, data_dir = load_dataset(args.dataset, "HOI", part_num)

    hm_metric_key = ["qR", "ra_xz", "pa", "slide", "pen"]
    hm_metric = {key: 0.0 for key in hm_metric_key}

    om_metric_key = ["precision", "recall", "f1", "cp_dist"]
    om_metric = {key: 0.0 for key in om_metric_key}

    om_item_key = [
        "TP", "FP", "FN", "TN", "cp_dist_num", "cp_dist_den",
        "TP_all", "FP_all", "FN_all", "TN_all", "cp_dist_num_all", "cp_dist_den_all",
    ]
    om_item = {key: 0.0 for key in om_item_key}

    obj_metric_key = [
        "ground_pen_rate",
        "floating_rate",
        "sliding_rate",
    ]
    obj_item_key = [
        f"{key}_{suffix}"
        for key in obj_metric_key
        for suffix in ["num", "den"]
    ]
    obj_item = {key: torch.tensor(0.0) for key in obj_item_key}

    N = len(ds.items)
    N_all = 0

    R = len(ds.items[0].hm_data) - 1
    N_each = [0 for _ in range(R)]

    hm_metric_ri = [{key: 0.0 for key in hm_metric_key} for _ in range(R)]
    om_metric_ri = [{key: 0.0 for key in om_metric_key} for _ in range(R)]
    om_item_ri = [{key: 0.0 for key in om_item_key} for _ in range(R)]
    obj_item_ri = [{key: torch.tensor(0.0) for key in obj_item_key} for _ in range(R)]
    obj_metric_ri = [{key: 0.0 for key in obj_metric_key} for _ in range(R)]

    with torch.no_grad():
        for mi in tqdm.tqdm(range(N)):
            N_all += R

            for ri in range(0, R):
                N_each[ri] += 1

                src_batch, tgt_batch, obj_batch, data_info = get_mi_src_tgt_all_frames(
                    ds, mi, 0, ri + 1, args.device
                )

                obj_input_batch = get_obj_input_batch(
                    src_batch, obj_batch, model.obj_ms_dict, args.device
                )

                out_choir, out_pwsame, gt, src_gt = model.run(
                    src_batch, tgt_batch, obj_batch, obj_input_batch,
                    post=True, only_pos=True
                )

                ri_metric = compute_metric(hm_metric_key, out_choir, gt)
                for key in hm_metric_key:
                    val = ri_metric[key].detach().item()
                    hm_metric[key] += val
                    hm_metric_ri[ri][key] += val

                obj_name = ds.items[mi].om_data.mesh_name
                cp_thres = ds.items[mi].om_data.cp_thres.to(args.device)
                cp_type = torch.from_numpy(ds.items[mi].om_data.cp_type).to(args.device)
                
                ri_metric = compute_om_metric(
                    om_item_key,
                    out_choir,
                    src_gt,
                    ds.obj_meshes[obj_name].vertices,
                    cp_thres,
                    cp_type,
                )

                for key in om_item_key:
                    om_item[key] += ri_metric[key].cpu().detach()
                    om_item_ri[ri][key] += ri_metric[key].cpu().detach()

                ri_obj_item = compute_obj_motion_items(
                    out_choir,
                    src_gt,
                    support_k=args.support_k,
                    ground_eps=args.ground_eps,
                    ground_v_eps=args.ground_v_eps,
                    floating_eps=args.floating_eps,
                    static_vel_eps=args.static_vel_eps,
                    sliding_eps=args.sliding_eps,
                )
                add_items(obj_item, ri_obj_item)
                add_items(obj_item_ri[ri], ri_obj_item)

                del src_batch, tgt_batch, obj_batch, obj_input_batch, data_info
                gc.collect()
                torch.cuda.empty_cache()

    for ri in range(R):
        precision = om_item_ri[ri]["TP"] / (om_item_ri[ri]["TP"] + om_item_ri[ri]["FP"] + 1e-8)
        recall = om_item_ri[ri]["TP"] / (om_item_ri[ri]["TP"] + om_item_ri[ri]["FN"] + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        om_metric_ri[ri]["precision"] = precision
        om_metric_ri[ri]["recall"] = recall
        om_metric_ri[ri]["f1"] = f1
        om_metric_ri[ri]["cp_dist"] = om_item_ri[ri]["cp_dist_num"] / (
            om_item_ri[ri]["cp_dist_den"] + 1e-8
        )

        precision_all = om_item_ri[ri]["TP_all"] / (
            om_item_ri[ri]["TP_all"] + om_item_ri[ri]["FP_all"] + 1e-8
        )
        recall_all = om_item_ri[ri]["TP_all"] / (
            om_item_ri[ri]["TP_all"] + om_item_ri[ri]["FN_all"] + 1e-8
        )
        f1_all = 2 * precision_all * recall_all / (precision_all + recall_all + 1e-8)

        om_metric_ri[ri]["precision_all"] = precision_all
        om_metric_ri[ri]["recall_all"] = recall_all
        om_metric_ri[ri]["f1_all"] = f1_all
        om_metric_ri[ri]["cp_dist_all"] = om_item_ri[ri]["cp_dist_num_all"] / (
            om_item_ri[ri]["cp_dist_den_all"] + 1e-8
        )
        obj_metric_ri[ri] = finalize_obj_metrics(obj_item_ri[ri])

    total_precision = om_item["TP"] / (om_item["TP"] + om_item["FP"] + 1e-8)
    total_recall = om_item["TP"] / (om_item["TP"] + om_item["FN"] + 1e-8)
    total_f1 = 2 * total_precision * total_recall / (total_precision + total_recall + 1e-8)

    om_metric["precision"] = total_precision
    om_metric["recall"] = total_recall
    om_metric["f1"] = total_f1
    om_metric["cp_dist"] = om_item["cp_dist_num"] / (om_item["cp_dist_den"] + 1e-8)

    total_precision_all = om_item["TP_all"] / (om_item["TP_all"] + om_item["FP_all"] + 1e-8)
    total_recall_all = om_item["TP_all"] / (om_item["TP_all"] + om_item["FN_all"] + 1e-8)
    total_f1_all = 2 * total_precision_all * total_recall_all / (
        total_precision_all + total_recall_all + 1e-8
    )

    om_metric["precision_all"] = total_precision_all
    om_metric["recall_all"] = total_recall_all
    om_metric["f1_all"] = total_f1_all
    om_metric["cp_dist_all"] = om_item["cp_dist_num_all"] / (
        om_item["cp_dist_den_all"] + 1e-8
    )
    obj_metric = finalize_obj_metrics(obj_item)


    ### Results ###
    print("===== Overall =====")
    
    print("### Human motion reconstruction")
    for key in hm_metric_key:
        print(f"{key}: {hm_metric[key] / N_all:.4f}", end="\t")
    
    print("\n")
    
    print("### Interaction semantics")
    for key in om_metric_key:
        val = om_metric[key]
        avg_str = f"{om_metric[key + '_all']:.4f}"
        print(f"{key}: {avg_str}", end="\t")
        
    print("\n")

    print("### Object motion plausibility")
    for key in obj_metric_key:
        val = obj_metric[key]
        if torch.is_tensor(val):
            val = val.item()
        print(f"{key}: {val:.4f}", end="\t")
        
    print("\n")