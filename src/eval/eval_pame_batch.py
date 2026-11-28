import os, argparse, tqdm, torch, gc
from mypath import *
from pame.dataset import (
    PairedDataset,
    PairedGraph_collate_fn,
)
from pame.model import out_post_fwd
from inference.model_loader import HMModel
from torch_scatter import scatter
from utils import tensor_utils


def sync_if_cuda(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def compute_err_each(tgt_batch, out, gt):
    # Metric from <Skeleton-Aware Networks for Deep Motion Retargeting>.
    # This tensor version avoids rebuilding fairmotion.Motion objects.
    sum_j = out["pa"].shape[1]
    b_single_frame = tgt_batch.batch[:sum_j]

    err = (out["pa"] - gt["pa"]) * (out["pa"] - gt["pa"])
    err = err.mean(dim=(0, 2))
    err = scatter(err, b_single_frame, dim=0, reduce="mean")

    height = scatter(
        tgt_batch.go[:sum_j, 1],
        b_single_frame,
        dim=0,
        reduce="max",
    )
    err /= height**2
    return err * 1000

def _single_frame_batch(gt, n_joints):
    return gt["batch"][:n_joints]

def _apply_metric_mask(value, gt, n_joints):
    b_single_frame = _single_frame_batch(gt, n_joints)
    if "mask" not in gt:
        return value, b_single_frame

    mask = gt["mask"].reshape(value.shape[0], -1)[0]
    return value[:, ~mask], b_single_frame[~mask]

def compute_metric_each(out, gt):
    # Pair-wise versions of the metrics in same.metric. This lets cross pairs
    # share the same forward pass with intra pairs without losing per-character
    # debug output.
    metrics = {}
    n_pairs = out["ra"].shape[1]

    qbi = gt["qbi"]
    qR_diff = gt["qR"][:, qbi].transpose(2, 3) @ out["qR"][:, qbi]
    qR_diff_aa = tensor_utils.matrix_to_axis_angle(qR_diff)
    qR_dist = torch.linalg.norm(qR_diff_aa, dim=-1)
    qR_batch = _single_frame_batch(gt, out["qR"].shape[1])[qbi]
    metrics["qR"] = scatter(
        torch.mean(qR_dist, dim=0), qR_batch, dim=0, dim_size=n_pairs, reduce="mean"
    )

    ra_xz_dist = torch.linalg.norm(
        gt["ra"][..., [2, 3]] - out["ra"][..., [2, 3]], dim=-1
    )
    metrics["ra_xz"] = torch.mean(ra_xz_dist, dim=0)

    pa_dist = torch.linalg.norm(out["pa"] - gt["pa"], dim=-1)
    pa_dist, pa_batch = _apply_metric_mask(pa_dist, gt, out["pa"].shape[1])
    metrics["pa"] = scatter(
        torch.mean(pa_dist, dim=0), pa_batch, dim=0, dim_size=n_pairs, reduce="mean"
    )

    out_pa = out["pa"]
    if "mask" in gt:
        mask = gt["mask"].reshape(out_pa.shape[0], -1)[0]
        out_pa = out_pa[:, ~mask]
        pa_batch = _single_frame_batch(gt, out["pa"].shape[1])[~mask]

    pv = out_pa[1:] - out_pa[:-1]
    h = out_pa[1:, :, 1]
    contact = torch.clamp(2 - 2 ** (h / 3), 0, 1).unsqueeze(-1)
    slide = (pv * contact).norm(dim=-1)
    metrics["slide"] = scatter(
        torch.mean(slide, dim=0), pa_batch, dim=0, dim_size=n_pairs, reduce="mean"
    )

    pen = torch.min(out_pa[..., 1], tensor_utils.Tensor([0]))
    metrics["pen"] = scatter(
        torch.mean(pen, dim=0), pa_batch, dim=0, dim_size=n_pairs, reduce="mean"
    )

    return metrics

def get_mi_pairs_all_graph(dataset, mi, ri_pairs, device):
    frame_cnt = dataset.frame_cnts[dataset.mi_ri_2_fi[mi][0]]
    batch = []
    for frame in range(frame_cnt):
        for src_ri, tgt_ri in ri_pairs:
            batch.append(dataset[mi, src_ri, tgt_ri, frame])
    return PairedGraph_collate_fn(batch, device=device), frame_cnt

def chunks(items, chunk_size):
    for start in range(0, len(items), chunk_size):
        yield items[start : start + chunk_size]

def safe_mean(total, count):
    if count == 0:
        return float("nan")
    return total / count


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="pame")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dataset", type=str, default="ReCHOIR/test/SAME")
    parser.add_argument("--pair_batch_size", type=int, default=0)
    parser.add_argument("--intra_batch_size", type=int, default=32)
    parser.add_argument("--empty_cache_every", type=int, default=0)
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
    run_cnt = [0]
    pair_batch_size = args.pair_batch_size or args.intra_batch_size

    def maybe_clear_cache():
        run_cnt[0] += 1
        if args.empty_cache_every > 0 and run_cnt[0] % args.empty_cache_every == 0:
            gc.collect()
            torch.cuda.empty_cache()

    def run_retarget_batch(mi, ri_pairs):
        (src_batch, tgt_batch), consq_n = get_mi_pairs_all_graph(
            ds, mi, ri_pairs, args.device
        )

        with torch.no_grad():
            z, hatD = model.model(src_batch, tgt_batch)
            if isinstance(z, dict):
                z = z["global"]

            out, gt = out_post_fwd(
                {"hatD": hatD, "z": z},
                tgt_batch,
                model.ms_dict,
                model.out_rep_cfg,
                consq_n,
            )
            retarget_err = compute_err_each(tgt_batch, out, gt)
            mi_metric = compute_metric_each(out, gt)

        del src_batch, tgt_batch, z, hatD, out, gt
        maybe_clear_cache()

        return (
            {key: value.detach().cpu().tolist() for key, value in mi_metric.items()},
            retarget_err.detach().cpu().tolist(),
        )

    for mi in tqdm.tqdm(range(N)):
        R_mi = len(ds.mi_ri_2_fi[mi])

        cross_pairs = [(0, ri) for ri in range(1, R_mi)]
        intra_pairs = [
            (src_ri, tgt_ri)
            for src_ri in range(1, R_mi)
            for tgt_ri in range(1, R_mi)
        ]
        all_pairs = cross_pairs + intra_pairs

        for ri_pairs in chunks(all_pairs, pair_batch_size):
            mi_metric, retarget_errs = run_retarget_batch(mi, ri_pairs)
            for pair_i, (src_ri, tgt_ri) in enumerate(ri_pairs):
                retarget_err = retarget_errs[pair_i]
                if src_ri == 0:
                    N_each[tgt_ri-1] += 1
                    for key in metric_key:
                        metric[key] += mi_metric[key][pair_i]
                        metric_each[tgt_ri-1][key] += mi_metric[key][pair_i]

                    cross_err += retarget_err
                    cross_cnt += 1
                else:
                    intra_err += retarget_err
                    intra_cnt += 1
    
    # print all metrics
    print("===== Overall =====")
    for key in metric_key:
        print(f"{key}: {safe_mean(metric[key], cross_cnt):.4f}", end="\t")        
    print(f"intra: {safe_mean(intra_err, intra_cnt):.4f}", end="\t")
    print(f"cross: {safe_mean(cross_err, cross_cnt):.4f}", end="\t")
    print("\n")
