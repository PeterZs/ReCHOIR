"""Export PAME retargeting results as BVH files."""
import argparse
from pathlib import Path

import torch
import tqdm

from conversions.graph_to_motion import hatD_recon_motion, save_reconstructed_bvh
from inference.data_loader import load_dataset, load_ri_2_name
from inference.model_loader import HMModel
from pame.dataset import get_mi_src_tgt_all_graph


@torch.no_grad()
def export_pair(model, dataset, mi, ri, character_name, save_dir, overwrite):
    file_indices = dataset.mi_ri_2_fi[mi]
    source_path = Path(dataset.filepaths[file_indices[0]])
    source_name = source_path.stem if source_path.suffix.lower() == ".bvh" else source_path.name
    target_path = Path(dataset.filepaths[file_indices[ri]])
    if target_path.suffix.lower() != ".bvh":
        target_path = target_path.with_name(target_path.name + ".bvh")
    save_path = save_dir / "motion" / "bvh" / "result" / f"{source_name}_{character_name}.bvh"
    if save_path.exists() and not overwrite:
        return

    (src_batch, tgt_batch), consq_n = get_mi_src_tgt_all_graph(dataset, mi, 0, ri, model.device)
    _, hatD = model.run(src_batch, tgt_batch)
    motions, _ = hatD_recon_motion(hatD, tgt_batch, model.out_rep_cfg, model.ms_dict, consq_n)
    save_reconstructed_bvh(motions[0], target_path, save_path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="pame")
    parser.add_argument("--dataset", default="ReCHOIR/test/SAME")
    parser.add_argument("--save_dir", type=Path, default=Path("save_bvh/pame"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mi", type=int, default=-1, help="Motion index, or -1 for all motions.")
    parser.add_argument("--ri", type=int, default=-1, help="Target index, or -1 for all non-source targets.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model = HMModel(args.model, args.device)
    part_num = model.cfg["model"].get("part_num", 6)
    dataset, _, _ = load_dataset(args.dataset, "HM", part_num)
    character_names = load_ri_2_name(dataset, args.dataset)

    motion_indices = range(len(dataset.mi_ri_2_fi)) if args.mi < 0 else [args.mi]
    jobs = []
    for mi in motion_indices:
        target_indices = range(1, len(dataset.mi_ri_2_fi[mi])) if args.ri < 0 else [args.ri]
        jobs.extend((mi, ri) for ri in target_indices)

    for mi, ri in tqdm.tqdm(jobs, desc="Saving PAME", unit="pair"):
        character_name = character_names[dataset.mi_ri_2_fi[mi][ri]]
        export_pair(model, dataset, mi, ri, character_name, args.save_dir, args.overwrite)
