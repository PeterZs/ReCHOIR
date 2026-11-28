"""Export ReCHOIR human motion as BVH and object motion as NPZ."""
import argparse
import shutil
from pathlib import Path

import numpy as np
import torch
import tqdm

from fairmotion.ops import conversions
from conversions.graph_to_motion import batch_graph_qrc_to_motion, save_reconstructed_bvh
from inference.data_loader import load_dataset
from inference.model_loader import HOIModel
from pame.model import accum_root
from rechoir.dataset_hoi import get_mi_src_tgt_all_frames, get_obj_input_batch
from utils.tensor_utils import cdn


def save_mesh(dataset, item, data_dir, save_dir, overwrite):
    mesh_name = item.om_data.mesh_name
    source_path = data_dir / item.o_filepath[0]
    mesh_base = save_dir / "obj" / "mesh" / mesh_name
    if source_path.is_file():
        mesh_path = mesh_base.with_suffix(source_path.suffix)
        if overwrite or not mesh_path.exists():
            mesh_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, mesh_path)
    else:
        # The processed dataset also carries vertices and downsampled points.
        mesh_path = mesh_base.with_suffix(".npz")
        if overwrite or not mesh_path.exists():
            mesh = dataset.obj_meshes[mesh_name]
            mesh_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(mesh_path, name=mesh.name,
                                vertices=cdn(mesh.vertices),
                                fps_points=cdn(mesh.fps_points),
                                ds_points=cdn(mesh.ds_points))
    return mesh_path.relative_to(save_dir).as_posix()


def make_object_data(out, obj_batch, mesh_name, mesh_path):
    # Compose with the same ground-plane root transform used in evaluation.
    root_T = accum_root(out["r"], len(out["r"]), apply_height=False)[:, 0]
    global_R = root_T[:, :3, :3] @ out["om_hqR"][:, 0]
    return {
        "hp": cdn(out["om_hp"][:, 0]),
        "hq": cdn(out["om_hq"][:, 0]),
        "cp_ids": cdn(out["cp_ids"][:, 0]),
        "cp_m": cdn(obj_batch["cp_m"][:, 0]),
        "cp_hp": cdn(out["cp_hp"][:, 0]),
        "gp": cdn(out["om_pa"][:, 0]),
        "gq": conversions.R2Rsix(cdn(global_R)),
        "fps": 30,
        "position_unit": "cm",
        "mesh_name": mesh_name,
        "mesh_path": mesh_path,
    }


@torch.no_grad()
def export_pair(model, dataset, data_dir, mi, ri, save_dir, mesh_path, overwrite):
    item = dataset.items[mi]
    processed_dir = data_dir / "motion" / "processed"
    target_rel_path = Path(item.h_filepath[ri]).relative_to(processed_dir)
    bvh_rel_path = target_rel_path.with_suffix("")
    target_bvh_path = data_dir / "motion" / "bvh" / bvh_rel_path

    source_path = Path(item.h_filepath[0]).with_suffix("")
    source_name = source_path.stem if source_path.suffix.lower() == ".bvh" else source_path.name
    character_name = item.hm_data[ri][0]
    output_rel_path = Path("result") / f"{source_name}_{character_name}.bvh"
    bvh_path = save_dir / "motion" / "bvh" / output_rel_path
    obj_path = save_dir / "obj" / "motion" / "processed" / output_rel_path.with_suffix(".bvh.npz")
    if not overwrite and bvh_path.exists() and obj_path.exists():
        return

    src_batch, tgt_batch, obj_batch, _ = get_mi_src_tgt_all_frames(dataset, mi, 0, ri, model.device)
    obj_input = get_obj_input_batch(src_batch, obj_batch, model.obj_ms_dict, model.device)
    # The checkpoint predicts object translation and takes rotation from the source.
    out, _, _, _ = model.run(src_batch, tgt_batch, obj_batch, obj_input,
                             post=True, only_pos=True, eval=False)
    if overwrite or not bvh_path.exists():
        motions, _ = batch_graph_qrc_to_motion(
            tgt_batch, out["q"].flatten(0, 1), out["r"].flatten(0, 1),
            out["c"].flatten(0, 1), len(out["r"]),
        )
        save_reconstructed_bvh(motions[0], target_bvh_path, bvh_path)
    if overwrite or not obj_path.exists():
        data = make_object_data(out, obj_batch, item.om_data.mesh_name, mesh_path)
        obj_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(obj_path, **data, cp_names=np.asarray(item.om_data.cp_names, dtype=str))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="rechoir")
    parser.add_argument("--dataset", default="ReCHOIR/test/OMOMO")
    parser.add_argument("--save_dir", type=Path, default=Path("save_bvh/rechoir"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mi", type=int, default=-1, help="Motion index, or -1 for all motions.")
    parser.add_argument("--ri", type=int, default=-1, help="Target index, or -1 for all non-source targets.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model = HOIModel(args.model, args.device)
    part_num = model.cfg["model"].get("part_num", 6)
    dataset, _, data_dir = load_dataset(args.dataset, "HOI", part_num)
    data_dir = Path(data_dir)

    motion_indices = range(len(dataset.items)) if args.mi < 0 else [args.mi]
    jobs = []
    for mi in motion_indices:
        target_indices = range(1, len(dataset.items[mi].hm_data)) if args.ri < 0 else [args.ri]
        jobs.extend((mi, ri) for ri in target_indices)

    mesh_paths = {}
    for mi, ri in tqdm.tqdm(jobs, desc="Saving ReCHOIR", unit="pair"):
        item = dataset.items[mi]
        mesh_name = item.om_data.mesh_name
        if mesh_name not in mesh_paths:
            mesh_paths[mesh_name] = save_mesh(dataset, item, data_dir, args.save_dir, args.overwrite)
        export_pair(model, dataset, data_dir, mi, ri, args.save_dir, mesh_paths[mesh_name], args.overwrite)
