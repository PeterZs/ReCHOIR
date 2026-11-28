import os, argparse, tqdm, csv, re
import numpy as np
import torch

from mypath import DATA_DIR
from fairmotion.data import bvh
from fairmotion.ops import conversions
from preprocess.hoi_dataset.compute_condition import compute_interaction
import open3d as o3d


def infer_dataset_family(char_name, motion_name=None):
    """Infer BEHAVE/OMOMO from case-sensitive subject naming in comp data."""
    names = [char_name]
    if motion_name is not None:
        names.append(motion_name)

    for name in names:
        for match in re.finditer(r"(?<![A-Za-z])(Sub|sub)(\d+)", str(name)):
            prefix, number = match.groups()
            subject_id = int(number)
            if prefix == "Sub" and subject_id < 10:
                return "behave"
            if prefix == "sub" and subject_id >= 10:
                return "omomo"

    raise ValueError(
        f"Could not infer dataset family from char_name={char_name}, "
        f"motion_name={motion_name}"
    )


""" ========================= Export OBJ data ========================= """
def export_condition_to_obj_npz(save_path, hoi_dataset, obj_meshes, data_labels=None):
    mesh_folder = os.path.join(os.path.dirname(os.path.dirname(save_path)), "mesh")
    align_dir = os.path.join(os.path.dirname(save_path), "align")

    # save object mesh data into npz
    for name, data in obj_meshes.items():
        mesh_npz_path = os.path.join(mesh_folder, f"{name}.npz")
        os.makedirs(os.path.dirname(mesh_npz_path), exist_ok=True)
        np.savez_compressed(mesh_npz_path,
                            name=name,
                            vertices=data['vertices'],      # [V, 3]
                            fps_points=data['fps_points'],  # [1024, 3]
                            ds_points=data['ds_points'],    # [24, 3]
        )

    # read and export
    exported_files = []
    for hoi_data in tqdm.tqdm(hoi_dataset, desc='Exporting aligned object motion...'):
        char_name, motion_name, hm, om, _, om_npz_fp = hoi_data

        # compute interaction
        obj_name = str(om['obj'])
        dataset_family = om['dataset_family']
        obj_mesh = obj_meshes[om['mesh_key']]
        contact_joints = data_labels.get(motion_name) if data_labels is not None else None
        cp_list, _, _, state = compute_interaction(hm, om, obj_mesh, contact_joints)

        if not cp_list:
            raise ValueError(f"{char_name}/{motion_name} has no recognized interaction joints")

        # contact points
        cp_names, cp_thres, cp_mask, cp_hp, cp_lp = [], [], [], [], []
        cp_type = []
        for cp in cp_list:
            cp_names.append(cp['name'])
            cp_thres.append(cp['thres'])
            cp_mask.append(cp['mask'])
            cp_hp.append(cp['hp'])
            cp_lp.append(cp['lp'])
            cp_type.append(cp['type'])
        cp_mask = np.stack(cp_mask).transpose(1, 0)   # [nF, iJ]
        cp_hp   = np.stack(cp_hp).transpose(1, 0, 2)  # [nF, iJ, 3]
        cp_lp   = np.stack(cp_lp).transpose(1, 0, 2)  # [nF, iJ, 3]
        if not cp_mask.any():
            print(f"{motion_name} has no contact points.")

        # save
        save_om_file = os.path.join(save_path, os.path.relpath(om_npz_fp, align_dir))
        os.makedirs(os.path.dirname(save_om_file), exist_ok=True)

        np.savez_compressed(
            save_om_file,
            motion_name = motion_name,
            # mesh info
            mesh_path = om['mesh_path'],
            mesh_name = obj_name,
            mesh_key = om['mesh_key'],
            dataset_family = dataset_family,
            # motion
            state = state,                       # [nF]
            # global motion
            gp = om['gp'],                       # [nF, 3]
            gq = conversions.R2Rsix(om['gqR']),  # [nF, 6]
            # human-relative motion
            hp = om['hp'],                       # [nF, 3]
            hq = conversions.R2Rsix(om['hqR']),  # [nF, 6]
            # interaction
            cp_type  = cp_type,                  # [iJ]
            cp_names = cp_names,                 # [iJ]
            cp_thres = cp_thres,                 # [iJ]
            cp_mask  = cp_mask,                  # [nF, iJ]
            cp_hp    = cp_hp,                    # [nF, iJ, 3]
            cp_lp    = cp_lp,                    # [nF, iJ, 3]
        )
        exported_files.append(save_om_file)

    return exported_files


def compute_statistics(data_dir, exported_files):
    normalize_keys = ["gp", "gq", "hp", "hq", "cp_hp", "cp_lp"]
    values = {key: [] for key in normalize_keys}
    for path in exported_files:
        with np.load(path) as data:
            for key in normalize_keys:
                feature = data[key]
                values[key].append(feature.reshape(-1, feature.shape[-1]))

    mean_stds_dict = {}
    for key in normalize_keys:
        v_stack = np.vstack(values[key])
        mean_stds_dict[key + "_m"] = torch.Tensor(v_stack.mean(axis=0))
        mean_stds_dict[key + "_s"] = torch.Tensor(v_stack.std(axis=0))

    ms_dict_path = os.path.join(data_dir, "obj_ms_dict.pt")
    torch.save(mean_stds_dict, ms_dict_path)
    print("saved statistics(mean/std) of", len(exported_files), "files into", ms_dict_path)


""" ========================= Data Loading ========================= """
def load_dataset(root_dir):

    # match processed human motion with aligned object motion
    hoi_file_pairs = []
    hm_npz_path = os.path.join(root_dir, "motion/processed")
    om_npz_path = os.path.join(root_dir, "obj/motion/align")
    for root, _, files in os.walk(hm_npz_path):
        char = os.path.relpath(root, hm_npz_path)
        for npz_file in files:
            if not npz_file.endswith(".npz"):
                continue
            hm_npz_fp = os.path.join(root, npz_file)
            om_npz_fp = os.path.join(om_npz_path, char, npz_file)
            if os.path.isfile(om_npz_fp):
                motion_name = npz_file.split(".")[0]
                hoi_file_pairs.append([char, motion_name, hm_npz_fp, om_npz_fp])
    hoi_file_pairs.sort()
    if not hoi_file_pairs:
        raise ValueError(f"No matching human and object motions in {root_dir}")

    hoi_dataset = []
    bvh_skel_models = {}
    obj_mesh_paths = {}
    mesh_dir = os.path.join(root_dir, "obj/mesh")
    for char, motion_name, hm_npz_fp, om_npz_fp in tqdm.tqdm(hoi_file_pairs, desc="Loading motions..."):
        if char not in bvh_skel_models:
            bvh_name = os.path.splitext(os.path.basename(hm_npz_fp))[0]
            bvh_path = os.path.join(root_dir, "motion/bvh", char, bvh_name)
            bvh_skel_models[char] = bvh.load(bvh_path, load_motion=False, ee_as_joint=True).skel

        with np.load(hm_npz_fp) as data:
            hm_data = {key: data[key] for key in ("p", "q", "r")}
        hm_data["bvh_skel"] = bvh_skel_models[char]
        if hm_data["p"].shape[1] != hm_data["bvh_skel"].num_joints():
            raise ValueError(f"BVH joint count does not match processed motion: {hm_npz_fp}")

        with np.load(om_npz_fp) as data:
            om_data = dict(data)
        if hm_data["r"].shape[0] != om_data["hp"].shape[0]:
            raise ValueError(f"Human and object frame counts differ: {om_npz_fp}")
        dataset_family = infer_dataset_family(char, motion_name)
        obj_name = str(om_data["obj"])
        mesh_name = obj_name + ".obj"
        mesh_path = os.path.join(mesh_dir, dataset_family, mesh_name)
        mesh_key = f"{dataset_family}/{obj_name}"
        if not os.path.isfile(mesh_path):
            mesh_path = os.path.join(mesh_dir, mesh_name)
            mesh_key = obj_name
        if not os.path.isfile(mesh_path):
            raise FileNotFoundError(f"No mesh for {dataset_family}/{obj_name} under {mesh_dir}")

        om_data["dataset_family"] = dataset_family
        om_data["mesh_key"] = mesh_key
        om_data["mesh_path"] = os.path.relpath(mesh_path, root_dir)
        obj_mesh_paths[mesh_key] = mesh_path
        hoi_dataset.append([char, motion_name, hm_data, om_data, hm_npz_fp, om_npz_fp])

    # sample object mesh points in centimeters
    obj_meshes = {}
    MTOCM = 100.0
    N_pcd = 1024
    N_dsp = 24
    for name, mesh_path in tqdm.tqdm(obj_mesh_paths.items(), desc="Loading object meshes..."):
        mesh = o3d.io.read_triangle_mesh(mesh_path)
        pcd = o3d.geometry.PointCloud()
        pcd.points = mesh.vertices
        if len(pcd.points) < N_pcd:
            raise ValueError(f"Mesh requires at least {N_pcd} vertices: {mesh_path}")

        fps_points = pcd.farthest_point_down_sample(N_pcd)
        ds_points = pcd.farthest_point_down_sample(N_dsp)
        obj_meshes[name] = {
            "vertices":   np.asarray(mesh.vertices) * MTOCM,
            "fps_points": np.asarray(fps_points.points) * MTOCM,
            "ds_points":  np.asarray(ds_points.points) * MTOCM,
        }

    return hoi_dataset, obj_meshes


""" ========================= MAIN ========================= """
def arg_parser():
    parser = argparse.ArgumentParser(description="Export human-object interaction conditions.")
    parser.add_argument("--data", type=str, required=True,
                        help="Dataset directory, absolute or relative to data/.")
    parser.add_argument("--train", action="store_true",
                        help="Also export object normalization statistics.")
    parser.add_argument("--label-dir", type=str,
                        default=os.path.join(DATA_DIR, "ReCHOIR"),
                        help="Directory containing optional BEHAVE and OMOMO label CSVs.")

    return parser.parse_args()


def _read_label_csv(label_file_path):
    if not os.path.isfile(label_file_path):
        return {}

    labels = {}
    with open(label_file_path, newline="", encoding="utf-8-sig") as label_file:
        reader = csv.DictReader(label_file)
        if reader.fieldnames is None:
            return labels
        if not {"DataName", "InteractionJoint"}.issubset(reader.fieldnames):
            raise ValueError(f"{label_file_path} must contain DataName and InteractionJoint columns")
        for row in reader:
            labels[row["DataName"]] = row["InteractionJoint"]

    return labels


def load_data_labels(data_arg, label_dir):
    data_labels = {}
    data_name = data_arg.lower()
    split = None
    if "train" in data_name:
        split = "train"
    elif "test" in data_name:
        split = "test"

    if split is None:
        return None

    load_behave = "behave" in data_name or "omomo" not in data_name
    load_omomo = "omomo" in data_name or "behave" not in data_name

    if load_omomo:
        omomo_label_path = os.path.join(label_dir, f"omomo_{split}_label.csv")
        data_labels.update(_read_label_csv(omomo_label_path))

    if load_behave:
        behave_label_path = os.path.join(label_dir, f"behave_{split}_label.csv")
        data_labels.update(_read_label_csv(behave_label_path))

    return data_labels if data_labels else None


if __name__ == "__main__":
    args = arg_parser()
    data_dir = os.path.join(DATA_DIR, args.data)
    if not os.path.isdir(data_dir) and not os.path.isabs(args.data):
        data_dir = os.path.join(DATA_DIR, "ReCHOIR", args.data)

    hoi_dataset, obj_meshes = load_dataset(data_dir)
    data_labels = load_data_labels(args.data, args.label_dir)

    save_path = os.path.join(data_dir, "obj/motion/processed")
    exported_files = export_condition_to_obj_npz(save_path, hoi_dataset, obj_meshes, data_labels)
    if args.train:
        compute_statistics(save_path, exported_files)
