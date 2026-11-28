import os, argparse, torch, pathlib, tqdm
import numpy as np

from mypath import *
from fairmotion.data import bvh
from utils.motion_utils import motion_normalize_h2s
from conversions.motion_to_graph import motion_2_states


def preprocess_motion(motion, save_path, normalized=False, only_fc=False):
    if not normalized:
        motion, tpose = motion_normalize_h2s(motion, False)  # 0.2~3s

    skel_state, poses_state = motion_2_states(motion)  # 0.1s

    lo, go, qb, edges, links = skel_state
    # In [4]: for ss in skel_state: print(ss.shape)
    # (28, 3)
    # (28, 3)
    # (28,)
    # (E, 2+ number of features(=currently 2: depth, reverse_depth))
    # (6, ) # links: rleg, lleg, hip-spine, rarm, larm, spine-head

    q, p, r, pv, qv, pprev, c = poses_state
    # In [5]: for ps in poses_state: print(ps.shape)
    # (300, 28, 6)
    # (300, 28, 3)
    # (300, 4)
    # (300, 28, 3)
    # (300, 28, 6)
    # (300, 28, 3)
    # (300, 28)
    
    if only_fc:    # only keep foot contact
        c_new = np.zeros_like(c)
        foot_joints = links[0][-3:] + links[1][-3:]  # rleg, lleg
        c_new[:, foot_joints] = c[:, foot_joints]
        c = c_new

    save_dir = os.path.dirname(save_path)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    np.savez_compressed(
        save_path,
        lo=lo,
        go=go,
        qb=qb,
        edges=edges,
        links=links,
        q=q,
        p=p,
        r=r,
        pv=pv,
        qv=qv,
        pprev=pprev,
        c=c,
    )


def preprocess_object_motion(human_motion, object_motion, save_path):
    # ['obj', 'trans', 'rot', 'scale']
    obj_name = object_motion["obj"]
    trans    = object_motion["trans"] * 100.0
    rot      = object_motion["rot"]
    scale    = object_motion["scale"]
    
    # [T, 4, 4]
    obj_T = np.eye(4)[np.newaxis, :, :].repeat(trans.shape[0], axis=0)
    obj_T[..., :3, :3] = rot
    obj_T[..., :3, 3] = trans

    # Preprocess the object motion data as needed
    used_hm_poses = human_motion.poses[1:]  # exclude the first frame (T-pose)
    F = len(used_hm_poses)
    facing_transforms = np.zeros((F, 4, 4))
    for frame in range(0, F):
        facing_transforms[frame] = used_hm_poses[frame].get_root_facing_transform_byRoot(
            use_height=False
        )
        
    
    # relative to human's first frame facing direction
    # first frame is deleted by wov (without velocity) flag
    obj_gT = np.linalg.inv(facing_transforms[0]) @ obj_T  # [T, 4, 4]
    obj_gqR = obj_gT[1:, :3, :3]
    obj_gp  = obj_gT[1:, :3, 3]
    
    # relative to human's facing direction at each frame
    obj_hT = np.linalg.inv(facing_transforms) @ obj_T     # [T, 4, 4]
    obj_hqR = obj_hT[1:, :3, :3]
    obj_hp  = obj_hT[1:, :3, 3]

    # Save the preprocessed object motion data
    np.savez_compressed(save_path,
                        obj=obj_name,
                        scale=scale,
                        gp=obj_gp,
                        gqR=obj_gqR,
                        hp=obj_hp,
                        hqR=obj_hqR)

def preprocess_single_data(
    input_dir_path,
    output_dir_path,
    append_log=False,
    only_fc=False,
):
    if not os.path.exists(output_dir_path):
        os.makedirs(output_dir_path)
    output_pair_path = os.path.join(output_dir_path, "pair.txt")
    valid_cnt = 0

    all_files_recursive = list(pathlib.Path(input_dir_path).rglob("*"))
    with open(output_pair_path, "a" if append_log else "w") as output_file:
        for filepath in tqdm.tqdm(all_files_recursive, desc="Processing single files...", total=len(all_files_recursive)):
            filepath = str(filepath)
            if filepath.endswith(".bvh"):
                relpath = os.path.relpath(filepath, input_dir_path)
                relpath_npz = relpath[:-4] + ".npz"
                out_save_full_path = os.path.join(output_dir_path, relpath_npz)

                if os.path.exists(out_save_full_path):
                    continue  # already processed
                valid_cnt += 1

                motion = bvh.load(filepath, ignore_root_skel=True, ee_as_joint=True)
                preprocess_motion(motion, out_save_full_path, normalized=False, only_fc=only_fc)

                outpaths = [relpath_npz, relpath_npz]
                output_file.write("\t".join(outpaths) + "\n")


def preprocess_paired_data(
    input_dir_path,
    output_dir_path,
    append_log=False,  # True when continuing the process (killed unexpectedly) or when merging multiple dataset
    only_fc=False,
):
    data_dir = os.path.relpath(input_dir_path, DATA_DIR)
    input_pair_path = os.path.join(input_dir_path, "pair.txt")

    if not os.path.exists(output_dir_path):
        os.makedirs(output_dir_path)
    output_pair_path = os.path.join(output_dir_path, "pair.txt")

    valid_cnt = 0
    with open(input_pair_path, "r") as file:
        with open(output_pair_path, "a" if append_log else "w") as output_file:
            line_cnt = file.readlines()
            file.seek(0)
            for line in tqdm.tqdm(file,
                                  desc="Processing data...",
                                  total=len(line_cnt)):
                words = line.rstrip().split(", ")

                batch_i, skel_i, relpath_a, relpath_b = words

                relpaths = [
                    # os.path.relpath(relpath_a, data_dir),
                    # os.path.relpath(relpath_b, data_dir),
                    relpath_a.split("bvh/")[-1],
                    relpath_b.split("bvh/")[-1]
                ]
                sanity_check = [
                    os.path.exists(os.path.join(input_dir_path, relpath_i))
                    for relpath_i in relpaths
                ]
                if not all(sanity_check):
                    for rp, sc in zip(relpaths, sanity_check):
                        if not sc:
                            print(
                                "err: no such file: ", os.path.join(input_dir_path, rp)
                            )
                    continue

                outpaths = []
                for relpath_i in relpaths:
                    input_hm_fp = os.path.join(input_dir_path, relpath_i)
                    out_hm_fp   = os.path.join(output_dir_path, relpath_i)
                    outpaths.append(relpath_i + ".npz")

                    if os.path.exists(out_hm_fp + ".npz"):
                        continue  # already processed
                    valid_cnt += 1

                    motion = bvh.load(
                        input_hm_fp, ignore_root_skel=True, ee_as_joint=True
                    )
                    
                    # object data
                    if "result" not in relpath_i:
                        input_om_fp  = os.path.join(input_dir_path.replace("motion/bvh", "obj/motion/raw"),
                                                    relpath_i.replace("bvh", "npz"))
                        output_om_fp = os.path.join(output_dir_path.replace("motion/processed", "obj/motion/align"),
                                                    relpath_i + ".npz")
                        
                        obj_motion = np.load(input_om_fp)
                        if not os.path.exists(os.path.dirname(output_om_fp)):
                            os.makedirs(os.path.dirname(output_om_fp))

                        preprocess_object_motion(motion, obj_motion, output_om_fp)
                    
                    # human data
                    preprocess_motion(motion, out_hm_fp, normalized=False, only_fc=only_fc)

                # if there's any error while processing path_a or path_b it won't be written to output_file
                output_file.write("\t".join(outpaths) + "\n")

                # # for testing purpose
                # if valid_cnt >= 90:
                #     break


def compute_statistics(
    output_dir,
):
    pair_path = os.path.join(DATA_DIR, output_dir, "pair.txt")
    assert os.path.exists(pair_path)

    rel_paths = []
    with open(pair_path, "r") as pair_file:
        for line in pair_file:
            if line.strip() == "":
                continue
            rel_paths.extend(line.strip().split())  # src_rel_path, dst_rel_path

    npz_unique_paths = [
        os.path.join(DATA_DIR, output_dir, rel_path) for rel_path in set(rel_paths)
    ]
    npz_unique_vals = [np.load(npz_path) for npz_path in npz_unique_paths]
    normalize_keys = ["lo", "go", "q", "p", "r", "pv", "qv", "pprev"]

    mean_stds_dict = {}
    for key in normalize_keys:
        key_dim = npz_unique_vals[0][key].shape[-1]
        v_stack = np.vstack(
            [vals[key].reshape(-1, key_dim) for vals in npz_unique_vals]
        )
        mean_stds_dict[key + "_m"] = torch.Tensor(v_stack.mean(axis=0))
        mean_stds_dict[key + "_s"] = torch.Tensor(v_stack.std(axis=0))

    ms_dict_path = os.path.join(DATA_DIR, output_dir, "ms_dict.pt")
    torch.save(mean_stds_dict, ms_dict_path)
    print("saved statistics(mean/std) of", len(rel_paths), "files into", ms_dict_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="ReCHOIR/test/OMOMO")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--wopair", action="store_true")
    parser.add_argument("--append_log", action="store_true")
    parser.add_argument("--only_fc", action="store_true")
    args = parser.parse_args()
    
    data_dir = os.path.join(DATA_DIR, args.data)
    in_path  = os.path.join(data_dir, "motion", "bvh")
    out_path = os.path.join(data_dir, "motion", "processed")

    if args.wopair:
        preprocess_ftn = preprocess_single_data
    else:
        preprocess_ftn = preprocess_paired_data

    preprocess_ftn(in_path, out_path, args.append_log, args.only_fc)

    if args.train:
        compute_statistics(out_path)