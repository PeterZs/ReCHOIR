import torch
import numpy as np

from utils.tensor_utils import tensor_q2qR

""" ========================= Data Processing ========================= """    
# Default
DEFAULT_JOINTS    = ['RightUpLeg', 'RightToeBase', 'LeftUpLeg', 'LeftToeBase',
                     'RightArm', 'RightHand_End', 'LeftArm', 'LeftHand_End']
DEFAULT_THRESHOLD = [0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10]

CONTACT_MIN_FRAMES = 5
CONTACT_MAX_GAP    = 5


def load_interaction_joints(bvh_skel):    
    if hasattr(bvh_skel, "index_joint"):
        joint_indices = bvh_skel.index_joint  # Fairmotion
    else:
        joint_indices = bvh_skel.idx_by_name

    interact_joints = []
    joint_set = DEFAULT_JOINTS
    contact_threshold = DEFAULT_THRESHOLD

    for j, joint in enumerate(joint_set):
        if joint in joint_indices:
            idx = joint_indices[joint]
            interact_joints.append({"name"   : joint,
                                    "id"     : idx,
                                    "threshold": contact_threshold[j]})

    return interact_joints


def _find_mask_runs(mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=bool)

    change_ids = np.flatnonzero(mask[1:] != mask[:-1]) + 1
    starts = np.concatenate(([0], change_ids))
    ends = np.concatenate((change_ids, [mask.shape[0]]))
    values = mask[starts]

    return starts, ends, values


def _smooth_contact_mask(mask, min_frames=CONTACT_MIN_FRAMES, max_gap=CONTACT_MAX_GAP):
    mask = np.asarray(mask, dtype=bool).copy()
    if mask.size == 0:
        return mask

    starts, ends, values = _find_mask_runs(mask)
    for idx, value in enumerate(values):
        if value or idx == 0 or idx == len(values) - 1:
            continue

        gap = ends[idx] - starts[idx]
        prev_len = ends[idx - 1] - starts[idx - 1]
        next_len = ends[idx + 1] - starts[idx + 1]
        if gap <= max_gap and prev_len >= min_frames and next_len >= min_frames:
            mask[starts[idx]:ends[idx]] = True

    starts, ends, values = _find_mask_runs(mask)
    for start, end, value in zip(starts, ends, values):
        if value and (end - start) < min_frames:
            mask[start:end] = False

    return mask


def compute_interaction(hm, om, obj_mesh, contact_joints=None):
    T = hm['r'].shape[0]
    
    # human motion
    hm_hp  = hm['p']
    hm_hqR = tensor_q2qR(torch.from_numpy(hm['q']))
    
    # set interaction joint data {"name", "id", "threshold"}
    interact_joints = load_interaction_joints(hm['bvh_skel'])
    for joint in interact_joints:
        id = joint["id"]
        joint["hp"]  = hm_hp[:, id]
        joint["hqR"] = hm_hqR[:, id]
    
    
    # object motion
    om_hp  = om['hp']
    om_hqR = om['hqR']
    inv_om_hqR = om_hqR.transpose(0, 2, 1)  # [T, 3, 3]

    verts = obj_mesh['vertices']
    verts = (np.einsum('tij, vj->tvi', om_hqR, verts)) + om_hp[:, None] # [T, V, 3]
    
    fsp_points = obj_mesh['fps_points']
    N_pcd = fsp_points.shape[0]
    pcd_hp = np.einsum('tij, vj->tvi', om_hqR, fsp_points) + om_hp[:, None]  # [T, P, 3]
    
    ds_points = obj_mesh['ds_points']
    N_dsp = ds_points.shape[0]
    dsp_hp = np.einsum('tij, vj->tvi', om_hqR, ds_points) + om_hp[:, None]  # [T, S, 3]
    
    # interaction 
    contact_points = []
    dist_j2pcd = np.zeros((len(interact_joints), T, N_pcd, 3))  # [J, T, P, 3]
    dist_j2dsp = np.zeros((len(interact_joints), T, N_dsp, 3))  # [J, T, S, 3]
    for j, joint in enumerate(interact_joints):
        j_hp  = joint["hp"]   # [T, 3]
        j_hqR = joint["hqR"]  # [T, 3, 3]
        
        # contact points
        thres = joint["threshold"]*100.0 # convert to cm
        dists = np.linalg.norm(verts - j_hp[:, None], axis=-1)  # [T, V]
        mask = dists < thres
        contact = _smooth_contact_mask(mask.any(axis=1))
        
        cp_lp = np.einsum('tij, tj->ti', inv_om_hqR, j_hp - om_hp)  # [T, 3]
        contact_points.append(
            {
                "name": joint["name"],
                "thres": thres,
                "mask": contact,
                "hqR": j_hqR,
                "hp": j_hp,
                "lp": cp_lp
            }
        )
        
        # pcd to joint distance
        pcd_dists = pcd_hp - j_hp[:, None]
        dist_j2pcd[j] = pcd_dists
        
        # downsampled points to joint distance
        dsp_dists = dsp_hp - j_hp[:, None]
        dist_j2dsp[j] = dsp_dists
    dist_j2pcd = dist_j2pcd.transpose(1,0,2,3)  # [T, J, P, 3]
    dist_j2dsp = dist_j2dsp.transpose(1,0,2,3)  # [T, J, S, 3]
    
    
    # filter contact points based on label data
    if contact_joints is not None:
        joint_names = []
        for joint in interact_joints:
            name = joint["name"].lower()
            name = name.replace('toebase', 'foot')
            name = name.replace('right', 'r')
            name = name.replace('left',  'l')
            name = name.replace('hand_end', 'hand')
            name = name.replace('shoulder', 'arm')
            joint_names.append(name)
        
        contact_list = [False] * len(interact_joints)
        for name in contact_joints.split(","):
            name = name.strip().lower()
            if name in joint_names:
                idx = joint_names.index(name)
                contact_list[idx] = True
                
        for j, cp in enumerate(contact_points):
            if not contact_list[j]:
                cp["mask"] = np.zeros_like(cp["mask"])
    
    for cp in contact_points:
        if cp["mask"].any():
            cp["type"] = True
        else:
            cp["type"] = False
    
    # state
    y = torch.from_numpy(pcd_hp[..., 1])
    bottomk = torch.topk(y, k=16, dim=-1, largest=False).values
    obj_gc = (bottomk < 2.0).any(dim=-1)  # [T]
    
    state = np.zeros((T,), dtype=np.int64)
    om_gp = om['gp']
    om_gpv = np.zeros(T, dtype=np.float32)
    om_gpv[1:] = np.linalg.norm(om_gp[1:] - om_gp[:-1], axis=-1) * 30.0  # [T-1]
    for f in range(1, T):
        if obj_gc[f]:
            if om_gpv[f] > 20.0:
                state[f] = 1   # moving on ground
            else:
                state[f] = 0   # static on ground
        else:
            state[f] = 2       # in the air
            
    
    return contact_points, dist_j2pcd, dist_j2dsp, state
    
