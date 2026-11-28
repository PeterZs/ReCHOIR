import torch
import torch_geometric

rep_dim = {
    "lo": 3,
    "go": 3,
    "q": 6,
    "r": 4,
    "c": 1,
    "p": 3,
    "pprev": 3,
    "pv": 3,
    "qv": 6,
}


class SkelPoseGraph(torch_geometric.data.Data):
    # class variable : should be set right after loading cfg, before using any of the data ...
    skel_cfg = []
    pose_cfg = []
    ms_dict = {}
    part_num = 5

    def __init__(self, skel_data, pose_data):
        super(SkelPoseGraph, self).__init__()
        # skel
        if skel_data is not None:
            self.lo = skel_data.lo
            self.go = skel_data.go
            self.edge_index = skel_data.edge_index

            # extra
            self.edge_feature = skel_data.edge_feature
            self.qb = skel_data.qb
            
            # link class
            # - 0: hips + spine
            # - 1: rleg
            # - 2: lleg
            # - 3: rarm
            # - 4: larm
            self.link_class = torch.zeros_like(self.edge_index[0])
            if self.part_num == 5:
                self.link_class[skel_data.spine_link] = 0
                self.link_class[skel_data.rleg_link]  = 1
                self.link_class[skel_data.lleg_link]  = 2
                self.link_class[skel_data.rarm_link]  = 3
                self.link_class[skel_data.larm_link]  = 4
                
                hip  = skel_data.spine_link[0]
                head = skel_data.spine_link[-3]
            elif self.part_num == 6:
                self.link_class[skel_data.hip_link]   = 0
                self.link_class[skel_data.spine_link] = 1
                self.link_class[skel_data.rleg_link]  = 2
                self.link_class[skel_data.lleg_link]  = 3
                self.link_class[skel_data.rarm_link]  = 4
                self.link_class[skel_data.larm_link]  = 5
                
                hip  = skel_data.hip_link[0]
                head = skel_data.spine_link[-3]
            elif self.part_num == 7:
                self.link_class[skel_data.hip_link]   = 0
                self.link_class[skel_data.spine_link] = 1
                self.link_class[skel_data.rleg_link]  = 2
                self.link_class[skel_data.lleg_link]  = 3
                self.link_class[skel_data.rarm_link]  = 4
                self.link_class[skel_data.larm_link]  = 5
                self.link_class[skel_data.neck_link]  = 6
                
                hip  = skel_data.hip_link[0]
                head = skel_data.neck_link[0]
                                        
            # interaction joints
            # RUpLeg, LUpLeg, RToeBase, LToeBase, RShoulder, LShoulder, RHand, LHand
            # self.contact_joints = torch.tensor(
            #     [[skel_data.rleg_link[0], skel_data.rleg_link[-2],
            #      skel_data.lleg_link[0], skel_data.lleg_link[-2],
            #      skel_data.rarm_link[0], skel_data.rarm_link[-1],
            #      skel_data.larm_link[0], skel_data.larm_link[-1]]]
            #     , dtype=torch.long)
            
            # Hips, Neck, RToeBase, LToeBase, RArm, LArm, RHand, LHand
            # self.contact_joints = torch.tensor(
            #     [[hip, head,
            #      skel_data.rleg_link[-2], skel_data.lleg_link[-2],
            #      skel_data.rarm_link[1], skel_data.rarm_link[-1],
            #      skel_data.larm_link[1], skel_data.larm_link[-1]]]
            #     , dtype=torch.long)
            # RightUpLeg, RToeBase, LeftUpLeg, LToeBase, RArm, LArm, RHand, LHand
            self.contact_joints = torch.tensor(
                [[skel_data.rleg_link[0], skel_data.rleg_link[-2],
                 skel_data.lleg_link[0], skel_data.lleg_link[-2],
                 skel_data.rarm_link[1], skel_data.rarm_link[-1],
                 skel_data.larm_link[1], skel_data.larm_link[-1]]]
                , dtype=torch.long)
            
        # pose
        if pose_data is not None:
            self.q = pose_data.q
            self.p = pose_data.p
            self.qv = pose_data.qv
            self.pv = pose_data.pv
            self.pprev = pose_data.pprev
            self.c = pose_data.c
            self.r_nopad = pose_data.r  # [1,rDim=4] -> r:[nJ, rDim=4] zeropad
        

    def normalize_x(self, key):
        val = getattr(self, key)
        if key + "_m" in self.ms_dict:
            m = self.ms_dict[key + "_m"].to(device=val.device)
            s = self.ms_dict[key + "_s"].to(device=val.device)
            val = (val - m) / s
        return val

    @property
    def skel_x(self):
        assert len(self.skel_cfg) > 0, "skel_cfg is not set"
        return torch.hstack([self.normalize_x(var) for var in self.skel_cfg])

    @property
    def edge_index_bidirection(self):
        return torch.hstack((self.edge_index, self.edge_index[[1, 0]]))

    @property
    def r(self):
        r_ = (
            self.ms_dict["r_m"]
            .repeat(self.q.shape[0], 1)
            .to(dtype=self.r_nopad.dtype, device=self.r_nopad.device)
        )
        if hasattr(self, "ptr"):
            # batched graph
            # r_: [sum(nJ), rDim]
            # self.r_nopad: [nB, rDim]
            r_[self.ptr[:-1]] = self.r_nopad
        else:
            # single graph
            # r_: [nJ, rDim]
            # self.r_nopad: [1, rDim]
            r_[0] = self.r_nopad
        return r_

    @property
    def pose_x(self):
        return torch.hstack([self.normalize_x(var) for var in self.pose_cfg])

    @property
    def src_x(self):
        return torch.hstack((self.skel_x, self.pose_x))

    @property
    def tgt_x(self):
        return self.skel_x

    @property
    def mask(self):
        if hasattr(self, "V_mask"):
            return self.V_mask
        else:
            nV, dtype, device = self.lo.shape[0], torch.bool, self.lo.device
            return torch.zeros(nV, dtype=dtype, device=device)

    @mask.setter
    def mask(self, mask):
        self.V_mask = mask

    @property
    def edge_mask_bidirection(self):
        # assume E_i = [parent_i, child_i] (except [0,0] for the root), thus nV == nE
        edge_mask_bidirection_ = self.mask.repeat(2)
        # first edge of a graph is [0,0] (typically edge=[parent,child], but root has no parent so self-edge is created)
        # self-edge will be added for all nodes inside GATConv layer, so rather mask one here to avoid redundant edges
        ptr = self.ptr[:-1] if hasattr(self, "ptr") else [0]
        edge_mask_bidirection_[ptr] = True
        edge_mask_bidirection_[self.edge_index.shape[1] + ptr] = True
        return edge_mask_bidirection_        

    @property
    def skel_depth(self):
        return self.edge_feature[:, 0]


def rnd_mask_by_part(B_skel, consq_n, mask_prob=0.5, demo=None):
    # mask single frame and repeat (to avoid flickering masks for the same joints among consecutive frames)
    device = B_skel.lo.device
    nV_sf = int(B_skel.lo.shape[0] / consq_n)
    mask_sf = torch.zeros((nV_sf,), device=device, dtype=torch.bool)
    
    if demo == "no_mask":
        return mask_sf.repeat(consq_n)

    nB = B_skel.batch.max() + 1
    nB_sf = int(nB / consq_n)
    
    # randomly select to mask or not
    do_mask = torch.rand(nB_sf) < mask_prob  # 50 %

    # randomly select body part
    n_part = 5
    rnd_part = torch.randint(0, n_part, (nB_sf, )).to(device=device)

    batch_sf = B_skel.batch[:nV_sf]
    link_class_sf = B_skel.link_class[:nV_sf]
    
    selected_part = rnd_part[batch_sf]
    selected_mask = do_mask[batch_sf]
    
    mask_sf = selected_mask & (link_class_sf == selected_part)
    
    mask = mask_sf.repeat(consq_n)
    mask[B_skel.ptr[:-1]] = False  # do not mask root nodes

    return mask


def rnd_mask(B_skel, consq_n, mask_prob=0.5, edge_thres=4, demo=None):
    # mask single frame and repeat (to avoid flickering masks for the same joints among consecutive frames)
    device = B_skel.lo.device
    nV_sf = int(B_skel.lo.shape[0] / consq_n)
    mask_sf = torch.zeros((nV_sf,), device=device, dtype=torch.bool)

    if demo == "no_mask":
        return mask_sf.repeat(consq_n)

    nB = B_skel.batch.max() + 1
    nB_sf = int(nB / consq_n)
    edge_batch = B_skel.batch[B_skel.edge_index[0]]
    edge_index_sf = B_skel.edge_index[:, edge_batch < nB_sf]

    # find end-effector
    ee = find_ee(B_skel)
    n_limb = 5
    assert len(ee) == n_limb * nB
    ee_sf = ee[: nB_sf * n_limb].reshape(nB_sf, n_limb)

    # randomly select to mask or not
    do_mask = torch.rand(nB_sf) < mask_prob  # 50 %

    # randomly select one limb per skeleton (and the corresponding end-effectors)
    rnd_ith_limb = torch.randint(0, n_limb - 1, (nB_sf, 1)).to(device=device)
    rnd_ee_sf = torch.gather(ee_sf, 1, rnd_ith_limb).flatten()

    # randomly select mask depth
    # e.g.) 0: just end-effector, 1: end-effector and its parent, 2: end-effector, parent, and grandparent, ...
    mask_ee_reach = torch.randint(0, edge_thres, (len(rnd_ee_sf),))

    # find all joints to be masked
    mask_joints = []
    ee_ascend = rnd_ee_sf
    for i in range(max(mask_ee_reach) + 1):
        mask_joints.append(ee_ascend[do_mask & (i <= mask_ee_reach)])
        ee_ascend = edge_index_sf[0, ee_ascend]  # ee-> up to parent
    mask_joints = torch.concat(mask_joints)
    mask_sf[mask_joints] = True
    
    return mask_sf.repeat(consq_n)


def find_ee(skel_graph):
    edge_feature, edge_index = skel_graph.edge_feature, skel_graph.edge_index
    return edge_index[1, edge_feature[:, 1] == 0]

def find_pee(skel_graph):
    edge_feature, edge_index = skel_graph.edge_feature, skel_graph.edge_index
    return edge_index[1, edge_feature[:, 1] == 1]


def find_feet(skel_graph):
    # CAUTION; this function assumes a single skel
    ee = find_ee(skel_graph)
    go = skel_graph.go
    left_foot, right_foot = None, None
    for foot in ee[torch.argsort(go[ee, 1])[:2]]:
        if go[foot, 0] > 0:
            left_foot = foot
        else:
            right_foot = foot
    assert left_foot != right_foot
    assert (left_foot is not None) and (right_foot is not None)
    return left_foot, right_foot

def find_active_joints_from_graph(skel_graph):
    # right toe, left toe, right hand, left hand
    edge_feature, edge_index = skel_graph.edge_feature, skel_graph.edge_index
    end = torch.max(skel_graph.link_class).item() + 1
    if   end == 5: start = 1   # 1: rf, 2: lf, 3: rh, 4: lh
    elif end == 6: start = 2   # 2: rf, 3: lf, 4: rh, 5: lh
    
    jidx_list = []
    for i in range(start, end):
        pee = edge_index[1, (edge_feature[:, 1] == 1) & (skel_graph.link_class == i)]
        jidx_list.append(pee)
    jidx_list = torch.stack(jidx_list, dim=0)
    
    return jidx_list



# hips, spine, feet, toes, hands
def find_active_joints(skel_batch):
    edge_feature, edge_index = skel_batch.edge_feature, skel_batch.edge_index
    link_class = skel_batch.link_class
    device = edge_index.device
    
    # ee -> 0: rtoe_end, 1: ltoe_end, 2: rhand_end, 3: lhand_end, 4: head_end
    ee = edge_index[1, edge_feature[:, 1] == 0]
    parents = {
        'pppp': ee-4,
        'ppp' : ee-3,
        'pp'  : ee-2,
        'p'   : ee-1,
    }
    
    # interaction joints
    hip_ids   = edge_index[1, edge_feature[:, 0] == -1]
    spine_ids = parents['pppp'][2::5] - 1
    rfoot_ids = parents['pp'][0::5]
    rtoe_ids  = parents['p'][0::5]
    lfoot_ids = parents['pp'][1::5]
    ltoe_ids  = parents['p'][1::5]
    rhand_ids = parents['p'][2::5]
    lhand_ids = parents['p'][3::5]
    
    joint_ids = torch.stack([hip_ids, spine_ids,
                             rfoot_ids, rtoe_ids, lfoot_ids, ltoe_ids,
                             rhand_ids, lhand_ids], dim=1)
    joint_ids = joint_ids.flatten()
    
    # p mask
    except_legs = (skel_batch.link_class != 1) & (skel_batch.link_class != 2)
    except_leg_joints = edge_index[1, except_legs]
    uplegs = torch.cat([parents['pppp'][0::5], parents['pppp'][1::5]])
    
    hip_p = torch.cat([except_leg_joints, uplegs])
    hip_p = torch.sort(hip_p).values
    
    spine_p = except_leg_joints
    spine_p = spine_p[~torch.isin(spine_p, hip_ids)]
    
    p_mask = [hip_p, spine_p,
              edge_index[1, link_class == 1],  # rfoot
              edge_index[1, link_class == 1],  # rtoe
              edge_index[1, link_class == 2],  # lfoot
              edge_index[1, link_class == 2],  # ltoe
              edge_index[1, link_class == 3],  # rhand
              edge_index[1, link_class == 4],  # lhand
    ]
    p_mask = [p.to(device) for p in p_mask]
    
    # q mask
    spine_q = torch.tensor([], dtype=torch.int)
    q_mask = [torch.cat([parents['pppp'][0::5], parents['ppp'][0::5],
                         parents['pppp'][1::5], parents['ppp'][1::5]]),  # hip
              spine_q,
              torch.cat([parents['pppp'][0::5], parents['ppp'][0::5]]),  # rfoot
              torch.cat([parents['pppp'][0::5], parents['ppp'][0::5], parents['pp'][0::5]]),  # rtoe
              torch.cat([parents['pppp'][1::5], parents['ppp'][1::5]]),  # lfoot
              torch.cat([parents['pppp'][1::5], parents['ppp'][1::5], parents['pp'][1::5]]),  # ltoe
              torch.cat([parents['ppp'][2::5], parents['pp'][2::5]]),  # rhand
              torch.cat([parents['ppp'][3::5], parents['pp'][3::5]]),  # lhand
    ]
    q_mask = [q.to(device) for q in q_mask]
    
    return 8, joint_ids, p_mask, q_mask


def get_masks(joint_id, edge_feature, edge_index, link_class):
    # 0: hips, 1: spine, 2: rfoot, 3: rtoe,
    # 4: lfoot, 5: ltoe, 6: rhand, 7: lhand
    
    # hips
    if joint_id == 0: 
        uni_num, counts = torch.unique(edge_index[0], return_counts=True)
        hips = uni_num[counts >= 3][0]
        legs = [1, 2]
        except_legs = edge_index[1, (link_class != 1) & (link_class != 2)]
        uplegs = torch.cat([(link_class == val).nonzero(as_tuple=False)[0] for val in legs])
        uplegs = edge_index[1, uplegs]
        mask_p = torch.cat([except_legs, uplegs])
        mask_q = torch.cat([uplegs, uplegs + 1])
        
        return hips, mask_p, mask_q
    # spine
    elif joint_id == 1:
        uni_num, counts = torch.unique(edge_index[0], return_counts=True)
        spine = uni_num[counts >= 3][1]
        except_legs = edge_index[1, (link_class != 1) & (link_class != 2)]
        mask_p = except_legs[1:]
        
        return spine, mask_p, None
    # rfoot
    elif joint_id == 2:
        chain = edge_index[1, link_class == 1]
        rfoot = chain[-3]
        mask_p = chain[1:]
        mask_q = chain[:2]
        
        return rfoot, mask_p, mask_q
    # rtoe
    elif joint_id == 3:
        chain = edge_index[1, link_class == 1]
        rtoe = chain[-2]
        mask_p = chain[1:]
        mask_q = chain[:3]
        
        return rtoe, mask_p, mask_q
    # lfoot
    elif joint_id == 4:
        chain = edge_index[1, link_class == 2]
        lfoot = chain[-3]
        mask_p = chain[1:]
        mask_q = chain[:2]
        
        return lfoot, mask_p, mask_q
    # ltoe
    elif joint_id == 5:
        chain = edge_index[1, link_class == 2]
        ltoe = chain[-2]
        mask_p = chain[1:]
        mask_q = chain[:3]
        
        return ltoe, mask_p, mask_q
    # rhand
    elif joint_id == 6:
        chain = edge_index[1, link_class == 3]
        rhand = chain[-2]
        mask_p = chain[1:]
        mask_q = chain[1:3]
        
        return rhand, mask_p, mask_q
    # lhand
    elif joint_id == 7:
        chain = edge_index[1, link_class == 4]
        lhand = chain[-2]
        mask_p = chain[1:]
        mask_q = chain[1:3]
        
        return lhand, mask_p, mask_q
    else:
        return None, None, None
    
    
def get_weights(joint_id, edge_feature, edge_index, link_class):
    # 0: hips, 1: spine, 2: rfoot, 3: rtoe,
    # 4: lfoot, 5: ltoe, 6: rhand, 7: lhand
    weights = torch.ones_like(link_class, dtype=torch.float)
    
    breakpoint()
    
    # hips
    if joint_id == 0: 
        uni_num, counts = torch.unique(edge_index[0], return_counts=True)
        hips = uni_num[counts >= 3][0]
        legs = [1, 2]
        except_legs = edge_index[1, (link_class != 1) & (link_class != 2)]
        uplegs = torch.cat([(link_class == val).nonzero(as_tuple=False)[0] for val in legs])
        uplegs = edge_index[1, uplegs]
        mask_p = torch.cat([except_legs, uplegs])
        mask_q = torch.cat([uplegs, uplegs + 1])
        
        return hips, weights
    # spine
    elif joint_id == 1:
        uni_num, counts = torch.unique(edge_index[0], return_counts=True)
        spine = uni_num[counts >= 3][1]
        except_legs = edge_index[1, (link_class != 1) & (link_class != 2)]
        mask_p = except_legs[1:]
        
        return spine, weights
    # rfoot
    elif joint_id == 2:
        chain = edge_index[1, link_class == 1]
        rfoot = chain[-3]
        weights[chain] = 0.5
        
        return rfoot, weights
    # rtoe
    elif joint_id == 3:
        chain = edge_index[1, link_class == 1]
        rtoe = chain[-2]
        weights[chain] = 0.5
        
        return rtoe, weights
    # lfoot
    elif joint_id == 4:
        chain = edge_index[1, link_class == 2]
        lfoot = chain[-3]
        weights[chain] = 0.5
        
        return lfoot, weights
    # ltoe
    elif joint_id == 5:
        chain = edge_index[1, link_class == 2]
        ltoe = chain[-2]
        weights[chain] = 0.5
        
        return ltoe, weights
    # rhand
    elif joint_id == 6:
        chain = edge_index[1, link_class == 3][1:]
        rhand = chain[-2]
        weights[chain] = 0.5
        
        return rhand, weights
    # lhand
    elif joint_id == 7:
        chain = edge_index[1, link_class == 4][1:]
        lhand = chain[-2]
        weights[chain] = 0.5
        
        return lhand, weights
    else:
        return None, weights