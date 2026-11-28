import numpy as np
import torch
from dataclasses import dataclass


#################### HUMAN DATA ####################
@dataclass
class SkelData:
    # [nJ, nDim]
    lo: torch.Tensor
    go: torch.Tensor
    qb: torch.BoolTensor
    # [nE, 2]
    edge_index: torch.LongTensor
    edge_feature: torch.LongTensor
    # [6, ]
    hip_link:   torch.LongTensor = None   # can be ignored
    spine_link: torch.LongTensor = None
    rleg_link:  torch.LongTensor = None
    lleg_link:  torch.LongTensor = None
    rarm_link:  torch.LongTensor = None
    larm_link:  torch.LongTensor = None
    neck_link:  torch.LongTensor = None

@dataclass
class PoseData:
    # [nJ, nDim]
    q: torch.Tensor
    p: torch.Tensor
    qv: torch.Tensor
    pv: torch.Tensor
    pprev: torch.Tensor
    c: torch.BoolTensor
    # [nDim]
    r: torch.Tensor
    
    
@dataclass
class HMotionData:
    # [T, nJ, nDim]
    q: torch.Tensor
    p: torch.Tensor
    qv: torch.Tensor
    pv: torch.Tensor
    pprev: torch.Tensor
    c: torch.BoolTensor
    # [T, nDim]
    r: torch.Tensor
    
    def __len__(self):
        return self.q.shape[0]
    
    def return_pose(self, fid):
        return HMotionData(
            q=self.q[fid],
            p=self.p[fid],
            qv=self.qv[fid],
            pv=self.pv[fid],
            pprev=self.pprev[fid],
            c=self.c[fid].reshape(-1, 1),
            r=self.r[fid].reshape(1, -1)
        )
    
    def return_subset(self, fstart, fend):
        return HMotionData(
            q=self.q[fstart:fend],
            p=self.p[fstart:fend],
            qv=self.qv[fstart:fend],
            pv=self.pv[fstart:fend],
            pprev=self.pprev[fstart:fend],
            c=self.c[fstart:fend],
            r=self.r[fstart:fend]
        )
    
def npz_2_hmdata(lo, go, qb, edges, links,
                q, p, qv, pv, pprev, c, r, part_num=5):
    if not (np.arange(edges.shape[0]) == edges[:, 1]).all():
        edges = edges[np.argsort(edges[:, 1])]  # sort by child idx - just in case ...
        
    hip_link   = np.array([])
    spine_link = links[2] + links[5][1:]
    neck_link  = np.array([])
    rleg_link  = links[0][1:]
    lleg_link  = links[1][1:]
    rarm_link  = links[3][1:]
    larm_link  = links[4][1:]
    
    if part_num == 6:
        hip_link   = [links[2][0]]
        spine_link = links[2][1:]+links[5][1:]
    elif part_num == 7:
        hip_link   = [links[2][0]]
        spine_link = links[2][1:]
        neck_link  = links[5][1:]
        
    skel_data = SkelData(
        torch.Tensor(lo),
        torch.Tensor(go),
        torch.BoolTensor(qb),
        torch.LongTensor(edges[:, :2]).transpose(1, 0),
        torch.LongTensor(edges[:, 2:]),
        torch.LongTensor(hip_link),   # hip
        torch.LongTensor(spine_link), # spine
        torch.LongTensor(rleg_link),  # rleg
        torch.LongTensor(lleg_link),  # lleg
        torch.LongTensor(rarm_link),  # rarm
        torch.LongTensor(larm_link),  # larm
        torch.LongTensor(neck_link),  # neck
    )
        
    motion_data = HMotionData(
        q=torch.Tensor(q),
        p=torch.Tensor(p),
        qv=torch.Tensor(qv),
        pv=torch.Tensor(pv),
        pprev=torch.Tensor(pprev),
        c=torch.BoolTensor(c),
        r=torch.Tensor(r)
    )
    
    return skel_data, motion_data



#################### OBJECT DATA ####################
@dataclass
class ObjectData:
    # object
    name: str
    vertices:   torch.Tensor=None
    fps_points: torch.Tensor=None
    ds_points:  torch.Tensor=None

def npz_2_odata(name, vertices, fps_points, ds_points):
    obj_data = ObjectData(
        name=name,
        vertices=torch.Tensor(vertices),
        fps_points=torch.Tensor(fps_points),
        ds_points=torch.Tensor(ds_points)
    )

    return obj_data


    
@dataclass
class OMotionData:
    motion_name: str
    mesh_name: str
    # [T, nDim]
    gp: torch.Tensor
    gq: torch.Tensor
    # [T, nDim]: relative to human root motion
    hp: torch.Tensor
    hq: torch.Tensor
    # [T, ]
    state: torch.LongTensor=None
    # Contact points
    cp_type: list=None              # [iJ]
    cp_names: list=None             # [iJ]
    cp_thres: torch.Tensor=None     # [iJ]
    cp_mask: torch.BoolTensor=None  # [nF, iJ]
    cp_hp: torch.Tensor=None        # [nF, iJ, 3]
    cp_lp: torch.Tensor=None        # [nF, iJ, 3]
    

def npz_2_omdata(motion_name, mesh_name, state, gp, gq, hp, hq,
                 cp_type, cp_names, cp_thres, cp_mask, cp_hp, cp_lp):
    motion_data = OMotionData(
        motion_name,
        mesh_name,
        torch.Tensor(gp),
        torch.Tensor(gq),
        torch.Tensor(hp),
        torch.Tensor(hq),
        torch.LongTensor(state),
        cp_type,
        cp_names,
        torch.Tensor(cp_thres),
        torch.BoolTensor(cp_mask),
        torch.Tensor(cp_hp),
        torch.Tensor(cp_lp)
    )
    
    return motion_data



#################### HOI DATA ####################
@dataclass
class HOIData:
    motion_name: str
    nframes:     int
    
    hm_data:     list   # [[char_name, skel_data, motion_data] for each character]
    om_data:     OMotionData   # motion_data
    
    h_filepath:  list   # [motion_paths for each character]
    o_filepath:  list   # [obj_mesh_path, obj_motion_path]
    
    def find_hm_data(self, char_name):
        for data in self.hm_data:
            if data[0] == char_name:
                return data
        return None