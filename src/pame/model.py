import torch, os
from mypath import RESULT_DIR
from pame.skel_pose_graph import rep_dim
from utils.file_io import load_model_cfg

# my_gat_conv: a modified version of `torch_geometric.nn.conv.gat_conv` to enable edge masking
from pame.gat_conv import GATConv
from torch_geometric.nn import global_max_pool, global_mean_pool

class GlobalPartSelfAttention(torch.nn.Module):
    """
    Input:
        tokens: [B, 1 + part_num, z_dim]
    Output:
        tokens: [B, 1 + part_num, z_dim]
    """
    def __init__(self, z_dim, num_heads=4, ff_mult=4, dropout=0.0, num_layers=1):
        super().__init__()

        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=z_dim,
            nhead=num_heads,
            dim_feedforward=z_dim * ff_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = torch.nn.TransformerEncoder(encoder_layer,
                                                   num_layers=num_layers)

    def forward(self, tokens):
        return self.encoder(tokens)


class PartGATEnc(torch.nn.Module):
    def __init__(self, rep_cfg, z_dim, enc_cfg, part_num=6):
        super(PartGATEnc, self).__init__()

        skel_dim = sum([rep_dim[k] for k in rep_cfg["skel"]])
        pose_dim = sum([rep_dim[k] for k in rep_cfg["pose"]])
        input_dim = skel_dim + pose_dim

        hid_lyrs = enc_cfg["hid_lyrs"]
        heads_num = enc_cfg["heads_num"]

        e_Fs = [input_dim] + hid_lyrs + [z_dim]
        self.convs = []
        for i, (fi_prev, fi) in enumerate(zip(e_Fs[:-1], e_Fs[1:])):
            if i != 0:
                fi_prev *= heads_num
            if i != len(e_Fs) - 2:
                heads = heads_num
            else:
                heads = 1
            self.convs.append(
                GATConv(fi_prev, fi, heads=heads, add_self_loops=True, fill_value=0)
            )
        self.convs = torch.nn.ModuleList(self.convs)

        self.part_attn = GlobalPartSelfAttention(z_dim)

        self.rep_cfg = rep_cfg        
        self.part_num = int(part_num)
        

    def forward(self, src_graph):
        x = src_graph.src_x
        edge_index_bi = src_graph.edge_index_bidirection
        edge_mask_bi = src_graph.edge_mask_bidirection
        batch_id = src_graph.batch

        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index_bi, edge_mask_bi)

            if (i + 1) != len(self.convs):
                x = torch.nn.ReLU()(x)

        ## Part-aware pooling
        V_mask = src_graph.mask
        B = batch_id.max().item() + 1
        
        z_global = global_max_pool(x, batch_id)
        z_parts = []
        for i in range(0, self.part_num): # spine, rleg, lleg, rarm, larm
            part = (src_graph.link_class == i)
            if V_mask.sum() > 0:
                part = part & (~V_mask)
            
            z_pool = global_max_pool(x[part], batch_id[part], size=B)
            
            z_parts.append(z_pool)
        
        z_parts = torch.stack(z_parts, dim=1)   # [B, part_num, z_dim]
        
        # part-level self-attention
        # tokens: [B, 1 + part_num, z_dim]
        tokens = torch.cat([z_global.unsqueeze(1), z_parts], dim=1)
        tokens = self.part_attn(tokens)
        z_global = tokens[:, 0]
        z_parts = tokens[:, 1:]

        return {
            "global": z_global,   # [B, z_dim]
            "parts": z_parts,     # [B, part_num, z_dim]
        }


class PartGATDec(torch.nn.Module):
    def __init__(self, rep_cfg, z_dim, dec_cfg, part_num=6):
        super(PartGATDec, self).__init__()

        skel_dim = sum([rep_dim[k] for k in rep_cfg["skel"]])
        out_dim = sum([rep_dim[k] for k in rep_cfg["out"]])

        hid_lyrs, heads_num, tgt_all_lyr = (
            dec_cfg["hid_lyrs"],
            dec_cfg["heads_num"],
            dec_cfg["tgt_all_lyr"],
        )
        
        self.part_num = part_num
        self.part_emb_dim = dec_cfg["part_emb_dim"]
        self.part_emb = torch.nn.Embedding(part_num, self.part_emb_dim)

        input_dim = skel_dim + (z_dim * 2) + self.part_emb_dim
        
        d_Fs = [input_dim] + hid_lyrs + [out_dim]
        self.deconvs = []
        for i, (fi_prev, fi) in enumerate(zip(d_Fs[:-1], d_Fs[1:])):
            if i != 0:
                fi_prev *= heads_num
            if i != len(d_Fs) - 2:
                heads = heads_num
            else:
                heads = 1

            if tgt_all_lyr and i != 0:
                fi_prev += skel_dim

            self.deconvs.append(
                GATConv(fi_prev, fi, heads=heads, add_self_loops=True, fill_value=0)
            )
        self.deconvs = torch.nn.ModuleList(self.deconvs)
        self.tgt_all_lyr = tgt_all_lyr

    def forward(self, z_set, tgt_graph):
        batch_id = tgt_graph.batch
        part_id  = tgt_graph.link_class
         
        # global latent per target joint
        z_g = z_set["global"][batch_id]                   # [sumJ, z_dim]

        # part latent per target joint
        z_p = z_set["parts"][batch_id, part_id]          # [sumJ, z_dim]

        # part embedding per target joint
        p_emb = self.part_emb(part_id)                 # [sumJ, part_emb_dim]

        # initial decoder input
        dec_x = torch.cat([z_g, z_p, p_emb], dim=-1)

        tgt_x = tgt_graph.tgt_x
        edge_index_bi = tgt_graph.edge_index_bidirection
        edge_mask_bi = tgt_graph.edge_mask_bidirection

        for i, conv in enumerate(self.deconvs):
            if self.tgt_all_lyr or i == 0:
                dec_x = torch.hstack((dec_x, tgt_x))
            dec_x = conv(dec_x, edge_index_bi, edge_mask_bi)

            if (i + 1) != len(self.deconvs):
                dec_x = torch.nn.ReLU()(dec_x)

        return dec_x


class PartWiseSAME(torch.nn.Module):
    def __init__(self, model_cfg, rep_cfg):
        super(PartWiseSAME, self).__init__()
        z_dim = model_cfg["z_dim"]
        enc_cfg = model_cfg["Encoder"]
        
        part_num = model_cfg.get("part_num", 6)

        self.encoder = PartGATEnc(rep_cfg, z_dim, enc_cfg, part_num)
        self.encoder = torch.nn.ModuleList(
            [self.encoder]
        )  # Legacy, preserved to run pretrained models;

        dec_cfg = model_cfg["Decoder"]
        self.decoder = PartGATDec(rep_cfg, z_dim, dec_cfg, part_num)
        self.decoder = torch.nn.ModuleList(
            [self.decoder]
        )  # Legacy, preserved to run pretrained models;

        self.rep_cfg = rep_cfg
        self.z_dim = z_dim

        if "load" in model_cfg:
            for load_i in model_cfg["load"]:
                self.load_params(
                    load_i["dir"], load_i["epoch"], load_i["prefix"], load_i["freeze"]
                )

        print(self)
        print("part num: ", part_num)

    def forward(self, src_graph, tgt_graph):
        z_set = self.encoder[0](src_graph)
        hatD = self.decoder[0](z_set, tgt_graph)

        return z_set, hatD

    @property
    def device(self):
        return next(self.parameters()).device

    def load_params(self, dir, epoch=None, prefix="", freeze=False):
        load_model_name = (
            "last_model.pt" if epoch is None else "model_{}.pt".format(epoch)
        )
        load_path = os.path.join(RESULT_DIR, dir, load_model_name)

        saved = torch.load(load_path, map_location=self.device)
        model_dict = self.state_dict()

        pretrained_dict = {
            k: v for k, v in saved["model"].items() if k.startswith(prefix)
        }
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict)

        # for key in model_dict.keys():
        #     if key not in dict(model.named_parameters()).keys():
        #         print(key)
        if freeze:
            for name, param in self.named_parameters():
                if name in pretrained_dict:
                    param.requires_grad = False
        print("load model from : ", load_path, " DONE")
        print("prefix : ", prefix, ", freeze:", freeze, "\n")


def make_load_model(model_epoch, device="cuda", freeze=False):
    if (len(model_epoch.split("/")) > 2) and (model_epoch.split("/")[-1].isdigit()):
        load_epoch = model_epoch.split("/")[-1]
        load_model = model_epoch[: model_epoch.find(load_epoch) - 1]
        load_epoch = int(load_epoch)
    else:
        load_epoch = None
        load_model = model_epoch
        print(model_epoch)
    config = load_model_cfg(load_model)

    model = PartWiseSAME(config["model"], config["representation"]).to(device)
    model.load_params(load_model, load_epoch, freeze=freeze)

    return model, config


######################## model fwd result post-processing functions ########################
from utils import tensor_utils
from fairmotion.utils import constants


# decompose hatD into each element (e.g: r,q,c)
def parse_hatD(hatD, root_ids, out_rep_cfg, ms_dict):
    out = {}
    k_start = 0
    for k in out_rep_cfg:
        k_dim = rep_dim[k]
        val = hatD[:, k_start : k_start + k_dim]
        if k + "_s" in ms_dict:
            device = val.device
            out[k + "_n"] = val
            out[k] = val * ms_dict[k + "_s"].to(device=device) + ms_dict[k + "_m"].to(
                device=device
            )
        else:
            out[k] = val

        if k == "r":
            out[k + "_n"] = out[k + "_n"][root_ids]
            out[k] = out[k][root_ids]
        k_start += k_dim  # increment element start index
    return out


# helper functions: reshape [nC*nB, ...] -> [nC, nB, ...]
def reshape_consq(v, consq_n):
    new_shape = tuple([consq_n, -1] + list(v.shape[1:]))
    return v.reshape(*new_shape)


def reshape_dict_consq(result_dict, consq_n):
    for k, v in result_dict.items():
        result_dict[k] = reshape_consq(v, consq_n)
    return result_dict


# forward-kinematics (batch by depth)
# Not global motion. still root relative position but hip has height
def FK(lo, qR, r, root_ids, skel_depth, skel_edge_index):

    # lo    [sumJ, 3]
    # qR    [sumJ, 3, 3]
    # r     [B, 4]
    # root_ids          [B]
    # skel_depth        [sumJ]
    # skel_edge_index   [2, sumJ]

    joint_T = tensor_utils.Tensor(constants.eye_T())[None, ...].repeat(
        lo.shape[0], 1, 1
    )
    joint_T[..., :3, :3] = qR
    joint_T[..., :3, 3] = lo
    joint_T[root_ids, 1, 3] = r[..., 3].flatten()  # height?
    joint_T[..., 3, 3] = 1

    for i in range(skel_depth.max() + 1):
        depth_i_idx = torch.where(skel_depth == i)[0]
        depth_i_edge = skel_edge_index[:, depth_i_idx]
        depth_i_parent, depth_i_child = depth_i_edge
        joint_T[depth_i_child] = (
            joint_T[depth_i_parent].clone() @ joint_T[depth_i_child].clone()
        )

    return joint_T


# accumulate delta root(r=(dx, dz, dtheta, h)) temporally to get a full global root trajectory (except height)
def accum_root(r, consq_n, apply_height=False):
    rT = tensor_utils.tensor_r_to_rT(r)  # [T, B, 4, 4]
    rT_accum = rT.clone()
    for i in range(1, consq_n):
        rT_accum[i] = rT_accum[i - 1].clone() @ rT_accum[i].clone()
    if apply_height:
        rT_accum[..., 1, 3] = r[..., 3]
    return rT_accum


def compute_pa_pv_ra(r, p, consq_n, batch):
    rT_accum = accum_root(
        r, consq_n, apply_height=False
    )  # [T, B, 4, 4] # do not apply height here; height is already reflected in positions('p')
    rT_accum_sel_reshaped = rT_accum.reshape(-1, 4, 4)[batch].reshape(
        consq_n, -1, 4, 4
    )  # [T, sumJ, 4, 4]
    Ta = rT_accum_sel_reshaped @ tensor_utils.tensor_p2T(p)  # [T, sumJ, 4, 4]
    pa = Ta[..., :3, 3]  # [consq_n, sumJ, 3]
    pv = pa[1:] - pa[:-1]
    ra = torch.stack(
        (
            rT_accum[..., 0, 0],
            rT_accum[..., 0, 2],
            rT_accum[..., 0, 3],
            rT_accum[..., 2, 3],
        ),
        dim=-1,
    )

    return pa, pv, ra


def out_post_fwd(out, tgt_batch, ms_dict, out_rep_cfg, consq_n):
    ###### OUT ######
    # decompose hatD -> q,r,c
    tgt_root_ids = tgt_batch.ptr[:-1]
    out.update(parse_hatD(out["hatD"], tgt_root_ids, out_rep_cfg, ms_dict))
    # q (6d representation) -> qR (rotation matrix)
    out["qR"] = tensor_utils.tensor_q2qR(out["q"])
    # FK
    out["fk_T"] = FK(
        tgt_batch.lo,
        out["qR"],
        out["r"],
        tgt_root_ids,
        tgt_batch.skel_depth,
        tgt_batch.edge_index,
    )
    # reshape [nC*nB, ...] -> [nC, nB, ...]
    reshape_dict_consq(out, consq_n)
    out["p"] = out["fk_T"][..., :3, 3]
    # accumulate temporally, compute velocity
    out["pa"], out["pv"], out["ra"] = compute_pa_pv_ra(
        out["r"], out["p"], consq_n, tgt_batch.batch
    )
    out["gqR"] = out["fk_T"][..., :3, :3]

    ###### GROUND_TRUTH ######
    gt = {"r": tgt_batch.r_nopad, "p": tgt_batch.p, "c": tgt_batch.c}
    gt["qR"] = tensor_utils.tensor_q2qR(tgt_batch.q)
    r_m = ms_dict["r_m"].to(device=gt["r"].device)
    r_s = ms_dict["r_s"].to(device=gt["r"].device)
    gt["r_n"] = (gt["r"] - r_m) / r_s    
    gt["fk_T"] = FK(
        tgt_batch.lo,
        gt["qR"],
        gt["r"],
        tgt_root_ids,
        tgt_batch.skel_depth,
        tgt_batch.edge_index,
    )
    gt = reshape_dict_consq(gt, consq_n)
    gt["pa"], gt["pv"], gt["ra"] = compute_pa_pv_ra(
        gt["r"], gt["p"], consq_n, tgt_batch.batch
    )
    gt["gqR"] = gt["fk_T"][..., :3, :3]
    gt["batch"] = tgt_batch.batch
    # qb_single_frame
    qbi = tgt_batch.qb
    if "mask" in tgt_batch:
        qbi = qbi & (~tgt_batch.mask)
    if consq_n > 1:
        repeat_n = out["q"].shape[0]
        gt["qbi"] = qbi.reshape(repeat_n, -1)[0]

    return out, gt


def out_post_fwd_w_src(out, tgt_batch, src_batch, ms_dict, out_rep_cfg, consq_n):
    ###### OUT ######
    # decompose hatD -> q,r,c
    tgt_root_ids = tgt_batch.ptr[:-1]
    out.update(parse_hatD(out["hatD"], tgt_root_ids, out_rep_cfg, ms_dict))
    # q (6d representation) -> qR (rotation matrix)
    out["qR"] = tensor_utils.tensor_q2qR(out["q"])
    # FK
    out["fk_T"] = FK(
        tgt_batch.lo,
        out["qR"],
        out["r"],
        tgt_root_ids,
        tgt_batch.skel_depth,
        tgt_batch.edge_index,
    )
    # reshape [nC*nB, ...] -> [nC, nB, ...]
    reshape_dict_consq(out, consq_n)
    out["p"] = out["fk_T"][..., :3, 3]
    # accumulate temporally, compute velocity
    out["pa"], out["pv"], out["ra"] = compute_pa_pv_ra(
        out["r"], out["p"], consq_n, tgt_batch.batch
    )
    out["gq"] = out["fk_T"][..., :3, :3]

    ###### GROUND_TRUTH ######
    gt = {"r": tgt_batch.r_nopad, "p": tgt_batch.p, "c": tgt_batch.c}
    gt["qR"] = tensor_utils.tensor_q2qR(tgt_batch.q)
    r_m = ms_dict["r_m"].to(device=gt["r"].device)
    r_s = ms_dict["r_s"].to(device=gt["r"].device)
    gt["r_n"] = (gt["r"] - r_m) / r_s    
    gt["fk_T"] = FK(
        tgt_batch.lo,
        gt["qR"],
        gt["r"],
        tgt_root_ids,
        tgt_batch.skel_depth,
        tgt_batch.edge_index,
    )
    gt = reshape_dict_consq(gt, consq_n)
    gt["pa"], gt["pv"], gt["ra"] = compute_pa_pv_ra(
        gt["r"], gt["p"], consq_n, tgt_batch.batch
    )
    gt["gq"] = gt["fk_T"][..., :3, :3]
    gt["batch"] = tgt_batch.batch
    # qb_single_frame
    qbi = tgt_batch.qb
    if "mask" in tgt_batch:
        qbi = qbi & (~tgt_batch.mask)
    if consq_n > 1:
        repeat_n = out["q"].shape[0]
        gt["qbi"] = qbi.reshape(repeat_n, -1)[0]
        
    
    ##### SOURCE GROUND_TRUTH #####
    src_gt = {"r": src_batch.r_nopad, "p": src_batch.p, "c": src_batch.c}
    src_gt["qR"] = tensor_utils.tensor_q2qR(src_batch.q)
    src_gt = reshape_dict_consq(src_gt, consq_n)
    src_gt["pa"], src_gt["pv"], src_gt["ra"] = compute_pa_pv_ra(
        src_gt["r"], src_gt["p"], consq_n, src_batch.batch
    )

    return out, gt, src_gt
