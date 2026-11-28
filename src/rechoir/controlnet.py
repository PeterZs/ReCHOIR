import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from mypath import RESULT_DIR
from utils.file_io import load_model_cfg
from pame.model import PartGATEnc, PartGATDec

from rechoir.model import ObjCondEncoder, ObjMotionDecoder, ZeroMLP


class ChoirNet(torch.nn.Module):
    def __init__(self, model_cfg, rep_cfg):
        super(ChoirNet, self).__init__()

        z_dim = model_cfg["z_dim"]
        self.z_dim = z_dim
        self.rep_cfg = rep_cfg
        self.part_num = int(model_cfg.get("part_num", 6))


        ### PAME (Freeze)
        enc_cfg = model_cfg["Encoder"]
        self.encoder = PartGATEnc(
            rep_cfg,
            z_dim,
            enc_cfg,
            self.part_num,
        )
        self.encoder = torch.nn.ModuleList([self.encoder])

        dec_cfg = model_cfg["Decoder"]
        self.decoder = PartGATDec(rep_cfg, z_dim, dec_cfg, self.part_num)
        self.decoder = torch.nn.ModuleList([self.decoder])


        ### Contact Encoder
        self.cond_encoder = ObjCondEncoder(z_dim, self.part_num)

        ### Contact Guider
        self.copy_decoder = PartGATDec(rep_cfg, z_dim, dec_cfg, self.part_num)
        self.copy_decoder = torch.nn.ModuleList([self.copy_decoder])

        L_DEC = len(self.copy_decoder[0].deconvs)
        self.zero_mlps = nn.ModuleList()
        for i in range(L_DEC):
            dec_out_dim = self.copy_decoder[0].deconvs[i].out_channels
            dec_head_dim = self.copy_decoder[0].deconvs[i].heads
            dim = dec_out_dim * dec_head_dim
            self.zero_mlps.append(ZeroMLP(dim))

        ### Object Motion Decoder
        obj_dec_cfg = model_cfg["ObjDecoder"]
        d_in = self.copy_decoder[0].deconvs[0].in_channels
        self.obj_decoder = ObjMotionDecoder(d_in, pool=obj_dec_cfg["pool"])

        if "load" in model_cfg:
            for load_i in model_cfg["load"]:
                self.load_params(
                    load_i["dir"],
                    load_i["epoch"],
                    load_i.get("initialize", False),
                    load_i.get("prefix", ""),
                    load_i.get("freeze", False),
                )

        print(self)
        print("part num: ", self.part_num)
        print("obj pooling: ", obj_dec_cfg["pool"])

    def _decoder_input(self, decoder, z_set, tgt_graph):
        batch_id = tgt_graph.batch
        part_id = tgt_graph.link_class

        z_g = z_set["global"][batch_id]
        z_p = z_set["parts"][batch_id, part_id]
        p_emb = decoder.part_emb(part_id)

        return torch.cat([z_g, z_p, p_emb], dim=-1)

    def forward(self, src_graph, tgt_graph, condition):
        z_h = self.encoder[0](src_graph)
        hatD = self.decoder[0](z_h, tgt_graph)

        # encode object and contact cues
        om, pcd, cp_hp, cp_m = condition
        z_o = self.cond_encoder(om, pcd, cp_hp, cp_m, z_h=z_h["parts"])
        z_fused = {
            "global": z_h["global"],
            "parts": z_h["parts"] + z_o,
        }

        # compute decoder input
        tgt_x = tgt_graph.tgt_x
        edge_index_bi = tgt_graph.edge_index_bidirection
        edge_mask_bi = tgt_graph.edge_mask_bidirection

        dec_x = self._decoder_input(self.decoder[0], z_h, tgt_graph)
        dec_c = self._decoder_input(self.copy_decoder[0], z_fused, tgt_graph)

        for i in range(len(self.decoder[0].deconvs)):
            if self.decoder[0].tgt_all_lyr or i == 0:
                dec_x = torch.hstack((dec_x, tgt_x))
                dec_c = torch.hstack((dec_c, tgt_x))

            dec_x = self.decoder[0].deconvs[i](
                dec_x, edge_index_bi, edge_mask_bi
            )
            dec_c = self.copy_decoder[0].deconvs[i](
                dec_c, edge_index_bi, edge_mask_bi
            )

            dec_x = dec_x + self.zero_mlps[i](dec_c)

            if (i + 1) != len(self.decoder[0].deconvs):
                dec_x = F.relu(dec_x)
                dec_c = F.relu(dec_c)

        z_node = self._decoder_input(self.copy_decoder[0], z_fused, tgt_graph)
        z_node = torch.hstack((z_node, tgt_graph.tgt_x))
        hatO = self.obj_decoder(z_node, tgt_graph.batch)

        return z_h, hatD, dec_x, hatO

    @property
    def device(self):
        return next(self.parameters()).device

    def load_params(self, dir, epoch=None, initialize=True, prefix="", freeze=False):
        model_path = os.path.join(RESULT_DIR, dir, epoch)
        saved = torch.load(model_path, map_location=self.device)

        model_dict = self.state_dict()
        pretrained_dict = {
            k: v for k, v in saved["model"].items() if k.startswith(prefix)
        }
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict)

        if initialize:
            for k, v in self.decoder[0].state_dict().items():
                self.copy_decoder[0].state_dict()[k].copy_(v)

            print("load pretrained same model from : ", model_path, " DONE")
            print("::: Training :::")
        else:
            print("load model from : ", model_path, " DONE")

        if freeze:
            for name, param in self.named_parameters():
                if name in pretrained_dict:
                    param.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        self.decoder.eval()

        if mode:
            self.cond_encoder.train()
            self.copy_decoder.train()
            self.zero_mlps.train()
            self.obj_decoder.train()
        else:
            self.cond_encoder.eval()
            self.copy_decoder.eval()
            self.zero_mlps.eval()
            self.obj_decoder.eval()
            
        return self

    def get_trainable_params(self):
        params = list(self.cond_encoder.parameters())
        params += list(self.copy_decoder.parameters())
        params += list(self.zero_mlps.parameters())
        params += list(self.obj_decoder.parameters())
        return params


def initialize_controlnet(pame_dir, config, device="cuda"):
    if (len(pame_dir.split("/")) > 2) and (pame_dir.split("/")[-1].isdigit()):
        pame_epoch = pame_dir.split("/")[-1]
        pame_model = pame_dir[: pame_dir.rfind(pame_epoch) - 1]
        pame_epoch = f"model_{int(pame_epoch)}.pt"
    else:
        pame_epoch = "last_model.pt"
        pame_model = pame_dir

    model = ChoirNet(config["model"], config["representation"]).to(device)
    model.load_params(pame_model, pame_epoch, initialize=True, freeze=True)

    return model


def load_trained_controlnet(rechoir_dir, device="cuda"):
    if (len(rechoir_dir.split("/")) > 2) and (rechoir_dir.split("/")[-1].isdigit()):
        rechoir_epoch = rechoir_dir.split("/")[-1]
        rechoir_model = rechoir_dir[: rechoir_dir.rfind(rechoir_epoch) - 1]
        rechoir_epoch = f"model_{int(rechoir_epoch)}.pt"
    else:
        rechoir_epoch = "last_model.pt"
        rechoir_model = rechoir_dir
    config = load_model_cfg(rechoir_model)

    model = ChoirNet(config["model"], config["representation"]).to(device)
    model.load_params(rechoir_model, rechoir_epoch, initialize=False, freeze=True)

    return model, config
