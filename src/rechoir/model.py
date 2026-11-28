import torch
import torch.nn as nn

from rechoir.pointnet_encoder import PointNet2EncoderLite
from torch_geometric.nn import global_mean_pool, global_max_pool



def init_zero(m):
    if isinstance(m, nn.Linear):
        nn.init.zeros_(m.weight)
        nn.init.zeros_(m.bias)
    else:
        raise ValueError("Unexpected module type {}".format(type(m)))
    
class ZeroMLP(nn.Module):
    def __init__(self, z_dim):
        super().__init__()
        
        self.mlp = nn.Linear(z_dim, z_dim)
        init_zero(self.mlp)
    
    def forward(self, x):
        return self.mlp(x)
    
class MLP(nn.Module):
    def __init__(self, in_dim, h_dim, out_dim, nlayers=2, dropout=0.0):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(nlayers - 1):
            layers += [
                nn.Linear(d, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            d = h_dim
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.net(x)
     
    
class ObjCondEncoder(torch.nn.Module):
    def __init__(self, out_dim, part_num, h_dim=128):
        super().__init__()
        self.part_num = part_num
                
        self.mesh_encoder = PointNet2EncoderLite(c_in=0, c_out=h_dim, num_keypoints=32)
        self.om_encoder   = MLP(9, h_dim, h_dim, nlayers=3)
        self.cp_encoder   = MLP(4, h_dim, h_dim, nlayers=3)
        self.cp_id_embed = nn.Embedding(8, h_dim)
        self.type_embed  = nn.Embedding(3, h_dim)
        
        # Embedding mixing with self-attention
        self.self_attn = nn.MultiheadAttention(
            embed_dim=h_dim, num_heads=4, batch_first=True
        )
        self.self_attn_norm = nn.LayerNorm(h_dim)
        self.self_ffn_norm  = nn.LayerNorm(h_dim)
        self.self_ffn = nn.Sequential(
            nn.Linear(h_dim, 4 * h_dim),
            nn.GELU(),
            nn.Linear(4 * h_dim, h_dim)
        )

        # learned part queries
        self.query_from_h = nn.Linear(out_dim, h_dim)
        self.part_queries = nn.Parameter(torch.randn(1, self.part_num, h_dim) * 0.02)
        
        self.part_attn = nn.MultiheadAttention(
            embed_dim=h_dim, num_heads=4, batch_first=True
        )
        self.part_attn_norm = nn.LayerNorm(h_dim)
        self.part_ffn_norm  = nn.LayerNorm(h_dim)
        self.part_ffn = nn.Sequential(
            nn.Linear(h_dim, 4 * h_dim),
            nn.GELU(),
            nn.Linear(4 * h_dim, h_dim)
        )
        
        # output projection
        self.out_proj = nn.Sequential(
            nn.LayerNorm(h_dim),
            nn.Linear(h_dim, out_dim)
        )        
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)
        
    def forward(self, om, obj_pcd, cp_hp, cp_m, z_h=None):
        B, IJ = cp_hp.shape[:2]
        
        # object motion token
        om_emb  = self.om_encoder(om).unsqueeze(1) # [B, 1, h_dim]
        om_type = torch.zeros(B, 1, dtype=torch.long, device=om.device)  # [B, 1]
        om_emb  = om_emb + self.type_embed(om_type)  # [B, 1, h_dim]
        
        # object mesh token
        obj_emb = self.mesh_encoder(obj_pcd)       # [B, n_points, h_dim]
        obj_type = torch.ones(B, obj_emb.shape[1], dtype=torch.long, device=om.device)  # [B, n_points]
        obj_emb  = obj_emb + self.type_embed(obj_type)  # [B, n_points, h_dim]
        
        # contact point tokens        
        cp = torch.cat([cp_hp, cp_m], dim=-1)      # [B, ij, 4]
        cp_emb = self.cp_encoder(cp)              # [B, ij, h_dim]
        joint_ids = torch.arange(IJ, device=cp_hp.device)[None].expand(B, -1)  # [B, IJ]
        cp_emb = cp_emb + self.cp_id_embed(joint_ids)
        
        cp_type = torch.full((B, IJ), 2, dtype=torch.long, device=om.device)  # [B, ij]
        cp_emb = cp_emb + self.type_embed(cp_type)  # [B, ij, h_dim]
        
        # self-attention among all tokens
        obj_emb = torch.cat([om_emb, obj_emb, cp_emb], dim=1)  # [B, 1+n_points+ij, h_dim]
        
        self_attn_out, _ = self.self_attn(obj_emb, obj_emb, obj_emb)  # [B, 1+n_points+ij, h_dim]
        obj_tokens = self.self_attn_norm(obj_emb + self_attn_out)
        obj_tokens = self.self_ffn_norm(obj_tokens + self.self_ffn(obj_tokens))
        
        # cross-attention from part queries to object tokens
        part_q = self.part_queries.expand(B, -1, -1)
        if z_h is not None:
            part_q = part_q + self.query_from_h(z_h.detach())
            
        cross_attn_out, _ = self.part_attn(part_q, obj_tokens, obj_tokens)  # [B, part_num, h_dim]
        part_feats = self.part_attn_norm(part_q + cross_attn_out)
        part_feats = self.part_ffn_norm(part_feats + self.part_ffn(part_feats))
        
        part_z_o = self.out_proj(part_feats)  # [B, part_num, out_dim]
        
        return part_z_o

    
class ObjMotionDecoder(torch.nn.Module):
    def __init__(self, z_dim, h_dim=128, out_dim=3, pool="mean"):
        super().__init__()
        self.node_mlp = MLP(z_dim, h_dim, h_dim, nlayers=3)
        self.out_mlp  = MLP(h_dim, h_dim, out_dim, nlayers=2)
        self.pool = pool
        
    def forward(self, node_feat, batch):
        h    = self.node_mlp(node_feat)    # [B*J, h_dim]
        if self.pool == "max":
            g = global_max_pool(h, batch)   # [B, h_dim]
        elif self.pool == "mean":
            g = global_mean_pool(h, batch)  # [B, h_dim]
        hatO = self.out_mlp(g)             # [B, out_dim]
        
        return hatO
        