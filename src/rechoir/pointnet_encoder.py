import torch
from torch import nn
from torch_geometric.nn import PointTransformerConv, global_mean_pool
from torch_cluster import knn_graph
from pointnet2_ops.pointnet2_modules import PointnetSAModuleMSG
  
    
class PointNet2EncoderLite(nn.Module):
    def __init__(self, c_in=3, c_out=128, num_keypoints=128):
        super(PointNet2EncoderLite, self).__init__()
        self.SA_modules = nn.ModuleList()
        
        self.SA_modules.append(
            PointnetSAModuleMSG(
                npoint=256,
                radii=[0.08, 0.16],
                nsamples=[8, 16],
                mlps=[[c_in, 16, 32], [c_in, 16, 32]],
                use_xyz=True,
            )
        )
        c_mid = 32 + 32
        
        self.SA_modules.append(
            PointnetSAModuleMSG(
                npoint=num_keypoints,
                radii=[0.16, 0.24],
                nsamples=[8, 16],
                mlps=[[c_mid, 64, 96], [c_mid, 64, 96]],
                use_xyz=True,
            )
        )
        c_last = 96 + 96
        
        self.num_keypoints = num_keypoints
        self.c_out = c_out
        self.proj = nn.Linear(c_last, c_out - 3)
    
    def _break_up_pc(self, pc):
        xyz = pc[..., :3].contiguous()
        features = pc[..., 3:]
        features = features.transpose(1, 2).contiguous() if features.numel() > 0 else None
        return xyz, features
    
    def forward(self, pointcloud):
        """
        Forward pass of the network
        Parameters
        ----------
        pointcloud: Variable(torch.cuda.FloatTensor)
            (B, N, 3 + input_channels) tensor
            Point cloud to run predicts on
            Each point in the point-cloud MUST
            be formated as (x, y, z, features...)
        """
        # B, P, C = pointcloud.shape
        # pointcloud = pointcloud.reshape(B*I, P, C)
        xyz, features = self._break_up_pc(pointcloud)

        for sa in self.SA_modules:
            xyz, features = sa(xyz, features)
        return torch.cat([xyz, self.proj(features.transpose(1, 2))], dim=-1)
    

class PointTransformerBlock(nn.Module):
    def __init__(self, in_channels, out_channels, k: int):
        super().__init__()
        self.k = k
        self.lin_in = nn.Linear(in_channels, out_channels)
        self.ptc = PointTransformerConv(
            in_channels=out_channels,
            out_channels=out_channels,
            pos_nn=nn.Sequential(
                nn.Linear(3, out_channels),
                nn.ReLU(),
                nn.Linear(out_channels, out_channels)
            ),
            attn_nn=nn.Sequential(
                nn.Linear(out_channels, out_channels),
                nn.ReLU(),
                nn.Linear(out_channels, out_channels)
            )
        )
        self.lin_out = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels)
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU()
        
    def forward(self, x, pos, batch):
        edge_index = knn_graph(pos, k=self.k, batch=batch, loop=False)  # [2, E]
        x = self.lin_in(x)
        x = self.ptc(x, pos, edge_index)
        x = self.lin_out(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class PointTransformerEncoder(torch.nn.Module):
    def __init__(self, feature_dim=256, k=16, hidden_dims=(64, 128, 256)):
        super().__init__()
        self.k = k
        self.input_mlp = torch.nn.Sequential(
            torch.nn.Linear(3, hidden_dims[0]),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dims[0], hidden_dims[0])
        )
        blocks = []
        ch = hidden_dims[0]
        for hd in hidden_dims:
            blocks.append(PointTransformerBlock(ch, hd, k))
            ch = hd
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Sequential(
            nn.Linear(ch, feature_dim),
        )

    def forward(self, pos):
        """
        pos: [N, 3]
        return: [feature_dim]
        """
        B, N, _ = pos.shape
        pos = pos.reshape(B * N, 3)  # [B*N, 3]
        batch = torch.arange(B, device=pos.device).repeat_interleave(N)  # [B*N]
        
        x = self.input_mlp(pos)
        for block in self.blocks:
            x = block(x, pos, batch=batch)
        x = global_mean_pool(x, batch=batch)  # global pooling
        x = self.head(x)
        
        return x