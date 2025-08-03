import networkx as nx
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch_geometric.nn import SAGEConv, to_hetero, GATConv
import torch_geometric.nn as gnn
from thop import profile
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
# from torch_sparse import SparseTensor


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob

    shape = (x.shape[0],) + (1,) * (
        x.ndim - 1
    )
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """

    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class _LayerNorm(nn.Module):
    """Layer Normalization base class."""

    def __init__(self, channel_size):
        super(_LayerNorm, self).__init__()
        self.channel_size = channel_size
        self.gamma = nn.Parameter(torch.ones(channel_size), requires_grad=True)
        self.beta = nn.Parameter(torch.zeros(channel_size), requires_grad=True)

    def apply_gain_and_bias(self, normed_x):
        """ Assumes input of size `[batch, chanel, *]`. """
        return (self.gamma * normed_x.transpose(1, -1) + self.beta).transpose(1, -1)


class GlobLN(_LayerNorm):
    """Global Layer Normalization (globLN)."""

    def forward(self, x):
        """ Applies forward pass.

        Works for any input size > 2D.

        Args:
            x (:class:`torch.Tensor`): Shape `[batch, chan, *]`

        Returns:
            :class:`torch.Tensor`: gLN_x `[batch, chan, *]`
        """
        dims = list(range(1, len(x.shape)))
        mean = x.mean(dim=dims, keepdim=True)
        var = torch.pow(x - mean, 2).mean(dim=dims, keepdim=True)
        return self.apply_gain_and_bias((x - mean) / (var + 1e-8).sqrt())


class ConvNormAct(nn.Module):
    """
    This class defines the convolution layer with normalization and a PReLU
    activation
    """

    def __init__(self, nIn, nOut, kSize, stride=1, groups=1):
        """
        :param nIn: number of input channels
        :param nOut: number of output channels
        :param kSize: kernel size
        :param stride: stride rate for down-sampling. Default is 1
        """
        super().__init__()
        padding = int((kSize - 1) / 2)
        self.conv = nn.Conv1d(
            nIn, nOut, kSize, stride=stride, padding=padding, bias=True, groups=groups
        )
        self.norm = GlobLN(nOut)
        self.act = nn.PReLU()

    def forward(self, input):
        output = self.conv(input)
        output = self.norm(output)
        return self.act(output)


class ConvNorm(nn.Module):
    """
    This class defines the convolution layer with normalization and PReLU activation
    """

    def __init__(self, nIn, nOut, kSize, stride=1, groups=1, bias=True):
        """
        :param nIn: number of input channels
        :param nOut: number of output channels
        :param kSize: kernel size
        :param stride: stride rate for down-sampling. Default is 1
        """
        super().__init__()
        padding = int((kSize - 1) / 2)
        self.conv = nn.Conv1d(
            nIn, nOut, kSize, stride=stride, padding=padding, bias=bias, groups=groups
        )
        self.norm = GlobLN(nOut)

    def forward(self, input):
        output = self.conv(input)
        return self.norm(output)


class NormAct(nn.Module):
    """
    This class defines a normalization and PReLU activation
    """

    def __init__(self, nOut):
        """
        :param nOut: number of output channels
        """
        super().__init__()
        # self.norm = nn.GroupNorm(1, nOut, eps=1e-08)
        self.norm = GlobLN(nOut)
        self.act = nn.PReLU()

    def forward(self, input):
        output = self.norm(input)
        return self.act(output)


class DilatedConv(nn.Module):
    """
    This class defines the dilated convolution.
    """

    def __init__(self, nIn, nOut, kSize, stride=1, d=1, groups=1):
        """
        :param nIn: number of input channels
        :param nOut: number of output channels
        :param kSize: kernel size
        :param stride: optional stride rate for down-sampling
        :param d: optional dilation rate
        """
        super().__init__()
        self.conv = nn.Conv1d(
            nIn,
            nOut,
            kSize,
            stride=stride,
            dilation=d,
            padding=((kSize - 1) // 2) * d,
            groups=groups,
        )

    def forward(self, input):
        return self.conv(input)


class DilatedConvNorm(nn.Module):
    """
    This class defines the dilated convolution with normalized output.
    """

    def __init__(self, nIn, nOut, kSize, stride=1, d=1, groups=1):
        """
        :param nIn: number of input channels
        :param nOut: number of output channels
        :param kSize: kernel size
        :param stride: optional stride rate for down-sampling
        :param d: optional dilation rate
        """
        super().__init__()
        self.conv = nn.Conv1d(
            nIn,
            nOut,
            kSize,
            stride=stride,
            dilation=d,
            padding=((kSize - 1) // 2) * d,
            groups=groups,
        )
        # 添加参数初始化
        nn.init.xavier_uniform_(self.conv.weight)
        if self.conv.bias is not None:
            nn.init.constant_(self.conv.bias, 0)
        self.norm = GlobLN(nOut)

    def forward(self, input):
        output = self.conv(input)
        return self.norm(output)


def construct_temporal_graph(tensor):
    N, T, M = tensor.shape
    device = tensor.device

    x = tensor.reshape(N * T, M)

    all_nodes = tensor.permute(1, 0, 2)  # [T, N, M]

    norm_nodes = F.normalize(all_nodes, p=2, dim=-1)
    sim_matrix = torch.bmm(norm_nodes, norm_nodes.transpose(1, 2))  # [T, N, N]

    k = 32
    topk_values, topk_indices = torch.topk(sim_matrix.flatten(-2, -1), k=k, dim=-1, largest=False)

    time_offsets = torch.arange(T, device=device)[:, None, None] * N
    src = (topk_indices // N)[..., None] + time_offsets
    dst = (topk_indices % N)[..., None] + time_offsets
    intra_edges = torch.stack([src.flatten(), dst.flatten()], dim=0)
    intra_edges = torch.cat([intra_edges, intra_edges.flip(0)], dim=1)  # 添加反向边

    norm_tensor = F.normalize(tensor, p=2, dim=-1)  # [N, T, M]
    current = norm_tensor[:, :-1].permute(1, 0, 2)  # [T-1, N, M]
    next_ = norm_tensor[:, 1:].permute(1, 0, 2)  # [T-1, N, M]

    sim_matrix = torch.bmm(current, next_.transpose(1, 2))  # [T-1, N, N]

    k = 64
    flat_sim = sim_matrix.view(-1, N * N)
    values, indices = torch.topk(flat_sim, k=k, dim=-1)

    time_base = torch.arange(T - 1, device=device)[:, None] * N
    src_nodes = (indices // N) + time_base
    dst_nodes = (indices % N) + time_base + N

    inter_edges = torch.stack([
        src_nodes.view(-1),
        dst_nodes.view(-1)
    ], dim=0)
    inter_edges = torch.cat([inter_edges, inter_edges.flip(0)], dim=1)  # 添加反向边

    return Data(
        x=x,
        edge_index_intra=intra_edges,
        edge_index_inter=inter_edges
    )


class LA(nn.Module):
    def __init__(self, inp: int, oup: int, kernel: int = 1) -> None:
        super().__init__()
        groups = 1
        if inp == oup:
            groups = inp
        self.local_embedding = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.global_embedding = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.global_act = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.act = nn.Sigmoid()


    def forward(self, x_l, x_g):
        """
        x_g: global features
        x_l: local features
        """
        B, N, T = x_l.shape
        local_feat = self.local_embedding(x_l)

        global_act = self.global_act(x_g)
        sig_act = F.interpolate(self.act(global_act), size=T, mode="nearest")

        global_feat = self.global_embedding(x_g)
        global_feat = F.interpolate(global_feat, size=T, mode="nearest")

        out = local_feat * sig_act + global_feat

        return out



class GATEncoder(nn.Module):
    def __init__(self, hidden_features, num_layers=2, dropout=0.2):
        super().__init__()

        self.first_linear = nn.Sequential(
            nn.Linear(hidden_features, hidden_features * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_features * 2, hidden_features),
            nn.ReLU(),
            nn.LayerNorm(hidden_features)
        )

        def _create_gat_layer():
            return GATConv(
                hidden_features,
                hidden_features // 4,
                heads=4,
                dropout=dropout,
                add_self_loops=False
            )

        self.conv_intra_layers = nn.ModuleList([_create_gat_layer() for _ in range(num_layers)])
        self.conv_inter_layers = nn.ModuleList([_create_gat_layer() for _ in range(num_layers)])

        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_features)
            for _ in range(num_layers)
        ])


    def forward(self, data):


        h = self.first_linear(data.x)
        initial_res = h

        for i, (conv_intra, conv_inter, norm) in enumerate(zip(self.conv_intra_layers, self.conv_inter_layers, self.norms)):
            identity = initial_res if i > 0 else h
            h_combined  = conv_intra(h, data.edge_index_intra)
            h_combined  = conv_inter(h_combined, data.edge_index_inter)
            h = h_combined  + identity
        return h



class Mlp(nn.Module):
    def __init__(self, in_features, hidden_size, drop=0.2):
        super().__init__()
        self.fc1 = ConvNorm(in_features, hidden_size, 1, bias=False)
        self.dwconv = nn.Conv1d(
            hidden_size, hidden_size, 5, 1, 2, bias=True, groups=hidden_size
        )
        self.act = nn.ReLU()
        self.fc2 = ConvNorm(hidden_size, in_features, 1, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
#

class SpatioTemporalExpander(nn.Module):
    def __init__(self, expand_dim):
        super().__init__()
        self.expand_dim = expand_dim
        self.decompose = nn.Sequential(
            nn.Conv3d(1, expand_dim, (1, 3, 3), padding=(0, 1, 1)),
            nn.GELU(),
            GlobLN(expand_dim)
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=expand_dim,
            num_heads=4,
            dropout=0.1,
        )
        self.mlp = Mlp(expand_dim, expand_dim* 2, drop=0.2)

        self.query_proj = nn.Linear(expand_dim, expand_dim, bias=False)
        self.kv_proj = nn.Sequential(
            nn.Linear(expand_dim, expand_dim // 2, bias=False),
            nn.GELU(),
            nn.Linear(expand_dim // 2, expand_dim * 2, bias=False)
        )

    def forward(self, x):
        """
        [B, C, T]
        [B, C, T, D]
        """

        B, C, T = x.shape
        x = x.unsqueeze(-1).contiguous()   #  [B, C, T, 1]

        x=x.unsqueeze(2).contiguous() #[B,C,1,T,1]
        x=x.permute(0,4,2,3,1).contiguous() #[B,1,1,T,C]

        x = self.decompose(x)  # [B, D, 1, T, C]
        x=x.squeeze(2).contiguous() # [B, D, T, C]
        x=x.permute(0,3,2,1).contiguous()  # [B, C, T, D]
        # x=x.squeeze(0)


        attn_input = x.view(B*T, C, self.expand_dim).contiguous()   #  [B*T, C, D]

        query = self.query_proj(attn_input)
        key, value = self.kv_proj(attn_input).chunk(2, dim=-1)
        expanded, _ = self.cross_attn(
            query=query,
            key=key,
            value=value
        )
        expanded=self.mlp(expanded.transpose(1, 2)).transpose(1, 2).contiguous()
        expanded = expanded.view(B, C, T, self.expand_dim).contiguous()
        x=expanded+x

        x = x.squeeze(0).contiguous()
        data1 = construct_temporal_graph(x)
        return data1


class SpatioTemporalCompressor(nn.Module):
    def __init__(self, in_channels, compressed_dim):
        super().__init__()
        self.hiddendim = in_channels
        self.graphdim=compressed_dim
        # self.compressed_dim = compressed_dim

        self.aggregate = nn.Sequential(
            GlobLN(compressed_dim),
            nn.GELU(),
            nn.Conv3d(compressed_dim, 1, (1, 3, 3), padding=(0, 1, 1)),

        )


    def forward(self, x):
        """
        输入形状: [B, C, T, D]
        输出形状: [B, C, T]
        """
        x = x.view(self.hiddendim, -1, self.graphdim).contiguous()
        x=x.unsqueeze(0).contiguous()
        # B, C, T, D = x.shape

        # attn_input = x.view(B * T, C, self.graphdim).contiguous()
        # # query = self.value_proj1(attn_input)
        # # key = self.value_proj2(attn_input)
        # # value = self.value_proj3(attn_input)
        # query = self.query_proj(attn_input)
        # key, value = self.kv_proj(attn_input).chunk(2, dim=-1)
        # expanded, _ = self.cross_attn(
        #     query=query,
        #     key=key,
        #     value=value
        # )
        # expanded = self.mlp(expanded.transpose(1, 2)).transpose(1, 2).contiguous()
        # expanded = expanded.view(B, C, T,self.graphdim).contiguous()
        # x=x+expanded


        # [B, C, T, D] -> [B, C, 1, T, D]
        x = x.unsqueeze(2)
        x=x.permute(0,4,2,3,1)#[B,D,1,T,C]
        x = self.aggregate(x)  # [B, 1, 1, T, C]
        x=x.squeeze(2)
        x=x.permute(0,3,2,1)
        x=x.squeeze(-1)


        return x

class UConvBlock(nn.Module):
    """
    This class defines the block which performs successive downsampling and
    upsampling in order to be able to analyze the input features in multiple
    resolutions.
    """

    def __init__(self, out_channels=128, in_channels=256, upsampling_depth=4,graphdim=32):
        super().__init__()
        self.proj_1x1 = ConvNormAct(out_channels, in_channels, 1, stride=1, groups=1)
        self.depth = upsampling_depth
        self.spp_dw = nn.ModuleList()
        self.spp_dw.append(
            DilatedConvNorm(
                in_channels, in_channels, kSize=5, stride=1, groups=in_channels, d=1
            )
        )

        for i in range(1, upsampling_depth):
            if i == 0:
                stride = 1
            else:
                stride = 2
            self.spp_dw.append(
                DilatedConvNorm(
                    in_channels,
                    in_channels,
                    kSize=2 * stride + 1,
                    stride=stride,
                    groups=in_channels,
                    d=1,
                )
            )

        self.res_conv = nn.Conv1d(in_channels, out_channels, 1)
        self.in_channels = in_channels

        self.last_layer = nn.ModuleList([])
        for i in range(self.depth - 1):
            self.last_layer.append(LA(in_channels, in_channels, 5))
        self.Gbnmf=GNNbasenmf(
            in_channels=in_channels,
            graphchannels=graphdim,
        )

    def forward(self, x):
        """
        :param x: input feature map
        :return: transformed feature map
        """
        residual = x.clone()
        # Reduce --> project high-dimensional feature maps to low-dimensional space
        output1 = self.proj_1x1(x)
        output = [self.spp_dw[0](output1)]

        # Do the downsampling process from the previous level
        for k in range(1, self.depth):
            out_k = self.spp_dw[k](output[-1])
            output.append(out_k)

        # global features
        global_f = torch.zeros(
            output[-1].shape, requires_grad=True, device=output1.device
        )

        for i, fea in enumerate(output):

            global_f = global_f + F.adaptive_avg_pool1d(
                fea, output_size=output[-1].shape[-1]
            )

        global_f= self.Gbnmf(global_f)

        x_fused = []
        # Gather them now in reverse order
        for idx in range(self.depth):
            local = output[idx]
            x_fused.append(local)

        expanded = None
        for i in range(self.depth - 2, -1, -1):
            if i == self.depth - 2:

                expanded = self.last_layer[i](x_fused[i],global_f)

            else:

                expanded = self.last_layer[i](x_fused[i], expanded)


        return  self.res_conv(expanded)+ residual


class Recurrent(nn.Module):
    def __init__(self, out_channels=128, in_channels=512, upsampling_depth=4, _iter=4,graphdim=32):
        super().__init__()
        self.unet = UConvBlock(out_channels, in_channels, upsampling_depth,graphdim)
        self.iter = _iter
        self.concat_block = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, 1, 1, groups=out_channels), nn.PReLU()
        )

    def forward(self, x):
        mixture = x.clone()
        for i in range(self.iter):
            if i == 0:
                x = self.unet(x)
            else:
                x = self.unet(self.concat_block(mixture + x))
        return x

class GNNbasenmf(nn.Module):
    def __init__(self, in_channels, graphchannels):
        super().__init__()
        self.SpatioTemporalExpander = SpatioTemporalExpander(graphchannels)
        self.gbnmf =nn.Sequential(
            GATEncoder(
            hidden_features=graphchannels,
            num_layers=1,
            dropout=0.5),
        )
        self.SpatioTemporalCompressor=SpatioTemporalCompressor(in_channels, graphchannels)


    def forward(self, input):
        data = self.SpatioTemporalExpander(input)
        data = self.gbnmf(data)
        data  = self.SpatioTemporalCompressor(data)
        return data+input


class Gnnnmfatt(nn.Module):
    def __init__(
        self,
        out_channels=64,
        in_channels=256,
        upsampling_depth=5,
        enc_kernel_size=4,
        num_sources=2,
        sample_rate=8000,
        graphdim=24,
        numblocks=9,
    ):
        super(Gnnnmfatt, self).__init__()

        # Number of sources to produce
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.upsampling_depth = upsampling_depth
        self.enc_kernel_size = enc_kernel_size * sample_rate // 1000
        self.enc_num_basis = self.enc_kernel_size // 2 + 1
        self.num_sources = num_sources
        self.sample_rate = sample_rate
        self.graphdim=graphdim
        self.numblocks=numblocks

        # Appropriate padding is needed for arbitrary lengths
        self.lcm = abs(
            self.enc_kernel_size // 4 * 4 ** self.upsampling_depth
        ) // math.gcd(self.enc_kernel_size // 4, 4 ** self.upsampling_depth)

        # Front end
        self.encoder = nn.Conv1d(
            in_channels=1,
            out_channels=self.enc_num_basis,
            kernel_size=self.enc_kernel_size,
            stride=self.enc_kernel_size // 4,
            padding=self.enc_kernel_size // 2,
            bias=False,
        )
        torch.nn.init.xavier_uniform_(self.encoder.weight)

        # Norm before the rest, and apply one more dense layer
        self.ln = GlobLN(self.enc_num_basis)
        self.bottleneck = nn.Conv1d(
            in_channels=self.enc_num_basis, out_channels=out_channels, kernel_size=1
        )

        # Separation module
        self.sm = Recurrent(out_channels, in_channels, upsampling_depth,  self.numblocks,self.graphdim)

        mask_conv = nn.Conv1d(out_channels,  self.enc_num_basis* num_sources, 1)
        self.mask_net = nn.Sequential(nn.PReLU(), mask_conv)

        # Back end
        self.decoder = nn.ConvTranspose1d(
            in_channels=self.enc_num_basis* num_sources,
            out_channels=num_sources,
            kernel_size=self.enc_kernel_size,
            stride=self.enc_kernel_size // 4,
            padding=self.enc_kernel_size // 2,
            groups=1,
            bias=False,
        )
        torch.nn.init.xavier_uniform_(self.decoder.weight)
        self.mask_nl_class = nn.ReLU()

    def pad_input(self, input, window, stride):
        """
        Zero-padding input according to window/stride size.
        """
        batch_size, nsample = input.shape

        # pad the signals at the end for matching the window/stride size
        rest = window - (stride + nsample % window) % window
        if rest > 0:
            pad = torch.zeros(batch_size, rest).type(input.type())
            input = torch.cat([input, pad], 1)
        pad_aux = torch.zeros(batch_size, window - stride).type(input.type())
        input = torch.cat([pad_aux, input, pad_aux], 1)

        return input, rest

    # Forward pass
    def forward(self, input_wav):
        # input shape: (B, T)
        was_one_d = False
        if input_wav.ndim == 1:
            was_one_d = True
            input_wav = input_wav.unsqueeze(0)
        if input_wav.ndim == 2:
            input_wav = input_wav
        if input_wav.ndim == 3:
            input_wav = input_wav.squeeze(1)

        x, rest = self.pad_input(
            input_wav, self.enc_kernel_size, self.enc_kernel_size // 4
        )
        # Front end
        x = self.encoder(x.unsqueeze(1))

        # Split paths
        s = x.clone()

        # Separation module
        x = self.ln(x)
        x = self.bottleneck(x)

        x = self.sm(x)

        x = self.mask_net(x)
        x = x.view(x.shape[0], self.num_sources, self.enc_num_basis, -1)
        x = self.mask_nl_class(x)
        x = x * s.unsqueeze(1)

        # Back end
        estimated_waveforms = self.decoder(x.view(x.shape[0], -1, x.shape[-1]))
        estimated_waveforms = estimated_waveforms[
            :,
            :,
            self.enc_kernel_size
            - self.enc_kernel_size
            // 4 : -(rest + self.enc_kernel_size - self.enc_kernel_size // 4),
        ].contiguous()
        if was_one_d:
            return estimated_waveforms.squeeze(0)

        return estimated_waveforms

    def get_model_args(self):
        model_args = {"n_src": 2}
        return model_args

    @classmethod
    def load_model(cls, path):
        package = torch.load(path, map_location=lambda storage, loc: storage)
        model = cls.load_model_from_package(package)
        return model


    @classmethod
    def load_model_from_package(cls, package):
        model = cls(
            # out_channels=package['out_channels'],in_channels=package['in_channels'],
            #         upsampling_depth=package['upsampling_depth'], enc_kernel_size=package['enc_kernel_size'],
            #         num_sources=package['num_sources'], sample_rate=package['sample_rate'],
            #         graphdim=package['graphdim'],numblocks=package['numblocks']
        out_channels = 64,
        in_channels = 256,
        upsampling_depth = 5,
        enc_kernel_size = 4,
        num_sources = 2,
        sample_rate = 8000,
        graphdim = 24,
        numblocks = 9,
                    )
        model.load_state_dict(package['state_dict'])
        return model

    @staticmethod
    def serialize(model, optimizer, epoch, tr_loss=None, cv_loss=None):
        package = {
            # hyper-parameter
            'out_channels': model.out_channels,'in_channels': model.in_channels,
            'upsampling_depth': model.upsampling_depth, 'enc_kernel_size': model.enc_kernel_size,
            'num_sources': model.num_sources, 'sample_rate': model.sample_rate,
            'graphdim': model.graphdim,'numblocks': model.numblocks,


            # state
            'state_dict': model.state_dict(),
            'optim_dict': optimizer.state_dict(),
            'epoch': epoch
        }

        if tr_loss is not None:
            package['tr_loss'] = tr_loss
            package['cv_loss'] = cv_loss
        return package

#




if __name__ == "__main__":

    data = torch.randn(1,16000)
    model = Gnnnmfatt()
    data = data
    model = model

    macs, params = profile(model, inputs=(data,))
    gmacs = macs / (10 ** 9)
    print("GMACs:", gmacs)

    print(f"Parameters: {params / 1e6:.2f}M")


