import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

import math
import numpy as np
import cv2
import imageio
import json

import copy
import dataclasses

import kaolin

from glob import glob
from tqdm import tqdm
from contextlib import nullcontext

from typing import Optional, Dict
from jaxtyping import Bool, Complex, Float, Inexact, Int, Integer, Num, Shaped, UInt
from torch import Tensor

from collections import defaultdict

from diffusers.models.embeddings import get_2d_sincos_pos_embed
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.attention_processor import JointAttnProcessor2_0
from diffusers.utils import is_torch_version

try:
    from diff_gaussian_rasterization_wda import GaussianRasterizationSettings, GaussianRasterizer
except:
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

inverse_sigmoid = lambda x: np.log(x / (1 - x))

ROOT     = os.path.realpath(os.path.join(__file__, "..", ".."))
LAM_ROOT = os.path.join(ROOT, "3rdparty", "LAM")
# lam_ckpt = os.path.join(LAM_ROOT, "model_zoo/lam_models/releases/lam/lam-20k/step_045500/model.safetensors")

sys.path.insert(0, ROOT)
from models.dinov2.dinov2.hub.backbones import dinov2_vitb14_reg
from models.FLAME_lam import FlameHeadSubdivided
from models.dino_encoder import DinoEncoder

from models.image_based_lighting import IBL, erp1_uv2dir, env_to_irradiance, hdr2ldr, linear2srgb, log_srgb
from models.gaussian_ray_tracing import GRT

# from utils.graphics.gaussian_raytrace import GaussianRayTracer

from utils.graphics.ray_utils import get_primary_ray

from utils.graphics           import vertex_normal
from utils.diff_gaussian_rasterization import make_diff_gaussian_rasterization
sys.path.pop(0)


DIFF_GAUSSIAN_RASTERIZATION_C2M = {
    3: make_diff_gaussian_rasterization(channels= 3)
}

def batch_rodrigues(rot_vecs, epsilon=1e-8, dtype=torch.float32):
    ''' Calculates the rotation matrices for a batch of rotation vectors
        Parameters
        ----------
        rot_vecs: torch.tensor Nx3
            array of N axis-angle vectors
        Returns
        -------
        R: torch.tensor Nx3x3
            The rotation matrices for the given axis-angle parameters
    '''

    batch_size = rot_vecs.shape[0]
    device = rot_vecs.device

    angle = torch.norm(rot_vecs + 1e-8, dim=1, keepdim=True)
    rot_dir = rot_vecs / angle

    cos = torch.unsqueeze(torch.cos(angle), dim=1)
    sin = torch.unsqueeze(torch.sin(angle), dim=1)

    # Bx1 arrays
    rx, ry, rz = torch.split(rot_dir, 1, dim=1)
    K = torch.zeros((batch_size, 3, 3), dtype=dtype, device=device)

    zeros = torch.zeros((batch_size, 1), dtype=dtype, device=device)
    K = torch.cat([zeros, -rz, ry, rz, zeros, -rx, -ry, rx, zeros], dim=1) \
        .view((batch_size, 3, 3))

    ident = torch.eye(3, dtype=dtype, device=device).unsqueeze(dim=0)
    rot_mat = ident + sin * K + (1 - cos) * torch.bmm(K, K)
    return rot_mat

# diff_gaussian_rasterization_03 = make_diff_gaussian_rasterization(channels= 3)

# ===================== Encoder ========================
class DPTHead(nn.Module):
    def __init__(
        self, 
        in_channels, 
        inner_channels, 
        use_clstoken=False,
        out_channel=1024,
    ):
        super(DPTHead, self).__init__()
        
        self.use_clstoken = use_clstoken
        self.projects = nn.ModuleList([
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channel,
                kernel_size=1,
                stride=1,
                padding=0,
            ) for out_channel in inner_channels
        ])
        
        if use_clstoken:
            self.readout_projects = nn.ModuleList()
            for _ in range(len(self.projects)):
                self.readout_projects.append(
                    nn.Sequential(
                        nn.Linear(2 * in_channels, in_channels),
                        nn.GELU()))
        
        self.output_conv = nn.Conv2d(sum(inner_channels) , out_channel, kernel_size=1, stride=1, padding=0)
        
    
    def forward(self, out_features, patch_h, patch_w):
        out = []
        for i, x in enumerate(out_features):
            if self.use_clstoken:
                x, cls_token = x[0], x[1]
                readout = cls_token.unsqueeze(1).expand_as(x)
                x = self.readout_projects[i](torch.cat((x, readout), -1))
            else:
                x = x[0]
            
            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))
            
            x = self.projects[i](x)
            
            out.append(x)
        
        fusion_feats = torch.cat(out, dim=1)        

        fusion_feats = self.output_conv(fusion_feats)
        
        return fusion_feats

class Dinov2FusionWrapper(nn.Module):
    """
    Dinov2FusionWrapper using original implementation, hacked with modulation.
    """
    def __init__(self, model_name: str, modulation_dim: int = None, freeze: bool = True, encoder_feat_dim: int = 384):
        super().__init__()
        self.modulation_dim = modulation_dim
        # self.model = self._build_dinov2(model_name, modulation_dim=modulation_dim)

        sub_name = "dinov2_vitl14_reg"
        self.model = torch.hub.load('models/dinov2', sub_name, source='local', pretrained=False)

        # state_dict = torch.load(os.path.join(ROOT, "Data/Models/DINOv2", f"{sub_name}_pretrain.pth"))
        # state_dict = {k: v for k, v in state_dict.items() if 'mask_token' not in k}  # DDP concern
        # if modulation_dim is not None:
        #     state_dict = {
        #         k.replace('norm1', 'norm1.norm').replace('norm2', 'norm2.norm'): v
        #         for k, v in state_dict.items()
        #     }
        #     self.model.load_state_dict(state_dict, strict=False)
        
        self.intermediate_layer_idx_info = {
            'dinov2_vits14_reg': [2, 5, 8, 11],
            'dinov2_vitb14_reg': [2, 5, 8, 11], 
            'dinov2_vitl14_reg': [4, 11, 17, 23], 
            'dinov2_vitg14_reg': [9, 19, 29, 39]
        }
        
        self.intermediate_layer_idx = self.intermediate_layer_idx_info[model_name]
        self.fusion_head = DPTHead(in_channels=self.model.embed_dim, 
                                   inner_channels=[self.model.embed_dim] * 4, 
                                   out_channel=encoder_feat_dim)

        if freeze:
            if modulation_dim is not None:
                raise ValueError("Modulated Dinov2 requires training, freezing is not allowed.")
            self._freeze()


    def _freeze(self):
        # logger.warning(f"======== Freezing Dinov2FusionWrapper ========")
        self.model.eval()
        for name, param in self.model.named_parameters():
            param.requires_grad = False

    @staticmethod
    def _build_dinov2(model_name: str, modulation_dim: int = None, pretrained: bool = True):
        # from importlib import import_module
        # sys.path.insert(0, ROOT)
        # dinov2_hub = import_module("models.dinov2.hub.backbones", package=__package__)
        # model_fn = getattr(dinov2_hub, model_name)
        # sys.path.pop(0)

        model_fn = dinov2_vitb14_reg

        # logger.debug(f"Modulation dim for Dinov2 is {modulation_dim}.")
        model = model_fn(modulation_dim=modulation_dim, pretrained=pretrained)
        return model

    # @torch.compile
    def forward(self, image: torch.Tensor, mod: torch.Tensor = None):
        # image: [N, C, H, W]
        # mod: [N, D] or None
        # RGB image with [0,1] scale and properly sized
        
        patch_h, patch_w = image.shape[-2] // self.model.patch_size, image.shape[-1] // self.model.patch_size
        
        features = self.model.get_intermediate_layers(image, self.intermediate_layer_idx, return_class_token=True)
        
        out_local = self.fusion_head(features,  patch_h, patch_w)

        out_global = None
        if out_global is not None:
            ret = torch.cat([out_local.permute(0, 2, 3, 1).flatten(1, 2), out_global.unsqueeze(1)], dim=1)
        else:
            ret = out_local.permute(0, 2, 3, 1).flatten(1, 2)
        return ret

# ===================== Decoder ========================

# ===================== Transformer ========================
class SD3JointTransformerBlock(nn.Module):
    r"""
    A Transformer block following the MMDiT architecture, introduced in Stable Diffusion 3.

    Reference: https://arxiv.org/abs/2403.03206

    Parameters:
        dim (`int`): The number of channels in the input and output.
        num_attention_heads (`int`): The number of heads to use for multi-head attention.
        attention_head_dim (`int`): The number of channels in each head.
        context_pre_only (`bool`): Boolean to determine if we should add some blocks associated with the
            processing of `context` conditions.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        eps: float,
        # num_attention_heads: int,
        # attention_head_dim: int,
        context_pre_only: bool = False,
        qk_norm: Optional[str] = None,
        use_dual_attention: bool = False,
    ):
        super().__init__()
        num_attention_heads = num_heads
        attention_head_dim = dim // num_attention_heads
        assert attention_head_dim * num_attention_heads == dim
        
        self.use_dual_attention = use_dual_attention
        self.context_pre_only = context_pre_only
        # context_norm_type = "ada_norm_continous" if context_pre_only else "ada_norm_zero"

        # if use_dual_attention:
        #     self.norm1 = SD35AdaLayerNormZeroX(dim)
        # else:
        #     self.norm1 = AdaLayerNormZero(dim)

        self.norm1 = nn.LayerNorm(dim)
            
        # if context_norm_type == "ada_norm_continous":
        #     self.norm1_context = AdaLayerNormContinuous(
        #         dim, dim, elementwise_affine=False, eps=1e-6, bias=True, norm_type="layer_norm"
        #     )
        # elif context_norm_type == "ada_norm_zero":
        #     self.norm1_context = AdaLayerNormZero(dim)
        # else:
        #     raise ValueError(
        #         f"Unknown context_norm_type: {context_norm_type}, currently only support `ada_norm_continous`, `ada_norm_zero`"
        #     )
        #     self.norm1_context = AdaLayerNormZero(dim)

        self.norm1_context = nn.LayerNorm(dim)

        processor = JointAttnProcessor2_0()

        self.attn = Attention(
            query_dim=dim,
            cross_attention_dim=None,
            added_kv_proj_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            context_pre_only=context_pre_only,
            bias=True,
            processor=processor,
            qk_norm=qk_norm,
            eps=eps,
        )

        if use_dual_attention:
            self.attn2 = Attention(
                query_dim=dim,
                cross_attention_dim=None,
                dim_head=attention_head_dim,
                heads=num_attention_heads,
                out_dim=dim,
                bias=True,
                processor=processor,
                qk_norm=qk_norm,
                eps=eps,
            )
        else:
            self.attn2 = None

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.ff = FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate")

        if not context_pre_only:
            self.norm2_context = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
            self.ff_context = FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate")
        else:
            self.norm2_context = None
            self.ff_context = None

        # let chunk size default to None
        self._chunk_size = None
        self._chunk_dim = 0

    # Copied from diffusers.models.attention.BasicTransformerBlock.set_chunk_feed_forward
    def set_chunk_feed_forward(self, chunk_size: Optional[int], dim: int = 0):
        # Sets chunk feed-forward
        self._chunk_size = chunk_size
        self._chunk_dim = dim

    def forward(
        self, hidden_states: torch.FloatTensor, encoder_hidden_states: torch.FloatTensor, temb: torch.FloatTensor=None
    ):
        # if self.use_dual_attention:
        #     norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp, norm_hidden_states2, gate_msa2 = self.norm1(
        #         hidden_states, emb=temb
        #     )
        # else:
        #     norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(hidden_states, emb=temb)

        # if self.context_pre_only:
        #     norm_encoder_hidden_states = self.norm1_context(encoder_hidden_states, temb)
        # else:
        #     norm_encoder_hidden_states, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = self.norm1_context(
        #         encoder_hidden_states, emb=temb
        #     )
        norm_hidden_states = self.norm1(hidden_states)
        norm_encoder_hidden_states = self.norm1_context(encoder_hidden_states)
        
        # Attention.
        attn_output, context_attn_output = self.attn(
            hidden_states=norm_hidden_states, encoder_hidden_states=norm_encoder_hidden_states
        )

        # Process attention outputs for the `hidden_states`.
        # attn_output = gate_msa.unsqueeze(1) * attn_output
        hidden_states = hidden_states + attn_output

        if self.use_dual_attention:
            attn_output2 = self.attn2(hidden_states=norm_hidden_states)
            # attn_output2 = gate_msa2.unsqueeze(1) * attn_output2
            hidden_states = hidden_states + attn_output2

        norm_hidden_states = self.norm2(hidden_states)
        # norm_hidden_states = norm_hidden_states * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        if self._chunk_size is not None:
            # "feed_forward_chunk_size" can be used to save memory
            ff_output = _chunked_feed_forward(self.ff, norm_hidden_states, self._chunk_dim, self._chunk_size)
        else:
            ff_output = self.ff(norm_hidden_states)
        # ff_output = gate_mlp.unsqueeze(1) * ff_output

        hidden_states = hidden_states + ff_output

        # Process attention outputs for the `encoder_hidden_states`.
        if self.context_pre_only:
            encoder_hidden_states = None
        else:
            # context_attn_output = c_gate_msa.unsqueeze(1) * context_attn_output
            encoder_hidden_states = encoder_hidden_states + context_attn_output

            norm_encoder_hidden_states = self.norm2_context(encoder_hidden_states)
            # norm_encoder_hidden_states = norm_encoder_hidden_states * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
            if self._chunk_size is not None:
                # "feed_forward_chunk_size" can be used to save memory
                context_ff_output = _chunked_feed_forward(
                    self.ff_context, norm_encoder_hidden_states, self._chunk_dim, self._chunk_size
                )
            else:
                context_ff_output = self.ff_context(norm_encoder_hidden_states)
            # encoder_hidden_states = encoder_hidden_states + c_gate_mlp.unsqueeze(1) * context_ff_output
            encoder_hidden_states = encoder_hidden_states +  context_ff_output

        return hidden_states, encoder_hidden_states

@dataclasses.dataclass
class TransformerConfig:
    hidden_size:         int = 512
    num_attention_heads: int = 4
    num_key_value_heads: int = 4

    num_hidden_layers:   int = 12

    attention_dropout: float = 0.0
    attention_bias:     bool = False

    # float data type
    float_dtype:         str = "bfloat16"

    # Norm
    qk_norm:            bool = False
    norm_type:           str = "RMSNorm"
    norm_eps:          float = 1e-5

    # MLP
    intermediate_size:   int = 2048
    moe_type:            str = "none"

    # intermediate_index: list = []
    # intermediate_index: Tuple    = ()
    intermediate_index: Dict = dataclasses.field(default_factory=dict)

    gradient_checkpointing: bool = True

class LAMTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        self.gradient_checkpointing = config.gradient_checkpointing

        num_head  = config.num_attention_heads
        dim_embd  = config.hidden_size
        dim_head  = dim_embd // num_head
        attn_bias = config.attention_bias
        attn_drop = config.attention_dropout

        self.float_dtype = getattr(torch, config.float_dtype)

        # self.sa_blocks  = nn.ModuleList([
        #     # SABlock(dim_embd, num_head, dim_head, attention_bias=attn_bias, attention_dropout=attn_drop) for _ in range(config.num_hidden_layers)
        #     SABlock(config, i) for i in range(config.num_hidden_layers)
        # ]) # .to(self.float_dtype)

        input_dim  = config.input_size
        inner_dim  = config.hidden_size
        num_heads  = config.num_attention_heads
        num_layers = config.num_hidden_layers
        eps = 1e-6

        self.linear_cond_proj = nn.Linear(input_dim, inner_dim) # DINO dim, Decoder dim

        self.layers = nn.ModuleList([ SD3JointTransformerBlock(dim=inner_dim, qk_norm="rms_norm", eps=eps, num_heads=num_heads, context_pre_only=(i==num_layers-1)) for i in range(num_layers)])

        self.norm = nn.LayerNorm(inner_dim, eps=eps)

    def forward(self, x: torch.Tensor, cond: torch.Tensor = None, mod: torch.Tensor = None):
        # x: [N, L, D]
        # cond: [N, L_cond, D_cond] or None
        # mod: [N, D_mod] or None
        # self.assert_runtime_integrity(x, cond, mod)
        
        cond = self.linear_cond_proj(cond)
        for layer in self.layers:
            if self.training and self.gradient_checkpointing:
                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs)
                    return custom_forward
                ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                x, cond = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(layer),
                    x,
                    cond,
                    **ckpt_kwargs,
                )
            else:
                x, cond = layer(
                    hidden_states=x,
                    encoder_hidden_states=cond,
                    temb=None,
                    # image_rotary_emb=None,
                )
        x = self.norm(x)
        return x

    # def forward(self, hidden_states, attention_mask=None, token_split=None):
    #     '''
    #     hidden_states:         (batch_size, seq_length, dim)
    #     '''
        
    #     # 0. Input
    #     batch, seq_len, _ = hidden_states.shape

    #     if hasattr(self, 'float_dtype'):
    #         hidden_states = hidden_states.to(self.float_dtype)

    #     intermediate_outputs = {}

    #     # 1. Self-Attn Block
    #     if self.training and self.gradient_checkpointing:
    #         for i, block in enumerate(self.sa_blocks):
    #             hidden_states = torch.utils.checkpoint.checkpoint(block,
    #                 hidden_states, attention_mask=attention_mask, token_split=token_split, use_reentrant=False,
    #             )

    #             if f"layer_{i}" in self.config.intermediate_index:
    #                 v = self.config.intermediate_index[f"layer_{i}"]
    #                 intermediate_outputs[v] = hidden_states
    #     else:
    #         for i, block in enumerate(self.sa_blocks):
    #             hidden_states = block(
    #                 hidden_states, attention_mask=attention_mask, token_split=token_split,
    #             )

    #             if f"layer_{i}" in self.config.intermediate_index:
    #                 v = self.config.intermediate_index[f"layer_{i}"]
    #                 intermediate_outputs[v] = hidden_states
                    

    #     output = hidden_states

    #     return output, intermediate_outputs

class PointEmbed(nn.Module):
    def __init__(self, hidden_dim=48, dim=128):
        super().__init__()

        assert hidden_dim % 6 == 0

        self.embedding_dim = hidden_dim
        e = torch.pow(2, torch.arange(self.embedding_dim // 6)).float() * np.pi
        e = torch.stack([
            torch.cat([e, torch.zeros(self.embedding_dim // 6),
                        torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6), e,
                        torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6),
                        torch.zeros(self.embedding_dim // 6), e]),
        ])
        self.register_buffer('basis', e)  # 3 x 16

        self.mlp = nn.Linear(self.embedding_dim+3, dim)
        self.norm = nn.LayerNorm(dim)

    @staticmethod
    def embed(input, basis):
        projections = torch.einsum(
            'bnd,de->bne', input, basis)
        embeddings = torch.cat([projections.sin(), projections.cos()], dim=2)
        return embeddings
    
    def forward(self, input):
        # input: B x N x 3
        embed = self.mlp(torch.cat([self.embed(input, self.basis), input], dim=2)) # B x N x C
        embed = self.norm(embed)
        return embed

class EnvmapPredictor(nn.Module):

    def __init__(self, resolution, channel, patch_size=2, input_width=1024, d_model=128, n_layer=4, n_dir=0):
        super().__init__()

        self.resolution = resolution
        self.patch_size = patch_size

        mid_channel     = 2**int(1+np.ceil(np.log2(channel))) # round up to power of 2. 6->8*2 7->8*2 8->8*2 9->16*2
        # mid_channel     = 2**int(np.ceil(np.log2(channel))) # round up to power of 2. 6->8 7->8 8->8 9->16
        self.mid_channel= mid_channel

        # d_model = 128 # 512
        # n_layer = 4

        transformer_config = TransformerConfig()
        transformer_config.input_size          = input_width
        transformer_config.hidden_size         = d_model
        transformer_config.num_attention_heads = d_model//64
        transformer_config.num_hidden_layers   = n_layer
    
        # self.pcl_embed   = PointEmbed(dim=1024)

        if n_dir > 0:
            self.register_parameter("dir_embed", nn.Parameter(torch.randn(1, n_dir, d_model)))
        else:
            self.dir_embed = None

        patch_hw = (resolution[0] // patch_size, resolution[1] // patch_size)
        # L = max(patch_hw)
        pos_embed = get_2d_sincos_pos_embed(d_model, patch_hw, base_size=max(patch_hw)) # patch_hw[0]*patch_hw[1], C
        print("pos_embed", pos_embed.shape)
        self.register_buffer("pos_embed", torch.from_numpy(pos_embed).float().unsqueeze(0))

        v, u = torch.meshgrid(
            torch.linspace(0, 1, resolution[0], dtype=torch.float32),
            torch.linspace(0, 1, resolution[1], dtype=torch.float32)
        )

        uv = torch.stack([u, v], dim=-1)
        print("uv_grid", u.shape, v.shape, uv.shape)
        print("uv_grid u", u)
        print("uv_grid v", v)

        self.register_buffer("uv_grid", uv.unsqueeze(0)) # 1,h,w,2

        if n_dir > 0:
            dir_base = torch.linspace(0, 1, n_dir+1)[:n_dir] + 0.5/n_dir
            # dir_base = inverse_sigmoid(dir_base)
            dir_base = torch.stack([dir_base, torch.full_like(dir_base, 0.5)], dim=-1) # n_dir, 2
            self.register_buffer("dir_base", dir_base.unsqueeze(0))                    # 1,n_dir,2

            dir_size = torch.full_like(dir_base, 1.1/n_dir)
            dir_size[...,1] = 1
            self.register_buffer("dir_size", dir_size)                             # 1,n_dir,2
        else:
            pass

        self.transformer = LAMTransformer(transformer_config)

        self.linear  = nn.Linear(d_model, patch_size**2 * mid_channel)
        self.conv    = nn.Sequential(
                            nn.Conv2d(mid_channel, channel, 3, stride=1, padding=1),
                            # nn.ReLU()
                            nn.Sigmoid()
                        )

        # torch.nn.init.constant_(self.conv[0].bias, inverse_sigmoid(0.95))
        # torch.nn.init.constant_(self.conv[0].bias, 0.95)
        if n_dir > 0:
            torch.nn.init.constant_(self.conv[0].bias, inverse_sigmoid(0.2))
        else:
            torch.nn.init.constant_(self.conv[0].bias, inverse_sigmoid(0.6))

        self.dir_light = nn.Linear(d_model, 7)
        torch.nn.init.constant_(self.dir_light.bias[-3:], inverse_sigmoid(0.5))
    
    def forward(self, image_feats, vis_dir=None):
        B = len(image_feats)
        H,W= self.resolution
        # W = self.resolution
        P = self.patch_size
        C_= self.mid_channel

        h, w = H//P, W//P

        if self.dir_embed is not None:
            x = torch.cat([self.dir_embed, self.pos_embed], dim=1).expand(len(image_feats), -1, -1) # [B, L, D]
        else:
            x = self.pos_embed.expand(len(image_feats), -1, -1) # [B, L, D]

        x = self.transformer(
            x,
            cond=image_feats,
            mod=None,
        )

        if self.dir_embed is not None:
            x_dir, x = torch.split(x, [self.dir_embed.size(1), x.size(1)-self.dir_embed.size(1)], dim=1)
            # print("uvdir", x_dir.shape, self.dir_base.shape)
            cen,s,i = torch.split(torch.sigmoid(self.dir_light(x_dir)), [2, 2, 3], dim=-1) # B,n_dir,[2,2,3]
            
            cen = self.dir_size*(cen-0.5) + self.dir_base
            # cen = (1/cen.size(1))*(cen-0.5) + self.dir_base
            # print(cen)
            # print("[0]", self.uv_grid[0,:,:,0])
            # print("[1]", self.uv_grid[0,:,:,1])

            # print(self.uv_grid.shape, cen.shape)
            diff = (self.uv_grid[:,:,:,None] - cen)  # B,h,w,n_dir,2
            du,dv= diff[...,0], diff[...,1]          # B,h,w,n_dir
            du   = torch.where(du < 0.5, du, 1 - du)
            dist = (du/s[:,None,None,:,0]).square() + (dv/s[:,None,None,:,1]).square() # B,h,w,n_dir
            mask = torch.exp(-10*dist)

            main_map = torch.einsum("bhwk,bkc->bhwc", mask, i)

            latent = self.linear(x).reshape(B, h, w, P, P, C_)   # B,h,w,p,p,C
            latent = torch.einsum("bhwijc->bchiwj", latent).reshape(B, C_, H, W)
            residual = self.conv(latent).permute(0, 2, 3, 1)

            hdr_map = main_map + residual

            return hdr_map 
        else:
            latent = self.linear(x).reshape(B, h, w, P, P, C_)   # B,h,w,p,p,C
            latent = torch.einsum("bhwijc->bchiwj", latent).reshape(B, C_, H, W)

            return self.conv(latent).permute(0, 2, 3, 1)

class DirEnvmapPredictor(nn.Module):

    def __init__(self, resolution, channel, patch_size=2, input_width=1024, d_model=128, n_layer=4, n_dir=0):
        super().__init__()

        self.resolution = resolution
        self.patch_size = patch_size

        mid_channel     = 2**int(1+np.ceil(np.log2(channel))) # round up to power of 2. 6->8*2 7->8*2 8->8*2 9->16*2
        self.mid_channel= mid_channel

        transformer_config = TransformerConfig()
        transformer_config.input_size          = input_width
        transformer_config.hidden_size         = d_model
        transformer_config.num_attention_heads = d_model//64
        transformer_config.num_hidden_layers   = n_layer
    
        # self.dir_embedder = nn.Identity()
        self.dir_embedder = PointEmbed(dim=input_width)
        if input_width != d_model:
            self.dir_embedder2 = PointEmbed(dim=d_model)
        else:
            self.dir_embedder2 = None

        patch_hw  = (resolution[0] // patch_size, resolution[1] // patch_size)
        # pos_embed = get_2d_sincos_pos_embed(d_model, patch_hw, base_size=max(patch_hw)) # patch_hw[0]*patch_hw[1], C
        # print("pos_embed", pos_embed.shape)
        # self.register_buffer("pos_embed", torch.from_numpy(pos_embed).float().unsqueeze(0))
        # self.register_buffer("dir_grid",  torch.from_numpy(pos_embed).float().unsqueeze(0))

        v, u = torch.meshgrid(
            # torch.linspace(0, 1, resolution[0], dtype=torch.float32),
            # torch.linspace(0, 1, resolution[1], dtype=torch.float32)
            torch.linspace(0, 1, patch_hw[0], dtype=torch.float32),
            torch.linspace(0, 1, patch_hw[1], dtype=torch.float32)
        )

        uv = torch.stack([u, v], dim=-1)
        print("uv_grid", u.shape, v.shape, uv.shape)
        print("uv_grid u", u)
        print("uv_grid v", v)

        # self.register_buffer("uv_grid", uv.unsqueeze(0)) # 1,h,w,2
        self.register_buffer("dir_grid",  erp1_uv2dir(2*uv-1).flatten(0, 1).unsqueeze(0)) # 1,h,w,3

        self.normal_predictor = nn.Sequential(
            nn.Linear(input_width, 1024),
            nn.SiLU(),
            nn.Linear(1024, 512),
            nn.SiLU(),
            nn.Linear(512, 2),
            nn.Tanh()
        )

        self.transformer = LAMTransformer(transformer_config)

        self.linear  = nn.Linear(d_model, patch_size**2 * mid_channel)
        self.conv    = nn.Sequential(
                            nn.Conv2d(mid_channel, channel, 3, stride=1, padding=1),
                            # nn.ReLU()
                            nn.Sigmoid()
                        )

        torch.nn.init.constant_(self.conv[0].bias, inverse_sigmoid(0.6))

    def forward(self, image_feats, vis_dir=None):
        B = len(image_feats)
        H,W= self.resolution
        # W = self.resolution
        P = self.patch_size
        C_= self.mid_channel

        h, w = H//P, W//P

        if vis_dir is not None:
            normal      = erp1_uv2dir(self.normal_predictor(image_feats)) # .unflatten(1, vis_dir.shape[1:3])
            in_dir      = 2*(normal * vis_dir).sum(dim=-1, keepdim=True)*normal - vis_dir
            # in_dir      = in_dir.flatten(1, 2)
            ret_dir     = normal
        else:
            in_dir      = erp1_uv2dir(self.normal_predictor(image_feats))  # B,L,3
            ret_dir     = in_dir
        image_feats = image_feats + self.dir_embedder(in_dir)          # B,L,D

        if self.dir_embedder2 is not None:
            x = self.dir_embedder2(self.dir_grid.expand(len(image_feats), -1, -1))
        else:
            x = self.dir_embedder(self.dir_grid.expand(len(image_feats), -1, -1))

        x = self.transformer(
            x,
            cond=image_feats,
            mod=None,
        )

        latent = self.linear(x).reshape(B, h, w, P, P, C_)   # B,h,w,p,p,C
        latent = torch.einsum("bhwijc->bchiwj", latent).reshape(B, C_, H, W)

        return self.conv(latent).permute(0, 2, 3, 1), ret_dir

# ===================== Gaussian ========================
class GaussianModel:
    def __init__(self, xyz=None, opacity=None, rotation=None, scaling=None, shs=None, offset=None, ply_path=None, sh2rgb=False,
    # =============== NEW ADD ================= 
    roughness = None,
    metallic  = None,
    occlusion = None,
    normal    = None,
    
    ) -> None:
        self.xyz: Tensor = xyz
        self.opacity: Tensor = opacity
        self.rotation: Tensor = rotation
        self.scaling: Tensor = scaling
        self.shs: Tensor = shs
        self.offset: Tensor = offset

        self.roughness: Tensor = roughness
        self.metallic:  Tensor = metallic
        self.occlusion: Tensor = occlusion
        self.normal:    Tensor = normal

        if ply_path is not None:
            self.load_ply(ply_path, sh2rgb=sh2rgb)
    
    def as_dict(self):
        return {
            "xyz":       self.xyz,
            "opacity":   self.opacity,
            "rotation":  self.rotation,
            "scaling":   self.scaling,
            "shs":       self.shs,
            "offset":    self.offset,
            "roughness": self.roughness,
            "metallic":  self.metallic,
            "occlusion": self.occlusion,
            "normal":    self.normal,
        }

def getWorld2View2(R, t, translate=np.array([.0, .0, .0]), scale=1.0):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0

    C2W = np.linalg.inv(Rt)
    cam_center = C2W[:3, 3]
    cam_center = (cam_center + translate) * scale
    C2W[:3, 3] = cam_center
    Rt = np.linalg.inv(C2W)
    return np.float32(Rt)

def getProjectionMatrix(znear, zfar, fovX, fovY):
    tanHalfFovY = math.tan((fovY / 2))
    tanHalfFovX = math.tan((fovX / 2))

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P

def intrinsic_to_fov(intrinsic, w, h):
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    fov_x = 2 * torch.arctan2(w, 2 * fx)
    fov_y = 2 * torch.arctan2(h, 2 * fy)
    return fov_x, fov_y

class Camera:
    def __init__(self, w2c, intrinsic, FoVx, FoVy, height, width, trans=np.array([0.0, 0.0, 0.0]), scale=1.0) -> None:
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.height = int(height)
        self.width = int(width)
        self.world_view_transform = w2c.transpose(0, 1)
        self.intrinsic = intrinsic

        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale

        self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0,1).to(w2c.device)
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

    @staticmethod
    def from_c2w(c2w, intrinsic, height, width):
        w2c = torch.inverse(c2w)
        FoVx, FoVy = intrinsic_to_fov(intrinsic, w=torch.tensor(width, device=w2c.device), h=torch.tensor(height, device=w2c.device))
        return Camera(w2c=w2c, intrinsic=intrinsic, FoVx=FoVx, FoVy=FoVy, height=height, width=width)

class _TruncExp(torch.autograd.Function):  # pylint: disable=abstract-method
    # Implementation from torch-ngp:
    # https://github.com/ashawkey/torch-ngp/blob/93b08a0d4ec1cc6e69d85df7f0acdfb99603b628/activation.py
    @staticmethod
    @torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)
    def forward(ctx, x):  # pylint: disable=arguments-differ
        ctx.save_for_backward(x)
        return torch.exp(x)

    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, g):  # pylint: disable=arguments-differ
        x = ctx.saved_tensors[0]
        return g * torch.exp(torch.clamp(x, max=15))

trunc_exp = _TruncExp.apply

def uv2normal(x, eps=0.001):

    uv = torch.sigmoid(x)*(1 + 2*eps) - eps

    u, v = torch.tensor_split(uv, 2, dim=-1)
    phi = (u - 0.5) * 2*torch.pi
    the = v * torch.pi

    cos_phi, sin_phi = map(lambda f:f(phi), [torch.cos, torch.sin])
    cos_the, sin_the = map(lambda f:f(the), [torch.cos, torch.sin])

    x = sin_the * cos_phi
    y = cos_the
    z = sin_the * sin_phi
    return torch.cat([x, y, z], dim=-1)

def get_activation(name):
    if name is None:
        return lambda x: x
    name = name.lower()
    if name == "none":
        return lambda x: x
    elif name == "lin2srgb":
        return lambda x: torch.where(
            x > 0.0031308,
            torch.pow(torch.clamp(x, min=0.0031308), 1.0 / 2.4) * 1.055 - 0.055,
            12.92 * x,
        ).clamp(0.0, 1.0)
    elif name == "exp":
        return lambda x: torch.exp(x)
    elif name == "shifted_exp":
        return lambda x: torch.exp(x - 1.0)
    elif name == "trunc_exp":
        return trunc_exp
    elif name == "shifted_trunc_exp":
        return lambda x: trunc_exp(x - 1.0)
    elif name == "sigmoid":
        return lambda x: torch.sigmoid(x)
    elif name == "tanh":
        return lambda x: torch.tanh(x)
    elif name == "shifted_softplus":
        return lambda x: F.softplus(x - 1.0)
    elif name == "scale_-11_01":
        return lambda x: x * 0.5 + 0.5
    else:
        try:
            return getattr(F, name)
        except AttributeError:
            raise ValueError(f"Unknown activation function: {name}")
class GSMLP(nn.Module):
    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        n_neurons: int,
        n_hidden_layers: int,
        activation: str = "relu",
        output_activation: Optional[str] = None,
        bias: bool = True,
    ):
        super().__init__()
        layers = [
            self.make_linear(
                dim_in, n_neurons, is_first=True, is_last=False, bias=bias
            ),
            self.make_activation(activation),
        ]
        for i in range(n_hidden_layers - 1):
            layers += [
                self.make_linear(
                    n_neurons, n_neurons, is_first=False, is_last=False, bias=bias
                ),
                self.make_activation(activation),
            ]
        layers += [
            self.make_linear(
                n_neurons, dim_out, is_first=False, is_last=True, bias=bias
            )
        ]
        self.layers = nn.Sequential(*layers)
        self.output_activation = get_activation(output_activation)

    def forward(self, x):
        x = self.layers(x)
        x = self.output_activation(x)
        return x

    def make_linear(self, dim_in, dim_out, is_first, is_last, bias=True):
        layer = nn.Linear(dim_in, dim_out, bias=bias)
        return layer

    def make_activation(self, activation):
        if activation == "relu":
            return nn.ReLU(inplace=True)
        elif activation == "silu":
            return nn.SiLU(inplace=True)
        else:
            raise NotImplementedError

class GSLayer(nn.Module):
    def __init__(self, in_channels, use_rgb, 
                 clip_scaling=0.2, 
                 init_scaling=-5.0,
                 scale_sphere=False,
                 init_density=0.1,
                 sh_degree=None, 
                 xyz_offset=True,
                 restrict_offset=True,
                 xyz_offset_max_step=None,
                 fix_opacity=False,
                 fix_rotation=False,
                 use_fine_feat=False,
                 pred_res=False,
                 render_config=None
                 ):
        super().__init__()
        self.clip_scaling = clip_scaling
        self.use_rgb = use_rgb
        self.restrict_offset = restrict_offset
        self.xyz_offset = xyz_offset
        self.xyz_offset_max_step = xyz_offset_max_step  # 1.2 / 32
        self.fix_opacity = fix_opacity
        self.fix_rotation = fix_rotation
        self.use_fine_feat = use_fine_feat
        self.scale_sphere = scale_sphere
        self.pred_res = pred_res
        
        self.attr_dict ={
            "shs": (sh_degree + 1) ** 2 * 3,
            "scaling": 3 if not scale_sphere else 1,
            "xyz": 3,
            "opacity": None,
            "rotation": None,
        }
        if not self.fix_opacity:
            self.attr_dict["opacity"] = 1
        if not self.fix_rotation:
            self.attr_dict["rotation"] = 4
        
        self.render_config = render_config
        # normal type
        if render_config.get("normal_type") in ["offset_origin", "offset_origin_mlp"]:
            self.attr_dict["normal"] = 3
        elif render_config.get("normal_type") == "pred2":
            self.attr_dict["normal"] = 2
        elif render_config.get("normal_type") == "pred3":
            self.attr_dict["normal"] = 3

        # shader type
        if render_config.get("shader_type") in ["vertex_sh2", "vertex_ibl", "vertex_grt", "vertex_grt_ao", "vertex_pbr_rand"]:
            # ================ NEW ADD
            # "normal":    None,
            # "roughness": None,
            # "metallic":  None,
            self.attr_dict["roughness"] = 1
            self.attr_dict["metallic"]  = 1

            if render_config.get("occlusion_type") == "static":
                self.attr_dict["occlusion"] = 1

        if render_config.get("skin_moe", False) is True:
            pbr_attr_c = 0
            for k in ["roughness", "metallic"]:
                pbr_attr_c += self.attr_dict.get(k, 0)
            self.attr_dict["moe_skin"] = (sh_degree + 1) ** 2 * 3 + pbr_attr_c
        
        INIT_METALLIC = 0.2
        
        normal_type = self.render_config.get("normal_type")
        head_type   = self.render_config.get("head_type")
        self.out_layers = nn.ModuleDict()
        for key, out_ch in self.attr_dict.items():
            if out_ch is None:
                layer = nn.Identity()
            else:
                if key == "shs" and use_rgb:
                    out_ch = 3
                if key == "shs":
                    shs_out_ch = out_ch
                if pred_res:
                    layer = nn.Linear(in_channels+out_ch, out_ch)
                else:
                    layer = nn.Linear(in_channels, out_ch)
                # if key == "moe_skin":
                #     layer = nn.Sequential(
                #         nn.Lin_channels, out_ch)

                if key == "normal" and normal_type == "offset_origin_mlp":
                    layer = nn.Sequential(
                        nn.Linear(in_channels, 512),
                        nn.SiLU(),
                        nn.Linear(512, out_ch)
                    )
                if key in ["normal", "roughness", "metallic", "occlusion"] and head_type == "mlp":
                    layer = nn.Sequential(
                        nn.Linear(in_channels, 512),
                        nn.SiLU(),
                        nn.Linear(512, out_ch)
                    )
            # initialize
            if not (key == "shs" and use_rgb):
                if key == "opacity" and self.fix_opacity:
                    pass
                elif key == "rotation" and self.fix_rotation:
                    pass
                # else:
                elif hasattr(layer, "weight"):   # modified
                    nn.init.constant_(layer.weight, 0)
                    nn.init.constant_(layer.bias, 0)
            if key == "scaling":
                nn.init.constant_(layer.bias, init_scaling)
            elif key == "rotation":
                if not self.fix_rotation:
                    nn.init.constant_(layer.bias, 0)
                    nn.init.constant_(layer.bias[0], 1.0)
            elif key == "opacity":
                if not self.fix_opacity:
                    nn.init.constant_(layer.bias, inverse_sigmoid(init_density))

            # ===== NEW ADD
            elif key == "roughness" and hasattr(layer, "weight"):
                print("init roughness")
                if head_type == "default":
                    # nn.init.constant_(layer.weight, 0)
                    nn.init.normal_(layer.weight, 0, 0.01)
                    nn.init.constant_(layer.bias,   inverse_sigmoid(0.5))
                elif head_type == "mlp":
                    # nn.init.constant_(layer[-1].weight, 0)
                    nn.init.normal_(layer[-1].weight, 0, 0.01)
                    nn.init.constant_(layer[-1].bias,   inverse_sigmoid(0.5))
            elif key == "metallic" and hasattr(layer, "weight"):
                print("init metallic")
                if head_type == "default":
                    # nn.init.constant_(layer.weight, 0)
                    nn.init.normal_(layer.weight, 0, 0.01)
                    # nn.init.constant_(layer.bias,   inverse_sigmoid(0.1))
                    nn.init.constant_(layer.bias,   inverse_sigmoid(INIT_METALLIC))
                elif head_type == "mlp":
                    # nn.init.constant_(layer[-1].weight, 0)
                    nn.init.normal_(layer[-1].weight, 0, 0.01)
                    # nn.init.constant_(layer[-1].bias,   inverse_sigmoid(0.1))
                    nn.init.constant_(layer[-1].bias,   inverse_sigmoid(INIT_METALLIC))
            elif key == "occlusion" and hasattr(layer, "weight"):
                print("init occlusion")
                if head_type == "default":
                    nn.init.constant_(layer.weight, 0)
                    nn.init.constant_(layer.bias,   inverse_sigmoid(0.8))
                elif head_type == "default":
                    nn.init.constant_(layer[-1].weight, 0)
                    nn.init.constant_(layer[-1].bias,   inverse_sigmoid(0.8))
            elif key == "normal" and hasattr(layer, "weight"):
                print("init normal")

                if normal_type == "offset_origin":
                    nn.init.constant_(layer.weight, 0)
                    nn.init.constant_(layer.bias,   0)
                elif normal_type == "offset_origin_mlp" or head_type == "mlp":
                    nn.init.constant_(layer[-1].weight, 0)
                    nn.init.constant_(layer[-1].bias,   0)
                elif normal_type == "pred3":
                    # nn.init.constant_(layer.weight, 0)
                    with torch.no_grad():
                        layer.bias.copy_(torch.as_tensor([0.0, 0.0, 1.0]))
                elif normal_type == "pred2":
                    # nn.init.constant_(layer.weight, 0)
                    with torch.no_grad():
                        layer.bias.copy_(torch.as_tensor([inverse_sigmoid(0.75), inverse_sigmoid(0.5)]))

                # phi = (u - 0.5) * 2*torch.pi
                # the = v * torch.pi

                # cos_phi, sin_phi = map(lambda f:f(phi), [torch.cos, torch.sin])
                # cos_the, sin_the = map(lambda f:f(the), [torch.cos, torch.sin])

                # x = sin_the * cos_phi
                # y = cos_the
                # z = sin_the * sin_phi

            self.out_layers[key] = layer
            
        if self.use_fine_feat:
            fine_shs_layer = nn.Linear(in_channels, shs_out_ch)
            nn.init.constant_(fine_shs_layer.weight, 0)
            nn.init.constant_(fine_shs_layer.bias, 0)
            self.out_layers["fine_shs"] = fine_shs_layer

        skin_index = torch.as_tensor(np.load(os.path.join(ROOT, "Data/LAM_skin_region.npy"))).long()
        self.register_buffer(f"skin_index", skin_index)
            
    def forward(self, x, pts, nrm, x_fine=None, gs_raw_attr=None, ret_raw=False, vtx_sym_idxs=None):
        assert len(x.shape) == 2
        ret = {}
        if ret_raw:
            raw_attr = {}
        ori_x = x
        for k in self.attr_dict:
            # if vtx_sym_idxs is not None and k in ["shs", "scaling", "opacity"]:
            if vtx_sym_idxs is not None and k in ["shs", "scaling", "opacity", "rotation"]:
                # print("==="*16*3, "\n\n\n"+"use sym mean.", "\n"+"==="*16*3)
                # x = (x + x[vtx_sym_idxs.to(x.device), :]) / 2.
                x = ori_x[vtx_sym_idxs.to(x.device), :]
            else:
                x = ori_x
            layer =self.out_layers[k]
            if self.pred_res and (not self.fix_opacity or k != "opacity") and (not self.fix_rotation or k != "rotation"):
                v = layer(torch.cat([gs_raw_attr[k], x], dim=-1))
                v = gs_raw_attr[k] + v
            else:
                v = layer(x)
            if ret_raw:
                raw_attr[k] = v 
            if k == "rotation":
                if self.fix_rotation:
                    v = matrix_to_quaternion(torch.eye(3).type_as(x)[None,: , :].repeat(x.shape[0], 1, 1)) # constant rotation
                else:
                    # assert len(x.shape) == 2
                    v = torch.nn.functional.normalize(v)
            elif k == "scaling":
                v = trunc_exp(v)
                if self.scale_sphere:
                    assert v.shape[-1] == 1
                    v = torch.cat([v, v, v], dim=-1)
                if self.clip_scaling is not None:
                    v = torch.clamp(v, min=0, max=self.clip_scaling)
            elif k == "opacity":
                if self.fix_opacity:
                    v = torch.ones_like(x)[..., 0:1]
                else:
                    v = torch.sigmoid(v)
            elif k == "shs":
                if self.use_rgb:
                    v[..., :3] = torch.sigmoid(v[..., :3])
                    if self.use_fine_feat:
                        v_fine = self.out_layers["fine_shs"](x_fine)
                        v_fine = torch.tanh(v_fine)
                        v = v + v_fine
                else:
                    if self.use_fine_feat:
                        v_fine = self.out_layers["fine_shs"](x_fine)
                        v = v + v_fine
                v = torch.reshape(v, (v.shape[0], -1, 3))
            elif k == "xyz":
                # TODO check
                if self.restrict_offset:
                    max_step = self.xyz_offset_max_step
                    v = (torch.sigmoid(v) - 0.5) * max_step
                if self.xyz_offset:
                    pass
                else:
                    assert NotImplementedError
                ret["offset"] = v  # offset attr
                v = pts + v   # xyz attr
            elif k in ["metallic", "roughness", "occlusion"]: # new add
                v = torch.sigmoid(v)
            elif k == "normal": # new add
                normal_type = self.render_config.get("normal_type")
                if normal_type == "offset_origin":
                    v = F.normalize(v + nrm, dim=-1)
                elif normal_type == "offset_origin_mlp":
                    v = F.normalize(v + nrm, dim=-1)
                elif normal_type == "origin":
                    v = F.normalize(nrm, dim=-1)
                elif normal_type == "pred3":
                    v = F.normalize(v, dim=-1)
                elif normal_type == "pred2":
                    v = uv2normal(v)
            ret[k] = v

        for part_key in ["skin"]:
            if f"moe_{part_key}" in ret:
                part_idx = getattr(self, f"{part_key}_index")
                moe_pred = ret.pop(f"moe_{part_key}")[part_idx]

                moe_shs  = torch.sigmoid(moe_pred[:, :3]).reshape(len(moe_pred), -1, 3)
                moe_rgh  = torch.sigmoid(moe_pred[:, 3:4])
                moe_met  = torch.sigmoid(moe_pred[:, 4:5])

                # print(part_idx.shape, ret["shs"].shape, moe_shs.shape)
                # ret["shs"][part_idx]       = moe_shs
                # ret["roughness"][part_idx] = moe_rgh
                # ret["metallic"][part_idx]  = moe_met
                ret["shs"]       = torch.scatter(ret["shs"],       0, part_idx[:, None, None].expand(-1, 1, 3), moe_shs)
                ret["roughness"] = torch.scatter(ret["roughness"], 0, part_idx[:, None], moe_rgh)
                ret["metallic"]  = torch.scatter(ret["metallic"],  0, part_idx[:, None], moe_met)
            
        if ret_raw:
            return GaussianModel(**ret), raw_attr
        else:
            return GaussianModel(**ret)

class GS3DRenderer(nn.Module):
    def __init__(self, human_model_path, subdivide_num, smpl_type, feat_dim, query_dim, 
                 use_rgb, sh_degree, xyz_offset_max_step, mlp_network_config,
                 expr_param_dim, shape_param_dim,
                 clip_scaling=0.2,
                 scale_sphere=False,
                 skip_decoder=False,
                 fix_opacity=False,
                 fix_rotation=False,
                 decode_with_extra_info=None,
                 gradient_checkpointing=False,
                 add_teeth=True,
                 teeth_bs_flag=False,
                 oral_mesh_flag=False,
                 render_config = None,
                 **kwargs,
                 ):
        super().__init__()
        print(f"#########scale sphere:{scale_sphere}, add_teeth:{add_teeth}")
        self.gradient_checkpointing = gradient_checkpointing
        self.skip_decoder = skip_decoder
        self.smpl_type = smpl_type
        assert self.smpl_type == "flame"
        self.sym_rend2 = True
        self.teeth_bs_flag = teeth_bs_flag
        self.oral_mesh_flag = oral_mesh_flag
        self.render_rgb = kwargs.get("render_rgb", True)
        print("==="*16*3, "\n Render rgb:", self.render_rgb, "\n"+"==="*16*3)
        
        self.scaling_modifier = 1.0
        self.sh_degree = sh_degree
        if use_rgb:
            self.sh_degree = 0

        use_rgb = use_rgb

        default_config = {"shader_type": "default", 
                          "normal_type": "z", 
                          "dynamic_nrm": False,
                          "tone_mapping":"none",
                          "gamma_correction": "none",
                          "color_clamp": "none",
                          "occlusion_specular": "none",
                          "aux_shader":  "none"
                          }

        render_config = render_config if render_config is not None else default_config

        self.render_config = copy.deepcopy(render_config)

        self.flame_model = FlameHeadSubdivided(
            300,
            100,
            add_teeth=add_teeth,
            add_shoulder=False,
            flame_model_path=f'{human_model_path}/flame_assets/flame/flame2023.pkl',
            flame_lmk_embedding_path=f"{human_model_path}/flame_assets/flame/landmark_embedding_with_eyes.npy",
            flame_template_mesh_path=f"{human_model_path}/flame_assets/flame/head_template_mesh.obj",
            flame_parts_path=f"{human_model_path}/flame_assets/flame/FLAME_masks.pkl",
            subdivide_num=subdivide_num,
            teeth_bs_flag=teeth_bs_flag,
            oral_mesh_flag=oral_mesh_flag
        )

        if not self.skip_decoder:
            self.pcl_embed = PointEmbed(dim=query_dim)

        self.mlp_network_config = mlp_network_config
        if self.mlp_network_config is not None:
            self.mlp_net = GSMLP(query_dim, query_dim, **self.mlp_network_config)

        init_scaling = -5.0
        self.gs_net = GSLayer(in_channels=query_dim,
                              use_rgb=use_rgb,
                              sh_degree=self.sh_degree,
                              clip_scaling=clip_scaling,
                              scale_sphere=scale_sphere,
                              init_scaling=init_scaling,
                              init_density=0.1,
                              xyz_offset=True,
                              restrict_offset=True,
                              xyz_offset_max_step=xyz_offset_max_step,
                              fix_opacity=fix_opacity,
                              fix_rotation=fix_rotation,
                              use_fine_feat=True if decode_with_extra_info is not None and decode_with_extra_info["type"] is not None else False,
                              render_config = render_config,
                              )
            
        energy = self.render_config.get("energy_compensation", True)
        # mix_f0 = self.render_config.get("mix_f0", True)
        f0_type= self.render_config.get("f0_type", "mix")

        ibl_kwargs = {
            "ao_resolution":       0, 
            "model":               "opengl", 
            "f0_type":             f0_type,
            "energy_compensation": energy, 
            "dual_specular_lobe":  self.render_config.get("dual_specular_lobe", False),
        }
        ibl_kwargs.update(render_config.get("ibl_kwargs", {}))
        
            # mix_f0=mix_f0, dual_specular_lobe=self.render_config.get("dual_specular_lobe", False)
        self.ibl_shader = IBL(**ibl_kwargs)
        # self.ibl_shader.F0.fill_(0.10) # 0.04 -> 0.1

        # GaussianRayTracer()
        grt_kwargs = render_config.get("grt_kwargs", {})

        # env_h, env_w = kwargs.get("envmap_hw", [64, 64])
        env_h, env_w = 64, 64

        self.grt_shader = GRT(**grt_kwargs)
        self.sh2_shader = SH2Lighting()
        self.env_map2sh = nn.Linear(env_h*env_w, 9)

        weight = get_env_map2sh_weight((env_h, env_w))
        with torch.no_grad():
            self.env_map2sh.weight.copy_(weight)
            self.env_map2sh.bias.fill_(0.0)

        self.env_map_scale = torch.pi / 2
        # erp1_uv2dir(grid)
        # sh_val = eval_sh(dir)  # 64x64, 9
        # weight = solid_angle   # 64x64
        # sh = env_map@(weight*sh_val)

        self.bg_img_head = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.Softplus(),
            nn.Conv2d(16, 3, 3, padding=1),
            nn.Sigmoid(),
        )
    
    def shader_fn(self, shader_type, normal_type, gs, env_map, viewpoint_camera):
        # env_map_scale = torch.pi / 2
        env_map_scale = self.env_map_scale #  torch.pi/2 # torch.pi

        if normal_type == "z":
            q = gs.rotation # F.normalize(rotation, dim=-1)
            w = q[..., 0]
            x = q[..., 1]
            y = q[..., 2]
            z = q[..., 3]
            normal_dir = torch.stack([2 * (x*z + w*y), 2 * (y*z - w*x), 1 - 2 * (x*x + y*y)], dim=-1)    # 3rd col vector
        else:
            normal_dir = gs.normal

        if shader_type == "vertex_grt":
            env_map    = env_map_scale * env_map
            material   = torch.cat([gs.shs.squeeze(1), gs.roughness, gs.metallic], dim=-1) # Nv, 5

            view_dir   = F.normalize(viewpoint_camera.camera_center.unsqueeze(0) - gs.xyz, dim=-1)  # N,3    gs.xyz -> camera
            view_pos   = viewpoint_camera.camera_center.unsqueeze(0).expand_as(gs.xyz)
            gs_attr    = (gs.xyz, gs.rotation, gs.scaling, gs.opacity)
            diffuse, specular = self.grt_shader.gaussian_shading(env_map, gs_attr, material, normal_dir, view_dir, view_pos)

            diffuse, specular = map(lambda t:t.reshape(-1, 3), (diffuse, specular))
        
        elif shader_type == "vertex_ibl":
            env_map    = env_map_scale * env_map.unsqueeze(0)
            material   = torch.cat([gs.shs.squeeze(1), gs.roughness, gs.metallic], dim=-1) # Nv, 5

            view_dir   = F.normalize(viewpoint_camera.camera_center.unsqueeze(0) - gs.xyz, dim=-1)  # N,3    gs.xyz -> camera
            diffuse, specular = self.ibl_shader.vertex_shading(env_map, material[None,None], normal_dir[None,None], view_dir[None,None])

            diffuse, specular = map(lambda t:t.reshape(-1, 3), (diffuse, specular))

        elif shader_type == "vertex_sh2":
            light_code = self.env_map2sh(env_map.permute(2, 0, 1).flatten(1)).transpose(0, 1).unsqueeze(0) # 1,9,3

            normal_dir = F.normalize(normal_dir, dim=-1)
            # material   = gs.shs.squeeze(1)
            material   = torch.cat([gs.shs.squeeze(1), gs.roughness, gs.metallic], dim=-1) # Nv, 5
            
            albedo_map = gs.shs.squeeze(1)[None] # 1,Nv,3
            diffuse    = self.sh2_shader(light_code, albedo_map, normal_dir[None]) # 1,Nv,3

            diffuse = diffuse.reshape(-1, 3)
            specular= torch.zeros_like(diffuse)

        return normal_dir, material, diffuse, specular

    # used
    def forward_single_view(self,
        gs: GaussianModel,
        viewpoint_camera: Camera,
        background_color: Optional[Float[Tensor, "3"]],
        env_map: Optional[Float[Tensor, "H W 3"]]
        ):
        # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
        device = gs.xyz.device
        screenspace_points = torch.zeros_like(gs.xyz, dtype=gs.xyz.dtype, requires_grad=True, device=device) + 0
        screenspace_points_= torch.zeros_like(gs.xyz, dtype=gs.xyz.dtype, requires_grad=True, device=device) + 0
        try:
            screenspace_points.retain_grad()
            screenspace_points_.retain_grad()
        except:
            pass
        
        bg_color = background_color
        # Set up rasterization configuration
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

        GSRSettings = GaussianRasterizationSettings
        GSR = GaussianRasterizer

        raster_settings = GSRSettings(
            image_height=int(viewpoint_camera.height),
            image_width=int(viewpoint_camera.width),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=bg_color,
            scale_modifier=self.scaling_modifier,
            viewmatrix=viewpoint_camera.world_view_transform,
            projmatrix=viewpoint_camera.full_proj_transform.float(),
            sh_degree=self.sh_degree,
            campos=viewpoint_camera.camera_center,
            prefiltered=False,
            debug=False
        )

        # raster_settings = GaussianRasterizationSettings(
        #     image_height=H, image_width=W,
        #     tanfovx=tanfovx[bi], tanfovy=tanfovy[bi],
        #     bg=bg_color,
        #     scale_modifier=1,
        #     viewmatrix=world_view_transform, projmatrix=full_proj_transform,
        #     sh_degree=0,
        #     campos=camera_center,
        #     prefiltered=False, debug=False
        # )
        # rasterizer = GaussianRasterizer(raster_settings=raster_settings)

        rasterizer = GSR(raster_settings=raster_settings)

        means3D = gs.xyz
        means2D = screenspace_points
        means2D_= screenspace_points_
        opacity = gs.opacity

        # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
        # scaling / rotation by the rasterizer.
        scales = None
        rotations = None
        cov3D_precomp = None
        scales = gs.scaling
        rotations = gs.rotation

        # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
        # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
        shs = None
        colors_precomp = None

        env_map_scale    = self.env_map_scale #  torch.pi/2 # torch.pi

        tone_mapping     = self.render_config.get("tone_mapping")
        gamma_correction = self.render_config.get("gamma_correction")
        color_clamp      = self.render_config.get("color_clamp")
        occlusion_specular = self.render_config.get("occlusion_specular")

        material   = None
        normal_dir = None
        orig_diff  = None
        orig_spec  = None
        diffuse    = None
        specular   = None
        diffuse2   = None
        specular2  = None
        if self.gs_net.use_rgb:
            shader_type = self.render_config.get("shader_type")
            normal_type = self.render_config.get("normal_type")
            aux_shader  = self.render_config.get("aux_shader")

            if shader_type == "vertex_pbr_rand":
                shader_choice = np.random.choice(["vertex_ibl", "vertex_grt"])
            else:
                shader_choice = shader_type

            if shader_choice == "default":
                colors_precomp = gs.shs.squeeze(1)

            elif shader_choice == "vertex_grt":
                normal_dir, material, diffuse, specular = self.shader_fn(shader_choice, normal_type, gs, env_map, viewpoint_camera)

                orig_diff = diffuse
                orig_spec = specular
                if gs.occlusion is not None:
                    material= torch.cat([material, gs.occlusion], dim=-1) # Nv, 5

                colors_precomp = (diffuse + specular)

            elif shader_choice == "vertex_grt_ao":
                normal_dir, material, diffuse, specular = self.shader_fn("vertex_grt", normal_type, gs, env_map, viewpoint_camera)

                orig_diff = diffuse
                orig_spec = specular
                if gs.occlusion is not None:

                    gs_ao     = GaussianModel(**gs.as_dict())
                    gs_ao.shs = torch.full_like(gs_ao.shs, 1/self.env_map_scale) # albedo := 1
                    gs_ao.metallic = torch.full_like(gs_ao.metallic, 0)          # metallic := 1
                    _, _, diffuse2, specular2 = self.shader_fn("vertex_grt", normal_type, gs_ao, env_map, viewpoint_camera)
                    occlusion = diffuse2[...,:1] + specular2[...,:1]
                    material  = torch.cat([material, occlusion], dim=-1) # Nv, 5

                colors_precomp = (diffuse + specular)

            elif shader_choice == "vertex_ibl":
                normal_dir, material, diffuse, specular = self.shader_fn(shader_choice, normal_type, gs, env_map, viewpoint_camera)

                orig_diff = diffuse
                orig_spec = specular
                if gs.occlusion is not None:
                    diffuse = diffuse * gs.occlusion
                    if occlusion_specular is True:
                        specular = specular * gs.occlusion
                    material= torch.cat([material, gs.occlusion], dim=-1) # Nv, 5
                colors_precomp = (diffuse + specular)

            elif shader_choice == "vertex_sh2":
                normal_dir, material, diffuse, specular = self.shader_fn(shader_choice, normal_type, gs, env_map, viewpoint_camera)

                orig_diff = diffuse
                orig_spec = specular
                if gs.occlusion is not None:
                    diffuse = diffuse * gs.occlusion
                    material= torch.cat([material, gs.occlusion], dim=-1) # Nv, 5
                colors_precomp = (diffuse)

            if aux_shader in ["vertex_grt", "vertex_grt_ao", "vertex_ibl", "vertex_sh2"]:
                if shader_type == "vertex_pbr_rand":
                    if shader_choice == "vertex_grt":
                        _, _, diffuse2, specular2 = self.shader_fn("vertex_ibl", normal_type, gs, env_map, viewpoint_camera)
                    elif shader_choice == "vertex_ibl":
                        _, _, diffuse2, specular2 = self.shader_fn("vertex_grt", normal_type, gs, env_map, viewpoint_camera)
                elif aux_shader == "vertex_grt_ao":
                    gs_ao     = GaussianModel(**gs.as_dict())
                    gs_ao.shs = torch.full_like(gs_ao.shs, 1/self.env_map_scale) # albedo := 1
                    gs_ao.roughness = torch.clamp(gs_ao.roughness, 0.6, 1.0)
                    _, _, diffuse2, specular2 = self.shader_fn("vertex_grt", normal_type, gs_ao, env_map, viewpoint_camera)
                else:
                    _, _, diffuse2, specular2 = self.shader_fn(aux_shader, normal_type, gs, env_map, viewpoint_camera)

            # # print(tone_mapping)
            # if tone_mapping == "log_srgb":
            #     colors_precomp = log_srgb(colors_precomp)
            # elif tone_mapping == "hdr2ldr":
            #     colors_precomp = hdr2ldr(colors_precomp)
            # elif tone_mapping == "reinhard":
            #     # reinhard tone mapping
            #     colors_precomp = hdrColor / (hdrColor + vec3(1.0))
            # elif False:
            #     # exposure tone mapping
            #     colors_precomp = 1 - torch.exp(-colors_precomp * exposure)

            # # gamma correction 
            # mapped = pow(mapped, (1.0 / 2.2))

        else:
            shs = gs.shs
        # Rasterize visible Gaussians to image, obtain their radii (on screen). 
        # torch.cuda.synchronize()
        # with boxx.timeit():
        with torch.autocast(device_type=device.type, dtype=torch.float32):
            raster_ret = rasterizer(
                means3D = means3D.float(),
                means2D = means2D.float(),
                shs = shs.float() if not self.gs_net.use_rgb else None,
                colors_precomp = colors_precomp.float() if colors_precomp is not None else None,
                opacities = opacity.float(),
                scales = scales.float(),
                rotations = rotations.float(),
                cov3D_precomp = cov3D_precomp
            )
            # print(means3D.shape, means2D.shape, colors_precomp.shape, opacity.shape, scales.shape, rotations.shape, bg_color.shape, viewpoint_camera.world_view_transform.shape, viewpoint_camera.full_proj_transform.shape)
            # print(means3D.device, means2D.device, colors_precomp.device, opacity.device, scales.device, rotations.device, bg_color.device, viewpoint_camera.world_view_transform.device, viewpoint_camera.full_proj_transform.device)

            buffer_list = []
            if material is not None:
            # if normal_dir is not None:
            # if orig_diff is not None:
                buffer_list.append(material)
                buffer_list.append(normal_dir)
                buffer_list.append(orig_diff)
                buffer_list.append(orig_spec)
            
            if len(buffer_list) > 0:
                size_list = [t.size(-1) for t in buffer_list]

                buffer = torch.cat(buffer_list, dim=-1)
                dim    = buffer.size(-1)

                if dim not in DIFF_GAUSSIAN_RASTERIZATION_C2M:
                    DIFF_GAUSSIAN_RASTERIZATION_C2M[dim] = make_diff_gaussian_rasterization(channels=dim)
                diff_gaussian_rasterization_nc = DIFF_GAUSSIAN_RASTERIZATION_C2M[dim]

                BufferGSRSettings = diff_gaussian_rasterization_nc.GaussianRasterizationSettings
                BufferGSR         = diff_gaussian_rasterization_nc.GaussianRasterizer
                buffer_raster_settings = BufferGSRSettings(
                    image_height=int(viewpoint_camera.height),
                    image_width=int(viewpoint_camera.width),
                    tanfovx=tanfovx,
                    tanfovy=tanfovy,
                    bg=torch.zeros(dim, device=device),
                    scale_modifier=self.scaling_modifier,
                    viewmatrix=viewpoint_camera.world_view_transform,
                    projmatrix=viewpoint_camera.full_proj_transform.float(),
                    sh_degree=self.sh_degree,
                    campos=viewpoint_camera.camera_center,
                    prefiltered=False,
                    debug=False
                )
                buffer_rasterizer = BufferGSR(raster_settings=buffer_raster_settings)
                
                buffer_ret = buffer_rasterizer(
                    means3D = means3D.float(),
                    means2D = means2D_.float(),
                    shs = None,
                    colors_precomp = buffer,
                    opacities = opacity.float(),
                    scales = scales.float(),
                    rotations = rotations.float(),
                    cov3D_precomp = cov3D_precomp
                )
            else:
                buffer_ret = None

        rendered_image, radii, rendered_depth, rendered_alpha = raster_ret

        if buffer_ret is not None:
            rendered_material, rendered_normal, rendered_diffuse, rendered_specular = torch.split(buffer_ret[0], [t.size(-1) for t in buffer_list], dim=0)
        else:
            rendered_material = rendered_normal = rendered_diffuse = rendered_specular = rendered_image

        # print(tone_mapping)
        if tone_mapping in ["log_srgb", "hdr2ldr", "reinhard"]:
            # print("rendered_image", rendered_image.max(), rendered_image.min())
            if tone_mapping == "log_srgb":
                rendered_image = log_srgb(rendered_image)
            elif tone_mapping == "hdr2ldr":
                rendered_image = hdr2ldr(rendered_image)
            elif tone_mapping == "hdr2ldr_srgb":
                rendered_image = linear2srgb(hdr2ldr(rendered_image))
            elif tone_mapping == "reinhard":
                # reinhard tone mapping
                rendered_image = (rendered_image) / (1 + rendered_image)

        if gamma_correction is True:
            # gamma correction 
            rendered_image = torch.pow(rendered_image, (1.0 / 2.2))

        if color_clamp is True:
            rendered_image = torch.clamp(rendered_image, 0, 1)

        ret = {
            "comp_rgb":    rendered_image.permute(1, 2, 0),  # [H, W, 3]
            "comp_rgb_bg": bg_color,
            "comp_mask":   rendered_alpha.permute(1, 2, 0),
            "comp_depth":  rendered_depth.permute(1, 2, 0),
            "comp_normal": rendered_normal.permute(1, 2, 0),
            "comp_material": rendered_material.permute(1, 2, 0),
            "comp_diffuse":  rendered_diffuse.permute(1, 2, 0),
            "comp_specular": rendered_specular.permute(1, 2, 0),
        }

        if gs.occlusion is not None:
            ret["vert_occlusion"] = gs.occlusion

        if diffuse is not None:
            ret["vert_diffuse"]  = diffuse
            ret["vert_specular"] = specular

        if diffuse2 is not None:
            ret["vert_diffuse2"] = diffuse2
            ret["vert_specular2"]= specular2

        return ret
            
    # used
    def animate_gs_model(self, gs_attr: GaussianModel, query_points, flame_data, debug=False):
        """
        query_points: [N, 3]
        """
        device = gs_attr.xyz.device
        if debug:
            N = gs_attr.xyz.shape[0]
            gs_attr.xyz = torch.ones_like(gs_attr.xyz) * 0.0
            
            rotation = matrix_to_quaternion(torch.eye(3).float()[None, :, :].repeat(N, 1, 1)).to(device) # constant rotation
            opacity = torch.ones((N, 1)).float().to(device) # constant opacity

            gs_attr.opacity = opacity
            gs_attr.rotation = rotation
            # gs_attr.scaling = torch.ones_like(gs_attr.scaling) * 0.05
            # print(gs_attr.shs.shape)

        with torch.autocast(device_type=device.type, dtype=torch.float32):
            # mean_3d = query_points + gs_attr.xyz  # [N, 3]
            mean_3d = gs_attr.xyz  # [N, 3]
            
            num_view = flame_data["expr"].shape[0]  # [Nv, 100]
            mean_3d = mean_3d.unsqueeze(0).repeat(num_view, 1, 1)  # [Nv, N, 3]
            query_points = query_points.unsqueeze(0).repeat(num_view, 1, 1)

            if self.teeth_bs_flag:
                expr = torch.cat([flame_data['expr'], flame_data['teeth_bs']], dim=-1)
            else:
                expr = flame_data["expr"]
            # print(flame_data["expr"].shape, expr.shape, num_view)
            ret = self.flame_model.animation_forward(v_cano=mean_3d,
                                                shape=flame_data["betas"].repeat(num_view, 1),
                                                expr=expr,
                                                rotation=flame_data["rotation"],
                                                neck=flame_data["neck_pose"],
                                                jaw=flame_data["jaw_pose"],
                                                eyes=flame_data["eyes_pose"],
                                                translation=flame_data["translation"],
                                                zero_centered_at_root_node=False,
                                                return_landmarks=False,
                                                return_verts_cano=False,
                                                # static_offset=flame_data['static_offset'].to('cuda'),
                                                static_offset=None,
                                                )
            mean_3d = ret["animated"]
            
        gs_attr_list = []                                                                  
        for i in range(num_view):
            shader_type = self.render_config.get("shader_type")
            dynamic_nrm = self.render_config.get("dynamic_nrm")
            # print(self.render_config)
            if shader_type == "default":
                gs_attr_copy = GaussianModel(xyz=mean_3d[i],
                                        opacity=gs_attr.opacity, 
                                        rotation=gs_attr.rotation, 
                                        scaling=gs_attr.scaling,
                                        shs=gs_attr.shs,
                                        offset=gs_attr.offset) # [N, 3]
            elif shader_type in ["vertex_ibl", "vertex_sh2", "vertex_grt", "vertex_grt_ao", "vertex_pbr_rand"]:
                if gs_attr.normal is not None:
                    T      = ret["skinning_T"][i]
                    normal = gs_attr.normal

                    if dynamic_nrm:
                        ori_3d = gs_attr.xyz  # [N, 3]
                        new_3d = mean_3d[i]

                        faces    = self.flame_model.faces_up
                        # face_uvs = self.flame_model.faces_up

                        ori_vf, new_vf = ori_3d[faces], new_3d[faces]
                        face_uvs = self.flame_model.verts_uvs_up[self.flame_model.textures_idx_up]

                        # print(ori_vf.shape, new_vf.shape, face_uvs.shape)
                        
                        # ori_fn= kaolin.ops.mesh.face_normals(ori_vf[None])
                        # new_fn= kaolin.ops.mesh.face_normals(new_vf[None])
                        # print(faces.shape, ori_fn.shape, new_fn.shape)
                        # ori_n = kaolin.ops.mesh.compute_vertex_normals(faces, ori_fn).squeeze(0)
                        # new_n = kaolin.ops.mesh.compute_vertex_normals(faces, new_fn).squeeze(0)
                        ori_n = vertex_normal(ori_3d[None], faces).squeeze(0)
                        new_n = vertex_normal(new_3d[None], faces).squeeze(0)

                        ori_t = kaolin.ops.mesh.vertex_tangents(faces, ori_vf, face_uvs, ori_n)
                        new_t = kaolin.ops.mesh.vertex_tangents(faces, new_vf, face_uvs, new_n)

                        ori_t, new_t = F.normalize(ori_t, dim=-1), F.normalize(new_t, dim=-1)

                        ori_b = torch.cross(ori_t, ori_n, dim=-1) # z point up
                        new_b = torch.cross(new_t, new_n, dim=-1) # z point up

                        ori_tbn = torch.stack([ori_t, ori_b, ori_n], dim=-1) # V,3,3
                        new_tbn = torch.stack([new_t, new_b, new_n], dim=-1) # V,3,3
                        # print(ori_tbn.shape, new_tbn.shape)

                        # ver_vf = self.flame_model.v_template_up[faces]
                        # ver_fn = kaolin.ops.mesh.face_normals(ver_vf[None])
                        # print(faces.shape, ver_fn.shape)
                        # noraml = kaolin.ops.mesh.compute_vertex_normals(faces, ver_fn).squeeze(0)
                        # normal = vertex_normal(self.flame_model.v_template_up[None], faces).squeeze(0)
                        normal = torch.einsum("nkj,nji,ni->nk", new_tbn, ori_tbn.transpose(1, 2), normal)

                        # print(T.shape, normal.shape)
                        # normal = torch.einsum("nij,nj->ni", T[:,:3,:3], normal)   # assuming normal is a static appearance attribute
                        # print("normal", normal.shape, gs_attr.normal.shape)

                # diffuse, specular = self.ibl_shader.vertex_shading(env_map, material.unsqueeze(1), normal_dir.unsqueeze(1), view_dir.unsqueeze(1))
                #     return diffuse.squeeze(1), specular.squeeze(1)

                gs_attr_copy = GaussianModel(xyz=mean_3d[i],
                                        opacity=gs_attr.opacity, 
                                        rotation=gs_attr.rotation, 
                                        scaling=gs_attr.scaling,
                                        shs=gs_attr.shs,
                                        offset=gs_attr.offset,
                                        # === NEW Attr ====
                                        roughness= gs_attr.roughness,
                                        metallic = gs_attr.metallic,
                                        occlusion= gs_attr.occlusion,
                                        normal   = normal,
                                        ) # [N, 3]
            gs_attr_list.append(gs_attr_copy)
        
        return gs_attr_list
        
    # used
    def forward_gs_attr(self, x, query_points, point_normal, flame_data, debug=False, x_fine=None, vtx_sym_idxs=None):
        """
        x: [N, C] Float[Tensor, "Np Cp"],
        query_points: [N, 3] Float[Tensor, "Np 3"]        
        """
        device = x.device
        if self.mlp_network_config is not None:
            x = self.mlp_net(x)
            if x_fine is not None:
                x_fine = self.mlp_net(x_fine)
        gs_attr: GaussianModel = self.gs_net(x, query_points, point_normal, x_fine, vtx_sym_idxs=vtx_sym_idxs)
        return gs_attr
            
    # used
    def get_query_points(self, flame_data, device):
        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=torch.float32):
                # print(flame_data["betas"].shape, flame_data["face_offset"].shape, flame_data["joint_offset"].shape)
                # positions, _, transform_mat_neutral_pose = self.flame_model.get_query_points(flame_data, device=device)  # [B, N, 3]
                positions = self.flame_model.get_cano_verts(shape_params=flame_data["betas"])  # [B, N, 3]
                # print(f"positions shape:{positions.shape}")
                
        return positions, flame_data
    
    # used
    def query_latent_feat(self,
                          positions: Float[Tensor, "*B N1 3"],
                          flame_data,
                          latent_feat: Float[Tensor, "*B N2 C"],
                          extra_info):
        device = latent_feat.device
        if self.skip_decoder:
            gs_feats = latent_feat
            assert positions is not None
        else:
            assert positions is None
            if positions is None:
                positions, flame_data = self.get_query_points(flame_data, device)

            with torch.autocast(device_type=device.type, dtype=torch.float32):
                pcl_embed = self.pcl_embed(positions)
                gs_feats = pcl_embed

        return gs_feats, positions, flame_data

    def forward_single_batch(
        self,
        gs_list: list[GaussianModel],
        c2ws: Float[Tensor, "Nv 4 4"],
        intrinsics: Float[Tensor, "Nv 4 4"],
        height: int,
        width: int,
        background_color: Optional[Float[Tensor, "Nv 3"]],
        debug: bool=False,
    ):
        out_list = []
        self.device = gs_list[0].xyz.device
        for v_idx, (c2w, intrinsic) in enumerate(zip(c2ws, intrinsics)):
            out_list.append(self.forward_single_view(
                                gs_list[v_idx], 
                                Camera.from_c2w(c2w, intrinsic, height, width),
                                background_color[v_idx], 
                            ))
        
        out = defaultdict(list)
        for out_ in out_list:
            for k, v in out_.items():
                out[k].append(v)
        out = {k: torch.stack(v, dim=0) for k, v in out.items()}
        out["3dgs"] = gs_list

        return out

    def get_sing_batch_smpl_data(self, smpl_data, bidx):
        smpl_data_single_batch = {}
        for k, v in smpl_data.items():
            smpl_data_single_batch[k] = v[bidx]  # e.g. body_pose: [B, N_v, 21, 3] -> [N_v, 21, 3]
            if k == "betas" or (k == "joint_offset") or (k == "face_offset"):
                smpl_data_single_batch[k] = v[bidx:bidx+1]  # e.g. betas: [B, 100] -> [1, 100]
        return smpl_data_single_batch
    
    def get_single_view_smpl_data(self, smpl_data, vidx):
        smpl_data_single_view = {}        
        for k, v in smpl_data.items():
            assert v.shape[0] == 1
            if k == "betas" or (k == "joint_offset") or (k == "face_offset") or (k == "transform_mat_neutral_pose"):
                smpl_data_single_view[k] = v  # e.g. betas: [1, 100] -> [1, 100]
            else:
                smpl_data_single_view[k] = v[:, vidx: vidx + 1]  # e.g. body_pose: [1, N_v, 21, 3] -> [1, 1, 21, 3]
        return smpl_data_single_view
            
    # used
    def forward_gs(self, 
        gs_hidden_features: Float[Tensor, "B Np Cp"],
        query_points: Float[Tensor, "B Np_q 3"],
        point_normal: Float[Tensor, "B Np_q 3"],
        flame_data,  # e.g., body_pose:[B, Nv, 21, 3], betas:[B, 100]
        additional_features: Optional[dict] = None,
        debug: bool = False,
        **kwargs):
                
        batch_size = gs_hidden_features.shape[0]
        
        query_gs_features, query_points, flame_data = self.query_latent_feat(query_points, flame_data, gs_hidden_features,
                                                                             additional_features)

        gs_model_list = []
        all_query_points = []
        for b in range(batch_size):
            all_query_points.append(query_points[b:b+1, :])
            if isinstance(query_gs_features, dict):
                ret_gs = self.forward_gs_attr(query_gs_features["coarse"][b], query_points[b], None, debug, 
                                                x_fine=query_gs_features["fine"][b], vtx_sym_idxs=None)
            else:
                ret_gs = self.forward_gs_attr(query_gs_features[b], query_points[b], point_normal[b], None, debug, vtx_sym_idxs=None)

            gs_model_list.append(ret_gs)

        query_points = torch.cat(all_query_points, dim=0)
        return gs_model_list, query_points, flame_data, query_gs_features

    def forward_res_refine_gs(self, 
        gs_hidden_features: Float[Tensor, "B Np Cp"],
        query_points: Float[Tensor, "B Np_q 3"],
        flame_data,  # e.g., body_pose:[B, Nv, 21, 3], betas:[B, 100]
        additional_features: Optional[dict] = None,
        debug: bool = False,
        gs_raw_attr_list: list = None,
        **kwargs):
                
        batch_size = gs_hidden_features.shape[0]
        
        query_gs_features, query_points, flame_data = self.query_latent_feat(query_points, flame_data, gs_hidden_features,
                                                                             additional_features)

        gs_model_list = []
        for b in range(batch_size):
            gs_model = self.gs_refine_net(query_gs_features[b], query_points[b], x_fine=None, gs_raw_attr=gs_raw_attr_list[b])
            gs_model_list.append(gs_model)
        return gs_model_list, query_points, flame_data, query_gs_features

    def forward_animate_gs(self, gs_model_list, query_points, flame_data, c2w, intrinsic, height, width,
                           background_color, debug=False):
        batch_size = len(gs_model_list)
        out_list = []

        for b in range(batch_size):
            gs_model = gs_model_list[b]
            query_pt = query_points[b]
            animatable_gs_model_list: list[GaussianModel] = self.animate_gs_model(gs_model,
                                                                                  query_pt,
                                                                                  self.get_sing_batch_smpl_data(flame_data, b),
                                                                                  debug=debug)
            assert len(animatable_gs_model_list) == c2w.shape[1]
            out_list.append(self.forward_single_batch(
                animatable_gs_model_list,
                c2w[b],
                intrinsic[b],
                height, width,
                background_color[b] if background_color is not None else None, 
                debug=debug))
            
        out = defaultdict(list)
        for out_ in out_list:
            for k, v in out_.items():
                out[k].append(v)
        for k, v in out.items():
            if isinstance(v[0], torch.Tensor):
                out[k] = torch.stack(v, dim=0)
            else:
                out[k] = v
                
        render_keys = ["comp_rgb", "comp_mask", "comp_depth"]
        for key in render_keys:
            out[key] = rearrange(out[key], "b v h w c -> b v c h w")
        
        return out

    def project_single_view_feats(self, img_vtx_ids, feats, nv, inter_feat=True):
        b, h, w, k = img_vtx_ids.shape
        c, ih, iw = feats.shape
        vtx_ids = img_vtx_ids
        if h != ih or w != iw:
            if inter_feat:
                feats = torch.nn.functional.interpolate(
                    rearrange(feats, "(b c) h w -> b c h w", b=1).float(), (h, w)
                ).squeeze(0)
                vtx_ids = rearrange(vtx_ids, "b (c h) w k -> (b k) c h w", c=1).long().squeeze(1)
            else:
                vtx_ids = torch.nn.functional.interpolate(
                    rearrange(vtx_ids, "b (c h) w k -> (b k) c h w", c=1).float(), (ih, iw), mode="nearest"
                ).long().squeeze(1)
        else:
            vtx_ids = rearrange(vtx_ids, "b h w k -> (b k) h w", b=1).long()
        vis_mask = vtx_ids > 0
        vtx_ids = vtx_ids[vis_mask]  # n
        vtx_ids = repeat(vtx_ids, "n -> n c", c=c)

        feats = repeat(feats, "c h w -> k h w c", k=k).to(vtx_ids.device)
        feats = feats[vis_mask, :] # n, c

        sums = torch.zeros((nv, c), dtype=feats.dtype, device=feats.device)
        counts = torch.zeros((nv), dtype=torch.int64, device=feats.device)

        sums.scatter_add_(0, vtx_ids, feats)
        one_hot = torch.ones_like(vtx_ids[:, 0], dtype=torch.int64).to(feats.device)
        counts.scatter_add_(0, vtx_ids[:, 0], one_hot)
        clamp_counts = counts.clamp(min=1)
        mean_feats = sums / clamp_counts.view(-1, 1) 
        return mean_feats
    
    def forward(self, 
        gs_hidden_features: Float[Tensor, "B Np Cp"],
        query_points: Float[Tensor, "B Np 3"],
        flame_data,  # e.g., body_pose:[B, Nv, 21, 3], betas:[B, 100]
        c2w: Float[Tensor, "B Nv 4 4"],
        intrinsic: Float[Tensor, "B Nv 4 4"],
        height,
        width,
        additional_features: Optional[Float[Tensor, "B C H W"]] = None,
        background_color: Optional[Float[Tensor, "B Nv 3"]] = None,
        debug: bool = False,
        **kwargs):
        
        # need shape_params of flame_data to get querty points and get "transform_mat_neutral_pose"
        gs_model_list, query_points, flame_data, query_gs_features = self.forward_gs(gs_hidden_features, query_points, flame_data=flame_data,
                                                                      additional_features=additional_features, debug=debug)
        
        out = self.forward_animate_gs(gs_model_list, query_points, flame_data, c2w, intrinsic, height, width, background_color, debug)
        
        return out
    
    def get_background_image(self, env_map, ray_dir):
        bg_im = self.ibl_shader.get_background_image(env_map, ray_dir)
        if self.bg_img_head is not None:
            return self.bg_img_head(bg_im.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        else:
            return bg_im

class LAMDecoder(nn.Module):
    def __init__(self, 
        shader_type = "default", # ["default", "vertex_ibl", "vertex_grt", "vertex_ibl_grt", "vertex_sh2"]
        normal_type = "none",    # ["none", "z", "pred"]      normal for primitive
        dynamic_nrm = False,     # [False, True]      normal for primitive
        head_type   = "default", # ["default", "mlp"]

        **render_kwargs
    ):
        super().__init__()

        transformer_config = TransformerConfig()
        transformer_config.input_size          = 1024
        transformer_config.hidden_size         = 1024
        transformer_config.num_attention_heads = 16
        transformer_config.num_hidden_layers   = 10
    
        self.pcl_embed   = PointEmbed(dim=1024)
        self.transformer = LAMTransformer(transformer_config)
        # self.renderer    = GS3DRenderer()

        # occlusion_type = "none",  # ["none", "static"]
        # dual_specular_lobe = False,
        # skin_moe           = False,

        # energy_compensation = True,
        # mix_f0              = True,

        render_config = {
            "shader_type": shader_type,
            "normal_type": normal_type,
            "dynamic_nrm": dynamic_nrm,
            "head_type":   head_type,
            # "occlusion_type": occlusion_type,
            # "dual_specular_lobe": dual_specular_lobe,
            # "skin_moe":           skin_moe,
            # "energy_compensation":energy_compensation,
            # "mix_f0":             mix_f0,
        }
        render_config.update(render_kwargs)

        # self.envmap_predictor = EnvmapPredictor(64, 3, patch_size=4)

        self.renderer = GS3DRenderer(human_model_path=os.path.join(LAM_ROOT, "model_zoo/human_parametric_models"),
                                     subdivide_num=1,
                                     smpl_type="flame",
                                     feat_dim=1024,
                                     query_dim=1024,
                                     use_rgb=True,
                                     sh_degree=3,
                                     mlp_network_config={
                                      "activation": "silu",
                                      "n_hidden_layers": 2,
                                      "n_neurons": 512
                                    },
                                     xyz_offset_max_step=0.2,
                                     clip_scaling=0.01,
                                     shape_param_dim=10,
                                     expr_param_dim=10,
                                    #  scale_sphere=kwargs.get("scale_sphere", False),
                                    #  fix_opacity=fix_opacity,
                                    #  fix_rotation=fix_rotation,
                                    #  skip_decoder=skip_decoder,
                                    #  decode_with_extra_info=kwargs.get("decode_with_extra_info", None),
                                    #  gradient_checkpointing=self.gradient_checkpointing,
                                    #  add_teeth=kwargs.get("add_teeth", True),
                                    #  teeth_bs_flag=kwargs.get("teeth_bs_flag", False),
                                    #  oral_mesh_flag=kwargs.get("oral_mesh_flag", False),
                                    #  use_mesh_shading=kwargs.get('use_mesh_shading', False),
                                    #  render_rgb=kwargs.get("render_rgb", True),
                                     add_teeth=False,
                                     skip_decoder=True,  # True for e2e_flame
                                     render_config = render_config
                                     )
    
    def forward(self, image_feats, query_points):

        x = self.pcl_embed(query_points) # [B, L, D]
        x = self.transformer(
            x,
            cond=image_feats,
            mod=None,
        )

        return x
    
    def decode_image_feature(self, image_feat, flame_params):
        query_points, flame_params = self.renderer.get_query_points(flame_params,
                                                                    device=image_feat.device)
        
        point_normal = vertex_normal(query_points, self.renderer.flame_model.faces_up) # shape offset only
        
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
            point_feat = self(image_feat, query_points)
        
        gs_model_list, query_points, flame_params, _ = self.renderer.forward_gs(gs_hidden_features=point_feat,
                                                query_points=query_points, point_normal=point_normal,
                                                flame_data=flame_params,)
        
        # envmap = self.envmap_predictor(image_feat)
        
        ret_dict = {
            "query_points":  query_points,
            "point_normal":  point_normal,
            "point_feat":    point_feat,
            "gs_model_list": gs_model_list,
            # "env_map":       envmap
        }

        return ret_dict
    
    def render_animate_gs(self, decoded, flame_params, c2w, K, H=512, W=512, save_animated=False):
        # decoded: BS
        # flame_params: (BS, N_drive)
        # c2w: (BS, N_drive, 4, 4)
        # K:   (BS, N_drive, 4, 4)

        gs_model  = decoded["gs_model_list"]
        query_pnt = decoded["query_points"]
        query_nrm = decoded["point_normal"]
        env_map   = decoded["env_map"]

        # print(len(gs_model), len(query_pnt))

        BS = len(gs_model)

        device = query_pnt.device
        
        bg_color = torch.ones(3, device=device)
        ret_dict = defaultdict(list)

        ani_gs_list = []
        vertex_list = []
        for bi in range(BS):
            sample_params = {k:v[bi] for k, v in flame_params.items()}

            # for k, v in sample_params.items():
            #     print(bi, k, v.shape)
            sample_params["betas"] = sample_params["betas"][:1]

            animated_gs = self.renderer.animate_gs_model(gs_model[bi], query_pnt[bi], sample_params)

            if save_animated is True:
                ani_gs_list.append(animated_gs)

            # print("animated_gs", len(animated_gs))

            NV = len(animated_gs)

            for vi in range(NV):
                vertex_list.append(animated_gs[vi].xyz)
                render_res  = self.renderer.forward_single_view(animated_gs[vi], Camera.from_c2w(c2w[bi,vi], K[bi,vi], H, W), bg_color, env_map[bi])

                for k, v in render_res.items():
                    ret_dict[k].append(v)

        for k, v in ret_dict.items():
            if isinstance(v[0], torch.Tensor):
                ret_dict[k] = torch.stack(v, dim=0)
            else:
                ret_dict[k] = v
        
        image    = ret_dict["comp_rgb"]
        alpha    = ret_dict["comp_mask"]
        depth    = ret_dict["comp_depth"]
        normal   = ret_dict["comp_normal"]
        material = ret_dict["comp_material"]
        diffuse  = ret_dict["comp_diffuse"]
        specular = ret_dict["comp_specular"]

        # normal = image
        aux = {
            "gs_attr":  ani_gs_list,
            "material": material,
            "diffuse":  diffuse,
            "specular": specular,
            "vertex":   torch.stack(vertex_list, dim=0),
            # "triangle": self.renderer.flame_model.faces_up,
        }
        if "vert_diffuse" in ret_dict:
            aux["vert_diffuse"] = ret_dict["vert_diffuse"]
        if "vert_diffuse2" in ret_dict:
            aux["vert_diffuse2"] = ret_dict["vert_diffuse2"]
        if "vert_occlusion" in ret_dict:
            aux["vert_occlusion"] = ret_dict["vert_occlusion"]
        if "vert_specular" in ret_dict:
            aux["vert_specular"] = ret_dict["vert_specular"]
        if "vert_specular2" in ret_dict:
            aux["vert_specular2"] = ret_dict["vert_specular2"]

        return image, alpha, depth, normal, aux

class EnvNetwork(nn.Module):
    def __init__(self, resolution=(64, 64), output_type="env_map", d_model=128, n_layer=4, n_dir=0, root_pose_cond=False, ignore_cam_position=False, predictor="default",
                 freeze_encoder=True):
        super().__init__()

        self.image_encoder    = DinoEncoder(name="DINOv3-B16", quantize=freeze_encoder)
        if ignore_cam_position:
            self.rec_condition    = nn.Sequential(
                nn.Linear(25, 1024),
                nn.SiLU(),
                nn.Linear(1024, 4*self.image_encoder.width)
            )
        else:
            self.rec_condition    = nn.Sequential(
                nn.Linear(32, 1024),
                nn.SiLU(),
                nn.Linear(1024, 4*self.image_encoder.width)
            )
        
        self.predictor = predictor
        if self.predictor == "default":
            self.envmap_predictor = EnvmapPredictor(
                resolution, 3, patch_size=4, input_width=self.image_encoder.width, 
                d_model=d_model, n_layer=n_layer, n_dir=n_dir)
        elif self.predictor in ["dir_light", "dir_normal"]:
            self.envmap_predictor = DirEnvmapPredictor(
                resolution, 3, patch_size=4, input_width=self.image_encoder.width, 
                d_model=d_model, n_layer=n_layer, n_dir=n_dir)

        self.root_pose_cond      = root_pose_cond
        self.ignore_cam_position = ignore_cam_position

        # self.normal_predictor = nn.Sequential(
        #     nn.Linear(input_width, 1024),
        #     nn.SiLU(),
        #     nn.Linear(1024, 2),
        #     nn.Tanh()
        # )

        # self.output_type = output_type

        # if output_type == "sh2":
        #     self.sh2_predictor = nn.Linear(64*64*3, 27)
        # else:
        #     self.sh2_preditor = None
    
    def forward(self, image, recon_params):
        image_feat = self.image_encoder(image)
        # image_feat = image_feat.clone().requires_grad_(True)

        if self.root_pose_cond is True:
            m2v            = recon_params["m2v"].clone()
            m2v[:, :3, :3] = recon_params["m2v"][:, :3, :3] @ batch_rodrigues(recon_params["rotation"])
            ndc            = recon_params["ndc"]
        else:
            m2v            = recon_params["m2v"].clone()
            ndc            = recon_params["ndc"]
        
        if self.ignore_cam_position:
            m2v = m2v[:, :3, :3]

        condition  = torch.cat([m2v.flatten(1), ndc.flatten(1)], dim=-1) # .expand(len(image_feat), -1)

        cond_feat  = self.rec_condition(condition).unflatten(-1, (-1, image_feat.size(-1)))

        if self.training:
            keep       = (torch.rand(len(cond_feat), 1, 1, device=cond_feat.device) < 0.8).float()
            # print("envnet training", cond_feat.shape, keep.shape)
            cond_feat  = cond_feat * keep

        # print(image_feat.shape, cond_feat.shape)

        ret = {}
        if self.predictor == "default":
            image_feat = torch.cat([image_feat, cond_feat], dim=1)
            envmap     = self.envmap_predictor(image_feat)
            
            ret["env_map"] = envmap

        elif self.predictor == "dir_light":
            h, w = image.size(1) // 16, image.size(2) // 16

            m2v               = recon_params["m2v"].clone()
            m2v[:, :3, :3]    = recon_params["m2v"][:, :3, :3] @ batch_rodrigues(recon_params["rotation"])
            vis_ori, vis_dir  = get_primary_ray(m2v, ndc, H=h, W=w)
            vis_dir           = F.normalize(vis_dir, dim=-1)

            envmap, in_dir = self.envmap_predictor(image_feat)
            in_dir         = in_dir.unflatten(1, (h, w))
            normal         = F.normalize(vis_dir + in_dir, dim=-1)

            ret["env_map"] = envmap
            ret["env_nrm"] = normal

        elif self.predictor == "dir_normal":
            h, w = image.size(1) // 16, image.size(2) // 16

            m2v               = recon_params["m2v"].clone()
            m2v[:, :3, :3]    = recon_params["m2v"][:, :3, :3] @ batch_rodrigues(recon_params["rotation"])
            vis_ori, vis_dir  = get_primary_ray(m2v, ndc, H=h, W=w)
            vis_dir           = F.normalize(vis_dir, dim=-1)

            envmap, normal = self.envmap_predictor(image_feat, vis_dir.flatten(1, 2))

            ret["env_map"] = envmap
            ret["env_nrm"] = normal.unflatten(1, (h, w))
        
        return ret

def get_env_map2sh_weight(res):
    H, W = res
    def eval_sh2(normals):
        #, locals:Dict[str, torch.Tensor]={}):
        '''
            normals:  [bs, N, 3]
            sh_coeff: [bs, 9, 3]
        '''

        pi = np.pi
        constant_factor = torch.as_tensor([
            0.5 * math.sqrt(1/pi),

            0.5 * math.sqrt(3/pi), 0.5 * math.sqrt(3/pi),
            0.5 * math.sqrt(3/pi),

            0.5 * math.sqrt(15/pi), 0.5 * math.sqrt(15/pi),
            0.25 * math.sqrt(5/pi),
            0.5 * math.sqrt(15/pi), 0.25 * math.sqrt(15/pi),
            ], dtype=torch.float32)

        x, y, z = normals.unbind(-1)
        sh = torch.stack([
            x * 0. + 1., 

            y, z,
            x,  
            
            x * y, y * z,
            3 * (z ** 2) - 1,
            x * z, x ** 2 - y ** 2, 
            ],
            dim=1)  # [bs, 9, N]
        sh = sh * constant_factor[None, :, None]   # [bs, 9, N]
        return sh

    # u, v = torch.meshgrid(
    #     torch.linspace(0, 1, H, dtype=torch.float32),
    #     torch.linspace(0, 1, W, dtype=torch.float32)
    # )
    v, u = torch.meshgrid(
        torch.linspace(0, 1, H, dtype=torch.float32),
        torch.linspace(0, 1, W, dtype=torch.float32)
    )

    uv = torch.stack([u, v], dim=-1)

    # erp1_uv2dir
    u, v = torch.tensor_split(uv, 2, dim=-1)
    phi = (u - 0.5) * 2*torch.pi
    the = v * torch.pi

    cos_phi, sin_phi = map(lambda f:f(phi), [torch.cos, torch.sin])
    cos_the, sin_the = map(lambda f:f(the), [torch.cos, torch.sin])

    x = sin_the * cos_phi
    y = cos_the
    z = sin_the * sin_phi

    # weight
    delta_theta = torch.pi / H
    delta_phi   = 2 * torch.pi / W
    solid_angles = (sin_the * delta_theta * delta_phi).reshape(1, -1)

    normal = torch.cat([x, y, z], dim=-1).flatten(0, 1)[None] # 1,64x64,3
    normal = F.normalize(normal, dim=-1)

    sh_val = eval_sh2(normal).transpose(1, 2) # 1,64x64,9

    weight = solid_angles.reshape(1, -1, 1) * sh_val

    return weight[0].transpose(0, 1) # 9,64x64

# @torch_compile_or_jit
def shading_SH2(normals, sh_coeff):
    #, locals:Dict[str, torch.Tensor]={}):
    '''
        normals:  [bs, N, 3]
        sh_coeff: [bs, 9, 3]
    '''

    pi = np.pi
    # np.sqrt will cause jit.script fail
    # constant_factor = torch.as_tensor(
    # [1 / math.sqrt(4 * pi), ((2 * pi) / 3) * (math.sqrt(3 / (4 * pi))), ((2 * pi) / 3) * (math.sqrt(3 / (4 * pi))), \
    #  ((2 * pi) / 3) * (math.sqrt(3 / (4 * pi))), (pi / 4) * (3) * (math.sqrt(5 / (12 * pi)))
    #  (pi / 4) * (3) * (math.sqrt(5 / (12 * pi))), \
    #  (pi / 4) * (3) * (math.sqrt(5 / (12 * pi))), (pi / 4) * (3 / 2) * (math.sqrt(5 / (12 * pi))),
    #  (pi / 4) * (1 / 2) * (math.sqrt(5 / (4 * pi)))], dtype=torch.float32, device=normals.device)
    # # constant_factor = locals.get("constant_factor", constant_factor.to(normals.device))
    # # locals["constant_factor"] = constant_factor
    # # constant_factor = constant_factor.to(normals.device)

    # x, y, z = normals.unbind(-1)
    # sh = torch.stack([
    #     x * 0. + 1., x, y, \
    #     z,  x * y, x * z,
    #     y * z, x ** 2 - y ** 2, 3 * (z ** 2) - 1
    #     ],
    #     dim=1)  # [bs, 9, N]

    constant_factor = torch.as_tensor([
        0.5 * math.sqrt(1/pi),

        0.5 * math.sqrt(3/pi), 0.5 * math.sqrt(3/pi),
        0.5 * math.sqrt(3/pi),

        0.5 * math.sqrt(15/pi), 0.5 * math.sqrt(15/pi),
        0.25 * math.sqrt(5/pi),
        0.5 * math.sqrt(15/pi), 0.25 * math.sqrt(15/pi),
        ], dtype=torch.float32)

    x, y, z = normals.unbind(-1)
    sh = torch.stack([
        x * 0. + 1., 

        y, z,
        x,  
        
        x * y, y * z,
        3 * (z ** 2) - 1,
        x * z, x ** 2 - y ** 2, 
        ],
        dim=1)  # [bs, 9, N]
    sh = sh * constant_factor[None, :, None]   # [bs, 9, N]

    shading = torch.einsum("bkc,bkn->bnc", sh_coeff, sh)
    return shading

class ShadingNetBase(nn.Module):
    def __init__(self):
        super().__init__()

        pi = np.pi

        constant_factor = torch.as_tensor([
            0.5 * math.sqrt(1/pi),

            0.5 * math.sqrt(3/pi), 0.5 * math.sqrt(3/pi),
            0.5 * math.sqrt(3/pi),

            0.5 * math.sqrt(15/pi), 0.5 * math.sqrt(15/pi),
            0.25 * math.sqrt(5/pi),
            0.5 * math.sqrt(15/pi), 0.25 * math.sqrt(15/pi),
            ], dtype=torch.float32)

        self.register_buffer("sh_constant_factor", constant_factor)
    
    def get_sh(self, normal, sh_coeff):
        #, locals:Dict[str, torch.Tensor]={}):
        '''
            normals:  [bs, N, 3]
            sh_coeff: [bs, 9, 3]
        '''

        # constant_factor = locals.get("constant_factor", constant_factor.to(normals.device))
        # locals["constant_factor"] = constant_factor
        # constant_factor = constant_factor.to(normals.device)

        x, y, z = normal.unbind(-1)
        sh = torch.stack([
            x * 0. + 1., 

            y, z,
            x,  
            
            x * y, y * z,
            3 * (z ** 2) - 1,
            x * z, x ** 2 - y ** 2, 
            ],
            dim=1)  # [bs, 9, N]

        shading = torch.einsum("bkc,bkn,k->bnc", sh_coeff, sh, self.sh_constant_factor)
        return shading

class SH2Lighting(ShadingNetBase):
    def __init__(self):
        super().__init__()

    # def forward(self, light_code, b_alpha, b_albedo, b_normal, b_depth, m2v, ndc, ray):
    def forward(self, light_code, b_albedo, b_normal):
        shade = self.get_sh(b_normal, light_code).relu()
        # shade = shade.reshape(b_normal.shape)
        image = b_albedo[..., :3] * shade # / torch.pi
        return image