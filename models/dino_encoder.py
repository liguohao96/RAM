import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = os.path.abspath(os.path.join(__file__, "..", ".."))

sys.path.insert(0, ROOT)
from utils import chunk_fn
sys.path.pop(0)

class DinoEncoder(nn.Module):
    def __init__(self, name="DINOv2-B14", img_resolution=512, quantize=True):
        super().__init__()

        if name.startswith("DINOv2"):
            vit_name = name.split("-")[1].lower()
            sub_name = f"dinov2_vit{vit_name}"

            # encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', source='local', pretrained=False)
            # encoder = torch.hub.load('models/dinov2', 'dinov2_vitb14', source='local', pretrained=False)
            # encoder.load_state_dict(torch.load(os.path.join(ROOT, "Data/Models/DINOv2", "dinov2_vitb14_pretrain.pth")))

            encoder = torch.hub.load('models/dinov2', sub_name, source='local', pretrained=False)
            encoder.load_state_dict(torch.load(os.path.join(ROOT, "Data/Models/DINOv2", f"{sub_name}_pretrain.pth"), map_location="cpu"))

            # copy from https://github.com/sihyun-yu/REPA/blob/67f714503e3892f993844aab088ffc5791c92613/utils.py#L89
            import timm
            del encoder.head
            patch_resolution = 16 * (img_resolution // 256)
            encoder.pos_embed.data = timm.layers.pos_embed.resample_abs_pos_embed(
                encoder.pos_embed.data, [patch_resolution, patch_resolution],
            )
            encoder.head = torch.nn.Identity()
            encoder.eval()

            # from dinov2.models.vision_transformer import vit_small, vit_base, vit_large 
            # # def vit_small(patch_size=16, num_register_tokens=0, **kwargs):

            # model = vit_base(
            #     patch_size=14,
            #     img_size=518,
            #     # img_size=(7*img_resolution//8),
            #     # init_values=1.0,
            #     # block_chunks=0
            # )
            # model.load_state_dict(torch.load(os.path.join(ROOT, "Data/Models/DINOv2", "dinov2_vits14_pretrain.pth")))

            self.dinov2 = torch.ao.quantization.convert(encoder)
            # self.dinov2 = encoder.to(torch.bfloat16)
        elif name.startswith("DINOv3"):
            try:
                from torch.amp import custom_fwd, custom_bwd
            except:
                import torch.amp as torch_amp
                def make_decorator(*args, **kwargs):
                    def decorator(func):
                        return func
                    return decorator
                torch_amp.custom_fwd = make_decorator
                torch_amp.custom_bwd = make_decorator

            vit_name = name.split("-")[1].lower()
            sub_name = f"dinov3_vit{vit_name}"

            hash = {"b16": "73cec8be", "l16": "8aa4cbdd", "h16plus": "7c1da9a5"}[vit_name]
            
            wgt_file= os.path.join(ROOT, "Data/Models/DINOv3", f"{sub_name}_pretrain_lvd1689m-{hash}.pth")
            encoder = torch.hub.load("models/dinov3", sub_name, source='local', pretrained=False)
            encoder.load_state_dict(torch.load(wgt_file, map_location="cpu"))

            encoder.head = torch.nn.Identity()
            encoder.eval()

            if quantize:
                self.dinov3 = torch.ao.quantization.convert(encoder)
            else:
                self.dinov3 = encoder

        self.quantize = quantize

        IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
        IMAGENET_DEFAULT_STD  = (0.229, 0.224, 0.225)

        self.register_buffer("mean", torch.as_tensor(IMAGENET_DEFAULT_MEAN))
        self.register_buffer("std",  torch.as_tensor(IMAGENET_DEFAULT_STD ))

        if hasattr(self, "dinov2"):
            self.width = self.dinov2.embed_dim
        elif hasattr(self, "dinov3"):
            self.width = self.dinov3.embed_dim

        self.interp_kwargs = {
            "mode":          "bilinear",
            "align_corners": False,
            "antialias":     True,
        }
    
    def forward(self, image):
        # image_bchw = 2*image.permute(0, 3, 1, 2)-1  # [b,h,w,c] in [0,1] -> [b,c,h,w] in [-1,1]

        B,H,W,C = image.shape

        if self.quantize:
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                image_bchw = ((image - self.mean)/self.std).permute(0, 3, 1, 2)

                if hasattr(self, "dinov2"):
                    # if H != self.net_resolution:
                    #     image_bchw = F.interpolate(image_bchw, (self.net_resolution, self.net_resolution), **self.interp_kwargs)
                    H_, D_ = 7*H//8, 7*W//8
                    image_bchw = F.interpolate(image_bchw, (H_, D_), **self.interp_kwargs)

                    feat_dict = self.dinov2.forward_features(image_bchw)
                elif hasattr(self, "dinov3"):
                    feat_dict = self.dinov3.forward_features(image_bchw)
        else:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                image_bchw = ((image - self.mean)/self.std).permute(0, 3, 1, 2)

                if hasattr(self, "dinov2"):
                    # if H != self.net_resolution:
                    #     image_bchw = F.interpolate(image_bchw, (self.net_resolution, self.net_resolution), **self.interp_kwargs)
                    H_, D_ = 7*H//8, 7*W//8
                    image_bchw = F.interpolate(image_bchw, (H_, D_), **self.interp_kwargs)

                    feat_dict = self.dinov2.forward_features(image_bchw)
                elif hasattr(self, "dinov3"):
                    feat_dict = self.dinov3.forward_features(image_bchw)
        return feat_dict["x_norm_patchtokens"]
        # {
        #     "x_norm_clstoken": x_norm[:, 0],
        #     "x_norm_regtokens": x_norm[:, 1 : self.num_register_tokens + 1],
        #     "x_norm_patchtokens": x_norm[:, self.num_register_tokens + 1 :],
        #     "x_prenorm": x,
        #     "masks": masks,
        # }