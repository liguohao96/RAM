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

class SapiensEncoders(nn.Module):
    def __init__(self, model_path_list):
        super().__init__()

        model_list = []
        model_type = []
        for model_path in model_path_list:
            model_name = os.path.splitext(os.path.basename(model_path))[0]

            if model_name.endswith("torchscript"):
                model = torch.jit.load(model_path).eval().to(torch.bfloat16)
            elif model_name.endswith("bfloat16"):
                model = torch.export.load(model_path).module().to(torch.bfloat16)
            # model = torch.ao.quantization.convert(model)
            model_list.append(model)

            if "normal" in model_path:
                model_type.append("normal")
            else:
                model_type.append("depth")
        
        self.model_list = nn.ModuleList(model_list)
        self.model_type = model_type

        IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
        IMAGENET_DEFAULT_STD  = (0.229, 0.224, 0.225)

        self.register_buffer("mean", torch.as_tensor(IMAGENET_DEFAULT_MEAN))
        self.register_buffer("std",  torch.as_tensor(IMAGENET_DEFAULT_STD ))

        self.interp_kwargs = {
            "mode":          "bilinear",
            "align_corners": False,
            "antialias":     True,
        }
    
    def forward(self, image):
        # image_bchw = 2*image.permute(0, 3, 1, 2)-1  # [b,h,w,c] in [0,1] -> [b,c,h,w] in [-1,1]

        B,H,W,C = image.shape

        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            image_bchw = ((image - self.mean)/self.std).permute(0, 3, 1, 2)

            if image_bchw.shape[2:] != (512, 512):
                imgs = F.interpolate(image_bchw, (512, 512), **self.interp_kwargs)
            else:
                imgs = image_bchw

            imgs_pad = F.pad(imgs, (128, 128, 256, 256), "constant", 0)  # 1, 3, 1024, 768

            # outs = []
            outs = {}
            for i, mod in enumerate(self.model_list):

                if self.model_type[i] == "normal":
                    # result = mod(imgs_pad) # (B, 3, 512, 384)
                    result = chunk_fn(mod, 1, [imgs_pad]) # reduce peak VRAM usage?
                    normal = F.pad(result, (-64, -64, -128, -128), "constant", 0) # (B, 3, 256, 256)

                    if normal.shape[2:] != image_bchw.shape[2:]:
                        normal = F.interpolate(normal, image_bchw.shape[2:], mode="bilinear")
                        normal = F.normalize(normal, dim=1)         # 1,3,h,w

                    # outs.append(normal.permute(0, 2, 3, 1))
                    outs["normal"] = normal.permute(0, 2, 3, 1)

                if self.model_type[i] == "depth":
                    result = mod(imgs_pad) # (B, 3, 1024, 768)
                    depth  = F.pad(result, (-128, -128, -256, -256), "constant", 0).float()   # remove padded

                    if depth.shape[2:] != image_bchw.shape[2:]:
                        depth = F.interpolate(depth, image_bchw.shape[2:], mode="bilinear") # 1,1,h,w

                    outs["depth"] = depth.permute(0, 2, 3, 1)

            # output = torch.cat(outs, dim=-1)  # (B,h,w,C0+C1+...)
            output = outs
        return output