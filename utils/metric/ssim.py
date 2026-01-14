# MODIFIED FROM https://github.com/graphdeco-inria/gaussian-splatting/blob/main/utils/loss_utils.py
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load
from math import exp
from glob import glob

try:
    # from fused_ssim import fused_ssim

    EXT  = os.path.join(os.path.dirname(__file__), "ext")
    NAME = "fused_ssim"

    src_list = []
    src_list += glob(os.path.join(EXT, NAME, "*.c"))
    src_list += glob(os.path.join(EXT, NAME, "*.cpp"))
    src_list += glob(os.path.join(EXT, NAME, "*.cu"))

    fssim_impl = load(name=NAME, sources=src_list, verbose=True)

    # from fused_ssim_cuda import fusedssim, fusedssim_backward
    fusedssim          = fssim_impl.fusedssim
    fusedssim_backward = fssim_impl.fusedssim_backward

    allowed_padding = ["same", "valid"]

    class FusedSSIMMap(torch.autograd.Function):
        @staticmethod
        def forward(ctx, C1, C2, img1, img2, padding="same", train=True):
            ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = fusedssim(C1, C2, img1, img2, train)

            if padding == "valid":
                ssim_map = ssim_map[:, :, 5:-5, 5:-5]

            ctx.save_for_backward(img1.detach(), img2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12)
            ctx.C1 = C1
            ctx.C2 = C2
            ctx.padding = padding

            return ssim_map

        @staticmethod
        def backward(ctx, opt_grad):
            img1, img2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = ctx.saved_tensors
            C1, C2, padding = ctx.C1, ctx.C2, ctx.padding
            dL_dmap = opt_grad
            if padding == "valid":
                dL_dmap = torch.zeros_like(img1)
                dL_dmap[:, :, 5:-5, 5:-5] = opt_grad
            grad = fusedssim_backward(C1, C2, img1, img2, dL_dmap, dm_dmu1, dm_dsigma1_sq, dm_dsigma12)
            return None, None, grad, None, None, None

    def fused_ssim(img1, img2, padding="same", train=True):
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        assert padding in allowed_padding

        map = FusedSSIMMap.apply(C1, C2, img1, img2, padding, train)
        return map.mean()


    class SSIM(nn.Module):
        def __init__(self, window_size=11, size_average=True):
            super().__init__()

            self.window_size  = window_size
            self.size_average = size_average

        def forward(self, img1, img2):
            return fused_ssim(img1, img2)

    print("SSIM: using fused ssim")
except:
    import traceback
    print(traceback.format_exc())

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    def gaussian(window_size, sigma):
        gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
        return gauss / gauss.sum()

    class SSIM(nn.Module):
        def __init__(self, window_size=11, size_average=True):
            super().__init__()

            self.window_size  = window_size
            self.size_average = size_average

            _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
            _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)

            # window = torch.as_tensor(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
            window = torch.as_tensor(_2D_window.contiguous())

            self.register_buffer("window", window)

        def forward(self, img1, img2):
            window_size  = self.window_size
            size_average = self.size_average

            channel = img1.size(1)
            device  = img1.device

            window = self.window.expand(channel, -1, -1, -1)
            # _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
            # _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
            # window = torch.as_tensor(_2D_window.expand(channel, 1, window_size, window_size).contiguous(), device=device)

            mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
            mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

            mu1_sq = mu1.pow(2)
            mu2_sq = mu2.pow(2)
            mu1_mu2 = mu1 * mu2

            sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
            sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
            sigma12   = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

            C1 = 0.01 ** 2
            C2 = 0.03 ** 2

            ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

            if size_average:
                return ssim_map.mean()
            else:
                return ssim_map
    print("SSIM: using naive ssim")