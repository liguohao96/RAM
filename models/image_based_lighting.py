import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision.transforms as transforms
import torchvision

import time
import numpy as np
import cv2
import imageio
import json

from easydict   import EasyDict
from contextlib import nullcontext

ROOT = os.path.abspath(os.path.join(__file__, "..", ".."))

sys.path.insert(0, ROOT)
from utils import chunk_fn
sys.path.pop(0)

with nullcontext("utils"):
    def erp1_uv2dir(uv):
        u, v = torch.tensor_split(uv, 2, dim=-1)
        phi = (u - 0.5) * 2*torch.pi
        the = v * torch.pi

        cos_phi, sin_phi = map(lambda f:f(phi), [torch.cos, torch.sin])
        cos_the, sin_the = map(lambda f:f(the), [torch.cos, torch.sin])

        x = sin_the * cos_phi
        y = cos_the
        z = sin_the * sin_phi

        # assert torch.isfinite(x).all()
        # assert torch.isfinite(y).all()
        # assert torch.isfinite(z).all()
        return torch.cat([x, y, z], dim=-1)

    def erp1_dir2uv(xyz):
        eps   = 1e-8
        x,y,z = torch.tensor_split(xyz, 3, dim=-1)

        # the = torch.acos(y)
        # phi = torch.atan2(z, x)  # arctan(z/x)
        the = torch.acos(torch.clamp(y, -0.99999, 0.99999))
        phi = torch.atan2(z, torch.where(x.abs()>eps, x, eps))
        # phi = torch.atan2(z, torch.where(x.abs()>eps, x, eps*x.sign()))

        u = phi / (2*torch.pi) + 0.5
        v = the / torch.pi
        # assert torch.isfinite(u).all()
        # assert torch.isfinite(v).all(), f"xyz:{xyz[torch.logical_not(torch.isfinite(v)).squeeze(-1)]} theta:{the[torch.logical_not(torch.isfinite(v))]}"
        ret = torch.cat([u, v], dim=-1)
        # ret = torch.nan_to_num(ret, nan=0, posinf=1.0, neginf=-1.0)
        return ret

    def normal2quater(n):
        # this is NOT the only solution
        # rot_vec = normalize(0.5*(n+[0,0,1]))
        # rot_vec = normalize(n+[0,0,1])
        rot_vec = torch.stack((n[..., 0], n[..., 1], n[..., 2]+1), dim=-1)
        rot_vec = F.normalize(rot_vec, dim=-1)

        gs_rot  = F.pad(rot_vec, (1, 0), "constant", 0.0)
        return gs_rot

    def quater2matrix(r):
        q = F.normalize(r, dim=-1)
        r = q[..., 0]
        x = q[..., 1]
        y = q[..., 2]
        z = q[..., 3]

        R = torch.zeros((q.size(0), 3, 3), device=r.device)

        R[:, 0, 0] = 1 - 2 * (y*y + z*z)
        R[:, 0, 1] = 2 * (x*y - r*z)
        R[:, 0, 2] = 2 * (x*z + r*y)
        R[:, 1, 0] = 2 * (x*y + r*z)
        R[:, 1, 1] = 1 - 2 * (x*x + z*z)
        R[:, 1, 2] = 2 * (y*z - r*x)
        R[:, 2, 0] = 2 * (x*z - r*y)
        R[:, 2, 1] = 2 * (y*z + r*x)
        R[:, 2, 2] = 1 - 2 * (x*x + y*y)

        return R

    def Hammersley(num):
        ret = np.zeros((num, 2), dtype=np.float32)
        ret[..., 0] = np.linspace(0, 1, num)

        bits = np.arange(num, dtype=np.uint32)

        # n = np.bitwise_or(np.left_shift(n, 16), np.right_shift(n, 16))
        # n = np.bitwise_or(np.bitwise_and(n, 0x55555555u)<<1, np.bitwise_and(n, 0xAAAAAAAAu)>>1)

        bits = (bits << 16) | (bits >> 16)
        bits = ((bits & 0x55555555) << 1) | ((bits & 0xAAAAAAAA) >> 1)
        bits = ((bits & 0x33333333) << 2) | ((bits & 0xCCCCCCCC) >> 2)
        bits = ((bits & 0x0F0F0F0F) << 4) | ((bits & 0xF0F0F0F0) >> 4)
        bits = ((bits & 0x00FF00FF) << 8) | ((bits & 0xFF00FF00) >> 8)

        ret[..., 1] = (bits).astype(np.float32) * 2.3283064365386963e-10
        return ret

    def FresnelSchlickRoughness(cosTheta, F0, roughness):
        return F0 + (torch.maximum(1-roughness, F0) - F0) * torch.pow(torch.clamp(1 - cosTheta[...,None], 0, 1), 5)
    def FresnelSchlick(cosTheta, F0):
        return F0 + (1 - F0) * torch.pow(torch.clamp(1 - cosTheta[...,None], 0, 1), 5)

    def ImportanceSampleGGX(Xi, N, roughness):
        a = (roughness*roughness)[..., None]

        Xi_y = Xi[None, ..., 1]

        phi = 2.0 * torch.pi * Xi[..., 0]
        cosTheta = torch.sqrt((1.0 - Xi_y) / (1.0 + (a*a - 1.0) * Xi_y))
        sinTheta = torch.sqrt(1.0 - cosTheta*cosTheta)

        H = torch.stack([torch.cos(phi)*sinTheta, torch.sin(phi)*sinTheta, cosTheta], dim=-1)

        mask      = N[...,2]<0.999
        up        = torch.zeros_like(N)
        up[...,0] = torch.logical_not(mask).float()
        up[...,2] = (mask).float()
        tangent   = F.normalize(torch.cross(up, N, dim=-1), dim=-1)
        bitangent = torch.cross(N, tangent, dim=-1)

        # return tangent[:, None]*H[..., 0:1] + bitangent[:, None]*H[..., 1:2] + N[:, None]*H[..., 2:3]

        mat = torch.stack([tangent, bitangent, N], dim=-1)
        return F.normalize(torch.einsum("nij,nkj->nki",  mat, H), dim=-1)
        
    def GeometrySchlickGGX(NdotV, roughness):
        a = roughness
        k = (a * a) / 2.0

        nom   = NdotV
        denom = NdotV * (1.0 - k) + k

        return nom / denom

    def GeometrySmith(N, V, L, roughness):
        NdotV = torch.einsum("...c,...c->...",   N, V).relu()
        NdotL = torch.einsum("...c,...lc->...l", N, L).relu()
        ggx2 = GeometrySchlickGGX(NdotV, roughness)
        ggx1 = GeometrySchlickGGX(NdotL, roughness.unsqueeze(-1))
        return ggx1 * ggx2.unsqueeze(-1)

    def linear2srgb(v):
        v = torch.where(v < 0.0031308, 12.92*v, 1.055* v.pow(1/2.4) - 0.055)
        v = v.clamp(0, 1)
        return v

    # def hdr2ldr(v, exposure=1.0, gamma=2.2):
    #     mapped = 1 - torch.exp(-v*exposure)
    #     v = v.pow(1 / gamma)
    #     return v
    def hdr2ldr(v, exposure=1.0, gamma=2.2):
        # two fitted ACES tone mapping 
        # https://computergraphics.stackexchange.com/questions/12213/aces-tonemapping-confusion
        A = 2.51
        B = 0.03
        C = 2.43
        D = 0.59
        E = 0.14
        return ((v * (A * v + B)) / (v * (C * v + D) + E)).clamp(0, 1)

    def log_srgb(v):
        log  = torch.log(torch.clamp(v, min=0, max=65535) + 1)  # log
        srgb = torch.where(log > 0.0031308, torch.pow(torch.clamp(log, min=0.0031308), 1.0/2.4)*1.055 - 0.055, 12.92*log)
        return srgb
    
    def grid_sample(input, grid):
        return F.grid_sample(input, grid, "bilinear", "border", align_corners=False)

def init_LUT(device=torch.device("cuda")):
    cos       = torch.linspace(0, 1, 512)  # x
    roughness = torch.linspace(0, 1, 512)  # y

    roughness, cos = torch.meshgrid(roughness, cos)
    cos, roughness = map(lambda t:t.flatten().to(device), [cos, roughness])

    Xi = torch.as_tensor(Hammersley(1024), dtype=torch.float32, device=device)

    def brdf_integrate(cos, roughness):
        V = torch.stack([ (1-cos.square()).sqrt(), torch.zeros_like(cos), cos ], dim=-1)    # B, 3
        N = torch.zeros_like(V)                                                       # B, 3
        N[..., 2] = 1

        H  = ImportanceSampleGGX(Xi, N, roughness)      # B, Ns, 3

        VH = torch.einsum("bi,bsi->bs", V, H)           # B, Ns
        L  = F.normalize(2*VH[...,None]*H - V.unsqueeze(-2), dim=-1)    # B, Ns, 3

        NdotL = torch.relu(L[..., 2])
        NdotH = torch.relu(H[..., 2])
        VdotH = torch.relu(VH)
        NdotV = cos[..., None]

        G     = GeometrySmith(N, V, L, roughness)    # B, Ns
        G_Vis = (G * VdotH) / (NdotH * NdotV + 1e-5) # B, Ns
        Fc    = torch.pow(1 - VdotH, 5)              # B, Ns

        A = torch.where(NdotL>0, (1 - Fc)*G_Vis, 0)
        B = torch.where(NdotL>0, Fc*G_Vis, 0)

        return A.mean(dim=-1), B.mean(dim=-1)

    A, B = chunk_fn(brdf_integrate, 512, [cos, roughness])

    # LUT = torch.stack([A, B, torch.zeros_like(A)], dim=-1)
    LUT = torch.stack([A, B], dim=-1)
    print(A.shape, B.shape, LUT.shape)

    LUT = LUT.reshape(512, 512, -1)
    return LUT

def init_Kulla_Conty(device=torch.device("cuda")):
    # https://howl144.github.io/2023/07/01/00018.%20Games202%20Hw4/
    cos       = torch.linspace(0, 1, 512)  # x
    roughness = torch.linspace(0, 1, 512)  # y

    roughness, cos = torch.meshgrid(roughness, cos)
    cos, roughness = map(lambda t:t.flatten().to(device), [cos, roughness])

    Xi = torch.as_tensor(Hammersley(1024), dtype=torch.float32, device=device)

    def brdf_integrate(cos, roughness):
        # cos = (1-cos.square()).sqrt()
        V = torch.stack([ (1-cos**2).sqrt(), torch.zeros_like(cos), cos ], dim=-1)    # B, 3
        N = torch.zeros_like(V)                                                       # B, 3
        N[..., 2] = 1

        H  = ImportanceSampleGGX(Xi, N, roughness)      # B, Ns, 3

        VH = torch.einsum("bi,bsi->bs", V, H)           # B, Ns
        L  = F.normalize(2*VH[...,None]*H - V.unsqueeze(-2), dim=-1)    # B, Ns, 3

        NdotL = torch.relu(L[..., 2])
        NdotH = torch.relu(H[..., 2])
        VdotH = torch.relu(VH)
        NdotV = cos[..., None]

        G     = GeometrySmith(N, V, L, roughness)    # B, Ns
        G_Vis = (G * VdotH) / (NdotH * NdotV + 1e-5) # B, Ns
        # G_Vis = (G) / (4 * cos[:,None] + 1e-5) # B, Ns
        Fc    = torch.pow(1 - VdotH, 5)        # B, Ns

        # F_term= ()

        # A = torch.where(NdotL>0, (1 - Fc)*G_Vis, 0)
        # B = torch.where(NdotL>0, Fc*G_Vis, 0)
        E_mu = torch.where(NdotL>0, G_Vis, 0)

        return E_mu.mean(dim=-1), E_mu.mean(dim=-1)

    E_mu, E_avg = chunk_fn(brdf_integrate, 512, [cos, roughness])

    mu = torch.linspace(0, 1, 512, device=E_mu.device)

    # E_mu  = (1-E_mu).reshape(512, 512, -1)
    E_mu  = (E_mu).reshape(512, 512, -1)
    # E_avg = E_mu.mean(dim=1, keepdim=True).expand(-1, 512, -1)
    E_avg = 2*(E_mu*mu[None, :, None]).mean(dim=1, keepdim=True).expand(-1, 512, -1)

    return E_mu, E_avg

def env_to_irradiance(env_map, int_res=16):
    '''
    input:
        env_map: (b,3,h,w)
    output:
        irradiance: (b,3,h,w)
    '''
    device   = env_map.device
    bs,_,h,w = env_map.shape

    with torch.no_grad():
        u = torch.linspace(0, 1, w, device=device)
        v = torch.linspace(0, 1, h, device=device)

        v, u = torch.meshgrid(v, u)
        query= torch.stack([u, v], dim=-1).flatten(0, 1)   # h*w

        nrm = erp1_uv2dir(query)
        q   = normal2quater(nrm)
        rot = quater2matrix(q)

        # Riemann sum (could be precomputed)
        phi   = torch.linspace(0, torch.pi*2, int_res*2,  device=device)
        theta = torch.linspace(0, torch.pi/2, int_res//2, device=device)
        theta, phi = torch.meshgrid(theta, phi)
        theta, phi = theta.flatten(), phi.flatten()                                       # i*j
        cos_phi = torch.cos(phi)
        sin_phi = torch.sin(phi)
        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)
        hemi_dir  = torch.stack([sin_theta*cos_phi, sin_theta*sin_phi, cos_theta], dim=-1)  # get direction in local frame

        query_dir = torch.einsum("pij,qj->pqi", rot, hemi_dir)                            # rotate the local direction to global h*w, i*j, 3

        # cos = (nrm.unsqueeze(1)*query_dir).sum(dim=-1)                                  # p,q
        # print(cos.shape, cos.min(), cos.max())
        # print((cos.cpu() - cos_theta).abs().mean())

        query_dir = F.normalize(query_dir, dim=-1)                                        # this some times got wrong
        query_uv  = 2*erp1_dir2uv(query_dir)-1

    # if np.prod(env_map.shape[1:3]) > 16*32:
    #     env_map_l = F.interpolate(env_map.permute(0, 3, 1, 2), (16, 32), mode="bilinear", align_corners=False)
    # else:
    #     env_map_l = env_map_l.permute(0, 3, 1, 2)
    env_map_l = env_map

    value     = grid_sample(env_map_l, query_uv.unsqueeze(0).expand(bs,-1,-1,-1)) # b,3,p,q

    irradiance = torch.pi * (value*(cos_theta*sin_theta).reshape(1,1,1,-1)).mean(dim=-1) # b,3,p
    
    irradiance = irradiance.unflatten(-1, (h, w))
    return irradiance

def env_prefilter(env_map, sH=None, sW=None, mip_level=5):
    '''
    input:
        env_map: (b,3,,h,w)
    output:
        mip_filetered: (b,3,d,h,w)
    '''

    device   = env_map.device
    bs,_,h,w = env_map.shape

    sH = sH if sH is not None else h
    sW = sW if sW is not None else w

    env_map_h = env_map

    prefilter_envmap = []

    Xi = torch.as_tensor(Hammersley(1024), dtype=torch.float32, device=device) # Ns
    for mip in range(mip_level):
        roughness = torch.as_tensor([mip / (mip_level-1)], dtype=torch.float32, device=device)

        u = torch.linspace(0, 1, sW)
        v = torch.linspace(0, 1, sH)
        v, u = torch.meshgrid(v, u)
        query= torch.stack([u, v], dim=-1).flatten(0, 1) # h*w, 2
        nrm = erp1_uv2dir(query).to(device)              # h*w, 3

        V = R = N = nrm                                  # h*w, 3

        H  = ImportanceSampleGGX(Xi, N, roughness)       # h*w, Ns, 3
        # print("H", H.shape, V.shape)
        VH = torch.einsum("ni,nsi->ns", V, H)            # h*w, Ns
        L  = F.normalize(2*VH[...,None]*H - V.unsqueeze(-2), dim=-1)    # h*w, Ns, 3

        NdotL = torch.einsum("ni,nsi->ns", N, L).relu()                 # h*w, Ns
        
        # https://chetanjags.wordpress.com/2015/08/26/image-based-lighting/

        query_uv  = 2*erp1_dir2uv(L)-1                                  # h*w, Ns, 2
        value     = grid_sample(env_map_h, query_uv[None].expand(bs,-1,-1,-1)) # B,3,h*w,Ns

        # print(value.shape, NdotL.shape)

        color  = torch.where(NdotL>0, value*NdotL, 0)
        weight = torch.where(NdotL>0, NdotL, 0)

        color = color.sum(dim=-1) / weight.sum(dim=-1)  # B,3,h*w
        # color = color.squeeze(0).T.reshape(sH, sW, 3)
        color = color.unflatten(-1, (sH, sW))

        prefilter_envmap.append(color)

    # prefilter_envmap = torch.stack(prefilter_envmap, dim=2) # H,W,MIP,3
    prefilter_envmap = torch.stack(prefilter_envmap, dim=2)  # B,3,mip,h,w
    return prefilter_envmap

class IBL(nn.Module):
    def __init__(self, ao_resolution=256, model="opengl", energy_compensation=False, mix_f0=False,
    f0_type="const", kd_type="metallic",
    dual_specular_lobe=False, lobe2_s=0.25, lobe2_w=0.15):
        super().__init__()

        LUT = init_LUT("cuda").cpu().clone().detach()

        print(f"LUT #NaN={torch.isnan(LUT).sum()} #INF={torch.isinf(LUT).sum()} #Total={LUT.numel()}")
        LUT = torch.nan_to_num(LUT, nan=0)

        self.register_buffer("F0", torch.as_tensor([0.04, 0.04, 0.04], dtype=torch.float32).reshape(1,1,1,3))

        self.register_buffer("LUT", LUT) # 512,512,2

        assert torch.isfinite(LUT).all(), f"#NaN={torch.isnan(LUT).sum()} #INF={torch.isinf(LUT).sum()} #Total={LUT.numel()}"

        # if energy_compensation is True:
        LUT_Emu, LUT_Eavg = init_Kulla_Conty("cuda")
        LUT_Emu, LUT_Eavg = map(lambda t:torch.nan_to_num(t.cpu().clone().detach(), nan=0), (LUT_Emu, LUT_Eavg))
        self.register_buffer("LUT_Emu",  LUT_Emu)  # 512,512,2
        self.register_buffer("LUT_Eavg", LUT_Eavg) # 512,512,2
        # self.register_buffer("LUT_F", LUT_F) # 512,512,2

        def Hammersley(num):
            ret = np.zeros((num, 2), dtype=np.float32)
            ret[..., 0] = np.linspace(0, 1, num)

            bits = np.arange(num, dtype=np.uint32)

            # n = np.bitwise_or(np.left_shift(n, 16), np.right_shift(n, 16))
            # n = np.bitwise_or(np.bitwise_and(n, 0x55555555u)<<1, np.bitwise_and(n, 0xAAAAAAAAu)>>1)

            bits = (bits << 16) | (bits >> 16)
            bits = ((bits & 0x55555555) << 1) | ((bits & 0xAAAAAAAA) >> 1)
            bits = ((bits & 0x33333333) << 2) | ((bits & 0xCCCCCCCC) >> 2)
            bits = ((bits & 0x0F0F0F0F) << 4) | ((bits & 0xF0F0F0F0) >> 4)
            bits = ((bits & 0x00FF00FF) << 8) | ((bits & 0xFF00FF00) >> 8)

            ret[..., 1] = (bits).astype(np.float32) * 2.3283064365386963e-10
            return ret

        # ImportanceSampleGGX
        Xi = torch.as_tensor(Hammersley(64), dtype=torch.float32)

        Xi_y = Xi[None, ..., 1]

        a = 1  # roughness**2

        phi = 2.0 * torch.pi * Xi[..., 0]
        # cosTheta = torch.sqrt(1.0 - Xi_y)
        cosTheta = torch.sqrt((1.0 - Xi_y) / (1.0 + (a*a - 1.0) * Xi_y))
        sinTheta = torch.sqrt(1.0 - cosTheta*cosTheta)

        H = torch.stack([torch.cos(phi)*sinTheta, torch.sin(phi)*sinTheta, cosTheta], dim=-1)

        self.register_buffer("sampled_dir", H.squeeze(0))

        self.ao_resolution       = ao_resolution
        self.model               = model
        self.energy_compensation = energy_compensation
        self.mix_f0              = mix_f0
        self.f0_type             = f0_type
        if self.mix_f0:
            self.f0_type = "mix"
        self.kd_type             = kd_type
        self.dual_specular_lobe  = dual_specular_lobe
        self.lobe2_s             = lobe2_s
        self.lobe2_w             = lobe2_w

        self.cached_envmap  = None
        self.irradiance_res = 16
        self.prefilter_hwm  = (None, None, 5)

    def get_ao(self, alpha, nrm_dir, depth, m2v, ndc):
        if self.ao_resolution <= 4:
            return 1

        # ndc = ndc.clone()
        # ndc[:, :2, 2] = 0

        alp = alpha.permute(0, 3, 1, 2)
        dep = depth[..., :1].permute(0, 3, 1, 2)
        pos = depth[..., 1:].permute(0, 3, 1, 2)
        # nrm = nrm_dir.permute(0, 3, 1, 2)

        # RADIUS = 0.0100 # 10.0 mm
        RADIUS = 0.0050 # 5.0 mm

        if depth.shape[1:3] != (self.ao_resolution, self.ao_resolution):
            dep_ori = dep
            pos_ori = pos
            # nrm_ori = nrm

            alp = F.interpolate(alp, (self.ao_resolution, self.ao_resolution), mode="bilinear", align_corners=False)
            dep = F.interpolate(dep, (self.ao_resolution, self.ao_resolution), mode="bilinear", align_corners=False)
            pos = F.interpolate(pos, (self.ao_resolution, self.ao_resolution), mode="bilinear", align_corners=False)
            # nrm = F.interpolate(nrm, (self.ao_resolution, self.ao_resolution), mode="bilinear", align_corners=False)

        u2d = pos[:, :, 1:-1, 2:] - pos[:, :, 1:-1, :-2]
        v2d = pos[:, :, 2:, 1:-1] - pos[:, :, :-2, 1:-1]
        nrm = F.normalize(torch.cross(v2d, u2d, dim=1), dim=1)
        nrm = F.pad(nrm, (1, 1, 1, 1), "constant", 0.0)

        dep_bhwc  = dep.permute(0, 2, 3, 1)
        with torch.no_grad():

            radius = RADIUS

            # randomize radius
            # radius = radius * torch.rand((dep.shape[0], dep.shape[2], dep.shape[3], self.sampled_dir.shape[0], 1), device=dep.device) # B,h,w,k,1
            radius = radius * torch.rand((dep.shape[0], dep.shape[2], dep.shape[3], self.sampled_dir.shape[0], 1), device=dep.device).sqrt() # B,h,w,k,1
            # radius = 1 * radius

            nrm_bhwc  = nrm.permute(0, 2, 3, 1)
            pos_bhwc  = pos.permute(0, 2, 3, 1)

            mask      = nrm_bhwc[...,2]<0.999
            up        = torch.zeros_like(nrm_bhwc)
            up[...,0] = torch.logical_not(mask).float()
            up[...,2] = (mask).float()
            tangent   = F.normalize(torch.cross(up, nrm_bhwc, dim=-1), dim=-1)
            bitangent = torch.cross(nrm_bhwc, tangent, dim=-1)
            mat = torch.stack([tangent, bitangent, nrm_bhwc], dim=-1)

            sampled_dir = torch.einsum("...ij,kj->...ki", mat, self.sampled_dir)
            # sampled_dir = nrm_bhwc.unsqueeze(-2).expand(-1,-1,-1,self.sampled_dir.size(0),-1)

            sampled_pnt = pos_bhwc[:,:,:,None,:] + radius*F.normalize(sampled_dir, dim=-1)                         # b,h,w,k,3

            homo_v = F.pad(sampled_pnt, (0, 1), "constant", 1)
            # proj_v = torch.einsum("b...c,bci->b...i", homo_v, (m2v.transpose(-1, -2) @ ndc.transpose(-1, -2)))     # b,h,w,k,4
            rot_v  = torch.einsum("b...c,bci->b...i", homo_v, m2v.transpose(-1, -2))     # b,h,w,k,4
            proj_v = torch.einsum("b...c,bci->b...i",  rot_v, ndc.transpose(-1, -2))     # b,h,w,k,4
            proj_2d = proj_v[..., :2] / proj_v[..., 3:]

            # proj_2d[..., 1] *= -1
            # proj_2d[..., 0] *= -1
            proj_2d[..., 0] = 2*ndc[:, 0, 2].reshape(-1, 1, 1, 1) - proj_2d[..., 0]
            # proj_2d[..., 1] =-2*ndc[:, 1, 2].reshape(-1, 1, 1, 1) + proj_2d[..., 1]

            point_dep = rot_v[:,None,...,:3].norm(dim=-1)                                # b,1,h,w,k

            sampled_dep = F.grid_sample(dep, proj_2d.flatten(1, 2), mode="bilinear", padding_mode="border", align_corners=False).unflatten(2, dep_bhwc.shape[1:3]) # b,1,h,w,k
            sampled_alp = F.grid_sample(alp, proj_2d.flatten(1, 2), mode="bilinear", padding_mode="zeros",  align_corners=False).unflatten(2, dep_bhwc.shape[1:3]) # b,1,h,w,k

            # hi = 2*self.ao_resolution//3
            # wi = 2*self.ao_resolution//3
            # print("pos_bhwc",    pos_bhwc[0, hi, wi])
            # print("sampled_pnt", sampled_pnt[0, hi, wi])
            # print("proj_2d",     (0.5+0.5*proj_2d[0, hi, wi])*self.ao_resolution, wi, hi)
            # print("point_dep",   point_dep[0, 0, hi, wi])
            # print("sampled_dep", sampled_dep[0, 0, hi, wi])
            # os._exit()

            # is_blocked  = (sampled_dep < point_dep).float()
            is_blocked  = sampled_alp*(sampled_dep < point_dep).float()
            block_scale = (RADIUS / ( (sampled_dep - dep[...,None]).abs() + 1e-3 ) - 0.5).sigmoid()

            is_blocked = is_blocked * block_scale
            val_naive = 1 - is_blocked.mean(dim=-1)

        val = val_naive
        if depth.shape[1:3] != val.shape[2:]:
            val = F.interpolate(val, depth.shape[1:3], mode="bilinear", align_corners=False)
        
        ao  = val.permute(0, 2, 3, 1)
        return ao

    def build_cache(self, env_map):
        env_map_bchw     = env_map[..., :3].permute(0, 3, 1, 2)
        irradiance       = env_to_irradiance(env_map_bchw, int_res=self.irradiance_res)
        prefilter_envmap = env_prefilter(env_map_bchw, *self.prefilter_hwm)

        self.cached_envmap = (irradiance, prefilter_envmap)

    def clear_cache(self):
        self.cached_envmap = None
    
    def freeze(self, env_map):
        with torch.no_grad():
            device = next(self.buffers()).device
            freeze_ibl = FreezedIBL().to(device)
            freeze_ibl.load_state_dict(self.state_dict())

            self.build_cache(env_map)
            irradiance, prefilter_mip = self.cached_envmap
            freeze_ibl.register_buffer("environ_map",      env_map.clone().detach())
            freeze_ibl.register_buffer("irradiance",       irradiance.clone().detach())
            freeze_ibl.register_buffer("prefilter_mip",    prefilter_mip.clone().detach())
            self.clear_cache()
        return freeze_ibl

    def vertex_shading(self, env_map, mat, nrm_dir, view_dir):
        if self.cached_envmap is not None:
            irradiance, prefilter_envmap = self.cached_envmap
        else:
            env_map_bchw     = env_map[..., :3].permute(0, 3, 1, 2)
            # irradiance       = env_to_irradiance(env_map_bchw)
            # prefilter_envmap = env_prefilter(env_map_bchw, 16, 32)
            irradiance       = env_to_irradiance(env_map_bchw, int_res=self.irradiance_res)
            prefilter_envmap = env_prefilter(env_map_bchw, *self.prefilter_hwm)
        LUT              = self.LUT

        _,h,w = env_map.shape[:3]

        bs = max(env_map.size(0), mat.size(0))

        N = nrm_dir
        V = view_dir
        VN = torch.einsum("...i,...i->...", V, N)         # B, H, W 
        R  = F.normalize(2*VN[...,None]*N - V, dim=-1)    # B, H, W, 3
        NdotV = (N*V).sum(dim=-1).relu()                  # B, H, W

        albedo, roughness, metallic = torch.split(mat, [3, 1, 1], dim=-1)

        if self.f0_type == "mix":
            F0 = torch.lerp(self.F0.clamp(0, 1), albedo, metallic)
        elif self.f0_type == "const":
            F0 = self.F0.clamp(0, 1)
        elif self.f0_type == "metallic":
            F0 = metallic                       # B,H,W,1
        else:
            raise Exception(f"unknown f0_type {self.f0_type}")
        # if self.mix_f0 is True:
        #     F0 = torch.lerp(self.F0.clamp(0, 1), albedo, metallic)
        #     # F0 = torch.lerp(albedo, self.F0.clamp(0, 1), metallic)
        # else:
        #     F0 = self.F0.clamp(0, 1)

        query_nrm = erp1_dir2uv(N)
        query_ref = erp1_dir2uv(R)
        # query_env = torch.cat([query_nrm, roughness], dim=-1)          # B, H, W, 3
        query_env = torch.cat([query_ref, roughness], dim=-1)          # B, H, W, 3
        query_lut = torch.cat([NdotV[..., None], roughness], dim=-1)   # B, H, W, 2

        # print(query_nrm.shape, query_ref.shape, query_env.shape, query_lut.shape)

        # print(prefilter_envmap.shape, query_env.shape)

        if self.model == "opengl":
            F_         = FresnelSchlickRoughness(NdotV, F0, roughness) # B,H,W 1,1,1,3, B,H,W,1
            # F_         = FresnelSchlick(NdotV, F0) # B,H,W 1,1,1,3
            irr_value  = grid_sample(irradiance.expand(bs,-1,-1,-1), (2*query_nrm-1).expand(bs,-1,-1,-1)).permute(0,2,3,1)  # B,H,W,C

            prefilteredColor = grid_sample(prefilter_envmap.expand(bs,-1,-1,-1,-1), 2*query_env.unsqueeze(1)-1) # B,C,1,H,W
            prefilteredColor = prefilteredColor.squeeze(2).permute(0,2,3,1)  # B,H,W,C
            envBRDF          = grid_sample(LUT.permute(2, 0, 1).unsqueeze(0).expand(bs,-1,-1,-1), 2*query_lut-1)                  # B,C,H,W

            if self.energy_compensation:
                # kS = F_ + metallic - F_*metallic
                kS = F_

                if self.kd_type == "origin":
                    kD = (1.0 - F_) * (1 - metallic) # origin
                elif self.kd_type == "metallic":
                    kD = (1 - metallic)
                # kD = (1.0 - F_) # * (1 - metallic)

                E_avg = grid_sample(self.LUT_Eavg.permute(2, 0, 1).unsqueeze(0).expand(bs,-1,-1,-1), 2*query_lut-1)                # B,C,H,W
                # E_avg = grid_sample(self.LUT_Emu.permute(2, 0, 1).unsqueeze(0).expand(bs,-1,-1,-1), 2*query_lut-1)                # B,C,H,W
                # F_ms = (1.0 - envBRDF[:, 0]) * (1.0 - envBRDF[:, 1])                                                        # B,H,W
                # f_ms = F_ms * E_avg[:,0] / torch.pi
                # f_ms = f_ms[..., None]

                E_avg = E_avg.permute(0, 2, 3, 1)
                F_avg = F0 + (1.0 - F0) * (0.049964878) # 
                # deepseek
                # compensation = (1.0 - F0) * (1.0 - F_avg) / (torch.pi * (1.0 - E_avg))
                # f_ms = compensation * (E_avg)
                # games202
                # compensation = F_avg / (1-F_avg*(1-E_avg))
                # f_ms = compensation * (E_avg)
                f_mul= 1 / (1-F_avg*(1-E_avg))
                # my
                # compensation = F_avg / (1-F_avg*(E_avg))
                # f_ms = compensation * (1-E_avg)

                diffuse    = irr_value * kD * albedo
                # specular   = prefilteredColor * (kS * envBRDF[:, 0, ..., None] + envBRDF[:, 1, ..., None] + f_ms)
                specular   = prefilteredColor * (kS * envBRDF[:, 0, ..., None] + envBRDF[:, 1, ..., None]) * f_mul
                # specular   = prefilteredColor * (kS )
                # specular   = prefilteredColor * (kS * envBRDF[:, 0, ..., None] + envBRDF[:, 1, ..., None])
                
                # specular   = specular * (1.0 + metallic * roughness)
            else:
                kS = F_
                # kD = (1.0 - F_) * (1 - metallic)

                if self.kd_type == "origin":
                    kD = (1.0 - F_) * (1 - metallic) # origin
                elif self.kd_type == "metallic":
                    kD = (1 - metallic)

                diffuse    = irr_value * kD * albedo
                specular   = prefilteredColor * (kS * envBRDF[:, 0, ..., None] + envBRDF[:, 1, ..., None])

                # if self.dual_specular_lobe:
                #     prefilteredColor2 = grid_sample(prefilter_envmap[:, 0].expand(bs,-1,-1,-1), 2*query_ref.unsqueeze(1)-1) # B,C,1,H,W
                #     prefilteredColor2 = prefilteredColor.squeeze(2).permute(0,2,3,1)  # B,H,W,C
                #     specular = 0.85*specular + 0.15*prefilteredColor2

            if self.dual_specular_lobe is True:
                # print("dual_specular_lobe", prefilter_envmap.shape, query_ref.shape)
                # query_env2 = torch.cat([query_ref, roughness], dim=-1)          # B, H, W, 3

                roughness2 = torch.clamp(self.lobe2_s * roughness, 0.01, 0.95)

                F_2 = FresnelSchlickRoughness(NdotV, F0, roughness2) # B,H,W 1,1,1,3, B,H,W,1

                query_env2        = torch.cat([query_ref, roughness2], dim=-1)          # B, H, W, 3
                query_lut2        = torch.cat([NdotV[..., None], roughness2], dim=-1)   # B, H, W, 2
                prefilteredColor2 = grid_sample(prefilter_envmap.expand(bs,-1,-1,-1,-1), 2*query_env2.unsqueeze(1)-1) # B,C,1,H,W
                prefilteredColor2 = prefilteredColor2.squeeze(2).permute(0,2,3,1)  # B,H,W,C

                envBRDF2          = grid_sample(LUT.permute(2, 0, 1).unsqueeze(0).expand(bs,-1,-1,-1), 2*query_lut2-1)                  # B,C,H,W

                if self.energy_compensation:

                    E_avg2 = grid_sample(self.LUT_Eavg.permute(2, 0, 1).unsqueeze(0).expand(bs,-1,-1,-1), 2*query_lut2-1)                # B,C,H,W

                    E_avg2 = E_avg2.permute(0, 2, 3, 1)
                    F_avg2 = F0 + (1.0 - F0) * (0.049964878) # 
                    f_mul2 = 1 / (1-F_avg2*(1-E_avg2))

                    specular2 = prefilteredColor2 * (F_2 * envBRDF2[:, 0, ..., None] + envBRDF2[:, 1, ..., None]) * f_mul2
                else:
                    specular2 = prefilteredColor2 * (F_2 * envBRDF2[:, 0, ..., None] + envBRDF2[:, 1, ..., None])

                # prefilteredColor2 = grid_sample(prefilter_envmap[:, :, 0].expand(bs,-1,-1,-1), 2*query_ref-1) # B,C,H,W
                # prefilteredColor2 = prefilteredColor2.permute(0,2,3,1)  # B,H,W,C
                # specular = (1-self.lobe2_w)*specular + self.lobe2_w*prefilteredColor2
                specular = (1-self.lobe2_w)*specular + self.lobe2_w*specular2

        # kS = F_
        # kD = (1.0 - kS) * (1 - metallic)
        # diffuse    = irr_value * albedo

        # specular   = prefilteredColor * (kS * envBRDF[:, 0, ..., None] + envBRDF[:, 1, ..., None])
        return (diffuse), (specular)

    def get_background_image(self, env_map, vin_dir):
        bs = max(env_map.size(0), vin_dir.size(0))
        query      = 2*erp1_dir2uv(vin_dir)-1
        background = grid_sample(env_map.permute(0,3,1,2).expand(bs,-1,-1,-1), query.expand(bs,-1,-1,-1)).permute(0,2,3,1) # 1,h,w,3
        return background

    def forward(self, env_map, alp_buff, mat_buff, nrm_buff, dep_buff, m2v, ndc, vin_dir):
        if False:
            if self.cached_envmap is not None:
                irradiance, prefilter_envmap = self.cached_envmap
            else:
                env_map_bchw     = env_map[..., :3].permute(0, 3, 1, 2)
                # irradiance       = env_to_irradiance(env_map_bchw)
                # prefilter_envmap = env_prefilter(env_map_bchw, 16, 32)
                irradiance       = env_to_irradiance(env_map_bchw, int_res=self.irradiance_res)
                prefilter_envmap = env_prefilter(env_map_bchw, *self.prefilter_hwm)
            LUT              = self.LUT

            _,h,w = env_map.shape[:3]

            bs = max(env_map.size(0), mat_buff.size(0))

            N = nrm_buff
            V = -vin_dir
            VN = torch.einsum("...i,...i->...", V, N)         # B, H, W 
            R  = F.normalize(2*VN[...,None]*N - V, dim=-1)    # B, H, W, 3
            NdotV = (N*V).sum(dim=-1).relu()                  # B, H, W

            albedo, roughness, metallic = torch.split(mat_buff, [3, 1, 1], dim=-1)

            if self.mix_f0 is True:
                F0 = torch.lerp(self.F0.clamp(0, 1), albedo, metallic)
            else:
                F0 = self.F0.clamp(0, 1)

            query_nrm = erp1_dir2uv(N)
            query_ref = erp1_dir2uv(R)
            # query_env = torch.cat([query_nrm, roughness], dim=-1)          # B, H, W, 3
            query_env = torch.cat([query_ref, roughness], dim=-1)          # B, H, W, 3
            query_lut = torch.cat([NdotV[..., None], roughness], dim=-1)   # B, H, W, 2

            if self.model == "opengl":
                F_         = FresnelSchlickRoughness(NdotV, F0, roughness)
                # F_         = FresnelSchlick(NdotV, F0) # B,H,W 1,1,1,3 B,H,W,1
                irr_value  = grid_sample(irradiance.expand(bs,-1,-1,-1), (2*query_nrm-1).expand(bs,-1,-1,-1)).permute(0,2,3,1)  # B,H,W,C

                prefilteredColor = grid_sample(prefilter_envmap.expand(bs,-1,-1,-1,-1), 2*query_env.unsqueeze(1)-1) # B,C,1,H,W
                prefilteredColor = prefilteredColor.squeeze(2).permute(0,2,3,1)  # B,H,W,C
                envBRDF          = grid_sample(LUT.permute(2, 0, 1).unsqueeze(0).expand(bs,-1,-1,-1), 2*query_lut-1)                  # B,C,H,W

                # specular   = prefilteredColor * (kS * envBRDF[:, 0, ..., None] + envBRDF[:, 1, ..., None])
                if self.energy_compensation:
                    kS = F_ # + metallic - F_*metallic
                    kD = (1.0 - F_) * (1 - metallic)

                    E_avg = grid_sample(self.LUT_Eavg.permute(2, 0, 1).unsqueeze(0).expand(bs,-1,-1,-1), 2*query_lut-1)                # B,C,H,W
                    F_ms = (1.0 - envBRDF[:, 0]) * (1.0 - envBRDF[:, 1])                                                        # B,H,W
                    f_ms = F_ms * E_avg[:,0] / torch.pi

                    diffuse    = irr_value * kD * albedo
                    # specular   = prefilteredColor * (kS * envBRDF[:, 0, ..., None] + envBRDF[:, 1, ..., None])
                    specular   = prefilteredColor * (kS * envBRDF[:, 0, ..., None] + envBRDF[:, 1, ..., None] + f_ms[...,None])
                    # specular   = prefilteredColor * f_ms
                else:
                    kS = F_
                    kD = (1.0 - F_) * (1 - metallic)

                    diffuse    = irr_value * kD * albedo
                    specular   = prefilteredColor * (kS * envBRDF[:, 0, ..., None] + envBRDF[:, 1, ..., None])

                ao         = self.get_ao(alp_buff, nrm_buff, dep_buff, m2v, ndc)
                ambient    = (diffuse + specular) * ao

            elif self.model == "principle":
                F_               = FresnelSchlickRoughness(NdotV, F0, roughness)
                prefilteredColor = grid_sample(prefilter_envmap.expand(bs,-1,-1,-1,-1), 2*query_env.unsqueeze(1)-1) # B,C,1,H,W
                prefilteredColor = prefilteredColor.squeeze(2).permute(0,2,3,1)  # B,H,W,C

                kS = F_
                # kD = (1.0 - kS) * (1 - metallic)
                # irr_value  = grid_sample(irradiance.expand(bs,-1,-1,-1), (2*query_nrm-1).expand(bs,-1,-1,-1)).permute(0,2,3,1)  # B,H,W,C
                # diffuse    = irr_value * albedo
                envBRDF    = grid_sample(LUT.permute(2, 0, 1).unsqueeze(0).expand(bs,-1,-1,-1), 2*query_lut-1)                  # B,C,H,W

                if self.energy_compensation:
                    # query_eo = torch.cat([NdotL[..., None], roughness], dim=-1)   # B, H, W, 2
                    # query_ei = query_lut
                    # E_o = grid_sample(LUT_Emu.permute(2, 0, 1).unsqueeze(0).expand(bs,-1,-1,-1), 2*query_eo-1)                  # B,C,H,W
                    # E_i = grid_sample(LUT_Emu.permute(2, 0, 1).unsqueeze(0).expand(bs,-1,-1,-1), 2*query_ei-1)                  # B,C,H,W

                    # E_avg = grid_sample(LUT_Eavg.permute(2, 0, 1).unsqueeze(0).expand(bs,-1,-1,-1), 2*query_ei-1)                  # B,C,H,W

                    # F_avg = 1
                    # F_ms = (1-E_o)*(1-E_i)/(torch.pi*(1-E_avg))
                    # F_add= (F_avg*E_avg)/(1-F_avg*(1-E_avg))
                    # # envBRDF

                    # specular   = prefilteredColor * (F_ * envBRDF[:, 0, ..., None] + envBRDF[:, 1, ..., None]) * (1 + roughness*0.5)

                    E_avg = grid_sample(self.LUT_Eavg.permute(2, 0, 1).unsqueeze(0).expand(bs,-1,-1,-1), 2*query_lut-1)                # B,C,H,W
                    F_ms = (1.0 - envBRDF[:, 0]) * (1.0 - envBRDF[:, 1])                                                        # B,H,W
                    f_ms = F_ms * E_avg[:,0] / torch.pi

                    specular   = prefilteredColor * (F_ * envBRDF[:, 0, ..., None] + envBRDF[:, 1, ..., None] + f_ms[..., None])
                else:
                    specular   = prefilteredColor * (F_ * envBRDF[:, 0, ..., None] + envBRDF[:, 1, ..., None])
                kD         = 1
                diffuse    = torch.zeros_like(specular)

                ao         = self.get_ao(alp_buff, nrm_buff, dep_buff, m2v, ndc)
                ambient    = (specular) * ao

        bs = max(env_map.size(0), mat_buff.size(0))
        diffuse, specular = self.vertex_shading(env_map, mat_buff, nrm_buff, -vin_dir)
        specular          = specular * (alp_buff > 0).float()
        ao                = self.get_ao(alp_buff, nrm_buff, dep_buff, m2v, ndc)
        ambient           = (diffuse + specular) * ao

        query      = 2*erp1_dir2uv(vin_dir)-1
        background = grid_sample(env_map.permute(0,3,1,2).expand(bs,-1,-1,-1), query.expand(bs,-1,-1,-1)).permute(0,2,3,1) # 1,h,w,3

        # assert torch.isfinite(env_map).all()
        # assert torch.isfinite(irradiance).all()
        # assert torch.isfinite(prefilter_envmap).all()

        # assert torch.isfinite(query_nrm).all()
        # assert torch.isfinite(query_ref).all()
        # assert torch.isfinite(query_env).all()
        # assert torch.isfinite(query_lut).all()

        # assert torch.isfinite(envBRDF).all()
        # assert torch.isfinite(F_).all()
        # assert torch.isfinite(albedo).all()
        # assert torch.isfinite(background).all()

        # return linear2srgb(ambient), linear2srgb(background)
        # return hdr2ldr(ambient), hdr2ldr(kD*diffuse), hdr2ldr(specular), ao, hdr2ldr(background)
        return (ambient), (diffuse), (specular), ao, (background)

    def extra_repr(self):
    # def __init__(self, ao_resolution=256, model="opengl", energy_compensation=False, mix_f0=False,
    # dual_specular_lobe=False):
        return f'ao_resolution={self.ao_resolution}, model={self.model}, energy_compensation={self.energy_compensation}, mix_f0={self.mix_f0}, f0_type={self.f0_type}, kd_type={self.kd_type}, dual_specular_lobe={self.dual_specular_lobe}'

class FreezedIBL(IBL):
    def __init__(self, ao_resolution=256):
        super().__init__()

    def build_cache(self, env_map):
        pass

    def clear_cache(self):
        self.cached_envmap = None
    
    def forward(self, env_map, alp_buff, mat_buff, nrm_buff, dep_buff, m2v, ndc, vin_dir):
        irradiance       = self.irradiance.expand(env_map.size(0), -1, -1, -1)
        prefilter_envmap = self.prefilter_mip.expand(env_map.size(0), -1, -1, -1, -1)

        LUT              = self.LUT

        _,h,w = env_map.shape[:3]

        bs = max(env_map.size(0), mat_buff.size(0))

        F0 = self.F0.clamp(0, 1)
        
        N = nrm_buff
        V = -vin_dir
        VN = torch.einsum("...i,...i->...", V, N)         # B, H, W 
        R  = F.normalize(2*VN[...,None]*N - V, dim=-1)    # B, H, W, 3
        NdotV = (N*V).sum(dim=-1).relu()                  # B, H, W

        albedo, roughness, metallic = torch.split(mat_buff, [3, 1, 1], dim=-1)

        query_nrm = erp1_dir2uv(N)
        query_ref = erp1_dir2uv(R)
        # query_env = torch.cat([query_nrm, roughness], dim=-1)          # B, H, W, 3
        query_env = torch.cat([query_ref, roughness], dim=-1)          # B, H, W, 3
        query_lut = torch.cat([NdotV[..., None], roughness], dim=-1)   # B, H, W, 2

        # print(prefilter_envmap.shape, query_env.shape)
        prefilteredColor = grid_sample(prefilter_envmap.expand(bs,-1,-1,-1,-1), 2*query_env.unsqueeze(1)-1) # B,C,1,H,W
        prefilteredColor = prefilteredColor.squeeze(2).permute(0,2,3,1)  # B,H,W,C

        F_ = FresnelSchlickRoughness(NdotV, F0, roughness)
        kS = F_
        kD = (1.0 - kS) * (1 - metallic)
        irr_value  = grid_sample(irradiance.expand(bs,-1,-1,-1), (2*query_nrm-1).expand(bs,-1,-1,-1)).permute(0,2,3,1)  # B,H,W,C
        diffuse    = irr_value * albedo
        envBRDF    = grid_sample(LUT.permute(2, 0, 1).unsqueeze(0).expand(bs,-1,-1,-1), 2*query_lut-1)                  # B,C,H,W

        specular   = prefilteredColor * (F_ * envBRDF[:, 0, ..., None] + envBRDF[:, 1, ..., None])
        # ao         = 1 # self.get_ao(nrm_buff, dep_buff)
        ao         = self.get_ao(alp_buff, nrm_buff, dep_buff, m2v, ndc)
        ambient    = (kD * diffuse + specular) * ao

        query      = 2*erp1_dir2uv(vin_dir)-1
        background = grid_sample(env_map.permute(0,3,1,2).expand(bs,-1,-1,-1), query.expand(bs,-1,-1,-1)).permute(0,2,3,1) # 1,h,w,3

        # assert torch.isfinite(env_map).all()
        # assert torch.isfinite(irradiance).all()
        # assert torch.isfinite(prefilter_envmap).all()

        # assert torch.isfinite(query_nrm).all()
        # assert torch.isfinite(query_ref).all()
        # assert torch.isfinite(query_env).all()
        # assert torch.isfinite(query_lut).all()

        # assert torch.isfinite(envBRDF).all()
        # assert torch.isfinite(F_).all()
        # assert torch.isfinite(albedo).all()
        # assert torch.isfinite(background).all()

        # return linear2srgb(ambient), linear2srgb(background)
        # return hdr2ldr(ambient), hdr2ldr(kD*diffuse), hdr2ldr(specular), ao, hdr2ldr(background)
        return (ambient), (kD*diffuse), (specular), ao, (background)

if __name__ == "__main__":
    device = torch.device("cuda")

    env_map_bchw = torch.ones((1,32,64,3), dtype=torch.float32, device=device)
    irradiance   = env_to_irradiance(env_map_bchw, int_res=256)

    assert irradiance.shape == env_map_bchw.shape

    print(irradiance[0,0,0,0]/env_map_bchw[0,0,0,0])
    print(irradiance[0,0,0,0]/torch.pi)

    LUT = init_LUT("cuda").cpu().clone().detach()
    
    RGB = torch.cat([LUT, torch.zeros_like(LUT[..., :1])], dim=-1)

    print(LUT.shape, RGB.shape)
    import imageio
    imageio.imwrite(os.path.join(ROOT, "temp", "ibl_lut.png"), (255*RGB.detach().cpu().numpy()).astype(np.uint8))