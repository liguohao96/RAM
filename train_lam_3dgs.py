'''
train Img-3D VAE with freezed SD VAE encoder
'''
import os
import sys
import platform
import subprocess
ROOT = os.path.join(os.path.abspath("."))

host = platform.node()
plat = f"{platform.python_version()}"
p    = subprocess.run([sys.executable, "-c", "import torch;print(torch.__version__)"], 
    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
tver = p.stdout.decode().rstrip()

assert 4 < len(tver) < 20, f"got torch.__version__ = '{tver}', by {sys.executable}, {p.stderr.decode()}"

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TORCH_EXTENSIONS_DIR"] = os.path.join(os.environ["HOME"], f"TORCH_EXT_ffreclam_{host}_{plat}_{tver}")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed   as dist
import torch.multiprocessing as mp
import numpy as np
import random
import time

# from torchvision.transforms.functional import rgb_to_lab

from torch.profiler import record_function
from safetensors.torch import load_file

import cv2
import imageio
import copy
import gc

# serialization
import json
import pickle

from tqdm        import tqdm
from glob        import glob
from typing      import Tuple, Iterable
from easydict    import EasyDict
from functools   import reduce
from contextlib  import nullcontext
from collections import defaultdict, OrderedDict
import itertools

from models.lpips import LPIPS
# from models.torch_utils.ops import upfirdn2d
# from models.gs_decoder_2    import batch_rodrigues

from models.LAM import batch_rodrigues

from models.image_based_lighting import erp1_dir2uv, grid_sample
from models.delight.l0_smoothing import L0Smoothing

record_function = torch.profiler.record_function

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__)))

sys.path.insert(0, ROOT)
from utils           import device_control, chunk_fn, near_far_from_sphere
from utils.io        import mesh_io
from utils.metric    import SSIM
from utils.graphics  import vertex_normal
from utils.graphics.raytrace  import PrimaryRayFunction
from utils.graphics.mesh2sd   import Mesh2SignedDistanceFunction, point_mesh_distance
from utils.graphics.ray_utils import get_primary_ray

from utils.algorithm.nn_functional import knn_search

from utils.training_dynamics import TensorTracker, MagnitudeTracker

device_control.compile_enabled = False

from datasets import IndexDataset, JoinDataset
sys.path.pop(0)

for t in ["bool", "int", "float", "complex", "object", "unicode", "str"]:
    if not hasattr(np, t):
        setattr(np, t, getattr(np, f"{t}_"))

def print_gpu_mem_usage(device=None, message=None):
    import psutil

    # stats = torch.cuda.memory_stats(device)

    alloc = torch.cuda.memory_allocated(device)
    peak  = torch.cuda.max_memory_allocated(device)

    info  = psutil.virtual_memory()

    stats = {
        "CPU mem used":  info.used,
        "GPU mem alloc": alloc,
        "GPU mem peak":  peak,
    }

    if message is not None:
        print(f"{message:=^40}")
    for k, v in stats.items():
        print(f"[{k:^15}] {v/2**20:.2f} MB")

def resize_2d(img_bhwc, H:int, W:int):
    b, h, w, c = img_bhwc.shape

    if (h, w) != (H, W):
        img_bhwc = F.interpolate(img_bhwc.permute(0, 3, 1, 2), (H, W), 
            mode="bilinear", align_corners=False, antialias=True).permute(0, 2, 3, 1)
    return img_bhwc

def rgb_to_yuv(rgb_tensor):
    """
    将 RGB 张量转换为 YUV 颜色空间
    输入: [B, 3, H, W] 范围 [0, 1]
    输出: [B, 3, H, W] YUV
    """
    # RGB 到 YUV 转换矩阵
    transform = torch.tensor([
        [0.299, 0.587, 0.114],
        [-0.14713, -0.28886, 0.436],
        [0.615, -0.51499, -0.10001]
    ], device=rgb_tensor.device, dtype=rgb_tensor.dtype)
    
    # 重塑以便进行矩阵乘法
    b, c, h, w = rgb_tensor.shape
    rgb_flat = rgb_tensor.permute(0, 2, 3, 1).reshape(-1, 3)  # [B*H*W, 3]
    
    # 应用转换
    yuv_flat = torch.mm(rgb_flat, transform.t())
    
    # 重塑回原始形状
    yuv = yuv_flat.reshape(b, h, w, 3).permute(0, 3, 1, 2)
    
    # 调整 UV 范围到 [0, 1] (原本是 [-0.5, 0.5])
    yuv[:, 1:, :, :] = yuv[:, 1:, :, :] + 0.5
    
    return yuv

def rgb_to_lab(rgb_tensor, illuminant='D65'):
    """
    将 RGB 张量转换为 Lab 颜色空间
    输入: [B, 3, H, W] 范围 [0, 1]
    输出: [B, 3, H, W] Lab
    """
    # 首先转换到 XYZ 颜色空间
    # mask = rgb_tensor > 0.04045
    # rgb_tensor = torch.where(
    #     mask,
    #     torch.pow((rgb_tensor + 0.055) / 1.055, 2.4),
    #     rgb_tensor / 12.92
    # )
    
    # RGB 到 XYZ 转换矩阵 (sRGB, D65)
    transform = torch.tensor([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ], device=rgb_tensor.device, dtype=rgb_tensor.dtype)
    
    # 重塑以便进行矩阵乘法
    b, c, h, w = rgb_tensor.shape
    rgb_flat = rgb_tensor.permute(0, 2, 3, 1).reshape(-1, 3)  # [B*H*W, 3]
    
    # 应用转换
    xyz_flat = torch.mm(rgb_flat, transform.t())
    xyz = xyz_flat.reshape(b, h, w, 3).permute(0, 3, 1, 2)
    
    # D65 白点参考值
    ref_white = torch.tensor([0.95047, 1.0, 1.08883], 
                            device=xyz.device, dtype=xyz.dtype)
    ref_white = ref_white.view(1, 3, 1, 1)
    
    # 归一化
    xyz_normalized = xyz / ref_white
    
    # XYZ 到 Lab 转换
    mask = xyz_normalized > 0.008856
    xyz_normalized = torch.where(
        mask,
        torch.pow(xyz_normalized, 1/3),
        7.787 * xyz_normalized + 16/116
    )
    
    L = torch.where(
        xyz[:, 1:2, :, :] > 0.008856,
        116 * torch.pow(xyz[:, 1:2, :, :], 1/3) - 16,
        903.3 * xyz[:, 1:2, :, :]
    )
    
    a = 500 * (xyz_normalized[:, 0:1, :, :] - xyz_normalized[:, 1:2, :, :])
    b = 200 * (xyz_normalized[:, 1:2, :, :] - xyz_normalized[:, 2:3, :, :])
    
    lab = torch.cat([L, a, b], dim=1)
    
    # 归一化到 [0, 1] 范围 (近似)
    lab[:, 0:1, :, :] = lab[:, 0:1, :, :] / 100  # L 在 [0, 100]
    lab[:, 1:, :, :] = (lab[:, 1:, :, :] + 128) / 255  # a,b 在 [-128, 127]
    
    return lab

def total_variance_loss(image, n_sample=1000, window_width=1):
    '''
    image: (B, H, W, C)
    '''
    device = image.device

    initial_coordinates = 2*torch.rand((image.shape[0], n_sample, 2), device=device) - 1
    perturbed_coordinates = initial_coordinates + torch.randn_like(initial_coordinates)*(window_width/image.size(1))

    all_coordinates = torch.cat([initial_coordinates, perturbed_coordinates], dim=1)

    value = F.grid_sample(image.permute(0, 3, 1, 2), all_coordinates.unflatten(1, (-1, 1)), mode="bilinear", align_corners=False)
    value = value.flatten(-2).transpose(-2, -1)

    value_initial   = value[:, :value.shape[1]//2]
    value_perturbed = value[:, value.shape[1]//2:]

    l_tv = F.l1_loss(value_initial, value_perturbed)
    return l_tv

def total_variance_loss2(image, weight=None):
    B, H, W, C = image.shape
    diff_i = image[:, 1:, :] - image[:, :-1, :]
    diff_j = image[:, :, 1:] - image[:, :, :-1]
    # div_i = diff_i[0].numel()
    # div_j = diff_j[0].numel()
    # tv_i = diff_i.pow(2).sum(dim=[1,2,3]) / div_i
    # tv_j = diff_j.pow(2).sum(dim=[1,2,3]) / div_j
    # tv_i = diff_i.pow(2).mean(dim=[1,2,3])
    # tv_j = diff_j.pow(2).mean(dim=[1,2,3])

    if weight is not None:
        diff_i = diff_i[:,:,:-1] * weight
        diff_j = diff_j[:,:-1,:] * weight

    tv_i = diff_i.abs().mean(dim=[1,2,3])
    tv_j = diff_j.abs().mean(dim=[1,2,3])
    tv   = tv_i + tv_j
    all_tv = tv.mean()
    return all_tv

def get_class(type_name):
    import importlib
    mod_name = ".".join(type_name.split(".")[:-1])
    obj_name = type_name.split(".")[-1]

    mod = importlib.import_module(mod_name)
    print(mod_name, mod)

    return getattr(mod, obj_name)

def get_grad_norm(params):
    pg_norms = [torch.linalg.vector_norm(p.grad, 2) for p in params if p.grad is not None]
    if len(pg_norms) == 0:
        return torch.as_tensor([0.])
    norm     = torch.linalg.vector_norm(torch.stack(pg_norms), 2).detach().cpu()
    return norm

inverse_sigmoid = lambda x: np.log(x / (1 - x))

class TrainSamplerByID(object):
    def __init__(self, id_list, pid_list, batch_size=1, group_size=2, keep_last=True, seed=110) -> None:
        super().__init__()

        pids = np.unique(pid_list)

        self.pid_set = pids

        self.rng       = np.random.RandomState(seed=seed)
        self.extra_rng = np.random.RandomState(seed=seed)

        vid_2_i = dict()
        pid_2_i = dict()
        i_2_fid = list()
        
        assert len(id_list) <= len(pid_list), f"{len(id_list)} {len(pid_list)}"
        fid = 0
        for i, (id, pid) in enumerate(zip(id_list, pid_list)):
            if pid not in pid_2_i:
                pid_2_i[pid] = list()
            pid_2_i[pid].append(i)

        self.id_list  = id_list
        self.pid_list = pid_list

        self.pid_2_i = pid_2_i

        self._batch_size  = batch_size
        self._group_size  = group_size
        self._keep_last   = keep_last

        # keep_last = True
        self._sections = (len(self.id_list) // self._batch_size) + (1 if len(self.id_list) % self._batch_size > 0 else 0)
        if self._keep_last:
            self._length      = self._sections
        else:
            self._length      = (len(self.id_list) // self._batch_size)

    def random(self, choice, size=1, weight=None, rng=None):
        choice  = choice
        replace = len(choice) < size
        prob    = None
        if weight is not None:
            prob = weight.flatten() / np.sum(weight)
        rng = self.rng if rng is None else rng
        return rng.choice(choice, size=size, replace=replace, p=prob)

    def random_exclude(self, choice, exclude, size=1, weight=None, rng=None):
        exclude = set(exclude) if isinstance(exclude, Iterable) else set([exclude])
        choice  = [ c for c in choice if c not in exclude ]
        replace = len(choice) < size
        prob    = None
        if weight is not None:
            prob = weight.flatten() / np.sum(weight)
        rng = self.rng if rng is None else rng
        return rng.choice(choice, size=size, replace=replace, p=prob)
    
    def __len__(self):
        if dist.is_initialized():
            return (self._length // dist.get_world_size()) + (1 if self._length % dist.get_world_size() > 0 else 0)
        else:
            return self._length

    def __iter__(self):
        total_random_id = list(range(len(self.id_list)))         # N
        self.rng.shuffle(total_random_id)

        # total_random_id = total_random_id[:self._length * self._batch_size] # L*B

        # total_random_id = np.array(total_random_id).reshape(self._length, self._batch_size) # L, B

        # if dist.get_rank() >= 0:
        #     total_random_id = total_random_id[dist.get_rank()::dist.get_world_size()]
        if dist.is_initialized():
            # N*L'*B
            # dist.barrier()
            total_size = len(self) * self._batch_size # L'*B
            total_size *= dist.get_world_size()       # N*L'*B
            total_random_id += total_random_id[:total_size - len(total_random_id)] # N*L'*B

            total_random_id = np.array(total_random_id).reshape(dist.get_world_size(), -1, self._batch_size)[dist.get_rank()] # L'*B
            assert len(total_random_id) == len(self)
        else:
            # L*B
            if self._keep_last is True:
                total_random_id = np.array_split(total_random_id, self._sections)
            else:
                total_random_id = np.array(total_random_id[:self._length*self._batch_size]).reshape(self._length, self._batch_size)

        for i in range(len(self)):
            batch = []

            random_id = total_random_id[i] # B
            
            dynamic_id = []
            for cur_i in random_id:
                pid    = self.pid_list[cur_i]    # 0, len(unique(self.vid_list))
                i_in_same_pid = self.pid_2_i[pid]      # 0, len(self.id_list)
                weight = None
                try:
                    rand_i = self.random_exclude(i_in_same_pid, cur_i, self._group_size-1, weight, rng=self.extra_rng)
                except Exception as ex:
                    print(f"unable to choice from {i_in_same_pid} while excluding {cur_i}")
                    rand_i = [cur_i] * (self._group_size-1)
                # dynamic_id.extend(rand_i)

                batch.append(cur_i)
                batch.extend(rand_i)
                
            # batch.extend([ self.id_list[j] for j in random_id  ])
            # batch.extend([ self.id_list[j] for j in dynamic_id ])
            # print("TrainSamplerByID", batch)

            yield batch

class SetGradFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inpt, grad, loss):
        ctx.save_for_backward(inpt, grad)
        return loss.detach()
    
    @staticmethod
    def backward(ctx, loss_g):
        inpt, grad = ctx.saved_tensors
        return grad, None, None

def train(args):

    torch.backends.cuda.enable_math_sdp(False)

    # Config
    #---------------------------------------------#
    with nullcontext("Config"):
        # import yaml
        # with open(args.conf) as f:
        #     config = yaml.load(f, yaml.FullLoader)

        def load_yaml(file):
            import yaml
            with open(file) as f:
                config = yaml.load(f, yaml.FullLoader)
            return config
        
        config = load_yaml(args.conf)

        def merge_dict(d_old, d_new):
            d_ret = copy.deepcopy(d_old)

            for k in d_new:
                if k in d_old:
                    v_old, v_new = d_old[k], d_new[k]

                    if isinstance(v_old, (dict,)) and isinstance(v_new, (dict,)):
                        d_ret[k] = merge_dict(v_old, v_new)
                    else:
                        d_ret[k] = d_new[k]
                else:
                    d_ret[k] = d_new[k]
            return d_ret
        
        loaded = set()
        while "base" in config:
            # config.pop("base")

            if config["base"] in loaded:
                raise Exception(f"found recursive base", config["base"])
            else:
                loaded.add(config["base"])
            base_config = load_yaml(config.pop("base"))
            # base_config.update(config)

            # config = base_config
            config = merge_dict(base_config, config)
        
        if args.name_prefix is not None:
            config["name"] = args.name_prefix + config["name"]
        
        print(config)
        
        CONFIG = copy.deepcopy(config)

        SAVE_ROOT = os.path.join(ROOT, "temp", config["name"])
        os.makedirs(SAVE_ROOT, exist_ok=True)
        
        EXP_NAME = config["name"]

    
        data_cfg  = config["data"]
        model_cfg = config["model"]
        train_cfg = config["train"]

    # Device/DDP
    #---------------------------------------------#
    with nullcontext("Device & DDP"):
        device_control.make_deterministic(seed=172592)

        device = device_control.init_device(args.enable_ddp)
        device_control.ddp_enabled = args.enable_ddp

        torch.backends.cudnn.benchmark     = True
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.set_deterministic_debug_mode("default")

        torch.set_float32_matmul_precision("high") # tf32

        torch.manual_seed(8765 + device_control.get_rank() * 29)
        torch.cuda.manual_seed(8765 + device_control.get_rank() * 29)
        np.random.seed(8765 + device_control.get_rank() * 29)
        random.seed(8765 + device_control.get_rank() * 29)

        # seed = 42
        # torch.manual_seed(seed)
        # torch.cuda.manual_seed(seed)
        # np.random.seed(seed)
        # random.seed(seed)

    # Log
    #---------------------------------------------#
    with nullcontext("Logs"):
        log_dir = os.path.join(ROOT, "Data", "log", config["name"])
        if device_control.get_rank() == 0:
            from torch.utils.tensorboard import SummaryWriter
            os.makedirs(log_dir, exist_ok=True)
            writer = SummaryWriter(log_dir)

            import yaml
            import zipfile
            with zipfile.ZipFile(os.path.join(SAVE_ROOT, "code.zip"), 'w') as zfile:
                def log_file(file_path, save_name):
                    with open(file_path, "r") as f:
                        content = f.read()
                        md_str  = f"## Python Code\n\n<pre><code>\n{content}</pre></code>\n"
                        writer.add_text(save_name, md_str, 0)

                        zfile.writestr(save_name, content)

                log_file(__file__,    "train.py")
                log_file(os.path.join(ROOT, "models", "LAM.py"),  "decoder.py")
                # log_file(args.conf,   "config.yaml")

                zfile.writestr("args.json", json.dumps(vars(args)))

                config_content = yaml.dump(config)
                print(config_content)

                environ_info_s = device_control.get_env_info()

                writer.add_text("config.yaml", f"## Python Code\n\n<pre><code>\n{config_content}</pre></code>\n", 0)
                writer.add_text("environ.log", f"## Python Code\n\n<pre><code>\n{environ_info_s}</pre></code>\n", 0)
                zfile.writestr( "config.yaml", config_content)
        else:
            writer = None

    SCALE = train_cfg.get("scale", 1)
    # MeshTopology & Render setups
    #---------------------------------------------#
    with nullcontext("MeshTopology & Render"):
        TOPOLOGY_CONFIG = {}
        mesh_topology = config.get("mesh_topology", "FLAME2020")
        if mesh_topology in ["FLAME2020", "FLAME2023"]:
            if mesh_topology == "FLAME2020":
                FLAME_MODEL_PATH = os.path.join(ROOT, "Data", "FLAME2020", "generic_model.pkl")
            elif mesh_topology == "FLAME2023":
                FLAME_MODEL_PATH = os.path.join(ROOT, "Data", "FLAME2023", "flame2023.pkl")

            with open(FLAME_MODEL_PATH, "rb") as f:
                data = pickle.load(f, encoding="latin1")

            # v_template = 1000 * data["v_template"]  # convert flame model to millimeter
            texr = np.load(os.path.join(ROOT, "Data", "FLAME2020", "FLAME_texture.npz"))

            TOPOLOGY_CONFIG["ver"]     = torch.as_tensor(data["v_template"].astype(np.float32)).reshape(-1, 3)*SCALE
            TOPOLOGY_CONFIG["tri"]     = torch.as_tensor(data["f"].astype(np.int32)).reshape(-1, 3)
            TOPOLOGY_CONFIG["uv"]      = torch.as_tensor(texr["vt"].astype(np.float32)).reshape(-1, 2)
            TOPOLOGY_CONFIG["uv_tri"]  = torch.as_tensor(texr["ft"].astype(np.int32)).reshape(-1, 3)
            TOPOLOGY_CONFIG["tri_long"]= TOPOLOGY_CONFIG["tri"].long()

            # # TOPOLOGY_CONFIG["tex_mean"]= torch.as_tensor(imageio.imread(os.path.join(ROOT, "Data", "FLAME2020", "tex_mean.png")))[None].float()
            # TOPOLOGY_CONFIG["tex_mean"]= torch.as_tensor(texr["mean"]/255.)[None, ..., [2,1,0]].float()    # 1,h,w,3

            # tex_pca_cache = os.path.join(ROOT, "Data", "tex_pca.bin")
            # if not os.path.exists(tex_pca_cache):
            #     tex_pca = texr["tex_dir"][..., [2,1,0], :8]/255.
            #     tex_pca = np.linalg.pinv(tex_pca.reshape(-1, 8)).T.reshape(tex_pca.shape).astype(np.float32)
            #     # np.save(tex_pca_cache, tex_pca)
            #     tex_pca.tofile(tex_pca_cache)
            # tex_pca = np.fromfile(tex_pca_cache, dtype=np.float32)

            # TOPOLOGY_CONFIG["tex_pca"] = torch.as_tensor(tex_pca).float()   # h,w,3,N
 
            add_tri = np.loadtxt(os.path.join(ROOT, "Data", "FLAME2020", "additional_tri.txt"), dtype=np.int32)
            # TOPOLOGY_CONFIG["wt_tri"] = torch.cat([TOPOLOGY_CONFIG["tri"], torch.as_tensor(add_tri, dtype=TOPOLOGY_CONFIG["tri"].dtype)]) # water tight
            TOPOLOGY_CONFIG["wt_tri"] = torch.as_tensor(np.loadtxt(os.path.join(ROOT, "Data", "FLAME2020", "sdf_tri.txt"), dtype=np.int32), dtype=TOPOLOGY_CONFIG["tri"].dtype)

            TOPOLOGY_CONFIG["wt_tri_long"] = TOPOLOGY_CONFIG["wt_tri"].long()

            # emoca/gdl/layers/losses/MediaPipeLandmarkLosses.py
            # https://github.com/tensorflow/tfjs-models/blob/838611c02f51159afdd77469ce67f0e26b7bbb23/face-landmarks-detection/src/mediapipe-facemesh/keypoints.ts
            # rightEyeIris: [473, 474, 475, 476, 477],
            # leftEyeIris: [468, 469, 470, 471, 472],
            TOPOLOGY_CONFIG["MP_LMK_SEL"] = torch.as_tensor([276, 282, 283, 285, 293, 295, 296, 300, 334, 336,  46,  52,  53,
                55,  63,  65,  66,  70, 105, 107, 249, 263, 362, 373, 374, 380,
                381, 382, 384, 385, 386, 387, 388, 390, 398, 466,   7,  33, 133,
                144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246,
                168,   6, 197, 195,   5,   4, 129,  98,  97,   2, 326, 327, 358,
                0,  13,  14,  17,  37,  39,  40,  61,  78,  80,  81,  82,  84,
                87,  88,  91,  95, 146, 178, 181, 185, 191, 267, 269, 270, 291,
                308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409,
                415, 
                468, 473]) # iris
            
            TOPOLOGY_CONFIG["MP_LMK_WGT"] = torch.ones_like(TOPOLOGY_CONFIG["MP_LMK_SEL"])
            TOPOLOGY_CONFIG["MP_LMK_WGT"][-2:]           = 2.5 # iris
            TOPOLOGY_CONFIG["MP_LMK_WGT"][52:65]         = 2.5 # nose
            TOPOLOGY_CONFIG["MP_LMK_WGT"][[57, 58, 64]]  = 5   # nose tip and wide corner

            TOPOLOGY_CONFIG["MP_LMK_WGT"][65:105]        = 2.5 # mouth
            TOPOLOGY_CONFIG["MP_LMK_WGT"][[72, 90]]      = 5 # mouth outer corner
            TOPOLOGY_CONFIG["MP_LMK_WGT"][[21, 37]]      = 5 # eye outer corner

            # LEFT_OUTTER_LIP_CORNER = 291 # 90
            # RIGHT_OUTTER_LIP_CORNER = 61 # 72
            # LEFT_EYE_LEFT_CORNER = 263   # 21
            # LEFT_EYE_RIGHT_CORNER = 362  # 22
            # RIGHT_EYE_LEFT_CORNER = 133  # 39
            # RIGHT_EYE_RIGHT_CORNER = 33  # 37

            TOPOLOGY_CONFIG["IB_LMK_WGT"] = torch.zeros(68)
            TOPOLOGY_CONFIG["IB_LMK_WGT"][27:36] = 2.5 # nose
            TOPOLOGY_CONFIG["IB_LMK_WGT"][30]    = 5   # nose tip
            TOPOLOGY_CONFIG["IB_LMK_WGT"][48:68] = 2.5 # mouth

            TOPOLOGY_CONFIG["IB_LMK_WGT"][[48, 54]] = 5 # mouth outer corner
            TOPOLOGY_CONFIG["IB_LMK_WGT"][[36, 45]] = 5 # eye outer corner

            flame_mediapipe_lmk_embedding_path = os.path.join(ROOT, "Data", "FLAME2020", "mediapipe_landmark_embedding.npz")
            flame_gaze_lmk_embedding_path      = os.path.join(ROOT, "Data", "FLAME2020", "gaze_landmark_embedding2.npz")
            flame_ibug68_lmk_embedding_path    = os.path.join(ROOT, "Data", "FLAME2020", "landmark_embedding.npy")

            lmk_embeddings_mediapipe = np.load(flame_mediapipe_lmk_embedding_path, 
                allow_pickle=True, encoding='latin1')
            lmk_faces_idx_mediapipe   = torch.tensor(lmk_embeddings_mediapipe['lmk_face_idx'].astype(np.int64), dtype=torch.long)
            lmk_bary_coords_mediapipe = torch.tensor(lmk_embeddings_mediapipe['lmk_b_coords'], dtype=torch.float32)

            lmk_embeddings_gaze = np.load(flame_gaze_lmk_embedding_path, 
                allow_pickle=True, encoding='latin1')

            lmk_faces_idx_gaze   = torch.tensor(lmk_embeddings_gaze['lmk_face_idx'].astype(np.int64), dtype=torch.long)
            lmk_bary_coords_gaze = torch.tensor(lmk_embeddings_gaze['lmk_b_coords'], dtype=torch.float32)

            TOPOLOGY_CONFIG["MP_LMK_face_idx"] = torch.cat([lmk_faces_idx_mediapipe,   lmk_faces_idx_gaze],   dim=0)
            TOPOLOGY_CONFIG["MP_LMK_b_coords"] = torch.cat([lmk_bary_coords_mediapipe, lmk_bary_coords_gaze], dim=0)

            lmk_embeddings_ibug68 = np.load(flame_ibug68_lmk_embedding_path, 
                allow_pickle=True, encoding='latin1')[()]
            lmk_faces_idx_ibug68   = torch.tensor(lmk_embeddings_ibug68['full_lmk_faces_idx'][0].astype(np.int64), dtype=torch.long)
            lmk_bary_coords_ibug68 = torch.tensor(lmk_embeddings_ibug68['full_lmk_bary_coords'][0], dtype=torch.float32)

            TOPOLOGY_CONFIG["IB_LMK_face_idx"] = torch.cat([lmk_faces_idx_ibug68],   dim=0)
            TOPOLOGY_CONFIG["IB_LMK_b_coords"] = torch.cat([lmk_bary_coords_ibug68], dim=0)

            def get_landmark4d(vertices, face_idx, b_coords):
                batch_size, num_verts, num_c = vertices.shape

                lmk_face_idx = face_idx.unsqueeze(dim=0).expand(batch_size, -1)
                lmk_b_coords = b_coords.unsqueeze(dim=0).expand(batch_size, -1, -1)

                lmk_faces    = torch.index_select(TOPOLOGY_CONFIG["tri_long"], 0, lmk_face_idx.reshape(-1)).view(batch_size, -1)       # BS,K*3
                # print(torch.gather(vertices, 1, lmk_faces.unsqueeze(-1).expand(-1, -1, num_c)).shape, lmk_faces.shape)
                lmk_vertices = torch.gather(vertices, 1, lmk_faces.unsqueeze(-1).expand(-1, -1, num_c)).reshape(batch_size, -1, 3, num_c)  # BS,K,3,3
    
                landmark_4d = torch.einsum('blfi,blf->bli', lmk_vertices, lmk_b_coords)
                return landmark_4d

            def get_landmark2d(vertices, face_idx, b_coords):
                landmark_4d =  get_landmark4d(vertices, face_idx, b_coords)
                landmark_2d = landmark_4d[..., :2] / landmark_4d[..., 3:]
                return 0.5*landmark_2d+0.5


        elif mesh_topology == "FaceScape":

            data = np.load(os.path.join(ROOT, "Data", "3DMM_FaceScape.npz"), allow_pickle=True)
            ver = (data["id_mean"] + data["exp_mean"]).reshape(-1, 3)
            tri = (data["tri"]).reshape(-1, 3)
            
            TOPOLOGY_CONFIG["ver"]     = torch.as_tensor(ver.astype(np.float32)).reshape(-1, 3)*SCALE
            TOPOLOGY_CONFIG["tri"]     = torch.as_tensor(tri.astype(np.int32)).reshape(-1, 3)
            TOPOLOGY_CONFIG["uv"]      = torch.as_tensor(data["uv"].astype(np.float32)).reshape(-1, 2)
            TOPOLOGY_CONFIG["uv_tri"]  = torch.as_tensor(data["uv_tri"].astype(np.int32)).reshape(-1, 3)

        for k, v in TOPOLOGY_CONFIG.items():
            TOPOLOGY_CONFIG[k] = v.to(device)
        
        # render setup
        fov  = 15
        tan  = np.tan(np.deg2rad(fov/2))
        cot  = 1/tan
        zz   = -2.0*SCALE # -2500*(np.tan(np.deg2rad(12/2)) * cot)
        # n, f = 500, 3000
        n, f = 0.01, 10*SCALE
        t    = n*tan
        r    = n*tan
        np_w2v = np.array([
            [ 1,  0,  0,  0],
            [ 0,  1,  0,  0],
            [ 0,  0,  1, zz],
            [ 0,  0,  0,  1]
            ], dtype=np.float32)
        np_v2n = np.array([
            [n/r,   0,  0, 0],
            [  0, n/t,  0, 0],
            [  0,   0, -(f+n)/(f-n), -2*f*n/(f-n)],
            [  0,   0, -1, 0]
            ], dtype=np.float32)
        m2v = torch.as_tensor(np_w2v).unsqueeze(0).to(device)
        ndc = torch.as_tensor(np_v2n)
        reverse_y = torch.diag(torch.as_tensor([1,-1,1,1]).float())
        # ndc = (ndc @ reverse_y).unsqueeze(0).to(device)
        ndc = (ndc).unsqueeze(0).to(device)

        RENDER_DEFAULT = {
            "m2v": m2v,
            "ndc": ndc,
        }

        # print(m2v, ndc)
    
    with open(os.path.join(ROOT, "Data", "LAM_symmetric.txt"), "r") as f:
        vi0_lst, vi1_lst, wgt_lst = [], [], []
        idx_lst = []
        for l in f.readlines():
            vi2_wgt = l.strip().split()
            vi0_lst.append(int(vi2_wgt[0]))
            vi1_lst.append(int(vi2_wgt[1]))
            idx_lst.append((int(vi2_wgt[0]), int(vi2_wgt[1])))
            wgt_lst.append(float(vi2_wgt[2]))
        
        # LAM_SYM_IDX = torch.as_tensor(idx_lst, dtype=torch.long,    device=device)
        LAM_SYM_IDX = torch.as_tensor([vi0_lst, vi1_lst], dtype=torch.long, device=device) # 2, L
        LAM_SYM_WGT = torch.as_tensor(wgt_lst, dtype=torch.float32, device=device)[:,None] # L, 1

    LAM_SKIN_INDX = torch.as_tensor(np.load("Data/LAM_skin_region.npy")).long().to(device)

    # Datasets
    #---------------------------------------------#
    with nullcontext("Dataset"):
        # def get_datasets_by_config(dataset_cfg, mode="train"):
        #     datasets    = {}
        #     for key, cfg in enumerate(dataset_cfg):
        #         train_dataset = get_class(cfg.get("type"))(*cfg.get("args"), **cfg.get("kwargs"))
        #         print(train_dataset, f"#sample: {len(train_dataset)}")

        #         datasets[key] = train_dataset
        #     return datasets
        
        # image_dataset = IndexDataset(JoinDataset(get_datasets_by_config(dataset_cfg)))

        datasets = {}
        # noimg_ds = {}
        group_ds = {}
        all_pid_list = []
        base_pid = 0
        tag_dict = {}
        for k, d_cfg in data_cfg.items():
            m_type   = d_cfg.get("type")
            m_args   = d_cfg.get("args",   list())
            m_kwargs = d_cfg.get("kwargs", dict())

            d_tmp = copy.deepcopy(d_cfg)
            d_tmp["kwargs"].pop("down_scale", None)
            tag_dict[k] = d_tmp

            D = get_class(m_type)(*m_args, **m_kwargs)

            print(f"{k} {len(D)}")
            if len(D) > 0:
                for ik, iv in D[0].items():
                    print(f"{k} [{ik}] {getattr(iv, 'shape', type(iv))}")

                    if ik == "light":
                        print(ik, iv[:4])
                    if ik == "exp":
                        print(ik, iv)
                    if ik == "eye_pose":
                        print(ik, iv)
                    if ik in ["m2v", "c2w"]:
                        # x, y, z = iv[:3, 0].numpy(), iv[:3, 1].numpy(), iv[:3, 2].numpy()
                        # xy_z = np.cross(x, y) @ z
                        # yz_x = np.cross(y, z) @ x
                        # zx_y = np.cross(z, x) @ y
                        # print(ik, iv, (xy_z, yz_x, zx_y))
                        print(ik, iv)

                        # m2v = iv
                        # c2w = np.linalg.inv(m2v)
                        # c2w[:3, 1:3] *= -1
                        # c2w = torch.as_tensor(c2w)
                        # w2c = torch.inverse(c2w)
                        # world_view_transform = w2c.transpose(0, 1)
                        # camera_center_lam = world_view_transform.inverse()[3, :3]

                        # m2v = torch.as_tensor(iv)
                        # camera_center_our = m2v.inverse()[:3, 3] # BS, 3

                        # print(torch.allclose(camera_center_our, camera_center_lam), camera_center_our, camera_center_lam,)

                    if ik == "ndc":
                        fov = 2*np.arctan(1/iv.reshape(4, 4)[0, 0])
                        # val = inv_sigmoid(fov/self.max_fov).item()
                        print(ik, f"fov={np.rad2deg(fov)}", iv)

            if "group" in k:
                group_ds[k] = D
                pid      = np.array(D.pid_list)
                _,pid    = np.unique(pid, return_inverse=True)  # make sure pid is [0, N)
                pid      = pid + base_pid
                base_pid = base_pid + len(np.unique(pid))

                all_pid_list.append(pid)
            else:
                datasets[k] = D
                # noimg_ds[k] = copy.deepcopy(D)
                # noimg_ds[k].dummy_image = True
        # train_dataset = IndexDataset(JoinDataset(datasets))
        # noimg_dataset = IndexDataset(JoinDataset(noimg_ds))
        train_dataset = JoinDataset(datasets) if len(datasets) > 0 else []
        group_dataset = JoinDataset(group_ds) if len(group_ds) > 0 else []
        # noimg_dataset = JoinDataset(noimg_ds)
        if args.max_length is not None and args.max_length < len(train_dataset):
            train_dataset = torch.utils.data.Subset(train_dataset, range(args.max_length))
            # noimg_dataset = torch.utils.data.Subset(noimg_dataset, range(args.max_length))
        
        print("#train", len(train_dataset))
        print("#group", len(group_dataset))

    # Networks
    #---------------------------------------------#
    with nullcontext("Networks"):
        Encoder_cfg = model_cfg["Encoder"]
        Decoder_cfg = model_cfg["Decoder"]

        from models.LAM import Dinov2FusionWrapper, LAMDecoder, GaussianModel, EnvNetwork

        def blend_pred_gt(pred, gt, current_step):
            ret = { k: v for k, v in pred.items() }

            gt_dict = {
                "shape": F.pad(gt["shape"], (0, ret["shape"].size(-1) - gt["shape"].size(-1)), "constant", 0),
                "exp":   F.pad(gt["exp"],   (0, ret["exp"].size(-1)   - gt["exp"].size(-1)  ), "constant", 0),
                "jaw_pose": gt["jaw_pose"],
                "eye_pose": gt["eye_pose"],

                "m2v":       gt["m2v"],
                "ndc":       gt["ndc"],
                "neck_pose": gt["neck_pose"],
            }

            for t in ["m2v", "shape"]:
                decay   = BLEND_DECAY_CFG.get(t, 0.00002)  # half by 100k step
                rand_v  = torch.rand(ret["shape"].size(0), device=device)
                from_gt = rand_v < min(1.0, (0.7)**(decay*current_step))

                if t == "shape":
                    for k in ["shape", "exp", "jaw_pose", "eye_pose"]:
                        gt_val = gt_dict[k]
                        ret[k] = torch.where(from_gt.unsqueeze(-1).expand(-1, gt_val.size(-1)), gt_val, ret[k])
                else:
                    for k in ["m2v", "ndc"]:
                        gt_val = gt_dict[k]
                        ret[k] = torch.where(from_gt.reshape(-1, 1, 1).expand(-1, *gt[k].shape[1:]), gt_val, ret[k])
                    for k in ["neck_pose"]:
                        gt_val = gt_dict[k]
                        ret[k] = torch.where(from_gt.unsqueeze(-1).expand(-1, gt_val.size(-1)), gt_val, ret[k])
            return ret
        
        def get_gt_image(data):
            if GTIMG_WITH_BACK:
                return data["image"]
            else:
                return data["image"] * (data["seg_reg"].sum(dim=-1, keepdim=True)>0).float()
            # if GTIMG_WITH_BACK:
            #     return data["image"]
            # else:
            #     # phase.name == "image"
            #     if "seg_reg" in data:
            #         image   = data["image"]
            #         mask_gt = (data["seg_reg"].sum(dim=-1, keepdim=True) > 0).float()
            #         image   = image*(mask_gt) + (1-mask_gt)
            #         return image
            # # else:
            # #     return data["image"] * (data["seg_reg"].sum(dim=-1, keepdim=True)>0).float()
            # return data["image"]
        
        def get_patchd_image(image, segim, m2v, ndc):
            _, H, W, _ = image.shape

            input_list = []

            if "img" in PATCH_D_CHANNELS:
                input_list.append(2*image - 1)
            if "seg" in PATCH_D_CHANNELS:
                input_list.append(2*segim2oldrgb(segim) - 1)
            if "segdetach" in PATCH_D_CHANNELS:
                input_list.append(2*segim2oldrgb(segim.detach()) - 1)
            if "cam" in PATCH_D_CHANNELS:
                ray_ro, ray_rd = get_ray_image(m2v, ndc, H=H, W=W)
                # input_list.append(torch.cat([ray_ro, ray_rd], dim=-1))
                input_list.append(ray_rd)
            return torch.cat(input_list, dim=-1)

        def get_nviewd_image(image, segim, m2v, ndc):
            _, H, W, _ = image.shape

            input_list = []

            if "img" in NVIEW_D_CHANNELS:
                input_list.append(2*image - 1)
            if "seg" in NVIEW_D_CHANNELS:
                input_list.append(2*segim2oldrgb(segim) - 1)
            if "segdetach" in NVIEW_D_CHANNELS:
                input_list.append(2*segim2oldrgb(segim.detach()) - 1)
            if "cam" in NVIEW_D_CHANNELS:
                ray_ro, ray_rd = get_ray_image(m2v, ndc, H=H, W=W)
                input_list.append(torch.cat([ray_ro, ray_rd], dim=-1))
            return torch.cat(input_list, dim=-1)

        import nvdiffrast.torch as dr
        drctx = dr.RasterizeCudaContext(device=device)
        def get_styled_image(image, segim, geobuf, data, blur_sigma=0):
            m2v, ndc = data["m2v"].detach(), data["ndc"].detach()

            BS, H, W, _ = image.shape
            with torch.no_grad():
                mask = (segim.sum(dim=-1, keepdim=True) > 0).float().detach()

            if STYLED_IMAGE_BG == "white":
                image = image*mask + (1-mask)
            elif STYLED_IMAGE_BG == "black":
                image = image*mask
            elif STYLED_IMAGE_BG == "render":
                image = image

            input_list = [2*image-1, 2*segim2oldrgb(segim)-1]  # white background
            if len(STYLED_COND_IMG) > 0:
                with torch.no_grad():
                    # n_shape, n_exp = Decoder.gs_renderer.config.n_shape, Decoder.gs_renderer.config.n_exp
                    n_shape, n_exp = Decoder.flame_cfg.n_shape, Decoder.flame_cfg.n_exp

                    flame_param = model_dict["Decoder"].pack_flame_param(data)
                    # rest_vertex, orig_vertex, flame_vertex, flame_lmk3d, joint_transform = model_dict["Decoder"].gs_renderer.flame(**flame_param._asdict())
                    rest_vertex, orig_vertex, flame_vertex, flame_lmk3d, joint_transform, code = model_dict["Decoder"].gs_renderer.forward_flame(flame_param)

                    v_pad = F.pad(flame_vertex, (0, 1), "constant", 1)

                    # proj_v = (homo_v @ (m2v.transpose(-1, -2) @ (ndc @ self.flip_axes).transpose(-1, -2)))
                    flip_axes = model_dict["Decoder"].gs_renderer.flip_axes
                    reverse_y = torch.diag(torch.as_tensor([1,-1,1,1]).float().to(image.device))
                    # ndc @ flip_axes @ m2v @ v
                    # v @ m2v.T @ (ndc@flip_axes).T
                    # proj_v = (v_pad @ (m2v.transpose(-1, -2) @ (ndc @ flip_axes).transpose(-1, -2))).contiguous()
                    proj_v = (v_pad @ (m2v.transpose(-1, -2) @ (ndc @ reverse_y).transpose(-1, -2))).contiguous()

                    rast, _  = dr.rasterize(drctx, proj_v, TOPOLOGY_CONFIG["tri"], resolution=[H, W])
                    # rast, _  = dr.rasterize(drctx, proj_v, TOPOLOGY_CONFIG["wt_tri"], resolution=[H, W])

                    if "normal" in STYLED_COND_IMG:
                        # normal: channel=3
                        if "normal" in geobuf:
                            im_nrm = geobuf["normal"]*mask
                        else:
                            ver, tri = flame_vertex, TOPOLOGY_CONFIG["tri_long"]

                            face_nrm = torch.cross(ver[:,tri[:,1]]-ver[:,tri[:,0]], ver[:,tri[:,2]]-ver[:,tri[:,0]], dim=-1)
                            rot_nrm  = F.normalize(face_nrm, dim=-1)     # B,Nf,3

                            im_nrm  = torch.zeros((BS,H,W,3), device=rot_nrm.device)
                            for bi in range(BS):
                                tri_ind = rast[bi,...,-1]
                                pix_msk = tri_ind >= 1           # H,W
                                tri_ind = tri_ind[tri_ind>=1]-1  # N
                                im_nrm[bi,pix_msk] = rot_nrm[bi, tri_ind.long()]

                        input_list.append(im_nrm)

                    if "uv" in STYLED_COND_IMG:
                        # uv: channel=3
                        im_uv, _ = dr.interpolate(TOPOLOGY_CONFIG["uv"], rast, TOPOLOGY_CONFIG["uv_tri"])
                        input_list.append(2*im_uv-1)

            
            # print([t.shape for t in input_list])

            cond_list  = [m2v.flatten(1), ndc.flatten(1)]

            # inpt, cond = torch.cat(input_list, dim=-1), torch.cat(cond_list, dim=-1)

            # blur
            blur_size = np.floor(blur_sigma * 3)
            if blur_size > 0:
                f = torch.arange(-blur_size, blur_size + 1, device=device).div(blur_sigma).square().neg().exp2()
                f = f / f.sum()
                # inpt = upfirdn2d.filter2d(inpt.permute(0, 3, 1, 2), f).permute(0, 2, 3, 1)
                input_list[0] = upfirdn2d.filter2d(input_list[0].permute(0, 3, 1, 2), f).permute(0, 2, 3, 1)

            inpt, cond = torch.cat(input_list, dim=-1), torch.cat(cond_list, dim=-1)

            return inpt, cond

        def depth_to_normal(depth, m2v, ndc, depth_type="dist"):
            ray_ori, ray_dir = get_primary_ray(m2v, ndc, H=depth.size(1), W=depth.size(2))
            # print(ray_ori.shape, ray_dir.shape, depth.shape)
            if depth_type == "dist":
                ray_dir = F.normalize(ray_dir, dim=-1)
            elif depth_type == "z":
                pass

            pos = ray_ori.expand_as(ray_dir) + ray_dir * depth
            # pos = depth[..., -3:]

            u2d = pos[:, 1:-1, 2:] - pos[:, 1:-1, :-2]
            v2d = pos[:, 2:, 1:-1] - pos[:, :-2, 1:-1]
            dep_nrm = F.normalize(torch.cross(v2d, u2d, dim=-1), dim=-1)
            dep_nrm = F.pad(dep_nrm, (0, 0, 1, 1, 1, 1), "constant", 0)

            return dep_nrm
        
        @device_control.torch_compile_or_jit
        def segim2oldrgb(segim):
            # works ok with (hair, glass) and hairg
            # eye face   -> red, green
            # hair glass -> blue
            # teeth      -> white
            # cloth      -> blue
            eye_f = segim[..., :2]
            teeth = segim[..., -2, None]
            other = segim[..., 2:]
            return torch.cat([eye_f+teeth, other.sum(dim=-1, keepdim=True)], dim=-1)

        @device_control.torch_compile_or_jit
        def get_ray_image(m2v, ndc, H:int, W:int):
            ray_org, ray_dir = get_primary_ray(m2v, ndc, H=H, W=W)
            ray_dir = F.normalize(ray_dir, dim=-1)
            ray_org = ray_org.expand_as(ray_dir)
            return ray_org, ray_dir

        def get_primary_ray_from_dict(params, H:int, W:int):
            # m2w               = torch.zeros(len(params["rotation"]), 4, 4, device=params["rotation"].device)
            # m2w[:, :3, :3]    = batch_rodrigues(params["rotation"])
            # m2w[:,  3,  3]    = 1
            # w2v, ndc          = params["m2v"], params["ndc"]
            # m2v               = w2v @ m2w
            m2v               = params["m2v"].clone()
            m2v[:, :3, :3]    = params["m2v"][:, :3, :3] @ batch_rodrigues(params["rotation"])
            ray_ori, ray_dir  = get_primary_ray(m2v, ndc, H=H, W=W)
            ray_dir           = F.normalize(ray_dir, dim=-1)
            return ray_ori, ray_dir

        print_gpu_mem_usage(message="before encoder")
        Encoder = Dinov2FusionWrapper(
            model_name="dinov2_vitl14_reg",
            freeze=False,
            encoder_feat_dim=1024,
        )

        print_gpu_mem_usage(message="before decoder")
        Decoder = LAMDecoder(**Decoder_cfg.get("kwargs", {}))

        print(Decoder)

        lam_ckpt = os.path.join(ROOT, "3rdparty", "LAM", "model_zoo/lam_models/releases/lam/lam-20k/step_045500/model.safetensors")
        ckpt = load_file(lam_ckpt, device='cpu')

        encoder_state_dict = {}
        decoder_state_dict = {}
        for k, v in ckpt.items():
            splited = k.split(".")

            if k.startswith("encoder"):
                encoder_state_dict[".".join(splited[1:])] = v
            else:
                decoder_state_dict[k] = v

        missing, wrong = Encoder.load_state_dict(encoder_state_dict, strict=False)
        print(f"load [encoder] missig:{missing} wrong:{wrong}")

        missing, wrong = Decoder.load_state_dict(decoder_state_dict, strict=False)
        print(f"load [decoder] missig:{missing} wrong:{wrong}")

        model_dict = {
            "Encoder":     Encoder,
            "Decoder":     Decoder,
        }
        
        if "EnvNet" in model_cfg:
            model_dict["EnvNet"] = EnvNetwork(**model_cfg["EnvNet"].get("kwargs", {}))
            print(model_dict["EnvNet"])

        if "Teacher" in model_cfg:
            from models.dino_encoder import DinoEncoder
            model_dict["Teacher"] = DinoEncoder(model_cfg["Teacher"])
            # model_dict["Teacher"].requires_grad_(False)

        if "Sapiens" in model_cfg:
            from models.sapiens_encoder import SapiensEncoders
            model_dict["Sapiens"] = SapiensEncoders(model_cfg["Sapiens"])
            # model_dict["Sapiens"].requires_grad_(False)


        print_gpu_mem_usage(message="before drop")
        for k in train_cfg.get("drop_models", []):
            model_dict.pop(k, None)
        print_gpu_mem_usage(message="after drop")

        # Decoder -> Decoder_ema
        for k, m in model_dict.items():
            if "ema" in k:
                ok = k.split("_")[0]
                om = model_dict[ok]
                m.load_state_dict(om.state_dict())

        for k, v in model_dict.items():
            if k in ["Encoder", "Decoder"] and writer is not None:
                param = sum([p.numel() for p in v.parameters()])
                print(f"## {k}:{param/2**20:.2f}MB")
                writer.add_text(f"NetArch/{k}", f"## {k} arch\n\nParams:{param/2**20:.2f}MB\n\n<pre><code>\n{v}</pre></code>\n", 0)
        
        print_gpu_mem_usage(message="before DDP")
        multi_device_ctx, main_process_dcr, model_dict = device_control.send_model_to_device(model_dict, device)
        print_gpu_mem_usage(message="after DDP")

        # for k in ["Decoder", "Decoder_ema"]:
        #     model_dict[k].transformer.bfloat16()
        if "ICLight" in model_cfg and model_cfg["ICLight"] is not False:
            from models.ICLight import ICLightAlbedo
            model_dict["ICLight"] = ICLightAlbedo(device)

        delight = L0Smoothing(param_lambda=0.01, param_kappa=4)

        Encoder = model_dict["Encoder"] 
        Decoder = model_dict["Decoder"] 

    # Train Setups
    #---------------------------------------------#
    with nullcontext("Train Setups"):
        loss_cfg  = config.get("loss",  {})
        train_cfg = config.get("train", {})

        optimizer_cfg = config.get("optimizer", {"type": "torch.optim.AdamW"})
        scheduler_cfg = config.get("scheduler", None)

        amp_scaler = torch.cuda.amp.GradScaler(init_scale=1, enabled=args.enable_amp)

        E_BEG, E_END = 0, train_cfg.get("training_epochs", 10)

        # data
        NUM_WORKERS     = train_cfg.get("num_workers",  4)
        FIX_IMAGE_CAM   = train_cfg.get("fix_image_cam", False)

        # model
        INTERP_KWARGS   = train_cfg.get("interp_kwargs", {"mode": "bilinear", "align_corners": False})
        # mode="bilinear", align_corners=False)
        DINO_IMAGE_RES  = train_cfg.get("dino_image_res", 504)

        # loss
        IMAGE_LOSS      = train_cfg.get("image_loss",  "l1_ssim")
        SEGIM_LOSS      = train_cfg.get("segim_loss",  "l1_ssim")
        SEGPD_LOSS      = train_cfg.get("segpd_loss",  "mse")
        GTIMG_WITH_BACK = train_cfg.get("gtimg_with_back",  True)
        # ALWAYS_GT_CAM   = train_cfg.get("always_gt_cam",  True)
        # BLEND_CAM_DECAY = train_cfg.get("blend_cam_decay",  0.0002)
        BLEND_DECAY_CFG = train_cfg.get("blend_decay_cfg", {}) 

        N_NOVEL_VIEW    = train_cfg.get("n_novel_view", 1)
        NOVEL_VIEW_IS   = train_cfg.get("novel_view_is", True)
        PATCHD_GAMMAS   = train_cfg.get("patchd_gammas", [16])
        PATCHD_MAX      = train_cfg.get("patchd_max", 0.5)
        NOVELD_MAX      = train_cfg.get("noveld_max", 0.5)
        STYLED_IMAGE_BG = train_cfg.get("styled_image_bg", "white")
        STYLED_COND_IMG = train_cfg.get("styled_cond_img", [])
        IMAGE_LOSS_MASK = train_cfg.get("image_loss_mask", False)
        # SEG_LOSS_TARGET = train_cfg.get("seg_loss_target", "seg")

        IC_MATCH_STEPS  = train_cfg.get("ic_match_steps", [0])
        IC_MATCH_LOSS   = train_cfg.get("ic_match_loss",  "l1")
        L0SMOOTH_STEPS  = train_cfg.get("l0smooth_steps", [1, 6])

        GLOBAL_RGH_R    = train_cfg.get("global_rgh_r",  None)
        GLOBAL_MET_R    = train_cfg.get("global_met_r",  None)
        GLOBAL_BCG_R    = train_cfg.get("global_bcg_r",  None)

        SKIN_RGH_MAX    = train_cfg.get("skin_rgh_max",  0.6)
        SKIN_MET_MIN    = train_cfg.get("skin_met_min",  0.05)
        SKIN_MET_INIT   = train_cfg.get("skin_met_init", 0.1)
        GLOBAL_OCC_MIN  = train_cfg.get("global_occ_min",0.8)
        RGH_SMOOTH_MUL  = train_cfg.get("rgh_smooth_mul",10)
        MET_SMOOTH_MUL  = train_cfg.get("met_smooth_mul",10)
        OCC_SMOOTH_MUL  = train_cfg.get("occ_smooth_mul",10)

        SHADOW_SCALE_K  = train_cfg.get("shadow_scale_k",20)
        SHADOW_SCALE_MIN= train_cfg.get("shadow_scale_min",0.1)
        SHADOW_SCALE_MAX= train_cfg.get("shadow_scale_max",0.5)

        GRAD_NORM       = train_cfg.get("grad_norm",   None)
        ACCUMULATE_ITER = train_cfg.get("accumulate_iter", 1)

        LMK_GRAD_ATTR   = train_cfg.get("lmk_wise_attr",   ["m2v", "ndc", "neck_pose", "jaw_pose", "eye_pose", "shape", "exp", "eyelid"])
                    # ["m2v", "ndc", "neck_pose", "exp"]
        GROUP_SIZE      = train_cfg.get("group_size", 2)
        DIAG_FLAT_IDX   = [(gi+1)**2-1 for gi in range(GROUP_SIZE)] # [0, G-1]
        FRAME_WISE_ATTR = train_cfg.get("frame_wise_attr", ["m2v", "ndc", "bg_raw", "neck_pose", "jaw_pose", "eye_pose", "shape", "exp", "eyelid"])

        LOG_STATE_STEPS = train_cfg.get("log_state_steps", 1000)
        LOG_LGRAD_STEPS = train_cfg.get("log_lgrad_steps", None)
        EVALUATE_EPOCHS = train_cfg.get("evaluate_epochs", list(range(0, E_END, 1)) + [E_END-1])

        EVAL_DOWNSCALE  = train_cfg.get("eval_downscale",  1)
        EVAL_INTERVAL   = train_cfg.get("eval_interval",   0)
        EVALUATE_STEPS  = train_cfg.get("evaluate_steps",  [])
        # SAVING_N_EPOCHS = train_cfg.get("saving_n_epochs", 10)
        # SAVING_N_KIMGS  = train_cfg.get("saving_n_kimgs",  500)
        SAVE_INTERVAL = train_cfg.get("save_interval",  5000)

        CHECKPOINT_MOE = train_cfg.get("checkpoint_moe", "none")

        # step_total, step_interval = E_END*len(train_dataset), (SAVE_INTERVAL)//args.batch_size
        step_total, step_interval = E_END*len(train_dataset), SAVE_INTERVAL
        SAVE_MODEL_STEPS = list(range(step_interval, step_total+1, step_interval))
        print("save model steps", SAVE_MODEL_STEPS[:100])

        GLOBAL_BATCH_SIZE = args.batch_size
        LOCAL_BATCH_SIZE  = GLOBAL_BATCH_SIZE // device_control.get_world_size()

        TRAIN_ENCODER     = train_cfg.get("train_encoder",  False)

        LPIPS_NET      = train_cfg.get("lpips_net", "vgg") # ["vgg", "alex"]
        EVAL_LPIPS_NET = train_cfg.get("eval_lpips_net", "alex")
        INIT_OCCLUSION = train_cfg.get("init_occlusion", "none")

        N_GPU = device_control.get_world_size()

        # if LOG_LGRAD_STEPS is not None:
        #     assert ACCUMULATE_ITER == 1, f"when log_lgrad_steps is not None, gradient accumulate should be 1 (no accumulate) current is {ACCUMULATE_ITER}. gradient will be manipulated for loss gradient logging"
        if ACCUMULATE_ITER != 1:
            print(f"when gradient accumulate is not 1, log_lgrad will be disabled")
            # LOG_LGRAD_STEPS = None

        BETA_THRESHOLD = 0.015

        # img_collate_fn = torch.utils.data.default_collate
        def img_collate_fn(data_list):
            # IGNORE_LABEL = ["ib_lmk_68"]
            IGNORE_LABEL = ["vid_path"]
            IGNORE_LABEL = []
            item_list = []
            # print("collate_fn", len(data_list))
            for i, data in enumerate(data_list):
                item = dict(data)

                m2v, ndc = data["m2v"], data["ndc"]

                if FIX_IMAGE_CAM is True:
                    # match with vfhq style 
                    J = np.array([-0.00155373, -0.14600852, -0.08243508])
                    if torch.is_tensor(m2v):
                        rot = m2v[:3, :3].clone().cpu().numpy()
                        t3d = m2v[ 3, :3].clone().cpu().numpy()
                        m2v = m2v.clone()
                        
                        m2v[:3,:3] = torch.eye(3)
                        m2v[:3, 3] += rot@J - J
                        # m2v[ 3,:3] += rot@J - J
                        # m2v[ 3, 2] *= -1
                        
                        # ori_p = rot@p+t3d = rot@(p-J)+J+new_t3d = rot@p - rot@J + new_t3d + J
                        # new_t3d = t3d + rot@J - J
                    else:
                        rot = m2v[:3, :3].copy()
                        t3d = m2v[ 3, :3].copy()
                        m2v = m2v.copy()
                        m2v[:3,:3] = np.eye(3)
                        m2v[:3, 3] += rot@J - J
                        # m2v[ 3, 2] *= -1
                    c2w = np.linalg.inv(m2v)
                    c2w[:3, 1:3] *= -1

# m2v [[ 1.          0.          0.         -0.01314568]
#  [ 0.          1.          0.         -0.01210159]
#  [ 0.          0.          1.         -0.8542284 ]
                    # print(m2v)

                    # J = np.array([[-0.00155373, -0.14600852, -0.08243508]])
                    # c2w[3,  1:2] *= -1
                    # print(c2w)
                else:
                    # old-style (c2w is not fixed)
                    c2w = np.linalg.inv(m2v)
                    c2w[:3, 1:3] *= -1

                S = 256
                S = data["image"].shape[0]/2

                K   = np.eye(4)
                K[0, 0] = S*ndc[0, 0]
                K[0, 2] = S
                K[1, 1] = S*ndc[1, 1]
                K[1, 2] = S

                item["c2w"] = c2w
                item["K"]   = K
                
                mask = (data["seg_reg"].sum(dim=-1, keepdim=True)>0).float()
                item["image_bg"]  = item["image"]*(1-mask) + (mask)

                item["ori_image"] = item["image"]
                item["raw_image"] = item["raw_image"]*mask + (1-mask)
                item["image"]     = item["image"]*mask + (1-mask)

                # print("rotation" not in item)

                if "rotation" not in item:
                    item["rotation"]    = np.zeros(3, dtype=np.float32)
                    item["translation"] = np.zeros(3, dtype=np.float32)

                    # match with vfhq style 
                    if FIX_IMAGE_CAM:
                        rvec, _ = cv2.Rodrigues(rot)
                        item["rotation"] = rvec.flatten().astype(np.float32)

                item_list.append(item)
            
            return torch.utils.data.default_collate(item_list)

        def grp_collate_fn(data_list):
            # IGNORE_LABEL = ["ib_lmk_68"]
            IGNORE_LABEL = ["vid_path"]
            IGNORE_LABEL = []
            item_list = []
            # print("collate_fn", len(data_list))
            for i, data in enumerate(data_list):
                item = dict(data)

                m2v, ndc = data["m2v"], data["ndc"]

                c2w = np.linalg.inv(m2v)
                c2w[:3, 1:3] *= -1

                S = 256
                S = data["image"].shape[0]/2

                K   = np.eye(4)
                K[0, 0] = S*ndc[0, 0]
                K[0, 2] = S
                K[1, 1] = S*ndc[1, 1]
                K[1, 2] = S

                item["c2w"] = c2w
                item["K"]   = K

                if "rotation" not in item:
                    item["rotation"]    = np.zeros(3, dtype=np.float32)
                    item["translation"] = np.zeros(3, dtype=np.float32)

                item_list.append(item)
            return torch.utils.data.default_collate(item_list)

        if group_dataset is not None and len(group_dataset) > 0:
            all_pid_array = torch.as_tensor(np.concatenate(all_pid_list), dtype=torch.long)
            train_sampler = TrainSamplerByID(list(range(len(group_dataset))), all_pid_array.detach().cpu().numpy().tolist(), 
                                                # batch_size=max(1, LOCAL_BATCH_SIZE//GROUP_SIZE), 
                                                batch_size=LOCAL_BATCH_SIZE, 
                                                group_size=GROUP_SIZE, seed=110)

            valid_sampler = TrainSamplerByID(list(range(len(group_dataset))), all_pid_array.detach().cpu().numpy().tolist(),
                                                batch_size=LOCAL_BATCH_SIZE, 
                                                group_size=GROUP_SIZE, seed=110)
        # train_sampler.RATE_D_S = LOCAL_BATCH_SIZE - 1

        # valid_sampler = TrainSamplerByID(list(range(len(train_dataset))), all_pid_array.detach().cpu().numpy().tolist(), batch_size=LOCAL_BATCH_SIZE, group_size=GROUP_SIZE, seed=110)
        # valid_sampler.RATE_D_S = LOCAL_BATCH_SIZE - 1

        if args.enable_ddp:
            print(f"using DistributedSampler with num_workers={NUM_WORKERS}")

            DistributedSampler = torch.utils.data.DistributedSampler

            if train_dataset is not None and len(train_dataset) > 0:
                train_dataset_copy = copy.deepcopy(train_dataset)
                img_loader = torch.utils.data.DataLoader(train_dataset_copy, batch_size=LOCAL_BATCH_SIZE, collate_fn=img_collate_fn, 
                    sampler=DistributedSampler(train_dataset_copy, drop_last=True),
                    num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
            else:
                img_loader = None

            if group_dataset is not None and len(group_dataset) > 0:
                group_dataset_copy = copy.deepcopy(group_dataset)
                grp_loader = torch.utils.data.DataLoader(group_dataset_copy, collate_fn=grp_collate_fn, 
                    batch_sampler=train_sampler,
                    num_workers=NUM_WORKERS, pin_memory=True)
            else:
                grp_loader = None

            # # noimg_dataset_copy = copy.deepcopy(noimg_dataset)
            # noimg_dataset_copy = noimg_dataset
            # m3d_loader = torch.utils.data.DataLoader(noimg_dataset_copy, batch_size=LOCAL_BATCH_SIZE, collate_fn=img_collate_fn, 
            #     sampler=DistributedSampler(noimg_dataset_copy),
            #     num_workers=1)

            if writer is not None:
                # random but with fixed sequence https://pytorch.org/docs/stable/notes/randomness.html
                g = torch.Generator()
                g.manual_seed(0)

                if train_dataset is not None and len(train_dataset) > 0:
                    valid_img_loader = torch.utils.data.DataLoader(copy.deepcopy(train_dataset), batch_size=LOCAL_BATCH_SIZE, collate_fn=img_collate_fn,
                        shuffle=True, generator=g)
                else:
                    valid_img_loader = None

                if group_dataset is not None and len(group_dataset) > 0:
                    valid_grp_loader = torch.utils.data.DataLoader(copy.deepcopy(group_dataset), batch_sampler=valid_sampler, collate_fn=grp_collate_fn,
                        generator=g)
                else:
                    valid_grp_loader = None
            else:
                valid_img_loader = torch.utils.data.DataLoader(list(range(len(train_dataset))), batch_size=LOCAL_BATCH_SIZE)

                if group_dataset is not None and len(group_dataset) > 0:
                    valid_grp_loader = torch.utils.data.DataLoader(list(range(len(group_dataset))), batch_sampler=valid_sampler)
                else:
                    valid_grp_loader = None
        else:
            print(f"using DefaultSampler with num_workers={NUM_WORKERS}")

            if train_dataset is not None and len(train_dataset) > 0:
                train_dataset_copy = copy.deepcopy(train_dataset)
                img_loader = torch.utils.data.DataLoader(train_dataset_copy, batch_size=LOCAL_BATCH_SIZE, collate_fn=img_collate_fn, 
                    shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
            else:
                img_loader = None

            if group_dataset is not None and len(group_dataset) > 0:
                group_dataset_copy = copy.deepcopy(group_dataset)
                grp_loader = torch.utils.data.DataLoader(group_dataset_copy, collate_fn=grp_collate_fn, 
                    batch_sampler=train_sampler,
                    num_workers=NUM_WORKERS, pin_memory=True)
            else:
                grp_loader = None

            # noimg_dataset_copy = noimg_dataset
            # m3d_loader = torch.utils.data.DataLoader(copy.deepcopy(noimg_dataset), batch_size=LOCAL_BATCH_SIZE, collate_fn=img_collate_fn, 
            #     shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)

            if train_dataset is not None and len(train_dataset) > 0:
                valid_img_loader = torch.utils.data.DataLoader(copy.deepcopy(train_dataset), batch_size=LOCAL_BATCH_SIZE, collate_fn=img_collate_fn,
                    shuffle=True, pin_memory=True)
            else:
                valid_img_loader = None

            if group_dataset is not None and len(group_dataset) > 0:
                valid_grp_loader = torch.utils.data.DataLoader(copy.deepcopy(group_dataset), batch_sampler=valid_sampler, collate_fn=grp_collate_fn,
                pin_memory=True)
            else:
                valid_grp_loader = None

        test_loader_d = {}
        # for k, v in test_dataset_d.items():
        #     test_loader_d[k] = torch.utils.data.DataLoader(v, batch_size=args.batch_size, collate_fn=geo_collate_fn)

        # beta = nn.Parameter(torch.full((1,), 0.1).detach().clone().requires_grad_(True)).to(device)
        pgrp = []

        p_groups = optimizer_cfg.get("groups", None) # default: add all
        if p_groups is None:
            pgrp.append({
                    "name": "decoder",
                    "params": Decoder.parameters(),
                })
        else:
            import re
            covered = set()
            for cfg in p_groups:
                regex = cfg.pop("regex")
                group_dict = copy.deepcopy(cfg)
                params     = []

                if ":" in regex:
                    mname, regex = regex.split(":")
                    model = model_dict.get(mname, Decoder)
                else:
                    model = Decoder

                for k, v in model.named_parameters():
                    if k not in covered \
                        and re.match(regex, k) is not None:
                        params.append(v)
                        covered.add(k)
                if len(params) == 0:
                    print(f"failed to find match and uncovered parameter with {regex}")
                group_dict["params"] = params

                lr = cfg.get("lr", None)
                if lr is None or lr > 0:
                    pgrp.append(group_dict)
        
        optm = get_class(optimizer_cfg.get("type"))(pgrp, *optimizer_cfg.get("args", []), **optimizer_cfg.get("kwargs", {}))
        schd = get_class(scheduler_cfg.get("type"))(optm, *scheduler_cfg.get("args", []), **scheduler_cfg.get("kwargs", {})) if scheduler_cfg is not None else None

        phases = []
        if img_loader is not None:
            phases.append(EasyDict(name="image", dataloader=img_loader, opt=optm, lr_scheduler=schd))
        if grp_loader is not None:
            phases.append(EasyDict(name="group", dataloader=grp_loader, opt=optm, lr_scheduler=schd))
        # phases.append(EasyDict(name="mimic", dataloader=m3d_loader, opt=optm, lr_scheduler=schd))

        phases = [ p for p in phases if p.name not in train_cfg.get("skip_phase", list()) ]

        param_info = []

        for key, mod in model_dict.items():
            model_train_num, model_total_num = 0, 0
            model_buffer_num = 0
            for p in mod.parameters():
                if p.requires_grad:
                    model_train_num += p.numel()
                model_total_num += p.numel()

            for b in mod.buffers():
                model_buffer_num += b.numel()

            mod_type = type(mod).__name__
            param_info.append({
                "name": f"{key}({mod_type})", 
                "train_param": model_train_num, "total_param": model_total_num, 
                "other": f"buffer={model_buffer_num}"
                })

        optim_params = set()
        for phase in phases:
            optim_total_num = 0
            optim_train_num = 0
            lr, wd = 0, 0

            opt_type = type(phase.opt).__name__
            for pgn, pg in enumerate(phase.opt.param_groups):
                group_train_num, group_total_num = 0, 0
                for param in pg["params"]:
                    optim_params.add(param)
                    if param.requires_grad:
                        group_train_num += param.numel()
                    group_total_num += param.numel()
                
                pg["lr"] *= (args.batch_size*ACCUMULATE_ITER/32)

                lr, wd = pg["lr"], pg["weight_decay"]
                betas, eps = pg["betas"], pg["eps"]

                if "name" in pg:
                    pgn = pg["name"]

                param_info.append({
                    "name": f"phase:{phase.name}({opt_type}[{pgn}])", 
                    "train_param": group_train_num, "total_param": group_total_num, 
                    "other": f"lr={lr} wd={wd} betas={betas} eps={eps}"
                    })

                optim_train_num += group_train_num
                optim_total_num += group_total_num

            if optim_total_num == 0:
                print(f"[phase:{phase.name}] Params optim train/total: {optim_train_num/2**20:.2f}/{optim_total_num/2**20:.2f}%")
            else:
                print(f"[phase:{phase.name}] Params optim train/total: {optim_train_num/2**20:.2f}/{optim_total_num/2**20:.2f}, {optim_train_num/optim_total_num*100:.2f}%")

            for pg in phase.opt.param_groups:
                name = pg.get("name", None)
                group_total_num = 0
                for param in pg["params"]:
                    lr, wd = pg["lr"], pg["weight_decay"]
                    group_total_num += param.numel()
                    betas, eps = pg["betas"], pg["eps"]
                print(f"    pg:{name} params: {group_total_num/2**10:.2f}K lr:{lr}, wd:{wd}, betas:{betas}, eps:{eps}, scheduler: {phase.get('lr_scheduler', None)}")

        pit_key   = ["name", "train_param", "total_param", "other"]
        pit_head  = "|".join([k for k in pit_key])
        pit_sepr  = "|".join([ "---" for k in pit_key])

        pit_data = []
        for pi in param_info:
            pit_data.append("|".join([ str(pi.get(k, None)) for k in pit_key]))
        pit_data  = "\n".join(pit_data)
        pi_str    = f"{pit_head}\n{pit_sepr}\n{pit_data}"

        if writer:
            print(pi_str)
            writer.add_text(f"ParamInfo", pi_str, 0)

        tensor_tracker = TensorTracker()

        class L1SSIM(nn.Module):
            def __init__(self, lambda_=0.2):
                super().__init__()

                self.lambda_ = lambda_

                self.l1_loss   = nn.L1Loss()
                self.ssim      = SSIM()
            
            def forward(self, pd_img, gt_img):
                pd_img, gt_img = pd_img.permute(0, 3, 1, 2), gt_img.permute(0, 3, 1, 2)
                if gt_img.is_inference():
                    gt_img = gt_img.clone()

                l1   = self.l1_loss(pd_img, gt_img)
                ssim = self.ssim(   pd_img, gt_img)

                # return (1-self.lambda_)*l1 + (self.lambda_)*(1-ssim)
                return l1 + (1-ssim)

        class MSESSIM(nn.Module):
            def __init__(self, lambda_=0.2):
                super().__init__()

                self.lambda_ = lambda_

                self.mse_loss  = nn.MSELoss()
                self.ssim      = SSIM()
            
            def forward(self, pd_img, gt_img):
                pd_img, gt_img = pd_img.permute(0, 3, 1, 2), gt_img.permute(0, 3, 1, 2)
                if gt_img.is_inference():
                    gt_img = gt_img.clone()

                mse  = self.mse_loss(pd_img, gt_img)
                ssim = self.ssim(    pd_img, gt_img)

                return (1-self.lambda_)*mse + (self.lambda_)*(1-ssim)

        ssim  = SSIM().to(device)
        lpips = LPIPS(net_type=LPIPS_NET).to(device).eval()
        eval_lpips = LPIPS(net_type=EVAL_LPIPS_NET).to(device).eval() if EVAL_LPIPS_NET != LPIPS_NET else lpips

        def get_image_loss(name):
            if name == "l1_ssim":
                image_loss = L1SSIM().to(device)
            elif name == "l1":
                image_loss = nn.L1Loss()
            elif name == "mse_ssim":
                image_loss = MSESSIM().to(device)
            elif name == "mse":
                image_loss = nn.MSELoss()
            return image_loss

        image_loss = get_image_loss(IMAGE_LOSS)

        if SEGIM_LOSS == IMAGE_LOSS:
            segim_loss = image_loss
        else:
            segim_loss = get_image_loss(SEGIM_LOSS)

        if SEGPD_LOSS == IMAGE_LOSS:
            segpd_loss = image_loss
        elif SEGPD_LOSS == SEGIM_LOSS:
            segpd_loss = segim_loss
        else:
            segpd_loss = get_image_loss(SEGPD_LOSS)

        # gan_loss     = GANLoss().to(device)

        weight_cfg = loss_cfg.get("weight", {})
        decay_cfg  = loss_cfg.get("decay",  {})

        INIT_STEPS = 1000

        def compute_loss(phase, data, step=None):
            loss_d = {}
            weight_d = copy.deepcopy(weight_cfg.get(phase.name))
            # weight_d = weight_cfg

            for k, decay_args in decay_cfg.get(phase.name, {}).items():
                if k in weight_d:
                    scale, dec_s = decay_args[:2]
                    if len(decay_args) > 2:
                        min_v, max_v = 1, 1
                        if scale > 1:
                            max_v = decay_args[2]
                        else:
                            min_v = decay_args[2]

                        weight_d[k] = weight_d[k] * np.clip(scale ** (1/dec_s), min_v, max_v)
                    else:
                        weight_d[k] = weight_d[k] * (scale ** (1/dec_s))

            img_wgt     = min(step/1e3, 1)
            s_match_wgt = min(step/(5*1e3), 1)
            
            init_factor = (1-step/INIT_STEPS)

            BLUR_INIT_SIGMA = 8
            blur_sigma = max(1 - step / (10 * 1e3), 0) * BLUR_INIT_SIGMA

            use_patchd_loss = "Style_D" in model_dict and weight_d.get("patchd", 0) > 0
            use_noveld_loss = "Style_D" in model_dict and weight_d.get("noveld", 0) > 0

            # Decoder.renderer.grt_shader.shadow_scale = min(step/(20*1e3), 0.8)
            Decoder.renderer.grt_shader.shadow_scale = np.clip(step/(SHADOW_SCALE_K*1e3), SHADOW_SCALE_MIN, SHADOW_SCALE_MAX)
            # Decoder.renderer.grt_shader.n_samples_x  = min(step/(50*1e3), 0.8)
            
            # blend predicted and GT condition
            # if phase.name == "image":
            if phase.name in ["image", "group"]:
                # if use_mv_img_loss:
                    # origin_data = data

                # mv_d = {k:v[LOCAL_BATCH_SIZE:] for k, v in data.items()}
                # data = {k:v[:LOCAL_BATCH_SIZE] for k, v in data.items()}
            
                image    = data["image"]
                B,H,W,C  = image.shape
                pixel_gt = get_gt_image(data)
                # mask_gt  = data.get("mask", None)
                bcgim_gt = data.get("image_bg", None)
                
                raw_image = data["raw_image"]
                ori_image = data.get("ori_image", None)

                if "mask" in data:
                    mask_gt = data["mask"]
                elif "seg_reg" in data:
                    mask_gt = (data["seg_reg"].sum(dim=-1, keepdim=True) > 0).float()
                else:
                    mask_gt = None
                
                # if phase.name == "image":
                # #     pixel_gt = pixel_gt*(mask_gt) + (1-mask_gt)
                #     raw_image = raw_image*(mask_gt) + (1-mask_gt)

                # if phase.name == "group":
                #     pixel_gt = torch.repeat_interleave(pixel_gt, GROUP_SIZE, dim=0)           # batch_size*group_size
                #     mask_gt  = torch.repeat_interleave(mask_gt,  GROUP_SIZE, dim=0)           # batch_size*group_size

                #     if "seg_reg" in data:
                #         data["seg_reg"] = torch.repeat_interleave(data["seg_reg"], GROUP_SIZE, dim=0)

                #     if "seg_cls" in data:
                #         data["seg_cls"] = torch.repeat_interleave(data["seg_cls"], GROUP_SIZE, dim=0)

                #     if "mp_lmk_478" in data:
                #         data["mp_lmk_478"] = torch.repeat_interleave(data["mp_lmk_478"], GROUP_SIZE, dim=0)

                #     if "ib_lmk_68" in data:
                #         data["ib_lmk_68"] = torch.repeat_interleave(data["ib_lmk_68"], GROUP_SIZE, dim=0)

                #     if "ib_lmk_vld" in data:
                #         data["ib_lmk_vld"] = torch.repeat_interleave(data["ib_lmk_vld"], GROUP_SIZE, dim=0)

                m2v_nvl = ndc_nvl = None
                if weight_d.get("noveld", 0) > 0 or weight_d.get("novelc", 0) > 0 or weight_d.get("novels", 0) > 0:
                    # noveld: novel-view discriminate
                    # novelc: novel-view, field consistency
                    # novels: novel-view, EMA predicted segmentation mask as pseudo-label
                    with torch.no_grad():
                        # if device_control.ddp_enabled:
                        #     m2v_all = device_control.gather(data["m2v"])
                        #     ndc_all = device_control.gather(data["ndc"])
                            
                        #     index   = torch.randperm(len(m2v_all), device=device)[:len(decoded["m2v"])]
                        #     m2v_nvl = m2v_all[index]
                        #     ndc_nvl = ndc_all[index]
                        # else:
                        #     m2v_nvl = torch.roll(data["m2v"], 1, 0)
                        #     ndc_nvl = torch.roll(data["ndc"], 1, 0)
                        
                        prob = NOVEL_VIEW_SAMPLES["prob"]
                        # indx = np.random.choice(np.arange(len(prob)), p=prob)
                        indx = torch.multinomial(prob, B*N_NOVEL_VIEW)

                        uniform = 1/(2*np.pi)

                        # m2v_nvl = NOVEL_VIEW_SAMPLES["m2v"][indx].to(device)
                        # ndc_nvl = NOVEL_VIEW_SAMPLES["ndc"][indx].to(device)
                        wgt_nvl = (uniform/(prob[indx]+1e-7)).to(device, dtype=torch.float32)

                        if N_NOVEL_VIEW > 1:
                            m2v_nvl = torch.repeat_interleave(data["m2v"], N_NOVEL_VIEW, dim=0).clone()
                            ndc_nvl = torch.repeat_interleave(data["ndc"], N_NOVEL_VIEW, dim=0).clone()
                        else:
                            m2v_nvl = data["m2v"].clone()
                            ndc_nvl = data["ndc"].clone()

                        rand_scale = (0.8 + torch.rand((B*N_NOVEL_VIEW,1), device=device)*(1.5 - 0.8))  # [0.6, 1.5]

                        m2v_nvl = NOVEL_VIEW_SAMPLES["m2v"][indx].clone().to(device)
                        ndc_nvl = NOVEL_VIEW_SAMPLES["ndc"][indx].clone().to(device)
                        m2v_nvl[:, :3, 3] = m2v_nvl[:, :3, 3]*rand_scale   # t3d

                        # m2v_nvl[:, :3, :3].copy_(NOVEL_VIEW_SAMPLES["m2v"][indx][:, :3, :3].to(device))  # rot
                        # m2v_nvl[:, :3, 3] = m2v_nvl[:, :3, 3]*rand_scale   # t3d
                        # # ndc_nvl = NOVEL_VIEW_SAMPLES["ndc"][indx].to(device)

                        # m2v_nvl = 

                        # if device_control.ddp_enabled:
                        #     m2v_all = device_control.gather(data["m2v"])
                        #     ndc_all = device_control.gather(data["ndc"])

                        #     # sy  = torch.linalg.norm(m2v_all[:, :2, 0], dim=-1)
                        #     # yaw = torch.arctan2(m2v_all[:, 0, 2], sy)               # B
                        #     yaw   = torch.arctan2(-m2v_all[:,2,0], m2v_all[:,0,0])

                        #     # sy    = torch.linalg.norm(data["m2v"][:, :2, 0], dim=-1)
                        #     # yawl  = torch.arctan2(data["m2v"][:, 0, 2], sy)             # b
                        #     yawl  = torch.arctan2(-data["m2v"][:,2,0], data["m2v"][:,0,0])
                        #     diff  = (yawl[:, None] - yaw[None, :])                  # b, B

                        #     index = torch.multinomial(diff.abs(), N_NOVEL_VIEW).flatten()    # b*n

                        #     m2v_nvl = m2v_all[index].clone()
                        #     ndc_nvl = ndc_all[index].clone()
                        # else:
                        #     if N_NOVEL_VIEW == 1:
                        #         m2v_nvl = torch.roll(data["m2v"], 1, 0)
                        #         ndc_nvl = torch.roll(data["ndc"], 1, 0)
                        #     else:
                        #         m2v_nvl, ndc_nvl = [], []
                        #         for i in range(N_NOVEL_VIEW):
                        #             m2v_nvl.append(torch.roll(data["m2v"], i+1, 0))
                        #             ndc_nvl.append(torch.roll(data["ndc"], i+1, 0))
                        #         m2v_nvl, ndc_nvl = torch.cat(m2v_nvl), torch.cat(ndc_nvl)

                with torch.inference_mode():
                    # print(data["img_path"])
                    if "Sapiens" in model_dict:
                        sapiens_dict = model_dict["Sapiens"](image)
                    else:
                        sapiens_dict = {}

                    if TRAIN_ENCODER is False:
                        if phase.name == "image":
                            prm = Encoder(F.interpolate(raw_image.permute(0, 3, 1, 2), (DINO_IMAGE_RES, DINO_IMAGE_RES), **INTERP_KWARGS))
                        elif phase.name == "group":
                            prm = Encoder(F.interpolate(raw_image[::GROUP_SIZE].permute(0, 3, 1, 2), (DINO_IMAGE_RES, DINO_IMAGE_RES), **INTERP_KWARGS))

                # print("GROUP_SIZE", GROUP_SIZE) 
                renamed_params = {
                    "betas":       data["shape"],
                    "expr":        data["exp"],
                    "neck_pose":   data["neck_pose"],
                    "jaw_pose":    data[ "jaw_pose"],
                    "eyes_pose":   data[ "eye_pose"],
                    "rotation":    data["rotation"],
                    "translation": data["translation"],
                    "m2v":         data["m2v"],
                    "ndc":         data["ndc"],
                    "c2w":         data["c2w"],
                    "K":           data["K"],
                }

                if phase.name == "image":
                    flame_params    = {k:v for k, v in renamed_params.items()}
                    flame_params_bv = {k:v.unflatten(0, (-1, 1)) for k, v in renamed_params.items()}
                elif phase.name == "group":
                    flame_params    = {k:v[::GROUP_SIZE] for k, v in renamed_params.items()}
                    flame_params_bv = {k:v.unflatten(0, (-1, GROUP_SIZE)) for k, v in renamed_params.items()}

                if TRAIN_ENCODER is False:
                    f = prm.clone().requires_grad_(True)      # batch_size
                else:
                    if phase.name == "image":
                        f = Encoder(F.interpolate(raw_image.permute(0, 3, 1, 2), (DINO_IMAGE_RES, DINO_IMAGE_RES), **INTERP_KWARGS))
                    elif phase.name == "group":
                        f = Encoder(F.interpolate(raw_image[::GROUP_SIZE].permute(0, 3, 1, 2), (DINO_IMAGE_RES, DINO_IMAGE_RES), **INTERP_KWARGS))

                # print(phase.name, "image_feat", f.shape)

                decoded = Decoder.decode_image_feature(f, flame_params) # batch_size
                # if phase.name == "image":
                #     decoded["env_map"] = model_dict["EnvNet"](bcgim_gt if bcgim_gt is not None else raw_image, flame_params)
                # elif phase.name == "group":
                #     decoded["env_map"] = model_dict["EnvNet"](bcgim_gt[::GROUP_SIZE] if bcgim_gt is not None else raw_image[::GROUP_SIZE], flame_params)
                if phase.name == "image":
                    # decoded["env_map"] = model_dict["EnvNet"](ori_image if ori_image is not None else raw_image, flame_params)
                    decoded.update(model_dict["EnvNet"](ori_image if ori_image is not None else raw_image, flame_params))
                elif phase.name == "group":
                    # decoded["env_map"] = model_dict["EnvNet"](ori_image[::GROUP_SIZE] if ori_image is not None else raw_image[::GROUP_SIZE], flame_params)
                    decoded.update(model_dict["EnvNet"](ori_image[::GROUP_SIZE] if ori_image is not None else raw_image[::GROUP_SIZE], flame_params))

                if args.debug and step % 10 == 0:
                    if ori_image is not None:
                        raw_bcg = torch.cat([raw_image, ori_image], dim=2).flatten(0, 1).clamp(0, 1)
                    else:
                        raw_bcg = torch.cat([raw_image, raw_image], dim=2).flatten(0, 1).clamp(0, 1)
                    imageio.imwrite(os.path.join(SAVE_ROOT, f"bcgim-{phase.name}-{step}.png"), (255*raw_bcg.detach().cpu().numpy()).astype(np.uint8))

                l_repa_proj = 0
                if weight_d.get("repa_proj", 0) > 0:
                    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=False):
                        t_feat = model_dict["Teacher"](raw_image)
                    s_feat = decoded["mid_feat"]
                    l_repa_proj = -torch.cosine_similarity(t_feat, s_feat).mean()

                l_ss_pred = 0
                if weight_d.get("ss_pred", 0) > 0:
                    s_out = decoded["ssa_reg"]
                    # print(t_out.shape, s_out.shape)
                    l_ss_pred = (mask_gt*F.mse_loss(t_out, s_out, reduction="none")).mean()

                if step == 0: 
                    for k, v in data.items():
                        if torch.is_tensor(v):
                            print(phase.name, "data", k, v.shape)
                    for k, v in decoded.items():
                        if torch.is_tensor(v):
                            print(phase.name, "decoded", k, v.shape, v.requires_grad, v.grad_fn)
                        elif isinstance(v[0], GaussianModel):
                            for kk in ["xyz", "opacity", "rotation", "scaling", "shs", "offset", "roughness", "metallic", "occlusion"]:
                                vv = getattr(v[0], kk, None)
                                if torch.is_tensor(vv):
                                    print(phase.name, "decoded gs", kk, vv.shape, vv.requires_grad, vv.grad_fn)

                # if phase.name == "image":
                #     b_data  = blend_pred_gt(decoded, data, step) # batch_size
                # else:
                #     b_data = {}
                #     for k, v in decoded.items():
                #         # if k in ["m2v", "ndc", "bg_raw"]:
                #         if k in FRAME_WISE_ATTR:
                #             # match with the input image: [a_0, a_0, a_1, a_1, b_0, b_0, b_1, b_1]
                #             b_data[k] = torch.repeat_interleave(v, GROUP_SIZE, dim=0)
                #         else:
                #             # swap between group: [a_0, a_1, a_0, a_1, b_0, b_1, b_0, b_1]
                #             b_data[k] = torch.repeat_interleave(v.unflatten(0, (-1, GROUP_SIZE)), GROUP_SIZE, dim=0).flatten(0, 1)

                #     gt_data = {}
                #     for k in ["m2v", "ndc", "bg_raw", "neck_pose", "jaw_pose", "eye_pose", "shape", "exp", "eyelid"]:
                #         if k in data:
                #             gt_data[k] = torch.repeat_interleave(data[k], GROUP_SIZE, dim=0)

                #     b_data  = blend_pred_gt(b_data, gt_data, step)  # batch_size*group

                # if step == 0: 
                #     for k, v in b_data.items():
                #         if torch.is_tensor(v):
                #             print(phase.name, "b_data", k, v.shape, v.requires_grad, v.grad_fn)

                # pixel_render, pixel_alpha, pixel_depth, pixel_normal, aux = Decoder.render_3dgs(b_data, b_data["m2v"], b_data["ndc"], H=H, W=W)

                # pixel_render = Decoder.render_animate_gs(decoded, flame_params, c2w, K, H=rdH, W=rdW)

                # # pixel_render = pixel_render + (1-pixel_alpha) # white background
                # pixel_render = pixel_render*mask + (1-mask)
                # pixel_render = pixel_render.clamp(0, 1)

                c2w_bv = flame_params_bv["c2w"]
                K_bv   = flame_params_bv["K"]

                # pixel_render, pixel_alpha, pixel_depth, pixel_normal, aux = Decoder.render_3dgs(r_data, r_data["m2v"], r_data["ndc"], H=rdH, W=rdW)
                pixel_render, pixel_alpha, pixel_depth, pixel_normal, aux = Decoder.render_animate_gs(decoded, flame_params_bv, c2w_bv, K_bv, H=H, W=W)

                if step == 0: 
                    print("render img/alp/dep/nrm", pixel_render.shape, pixel_alpha.shape, pixel_depth.shape, pixel_normal.shape)
                    for k, v in aux.items():
                        if torch.is_tensor(v):
                            print(phase.name, "render aux", k, v.shape, v.requires_grad, v.grad_fn)
                    
                    for n, v in zip(
                        ["xyz", "rgb", "nrm", "opa", "sca", "rot"],
                        aux["gs_attr"]
                    ):
                        print("render aux gs_attr", n, v.shape, v.requires_grad, v.grad_fn)

                l_img_mse= (pixel_render.clamp(0, 1) - pixel_gt).square().mean()
                # l_img_gs = (pixel_render - pixel_gt).square().mean() if IMAGE_LOSS == "mse" else (l1_with_ssim(pixel_render, pixel_gt))
                # l_img_gs = image_loss(pixel_render, pixel_gt)
                if IMAGE_LOSS_MASK:
                    l_img_gs = image_loss(pixel_render*mask_gt, pixel_gt*mask_gt)
                else:
                    l_img_gs = image_loss(pixel_render, pixel_gt)
                # l_lpips  = lpips(2*pixel_render.permute(0, 3, 1, 2)-1, 2*pixel_gt.permute(0, 3, 1, 2)-1).mean() if weight_d.get("lpips", 0) > 0 else 0
                if weight_d.get("lpips", 0) > 0:
                    if IMAGE_LOSS_MASK:
                        # white bg
                        img_rd, img_gt = pixel_render*mask_gt + (1-mask_gt), pixel_gt*mask_gt + (1-mask_gt)
                    else:
                        img_rd, img_gt = pixel_render, pixel_gt
                    l_lpips  = lpips(2*img_rd.permute(0, 3, 1, 2)-1, 2*img_gt.permute(0, 3, 1, 2)-1).mean()
                else:
                    l_lpips = 0

                # l_alp_gs = (pixel_alpha - mask_gt).square().mean() if mask_gt is not None else 0
                l_alp_gs = segim_loss(pixel_alpha, mask_gt) if mask_gt is not None else 0

                # part-wise mse
                with torch.no_grad():
                    # if phase.name == "image":
                    #     error = (pixel_render - pixel_gt).square()
                    # else:
                    #     error = (pixel_render - pixel_gt).square()[::GROUP_SIZE]
                    error = (pixel_render - pixel_gt).square()

                    if "seg_reg" in data:
                        old_m  = segim2oldrgb(data["seg_reg"])
                        head_m = data["seg_reg"][..., :2].sum(dim=-1) > 0  # face eye
                        free_m = data["seg_reg"][..., 2] > 0               # hair glass teeth cloth
                        back_m = data["seg_reg"].sum(dim=-1) < 1e-3
                        tensor_tracker.add("head_mse", error[head_m].mean())
                        tensor_tracker.add("free_mse", error[free_m].mean())
                        tensor_tracker.add("back_mse", error[back_m].mean())

                l_seg_reg, l_seg_cls = 0, 0
                with nullcontext("segim"):
                    if "seg_reg" in data and "segim" in aux:
                        l_seg_cls = F.binary_cross_entropy(aux["segim"], data["seg_reg"])

                        # l_seg_reg = (aux["segim"] - data["seg_reg"]).square().mean()
                        # l_seg_reg = (aux["segim"] - data["seg_reg"]).square().mean() if IMAGE_LOSS == "mse" else F.l1_loss(aux["segim"], data["seg_reg"])

                        l_seg_reg = segim_loss(aux["segim"], data["seg_reg"])
                        # if SEG_LOSS_TARGET == "seg":
                        #     l_seg_reg = segim_loss(aux["segim"], data["seg_reg"])
                        # elif SEG_LOSS_TARGET == "alpha":
                        #     l_seg_reg = l_alp_gs # segim_loss(pixel_alpha, mask_gt)

                        if "seg_reg" in decoded:
                            if decoded["seg_reg"].shape[1:3] != data["seg_reg"].shape[1:3]:
                                gt_segim = F.interpolate(data["seg_reg"].permute(0, 3, 1, 2), decoded["seg_reg"].shape[1:3], mode="nearest").permute(0, 2, 3, 1)
                            else:
                                gt_segim = data["seg_reg"]
                            if phase.name == "group":
                                gt_segim = gt_segim[::GROUP_SIZE]
                            l_seg_reg = l_seg_reg + segpd_loss(decoded["seg_reg"], gt_segim)

                l_ss_match = 0
                if weight_d.get("ss_match", 0) > 0:
                    if weight_d.get("ss_pred", 0) > 0:
                        s_out = decoded["ssa_reg"]
                    else:
                        s_out = sapiens_dict

                    l_nrm_cos = l_dep_cor = 0
                    if "normal" in s_out:
                        # normal
                        if phase.name == "image":
                            gt_nrm        = s_out["normal"].float()
                        elif phase.name == "group":
                            # gt_nrm        = torch.repeat_interleave(s_out["normal"].float(), GROUP_SIZE, dim=0)
                            gt_nrm        = s_out["normal"].float()
                        rot           = (data["m2v"][:, :3, :3]).transpose(-1, -2)
                        # m2w           = batch_rodrigues(data["rotation"])
                        # rot           = (data["m2v"][:, :3, :3] @ m2w).transpose(-1, -2)
                        world_normal  = torch.einsum("bhwi,bji->bhwj", gt_nrm, rot.detach())

                        normal_weight = (mask_gt[..., 0])*(pixel_alpha[..., 0].detach())

                        # depth_normal  = depth_to_normal(pixel_depth[..., :1], data["m2v"].detach(), data["ndc"].detach(), "z")
                        # l_nrm_cos     = (mask_gt[..., 0]*(1 - F.cosine_similarity(pixel_normal, world_normal.detach(), dim=-1))).mean() + \
                        #                 (mask_gt[..., 0]*(1 - F.cosine_similarity(depth_normal, world_normal.detach(), dim=-1))).mean()
                        l_nrm_cos     = (normal_weight*(1 - F.cosine_similarity(pixel_normal, world_normal.detach(), dim=-1))).mean()

                        if "env_nrm" in decoded:
                            predict_normal = F.interpolate(decoded["env_nrm"].permute(0, 3, 1, 2), world_normal.shape[1:3], mode="bilinear").permute(0, 2, 3, 1)
                            # print(decoded["env_nrm"].shape, predict_normal.shape, world_normal.shape)
                            l_nrm_cos     = l_nrm_cos + 0.3*(normal_weight*(1 - F.cosine_similarity(predict_normal, world_normal.detach(), dim=-1))).mean()
                        
                        # if step % 50 == 0:
                        #     depth_normal  = depth_to_normal(pixel_depth[..., :1], data["m2v"].detach(), data["ndc"].detach(), "z")
                        #     nrms = 0.5 + 0.5*torch.cat([pixel_depth[...,:1].expand(-1,-1,-1,3), world_normal, pixel_normal, depth_normal], dim=2).flatten(0, 1)
                        #     imageio.imwrite(os.path.join(SAVE_ROOT, f"normal-{step}.png"), (255*nrms.detach().cpu().numpy()).astype(np.uint8))

                        if args.debug and step % 10 == 0:
                            print(normal_weight.shape)

                            im_nrm = torch.zeros_like(image, device=device)
                            ver, tri = aux["vertex"], Decoder.renderer.flame_model.faces_up # aux["triangle"]

                            ray_m2v   = data["m2v"].to(device)
                            ray_ndc   = data["ndc"].to(device)
                            org, dir  = get_primary_ray(ray_m2v, ray_ndc, H=H, W=W)
                            dir       = F.normalize(dir, dim=-1)
                            b,h,w,_   = dir.shape

                            query_ray = torch.cat([org.expand_as(dir), dir], dim=-1) # 1,N,6

                            faces = ver[:, tri.flatten()].reshape(b, -1, 3, 3)
                            f_nrm = F.normalize(torch.cross(faces[:,:,1]-faces[:,:,0], faces[:,:,2]-faces[:,:,0],dim=-1),dim=-1)
                            i_map, d_map, p_map = PrimaryRayFunction.apply(faces, query_ray.flatten(1, 2))                    

                            i_map = i_map.reshape(b, h, w)

                            for bi in range(b):
                                mask = i_map[bi]>=0
                                print("mask", bi, mask.float().mean())
                                im_nrm[bi][mask] = f_nrm[bi, i_map[bi][mask]]

                            nrm_dep = torch.cat([normal_weight[...,None].expand(-1,-1,-1,3), 0.5+0.5*pixel_normal, 0.5+0.5*world_normal, 0.5+0.5*im_nrm], dim=2).flatten(0, 1)
                            imageio.imwrite(os.path.join(SAVE_ROOT, f"ss_match-{phase.name}-{step}.png"), (255*nrm_dep.detach().cpu().numpy()).astype(np.uint8))
                    
                    if "depth" in s_out:
                        gt_dep = mask_gt*s_out["depth"].float()
                        pd_dep = mask_gt*pixel_depth[..., :1]

                        l_dep_cor = []
                        for bi in range(B):
                            R = torch.corrcoef(torch.stack((pd_dep[bi], gt_dep[bi]), dim=0).reshape(2, -1))
                            # l_dep_cor.append(R[0, 1] / (R[0, 0] * R[1, 1]).sqrt())
                            l_dep_cor.append(R[0, 1])
                            # print(f"[{bi}] {R.flatten()}")
                        l_dep_cor = (-torch.stack(l_dep_cor).abs()).mean()

                        # deps = torch.cat([gt_dep, pd_dep], dim=2).flatten(0, 1).expand(-1, -1, 3)
                        # imageio.imwrite(os.path.join(SAVE_ROOT, f"depth-{step}.png"), (255*deps.detach().cpu().numpy()).astype(np.uint8))
                    
                    l_ss_match = l_nrm_cos + l_dep_cor

                l_ic_match = 0
                if "ICLight" in model_dict and weight_d.get("ic_match", 0) > 0 and step % 10 in IC_MATCH_STEPS:
                    with torch.inference_mode():
                        if phase.name == "image":
                            alb_image, mid_images = model_dict["ICLight"](raw_image)
                        else:
                            alb_image, mid_images = model_dict["ICLight"](raw_image[::GROUP_SIZE])

                    has_occlusion = "occlusion" in Decoder.renderer.gs_net.out_layers
                    if phase.name == "image":
                        albedo_buf = aux["material"][..., :3]
                        if has_occlusion:
                            albedo_buf = albedo_buf * aux["material"][..., -1:]
                    else:
                        albedo_buf = aux["material"][::GROUP_SIZE, ..., :3]
                        if has_occlusion:
                            albedo_buf = albedo_buf * aux["material"][::GROUP_SIZE, ..., -1:]
                        
                    # if alb_image.shape[1:] != albedo_buf.shape[1:]:
                    #     alb_image = F.interpolate(alb_image.permute(0, 3, 1, 2), albedo_buf.shape[1:3], mode="bilinear", align_corners=False).permute(0, 2, 3, 1)

                    with torch.no_grad():
                        if phase.name == "image":
                            fg_image   = mask_gt*raw_image
                            brightness = 0.299 * fg_image[..., 0] + 0.587 * fg_image[..., 1] + 0.114 * fg_image[..., 2]  # [B, H, W]

                            k = int(0.95 * brightness.numel()//len(brightness))  # 90%位置的索引
                            thresholds = torch.kthvalue(brightness.flatten(1), k, dim=1).values  # [B]
                            thresholds = thresholds.view(-1, 1, 1)  # [B, 1, 1]
                            mask       = (brightness < thresholds).float()  # [B, H, W]

                            ic_match_wgt = mask[...,None] * mask_gt
                        else:
                            fg_image     = mask_gt[::GROUP_SIZE]*raw_image[::GROUP_SIZE]

                            brightness = 0.299 * fg_image[..., 0] + 0.587 * fg_image[..., 1] + 0.114 * fg_image[..., 2]  # [B, H, W]

                            k = int(0.95 * brightness.numel()//len(brightness))  # 90%位置的索引
                            thresholds = torch.kthvalue(brightness.flatten(1), k, dim=1).values  # [B]
                            thresholds = thresholds.view(-1, 1, 1)  # [B, 1, 1]
                            mask       = (brightness < thresholds).float()  # [B, H, W]

                            ic_match_wgt = mask[...,None] * mask_gt[::GROUP_SIZE]

                    # if phase.name == "image":
                    #     l_ic_match = (mask_gt*(albedo_buf - alb_image).square()).mean()
                    # else:
                    #     l_ic_match = (mask_gt[::GROUP_SIZE]*(albedo_buf - alb_image).square()).mean()

                    # assert alb_image.shape == albedo_buf.shape, f"{alb_image.shape} != {albedo_buf.shape}"

                    # l_ic_match = (ic_match_wgt*(albedo_buf - alb_image).square()).mean()
                    if IC_MATCH_LOSS == "l1":
                        # assert albedo_buf.shape == alb_image.shape, f"{albedo_buf.shape} != {alb_image.shape}"
                        l_ic_match = (ic_match_wgt*(albedo_buf - alb_image).abs()).mean()
                    elif IC_MATCH_LOSS == "lab":
                        alb_buf_lab, alb_img_lab = map(lambda t:rgb_to_lab(t.permute(0,3,1,2)), [albedo_buf, alb_image])
                        l_ic_match = (ic_match_wgt.permute(0,3,1,2)*(alb_buf_lab[:,1:] - alb_img_lab[:,1:]).abs()).mean()
                    elif IC_MATCH_LOSS == "yuv":
                        alb_buf_yuv, alb_img_yuv = map(lambda t:rgb_to_yuv(t.permute(0,3,1,2)), [albedo_buf, alb_image])
                        l_ic_match = (ic_match_wgt.permute(0,3,1,2)*(alb_buf_yuv[:,1:] - alb_img_yuv[:,1:]).abs()).mean()

                    if args.debug:
                        print("ic_match", phase.name, has_occlusion, mask_gt.shape, ic_match_wgt.shape, albedo_buf.shape, alb_image.shape)
                        if phase.name == "image":
                            alb_pd_gt = torch.cat([ic_match_wgt.expand(-1,-1,-1,3), raw_image, alb_image, albedo_buf]+mid_images, dim=2).flatten(0, 1)
                        else:
                            alb_pd_gt = torch.cat([ic_match_wgt.expand(-1,-1,-1,3), raw_image[::GROUP_SIZE], alb_image, albedo_buf]+mid_images, dim=2).flatten(0, 1)
                        imageio.imwrite(os.path.join(SAVE_ROOT, f"albedo-{phase.name}-{step}.png"), (255*alb_pd_gt.detach().cpu().numpy()).astype(np.uint8))

                l_nrm_dep = 0
                if weight_d.get("nrm_dep", 0) > 0:
                    m2v = data["m2v"]
                    sy  = torch.linalg.norm(m2v[:, :2, 0], dim=-1)
                    yaw = torch.arctan2(m2v[:, 0, 2], sy)

                    gt_weight = torch.exp(-0.1*yaw.abs())

                    flip_axes = torch.diag(torch.as_tensor([1,-1,-1], dtype=torch.float32, device=device))
                    rot       = flip_axes @ data["m2v"][:, :3, :3]
                    # rot       = flip_axes @ data["m2v"][:, :3, :3] @ batch_rodrigues(data["rotation"])
                    depth_normal = depth_to_normal(pixel_depth[..., :1], data["m2v"], data["ndc"])
                    # if ROT_NORMAL:
                    #     p_nrm = torch.einsum("bhwi,bji->bhwj", pixel_normal, rot)
                    #     d_nrm = torch.einsum("bhwi,bji->bhwj", depth_normal, rot)
                    # else:
                    #     p_nrm = torch.einsum("bhwi,bji->bhwj", pixel_normal, rot)
                    #     d_nrm = torch.einsum("bhwi,bji->bhwj", depth_normal, rot)
                    nrm_dep_wgt = (pixel_alpha.squeeze(-1) > 0.8).float()

                    l_nrm_dep = (nrm_dep_wgt*(1 - F.cosine_similarity(pixel_normal, depth_normal.detach(), dim=-1))).mean()

                    if args.debug and step % 10 == 0:
                        # print()

                        im_nrm = torch.zeros_like(image, device=device)
                        # ver, tri = aux["vertex"], aux["triangle"]
                        ver, tri = aux["vertex"], Decoder.renderer.flame_model.faces_up # aux["triangle"]

                        ray_m2v   = data["m2v"].to(device)
                        ray_ndc   = data["ndc"].to(device)
                        org, dir  = get_primary_ray(ray_m2v, ray_ndc, H=H, W=W)
                        dir       = F.normalize(dir, dim=-1)
                        b,h,w,_   = dir.shape

                        query_ray = torch.cat([org.expand_as(dir), dir], dim=-1) # 1,N,6

                        faces = ver[:, tri.flatten()].reshape(b, -1, 3, 3)
                        f_nrm = F.normalize(torch.cross(faces[:,:,1]-faces[:,:,0], faces[:,:,2]-faces[:,:,0],dim=-1),dim=-1)
                        i_map, d_map, p_map = PrimaryRayFunction.apply(faces, query_ray.flatten(1, 2))                    

                        i_map = i_map.reshape(b, h, w)

                        for bi in range(b):
                            mask = i_map[bi]>=0
                            print("mask", bi, mask.float().mean())
                            im_nrm[bi][mask] = f_nrm[bi, i_map[bi][mask]]

                        nrm_dep = torch.cat([nrm_dep_wgt[...,None].expand(-1,-1,-1,3), 0.5+0.5*pixel_normal, 0.5+0.5*depth_normal, 0.5+0.5*im_nrm], dim=2).flatten(0, 1)
                        imageio.imwrite(os.path.join(SAVE_ROOT, f"nrm_dep-{phase.name}-{step}.png"), (255*nrm_dep.detach().cpu().numpy()).astype(np.uint8))

                image        = pixel_gt
                image_gray   = 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
                image_grad_x = image_gray[:, :-1, 1:] - image_gray[:, :-1, :-1]  # [B, H-1, W-1]
                image_grad_y = image_gray[:, 1:, :-1] - image_gray[:, :-1, :-1]  # [B, H-1, W-1]
                smooth_wgt   = torch.sqrt(image_grad_x**2 + image_grad_y**2 + 1e-6).unsqueeze(-1)
                smooth_wgt   = torch.exp(-smooth_wgt * 10)

                l_mat_l0smooth = l_mat_smooth = l_occ_match = 0
                with nullcontext("material"):
                    im_mat = aux["material"]

                    if im_mat.size(-1) > 5:
                        albedo, roughness, metallic, occlusion = torch.split(im_mat[..., :6], (3, 1, 1, 1), dim=-1)

                        l_mat_smooth = 1*total_variance_loss2(albedo,     weight=smooth_wgt) + \
                                       RGH_SMOOTH_MUL*total_variance_loss2(roughness,  weight=smooth_wgt) + \
                                       MET_SMOOTH_MUL*total_variance_loss2(metallic,   weight=smooth_wgt) + \
                                       OCC_SMOOTH_MUL*total_variance_loss2(occlusion, weight=smooth_wgt)
                    
                        l_occ_match  = (image_gray.unsqueeze(-1) - occlusion).abs().mean()
                    else:
                        l_mat_smooth = total_variance_loss2(im_mat, weight=smooth_wgt)

                    if weight_d.get("mat_l0smooth", 0) > 0 and step % 10 in L0SMOOTH_STEPS:
                        np_alb = im_mat[...,:3].cpu().detach().numpy()
                        np_l0s = list(map(lambda alb:delight.run(alb), np_alb))
                        gt_l0s = torch.as_tensor(np_l0s, device=im_mat.device)

                        l_mat_l0smooth = F.l1_loss(im_mat[..., :3], gt_l0s)
                
                l_shader_match = 0
                with nullcontext("shader_match"):
                    if weight_d.get("shader_match", 0) > 0:

                        if Decoder.renderer.render_config.get("aux_shader") == "vertex_grt_ao":

                            gt_occ = aux["vert_diffuse2"][...,:1]
                            if Decoder.renderer.render_config.get("occlusion_specular") is True and "vert_specular2" in aux:
                                gt_occ = gt_occ + aux["vert_specular2"][...,:1]

                            if phase.name == "group":
                                gt_occ = gt_occ[::GROUP_SIZE].detach() # single channel
                            else:
                                gt_occ = gt_occ.detach() # single channel

                            # print("occ_shape", gt_occ.shape, len(decoded["gs_model_list"]), decoded["gs_model_list"][0].occlusion.shape)
                            l_shader_match = 0
                            mul            = (s_match_wgt / len(decoded["gs_model_list"])) 
                            for bi in range(len(decoded["gs_model_list"])):
                                l_shader_match = l_shader_match + mul * (decoded["gs_model_list"][bi].occlusion - gt_occ[bi]).abs().mean()

                        elif Decoder.renderer.render_config.get("shader_type") == "vertex_grt_ao":

                            gt_occ = aux["vert_diffuse2"][...,:1]
                            if Decoder.renderer.render_config.get("occlusion_specular") is True and "vert_specular2" in aux:
                                gt_occ = gt_occ + aux["vert_specular2"][...,:1]

                            if phase.name == "group":
                                gt_occ = gt_occ[::GROUP_SIZE].detach() # single channel
                            else:
                                gt_occ = gt_occ.detach() # single channel

                            # print("occ_shape", gt_occ.shape, len(decoded["gs_model_list"]), decoded["gs_model_list"][0].occlusion.shape)
                            l_shader_match = 0
                            mul            = (s_match_wgt / len(decoded["gs_model_list"])) 
                            for bi in range(len(decoded["gs_model_list"])):
                                l_shader_match = l_shader_match + mul * (decoded["gs_model_list"][bi].occlusion - gt_occ[bi]).abs().mean()

                        else:
                            if "vert_diffuse" in aux and "vert_diffuse2" in aux:
                                # l_shader_match = (aux["vert_diffuse"] - aux["vert_diffuse2"]).square().mean()
                                l_shader_match = s_match_wgt * (aux["vert_diffuse"] - aux["vert_diffuse2"].detach()).abs().mean()
                    
                            if Decoder.renderer.render_config.get("occlusion_specular") is True and "vert_specular" in aux and "vert_specular2" in aux:
                                # l_shader_match = (aux["vert_diffuse"] - aux["vert_diffuse2"]).square().mean()
                                l_shader_match = l_shader_match + s_match_wgt * (aux["vert_specular"] - aux["vert_specular2"].detach()).abs().mean()

                        if args.debug and step % 10 == 0:
                            with torch.no_grad():
                                print("shader_match", phase.name)
                                if phase.name == "image":
                                    ibl_rgb = (aux["vert_diffuse"]  + aux["vert_specular"])
                                    grt_rgb = (aux["vert_diffuse2"] + aux["vert_specular2"])

                                    ibl_dec = dict(decoded)
                                    ibl_dec["gs_model_list"] = [GaussianModel(**gs.as_dict()) for gs in ibl_dec["gs_model_list"]]

                                    grt_dec = dict(decoded)
                                    grt_dec["gs_model_list"] = [GaussianModel(**gs.as_dict()) for gs in grt_dec["gs_model_list"]]

                                    for bi in range(len(ibl_dec["gs_model_list"])):
                                        ibl_dec["gs_model_list"][bi].shs = ibl_rgb[bi].unsqueeze(1)
                                        grt_dec["gs_model_list"][bi].shs = grt_rgb[bi].unsqueeze(1)

                                    _, _, _, _, ibl_aux = Decoder.render_animate_gs(ibl_dec, flame_params_bv, c2w_bv, K_bv, H=H, W=W)
                                    _, _, _, _, grt_aux = Decoder.render_animate_gs(grt_dec, flame_params_bv, c2w_bv, K_bv, H=H, W=W)

                                    alb = aux["material"][..., :3]

                                    ibl_image, grt_image = ibl_aux["material"][...,:3], grt_aux["material"][...,:3]

                                    dbg_img = torch.cat([ibl_image, grt_image, (ibl_image-grt_image).abs(), 0.5*ibl_image/alb, 0.5*grt_image/alb], dim=2).flatten(0, 1).clamp(0, 1)

                                    imageio.imwrite(os.path.join(SAVE_ROOT, f"shader-{phase.name}-{step}.png"), (255*dbg_img.detach().cpu().numpy()).astype(np.uint8))
                                # else:
                                #     ibl_rgb = (aux["vert_diffuse"]  + aux["vert_specular"])
                                #     grt_rgb = (aux["vert_diffuse2"] + aux["vert_specular2"])

                                #     ibl_dec = dict(decoded)
                                #     ibl_dec["gs_model_list"] = [GaussianModel(**gs.as_dict()) for gs in ibl_dec["gs_model_list"]][::GROUP_SIZE]

                                #     grt_dec = dict(decoded)
                                #     grt_dec["gs_model_list"] = [GaussianModel(**gs.as_dict()) for gs in grt_dec["gs_model_list"]][::GROUP_SIZE]

                                #     for bi in range(len(ibl_dec["gs_model_list"])):
                                #         ibl_dec["gs_model_list"][bi].shs = ibl_rgb[bi].unsqueeze(1)
                                #         grt_dec["gs_model_list"][bi].shs = grt_rgb[bi].unsqueeze(1)

                                #     _, _, _, _, ibl_aux = Decoder.render_animate_gs(ibl_dec, flame_params_bv, c2w_bv, K_bv, H=H, W=W)

                                #     _, _, _, _, grt_aux = Decoder.render_animate_gs(grt_dec, flame_params_bv, c2w_bv, K_bv, H=H, W=W)

                                #     ibl_image, grt_image = ibl_aux["material"][...,:3], ibl_aux["material"][...,:3]

                                #     dbg_img = torch.cat([ibl_image, grt_image], dim=2).flatten(0, 1)

                                # imageio.imwrite(os.path.join(SAVE_ROOT, f"shader-{phase.name}-{step}.png"), (255*dbg_img.detach().cpu().numpy()).astype(np.uint8))

                l_diff_smooth = l_spec_l1 = 0
                with nullcontext("buffer"):
                    # if "diffuse" in aux:
                    # l_mat_smooth = 1*total_variance_loss2(albedo,     weight=smooth_wgt) + \
                    l_diff_smooth = total_variance_loss2(aux["diffuse"], weight=smooth_wgt)
                    l_spec_l1     = aux["specular"].abs().mean()

                l_bcg_l1     = 0
                l_bcg_neg_l1 = 0
                l_bcg_ref_l1 = 0
                l_bcg_range  = 0
                l_bcg_rgbvar = 0
                l_bcg_smooth = 0
                l_bcg_image  = 0
                if "env_map" in decoded:
                    env_map      = decoded["env_map"]
                    l_bcg_rgbvar = (env_map[...,:3] - env_map[...,:3].mean(dim=-1, keepdim=True)).square().mean()
                    l_bcg_smooth = total_variance_loss2(env_map)
                    l_bcg_l1     = (env_map).abs().mean()
                    l_bcg_neg_l1 = -(env_map).abs().mean()

                    fg_image     = mask_gt*raw_image
                    brightness   = 0.299 * fg_image[..., 0] + 0.587 * fg_image[..., 1] + 0.114 * fg_image[..., 2]  # [B, H, W]
                    # val, idx     = torch.sort(brightness.flatten(1), dim=-1)  # B,H*W  B,H*W
                    # top_idx      = idx[:, -idx.shape[-1]//64:]                # B,(H*W)//16
                    # top_val      = val[:, -idx.shape[-1]//64:]                # B,(H*W)//16

                    # idx     = torch.multinomial(brightness.flatten(1), dim=-1)  # B,H*W  B,H*W
                    top_idx = torch.multinomial(brightness.flatten(1), 1024)      # B,K
                    top_val = torch.gather(brightness.flatten(1), 1, top_idx)     # B,K

                    ray_ori, ray_dir = get_primary_ray_from_dict(renamed_params, H=H, W=W)
                    ray_dir      = F.normalize(ray_dir, dim=-1)
                    nrm_dir      = F.normalize(pixel_normal, dim=-1).detach()
                    ray_dir      = torch.gather(ray_dir.flatten(1, 2), 1, top_idx.unsqueeze(-1).expand(-1, -1, ray_dir.size(-1)))
                    nrm_dir      = torch.gather(nrm_dir.flatten(1, 2), 1, top_idx.unsqueeze(-1).expand(-1, -1, ray_dir.size(-1)))
                    ref_dir      = 2*(ray_dir * nrm_dir).sum(dim=-1, keepdim=True)*nrm_dir - ray_dir
                    ref_dir      = -ref_dir

                    bg_ref_rgb   = Decoder.renderer.ibl_shader.get_background_image(env_map, ref_dir.unsqueeze(1))     # B,1,K,3
                    bg_ref_int   = 0.299 * bg_ref_rgb[..., 0] + 0.587 * bg_ref_rgb[..., 1] + 0.114 * bg_ref_rgb[..., 2]# B,1,K
                    l_bcg_ref_l1 = -(bg_ref_int.squeeze(1) * top_val).mean()

                    if GLOBAL_BCG_R is not None:
                        l_bcg_range = GLOBAL_BCG_R[2]*(env_map - torch.clamp(env_map, GLOBAL_BCG_R[0], GLOBAL_BCG_R[1]).detach()).square().mean()

                    # if bcgim_gt is not None:
                    #     m2v, ndc          = renamed_params["m2v"], renamed_params["ndc"]
                    #     ray_ori, ray_dir  = get_primary_ray(m2v, ndc, H=H, W=W)
                    #     ray_dir           = F.normalize(ray_dir, dim=-1)
                    #     bg_im             = Decoder.renderer.ibl_shader.get_background_image(env_map, ray_dir)

                    #     # bg_im = bg_im * (1-mask_gt) + mask_gt

                    #     # l_bcg_image = F.mse_loss(bg_im, bcgim_gt)
                    #     l_bcg_image = ((1-mask_gt)*(bg_im - bcgim_gt).square()).mean()
                    if ori_image is not None:
                        # m2w               = batch_rodrigues(renamed_params["rotataion"])
                        # w2v, ndc          = renamed_params["m2v"], renamed_params["ndc"]
                        # m2v               = w2v @ m2w
                        # ray_ori, ray_dir  = get_primary_ray(m2v, ndc, H=H, W=W)
                        # ray_dir           = F.normalize(ray_dir, dim=-1)

                        ray_ori, ray_dir  = get_primary_ray_from_dict(renamed_params, H=H, W=W)
                        bg_im             = Decoder.renderer.get_background_image(env_map, ray_dir)
                        if phase.name == "image":
                            l_bcg_image   = ((1-mask_gt)*(bg_im - ori_image).square()).mean()
                        else:
                            l_bcg_image   = ((1-mask_gt[::GROUP_SIZE])*(bg_im - ori_image[::GROUP_SIZE]).square()).mean()

                        if args.debug and step % 10 == 0:
                            print("bcg_image", phase.name, mask_gt.shape, raw_image.shape, ori_image.shape, bg_im.shape)
                            bcg = torch.cat([mask_gt.expand(-1,-1,-1,3), raw_image, ori_image, bg_im], dim=2).flatten(0, 1)
                            imageio.imwrite(os.path.join(SAVE_ROOT, f"bcg-{phase.name}-{step}.png"), (255*bcg.detach().cpu().numpy()).astype(np.uint8))
                
                l_fs_offset = 0
                gs_model    = decoded["gs_model_list"]
                epsilon     = 1e-4
                for bi in range(len(gs_model)):
                    l_fs_offset = l_fs_offset + (gs_model[bi].offset - epsilon).square().mean()
                l_fs_offset = l_fs_offset / len(gs_model)

                l_mat_sym = l_skin_std = 0
                l_mat_reg = l_occ_reg  = 0
                for bi in range(len(gs_model)):
                    alb = gs_model[bi].shs[:, 0]  # Np, 3
                    # mat = gs_model[bi].shs
                    # mat = gs_model[bi].shs
                    # print(alb.shape, LAM_SYM_IDX.shape, LAM_SYM_WGT.shape)
                    idx0 = LAM_SYM_IDX[0, :]
                    idx1 = LAM_SYM_IDX[1, :]
                    lsym_alb = (LAM_SYM_WGT*(alb[idx0] - alb[idx1]).square()).mean()
                    lsym_rgh = lsym_met = 0

                    rgh = gs_model[bi].roughness  # Np, 1 or None
                    met = gs_model[bi].metallic   # Np, 1 or None
                    occ = gs_model[bi].occlusion  # Np, 1 or None
                    skin_alb = alb[LAM_SKIN_INDX]
                    lstd_alb = torch.std(skin_alb, dim=0).mean()
                    lstd_rgh = lstd_met = 0

                    # has_occlusion = "occlusion" in Decoder.renderer.gs_net.out_layers
                    if occ is not None:
                        # l_occ_reg = l_occ_reg + F.softplus(0.9 - occ).mean()
                        # occ_reg   = (GLOBAL_OCC_MIN - occ).relu().mean()
                        occ_reg   = torch.where(occ > 0.2, GLOBAL_OCC_MIN - occ, occ).relu().mean()
                        l_occ_reg = l_occ_reg + occ_reg

                    if rgh is not None:
                        skin_rgh = rgh[LAM_SKIN_INDX]
                        lstd_rgh = torch.std(skin_rgh, dim=0).mean()
                        lsym_rgh = (LAM_SYM_WGT*(rgh[idx0] - rgh[idx1]).square()).mean()
                        rgh_reg  = (skin_rgh - SKIN_RGH_MAX).relu().mean()
                        if GLOBAL_RGH_R is not None:
                            rgh_reg  = rgh_reg + GLOBAL_RGH_R[2]*(rgh - torch.clamp(rgh, GLOBAL_RGH_R[0], GLOBAL_RGH_R[1]).detach()).square().mean()
                    if met is not None:
                        skin_met = met[LAM_SKIN_INDX]
                        lstd_met = torch.std(skin_met, dim=0).mean()
                        lsym_met = (LAM_SYM_WGT*(met[idx0] - met[idx1]).square()).mean()
                        met_reg  = (SKIN_MET_MIN - skin_met).relu().mean()
                        if GLOBAL_MET_R is not None:
                            met_reg  = met_reg + GLOBAL_MET_R[2]*(met - torch.clamp(met, GLOBAL_MET_R[0], GLOBAL_MET_R[1]).detach()).square().mean()

                    # print("skin_std", alb.shape, LAM_SKIN_INDX.shape, skin_alb.shape)
                    l_mat_sym  = l_mat_sym  + (lsym_alb + 0.5*lsym_rgh + 0.5*lsym_met)
                    l_skin_std = l_skin_std + (lstd_alb + 0.1*lstd_rgh + 0.1*lstd_met)
                    l_mat_reg  = l_mat_reg  + (rgh_reg + met_reg)
                    # l_occ_reg = l_occ_reg + occ_reg

                l_mat_sym, l_skin_std = l_mat_sym / len(gs_model), l_skin_std / len(gs_model)
                l_mat_reg, l_occ_reg  = l_mat_reg / len(gs_model), l_occ_reg  / len(gs_model)

                if writer is not None and step % LOG_STATE_STEPS == 0:
                    avg_rgh = avg_met = avg_occ = 0
                    min_rgh = min_met = min_occ = 10
                    max_rgh = max_met = max_occ = 0
                    max_env = max_met = max_occ = 0
                    for bi in range(len(gs_model)):
                        avg_rgh = avg_rgh + gs_model[bi].roughness.mean()  # Np, 1 or None
                        avg_met = avg_met + gs_model[bi].metallic.mean()   # Np, 1 or None
                        avg_occ = avg_occ + gs_model[bi].occlusion.mean()  # Np, 1 or None

                        min_rgh = min(min_rgh, gs_model[bi].roughness.min().item())  # Np, 1 or None
                        min_met = min(min_met, gs_model[bi].metallic.min().item())   # Np, 1 or None
                        min_occ = min(min_occ, gs_model[bi].occlusion.min().item())  # Np, 1 or None

                        max_rgh = max(max_rgh, gs_model[bi].roughness.max().item())  # Np, 1 or None
                        max_met = max(max_met, gs_model[bi].metallic.max().item())   # Np, 1 or None
                        max_occ = max(max_occ, gs_model[bi].occlusion.max().item())  # Np, 1 or None
                    
                    avg_rgh = avg_rgh.item() / len(gs_model)
                    avg_met = avg_met.item() / len(gs_model)
                    avg_occ = avg_occ.item() / len(gs_model)
                    min_env = decoded["env_map"].min().item()
                    max_env = decoded["env_map"].max().item()
                    writer.add_scalar(f"PBR/{phase.name}/roughness.mean", avg_rgh, step)
                    writer.add_scalar(f"PBR/{phase.name}/roughness.min",  min_rgh, step)
                    writer.add_scalar(f"PBR/{phase.name}/roughness.max",  max_rgh, step)

                    writer.add_scalar(f"PBR/{phase.name}/metallic.mean",  avg_met, step)
                    writer.add_scalar(f"PBR/{phase.name}/metallic.min",   min_met, step)
                    writer.add_scalar(f"PBR/{phase.name}/metallic.max",   max_met, step)

                    writer.add_scalar(f"PBR/{phase.name}/occlusion.mean", avg_occ, step)
                    writer.add_scalar(f"PBR/{phase.name}/occlusion.min",  min_occ, step)
                    writer.add_scalar(f"PBR/{phase.name}/occlusion.max",  max_occ, step)

                    writer.add_scalar(f"PBR/{phase.name}/envmap.min",  min_env, step)
                    writer.add_scalar(f"PBR/{phase.name}/envmap.max",  max_env, step)
                
                # image space
                loss_d["img_mse"] = img_wgt * l_img_mse
                loss_d["img_gs"]  = img_wgt * l_img_gs
                loss_d["alp_gs"]  = l_alp_gs
                loss_d["lpips"]   = img_wgt * l_lpips

                # segment
                loss_d["seg_reg"] = l_seg_reg # seg regression
                loss_d["seg_cls"] = l_seg_cls # seg classification

                # representation
                loss_d["bcg_rgbvar"] = l_bcg_rgbvar # variance of environ map RGB
                loss_d["bcg_l1"]     = l_bcg_l1     # l1 regularization of environ map RGB
                loss_d["bcg_neg_l1"] = l_bcg_neg_l1 # l1 growth of environ map RGB
                loss_d["bcg_ref_l1"] = l_bcg_ref_l1 # l1 reflectance of environ map RGB
                loss_d["bcg_range"]  = l_bcg_range  # range regularization of environ map RGB
                loss_d["bcg_smooth"] = l_bcg_smooth # smooth environ map RGB(feature)
                loss_d["bcg_image"]  = l_bcg_image  # environ map RGB(feature) match input
                loss_d["mat_smooth"] = l_mat_smooth # smooth material map
                # loss_d["occ_match"]  = l_occ_match  # match occlusion to YUV's Y
                loss_d["diff_smooth"]= l_diff_smooth # smooth diffuse map
                loss_d["shader_match"]= l_shader_match # match different shader
                loss_d["spec_l1"]    = l_spec_l1     # l1 regularization on specular map
                loss_d["occ_reg"]    = l_occ_reg     # occlusion regularization
                loss_d["mat_reg"]    = l_mat_reg   # roughness, metallic regularization
                loss_d["repa_proj"]  = l_repa_proj
                # loss_d["ss_pred"]    = l_ss_pred
                loss_d["ss_match"]   = l_ss_match
                loss_d["ic_match"]   = l_ic_match

                # FLAME param regularization
                # loss_d["flame_reg"]  = l_flame_reg

                # Gaussian constraints
                loss_d["fs_offset"]      = l_fs_offset      # free GS xyz offset
                # loss_d["pos_smooth"]     = l_pos_smooth     # smooth of rendered position map
                # loss_d["nrm_smooth"]     = l_nrm_smooth     # smooth of rendered normal map
                loss_d["nrm_dep"]      = l_nrm_dep          # match normal and depth-to-normal
                # loss_d["tri_smooth"]     = l_tri_smooth     # smooth of triplane
                # loss_d["fs_dis2mesh"]    = l_fs_dis2mesh
                loss_d["mat_sym"]        = l_mat_sym  # GS material symmetric
                loss_d["skin_std"]       = l_skin_std # GS skin region std
                loss_d["mat_l0smooth"]   = l_mat_l0smooth # albedo L0Smooth delight (but could not delight specular)

                # loss_d["lmk"]    = l_lmk
                # loss_d["m2v"]    = l_m2v

                # 3D reconstruction
                # loss_d["rec3d_reg"]  = l_rec3d_reg
                # loss_d["rec3d_lmk"]  = l_rec3d_lmk
                # loss_d.update(l_rec3d_dic)

                # loss_d["patchd"] = l_patchd
                # loss_d["noveld"] = l_noveld
                # loss_d["cycle"]  = l_cycle
                # loss_d["novelc"] = l_novelc
                # loss_d["novels"] = l_novels
                # loss_d["mvimg"]  = l_mvimg

                # if "vq_loss" in decoded:
                #     loss_d["vq_loss"] = decoded["vq_loss"]

            loss_d["all"] = reduce(lambda a,b:a+b, [w*loss_d[k] for k, w in weight_d.items() if w > 0], 0)
            return loss_d

        # valid_img_iter = iter(valid_img_loader)
        # if group_dataset is not None and len(group_dataset) > 0:
        if valid_img_loader is not None:
            valid_img_iter = iter(valid_img_loader)
        if valid_grp_loader is not None:
            valid_grp_iter = iter(valid_grp_loader)

        # GEN_LATENT_POOL = torch.load(os.path.join(ROOT, "Data", "precompute_latent.pth"), map_location="cpu")

        @torch.no_grad()
        def log_state_function(epoch, step):
            if writer is None:
                return

            save_image_dict = {}

            def mask2color(segim, num_class=None):
                num_class = num_class if num_class is not None else segim.size(-1)
                palette = torch.tensor([2**25 - 1, 2**15 - 1, 2**21 - 1])

                palette = [tuple((i * palette) % 255) for i in range(1, num_class+1)]
                palette = torch.as_tensor(palette).float() / 255.

                remap = torch.einsum("...k,kc->...c", segim.float(), palette.to(segim.device))
                return remap

            def render_data(data, m2v=None, ndc=None, latent=None, predicted_campose=False, reset_dict=None, segim2rgb=False, seg_reg_from_render=False):
                image = data["image"].to(device)
                raw_i = data["raw_image"].to(device)
                # raw_i = data["image"].to(device)

                H, W = image.shape[1:3]

                # image  = F.interpolate(image.permute(0, 3, 1, 2), (H, W)).permute(0, 2, 3, 1) # B, H, W, 3

                # if "seg_reg" in data:
                #     mask_gt = (data["seg_reg"].sum(dim=-1, keepdim=True) > 0).float()
                #     image   = image*(mask_gt) + (1-mask_gt)
                image = get_gt_image(data)

                bs = image.size(0)

                m2v_ = m2v if m2v is not None else RENDER_DEFAULT["m2v"].expand(bs, -1, -1)
                ndc_ = ndc if ndc is not None else RENDER_DEFAULT["ndc"].expand(bs, -1, -1)

                m2v_ = m2v_.to(device)
                ndc_ = ndc_.to(device)

                renamed_params = {
                    "betas":       data["shape"],
                    "expr":        data["exp"],
                    "neck_pose":   data["neck_pose"],
                    "jaw_pose":    data[ "jaw_pose"],
                    "eyes_pose":   data[ "eye_pose"],
                    "rotation":    data["rotation"],
                    "translation": data["translation"],
                    "m2v":         data["m2v"],
                    "ndc":         data["ndc"],
                    "c2w":         data["c2w"],
                    "K":           data["K"],
                }

                renamed_params = {k:v.to(device) for k, v in renamed_params.items()}

                # timer = device_control.Timer()
                with torch.no_grad():
                    # prm = Encoder(image.permute(0, 3, 1, 2)) if latent is None else latent.to(device)
                    # decoded = Decoder.decode_image_feature(prm)

                    def img2dec(img, shape, rotation, m2v, ndc):

                        if "Embedding" in model_dict and "index" in data:
                            idx = data["index"]
                            e_i = di2ei[idx]
                            prm = model_dict["Embedding"](e_i).reshape(len(idx), 16, 256//8, 256//8)
                        else:
                            # prm = Encoder(img.permute(0, 3, 1, 2))
                            prm = Encoder(F.interpolate(img.permute(0, 3, 1, 2), (DINO_IMAGE_RES, DINO_IMAGE_RES), **INTERP_KWARGS))
                        
                        flame_params = {"betas": shape, "rotation": rotation, "m2v": m2v, "ndc": ndc}
                        dec = Decoder.decode_image_feature(prm, flame_params)
                        # dec["env_map"] = model_dict["EnvNet"](img, flame_params)
                        dec.update(model_dict["EnvNet"](img, flame_params))
                        return dec

                    beta    = renamed_params["betas"]
                    root_p  = renamed_params["rotation"]
                    m2v     = renamed_params["m2v"]
                    ndc     = renamed_params["ndc"]
                    decoded = chunk_fn(img2dec, 1, [raw_i, beta, root_p, m2v, ndc])

                recon = []

                # pixel_render, pixel_alpha, pixel_depth, pixel_normal, aux = Decoder.render_3dgs(decoded, m2v_, ndc_, H=H, W=W)
                # rim_ret = Decoder.render_3dgs(decoded, m2v_, ndc_, H=H, W=W)

                flame_params_bv = {k:v.unflatten(0, (-1, 1)) for k, v in renamed_params.items()}

                c2w_bv = flame_params_bv["c2w"]
                K_bv   = flame_params_bv["K"]
                
                rim_ret = Decoder.render_animate_gs(decoded, flame_params_bv, c2w_bv, K_bv, H=H, W=W)
                # pixel_render, pixel_alpha, pixel_depth, pixel_normal, aux = Decoder.render_animate_gs(decoded, flame_params_bv, c2w_bv, K_bv, H=H, W=W)

                im_seg = torch.zeros_like(image, device=device)
                if "segim" in rim_ret[4]:
                    segim  = rim_ret[4]["segim"]
                    if segim2rgb:
                        segim = segim2oldrgb(segim)
                    im_seg = segim if segim.size(-1) == 3 else mask2color(segim)

                im_nrm = None
                if "vertex" in rim_ret[4] and "triangle" in rim_ret[4]:
                    im_nrm = torch.zeros_like(image, device=device)
                    ver, tri = rim_ret[4]["vertex"], rim_ret[4]["triangle"]

                    ray_m2v  = m2v_.to(device)
                    ray_ndc  = ndc_.to(device)
                    org, dir = get_primary_ray(ray_m2v, ray_ndc, H=H, W=W)
                    dir      = F.normalize(dir, dim=-1)

                    b,h,w,_  = dir.shape

                    query_ray = torch.cat([org.expand_as(dir), dir], dim=-1) # 1,N,6
                    faces = ver[:, tri.flatten()].reshape(b, -1, 3, 3)
                    f_nrm = F.normalize(torch.cross(faces[:,:,1]-faces[:,:,0], faces[:,:,2]-faces[:,:,0],dim=-1),dim=-1)
                    i_map, d_map, p_map = PrimaryRayFunction.apply(faces, query_ray.flatten(1, 2))                    

                    i_map = i_map.reshape(b, h, w)

                    for bi in range(b):
                        mask = i_map[bi]>=0
                        print("mask", bi, mask.float().mean())
                        im_nrm[bi][mask] = f_nrm[bi, i_map[bi][mask]]

                # recon.append(torch.cat([
                #     0.5+0.5*im_nrm,                  # RT-image
                #     im_seg,                          # 3dgs-seg
                #     rim_ret[0], 0.5+0.5*rim_ret[3],  # 3dgs-image, 3dgs-normal
                #     resize_2d(decoded["material"][..., :3], H=H, W=W),

                #     resize_2d(rim_ret[4]["background"], H=H, W=W)
                #     # resize_2d(decoded["bump"].expand(-1, -1, -1, 3),                             H=H, W=W),
                #     # resize_2d(decoded["field"].norm(dim=-1, keepdim=True).expand(-1, -1, -1, 3), H=H, W=W),

                #     # resize_2d(rim_ret[4]["uv_base_pos"]*0.5+0.5, H=H, W=W),
                #     # resize_2d(rim_ret[4]["uv_base_nrm"]*0.5+0.5, H=H, W=W),
                #     # resize_2d(rim_ret[4]["uv_bump_pos"]*0.5+0.5, H=H, W=W),
                #     # resize_2d(rim_ret[4]["uv_bump_nrm"]*0.5+0.5, H=H, W=W),
                #     ], dim=1)) # 1, 2*H, W 3

                # tH, tW     = TOPOLOGY_CONFIG["tex_mean"].shape[1:3]
                # mH, mW     = decoded["material"].shape[1:3]
                # mat_param  = torch.einsum("b...,...k->bk", resize_2d(decoded["material"][..., :3], H=tH, W=tW) - TOPOLOGY_CONFIG["tex_mean"], TOPOLOGY_CONFIG["tex_pca"])
                # print("mat_param", mat_param.shape)
                # tex = torch.einsum("bk,...k->b...", mat_param, TOPOLOGY_CONFIG["tex_dir"])+TOPOLOGY_CONFIG["tex_mean"]
                # tex = resize_2d(tex, H=H, W=W)

                if im_nrm is not None:
                    recon.append(0.5+0.5*im_nrm.cpu()) # RT-normal

                recon.extend([
                    # 0.5+0.5*im_nrm.cpu(),                  # RT-image
                    # im_seg.cpu(),                          # 3dgs-seg
                    rim_ret[0].cpu(), 0.5+0.5*rim_ret[3].cpu(),  # 3dgs-image, 3dgs-normal
                    # resize_2d(decoded["material"][..., :3], H=H, W=W).cpu(),
                    # tex.cpu(),
                    ]) # 1, 2*H, W 3

                if "material" in rim_ret[4]:
                    im_mat = rim_ret[4]["material"]
                    recon.append(im_mat[...,:3].cpu()) # RT-albedo

                if "seg_reg" in decoded:
                    if seg_reg_from_render:
                        with torch.no_grad():
                            decoded_ = Decoder.decode_image_feature(Encoder(rim_ret[0].permute(0, 3, 1, 2)))
                        segim = resize_2d(decoded_["seg_reg"], H=H, W=W)
                    else:
                        segim = resize_2d(decoded["seg_reg"], H=H, W=W)
                    if segim2rgb:
                        segim = segim2oldrgb(segim)
                    pd_seg = segim if segim.size(-1) == 3 else mask2color(segim)
                    recon.append(pd_seg.cpu())
                if "ssa_reg" in decoded and decoded["ssa_reg"].size(-1) in [1, 3]:
                    if decoded["ssa_reg"].size(-1) == 1:
                        pd_ssa = decoded["ssa_reg"].expand(-1,-1,-1,3)
                    else:
                        rot           = (m2v_[:, :3, :3]).transpose(-1, -2)
                        world_normal  = torch.einsum("bhwi,bji->bhwj", decoded["ssa_reg"][...,:3], rot.detach())

                        pd_ssa = 0.5+0.5*world_normal
                        # pd_ssa = 0.5+0.5*decoded["ssa_reg"][..., :3]
                    recon.append(pd_ssa.cpu())

                # print([t.shape for t in image_list])
                if "background" in rim_ret[4]:
                    recon.append(resize_2d(rim_ret[4]["background"], H=H, W=W).cpu())

                # if "bg_raw" in decoded and Decoder.use_sh2 is False:
                #     recon.append(resize_2d(decoded["bg_raw"][...,:3], H=H, W=W).expand(bs,-1,-1,-1).cpu())

                if "env_map" in decoded:
                    recon.append(resize_2d(decoded["env_map"][...,:3], H=H, W=W).expand(bs,-1,-1,-1).cpu())
                        
                    env_map           = decoded["env_map"]
                    # m2w               = batch_rodrigues(renamed_params["rotataion"])
                    # w2v, ndc          = renamed_params["m2v"], renamed_params["ndc"]
                    # m2v               = w2v @ m2w
                    # ray_ori, ray_dir  = get_primary_ray(m2v, ndc, H=H, W=W)
                    # ray_dir           = F.normalize(ray_dir, dim=-1)
                    ray_ori, ray_dir  = get_primary_ray_from_dict(renamed_params, H=H, W=W)
                    bg_im             = Decoder.renderer.get_background_image(env_map, ray_dir)
                    # bg_im             = bg_im * (1-mask_gt) + mask_gt

                    if "image_bg" in data:
                        recon.append(data["image_bg"].cpu())
                    recon.append(bg_im.cpu())

                if "env_nrm" in decoded:
                    recon.append(0.5+0.5*resize_2d(decoded["env_nrm"][...,:3], H=H, W=W).expand(bs,-1,-1,-1).cpu())

                if "mp_lmk_478" in data and data["mp_lmk_478"].size(0) == bs and "projected_vertex" in rim_ret[4]:
                    aux = rim_ret[4]
                    pd_lmk_2d   = get_landmark2d(aux["projected_vertex"], TOPOLOGY_CONFIG["MP_LMK_face_idx"], TOPOLOGY_CONFIG["MP_LMK_b_coords"])
                    gt_lmk_2d   = data["mp_lmk_478"][:, TOPOLOGY_CONFIG["MP_LMK_SEL"].to(data["mp_lmk_478"].device)]

                    yaw_rad = torch.atan2(m2v_[:, 2, 0], m2v_[:, 0, 0]).detach().cpu().numpy()

                    # image  = torch.cat([im_lmk, image], dim=1)
                    im_lmk = image.detach().cpu().numpy().copy()
                    for bi in range(len(im_lmk)):
                        pd_lmk = (H*pd_lmk_2d[bi].detach().cpu().numpy()).astype(np.int32)
                        gt_lmk = (H*gt_lmk_2d[bi].detach().cpu().numpy()).astype(np.int32)

                        if "img_path" in data and len(data["img_path"]) == bs:
                            cv2.putText(im_lmk[bi], os.path.basename(str(data["img_path"][bi])), (10, 20), cv2.FONT_HERSHEY_PLAIN, 0.80, (0.8, 0.8, 0), 1)

                        yaw_str = f"{np.rad2deg(yaw_rad)[bi]}"
                        cv2.putText(im_lmk[bi], yaw_str, (10, 40), cv2.FONT_HERSHEY_PLAIN, 0.80, (0.8, 0.8, 0), 1)

                        pd_c = (0.8, 0.8, 0.1)
                        gt_c = (0.1, 0.8, 0.8)
                        for ki in range(len(pd_lmk)):
                            x, y = pd_lmk[ki, :2]
                            cv2.circle(im_lmk[bi], (x, y), 1, pd_c, -1)
                            if ki in list(range(52, 65)) + [57, 58, 64] + [90, 72]:
                                cv2.putText(im_lmk[bi], str(ki), (x, y), cv2.FONT_HERSHEY_PLAIN, 0.80, pd_c, 1)

                            x, y = gt_lmk[ki, :2]
                            cv2.circle(im_lmk[bi], (x, y), 2, gt_c, -1)
                            if ki in list(range(52, 65)) + [57, 58, 64] + [90, 72]:
                                cv2.putText(im_lmk[bi], str(ki), (x, y), cv2.FONT_HERSHEY_PLAIN, 0.80, gt_c, 1)
                    
                    recon.append(torch.as_tensor(im_lmk, device="cpu"))
                elif "ib_lmk_68" in data and data["ib_lmk_68"].size(0) == bs and "projected_vertex" in rim_ret[4]:
                    aux = rim_ret[4]
                    pd_lmk_2d   = get_landmark2d(aux["projected_vertex"], TOPOLOGY_CONFIG["IB_LMK_face_idx"], TOPOLOGY_CONFIG["IB_LMK_b_coords"])

                    gt_lmk_2d   = data["ib_lmk_68"]
                    gt_lmk_vld  = data["ib_lmk_vld"]

                    # ver    = aux["vertex"]
                    # homo_v = F.pad(ver, (0, 1), "constant", 1.0)
                    # # proj_v = (homo_v @ (m2v_.transpose(-1, -2) @ (ndc_).transpose(-1, -2)))
                    # proj_v = (homo_v @ (m2v_.transpose(-1, -2) @ (ndc_ @ Decoder.gs_renderer.flip_axes).transpose(-1, -2)))
                    # pd_lmk_2d = get_landmark2d(proj_v, TOPOLOGY_CONFIG["IB_LMK_face_idx"], TOPOLOGY_CONFIG["IB_LMK_b_coords"])

                    # gt_lmk_2d   = data["ib_lmk_68"]
                    # gt_lmk_vld  = data["ib_lmk_vld"]

                    im_lmk = image.detach().cpu().numpy().copy()
                    for bi in range(len(im_lmk)):
                        pd_lmk = (H*pd_lmk_2d[bi].detach().cpu().numpy()).astype(np.int32)
                        gt_lmk = (H*gt_lmk_2d[bi].detach().cpu().numpy()).astype(np.int32)
                        gt_vld = (gt_lmk_vld[bi].flatten().detach().cpu().numpy() > 0).tolist()

                        # print("pd_lmk_2d norm", np.linalg.norm(pd_lmk, axis=-1).mean())
                        # print("gt_lmk_2d norm", np.linalg.norm(gt_lmk, axis=-1).mean())

                        pd_c = (0.8, 0.8, 0.1)
                        gt_c = (0.1, 0.8, 0.8)
                        for ki in range(len(pd_lmk)):
                            x, y = pd_lmk[ki, :2]
                            if gt_vld[ki] is False:
                                continue
                            cv2.circle(im_lmk[bi], (x, y), 1, pd_c, -1)
                            if ki in [30, 33, 39, 42, 48, 54]:
                                cv2.putText(im_lmk[bi], str(ki), (x, y), cv2.FONT_HERSHEY_PLAIN, 0.80, pd_c, 1)

                        for ki in range(len(gt_lmk)):
                            x, y = gt_lmk[ki, :2]
                            if gt_vld[ki] is False:
                                continue
                            cv2.circle(im_lmk[bi], (x, y), 2, gt_c, -1)
                            # if ki in list(range(52, 65)) + [57, 58, 64] + [90, 72]:
                            if ki in [30, 33, 39, 42, 48, 54]:
                                cv2.putText(im_lmk[bi], str(ki), (x, y), cv2.FONT_HERSHEY_PLAIN, 0.80, gt_c, 1)
                    
                    recon.append(torch.as_tensor(im_lmk, device="cpu"))

                recon = torch.cat(recon, dim=1) # B, n*H, W, 3
                image = torch.cat([image.cpu(), recon], dim=1)

                if "seg_reg" in data and data["seg_reg"].size(0) == bs:
                    im_seg = data["seg_reg"] if data["seg_reg"].size(-1) == 3 else mask2color(data["seg_reg"])
                    im_seg = im_seg.to(image.device)
                    image  = torch.cat([im_seg, image], dim=1)
                if "mask" in data and data["mask"].size(0) == bs:
                    im_msk = data["mask"].expand(-1, -1, -1, 3)
                    im_msk = im_msk.to(image.device)
                    image  = torch.cat([im_msk, image], dim=1)

                return image.clamp(0, 1)

            def render_detail(data, m2v=None, ndc=None, latent=None, predicted_campose=False, reset_dict=None, segim2rgb=False, seg_reg_from_render=False):
                image = data["image"].to(device)
                raw_i = data["raw_image"].to(device)
                # raw_i = data["image"].to(device)

                H, W = image.shape[1:3]

                # image  = F.interpolate(image.permute(0, 3, 1, 2), (H, W)).permute(0, 2, 3, 1) # B, H, W, 3

                # if "seg_reg" in data:
                #     mask_gt = (data["seg_reg"].sum(dim=-1, keepdim=True) > 0).float()
                #     image   = image*(mask_gt) + (1-mask_gt)
                image = get_gt_image(data)

                bs = image.size(0)

                m2v_ = m2v if m2v is not None else RENDER_DEFAULT["m2v"].expand(bs, -1, -1)
                ndc_ = ndc if ndc is not None else RENDER_DEFAULT["ndc"].expand(bs, -1, -1)

                m2v_ = m2v_.to(device)
                ndc_ = ndc_.to(device)

                renamed_params = {
                    "betas":       data["shape"],
                    "expr":        data["exp"],
                    "neck_pose":   data["neck_pose"],
                    "jaw_pose":    data[ "jaw_pose"],
                    "eyes_pose":   data[ "eye_pose"],
                    "rotation":    data["rotation"],
                    "translation": data["translation"],
                    "m2v":         data["m2v"],
                    "ndc":         data["ndc"],
                    "c2w":         data["c2w"],
                    "K":           data["K"],
                }

                renamed_params = {k:v.to(device) for k, v in renamed_params.items()}

                # timer = device_control.Timer()
                with torch.no_grad():
                    # prm = Encoder(image.permute(0, 3, 1, 2)) if latent is None else latent.to(device)
                    # decoded = Decoder.decode_image_feature(prm)

                    def img2dec(img, shape, rotation, m2v, ndc):

                        if "Embedding" in model_dict and "index" in data:
                            idx = data["index"]
                            e_i = di2ei[idx]
                            prm = model_dict["Embedding"](e_i).reshape(len(idx), 16, 256//8, 256//8)
                        else:
                            # prm = Encoder(img.permute(0, 3, 1, 2))
                            prm = Encoder(F.interpolate(img.permute(0, 3, 1, 2), (DINO_IMAGE_RES, DINO_IMAGE_RES), **INTERP_KWARGS))
                        
                        flame_params = {"betas": shape, "rotation": rotation, "m2v": m2v, "ndc": ndc}
                        dec = Decoder.decode_image_feature(prm, flame_params)
                        # dec["env_map"] = model_dict["EnvNet"](img, flame_params)
                        dec.update(model_dict["EnvNet"](img, flame_params))
                        return dec

                    beta    = renamed_params["betas"]
                    root_p  = renamed_params["rotation"]
                    m2v     = renamed_params["m2v"]
                    ndc     = renamed_params["ndc"]
                    decoded = chunk_fn(img2dec, 1, [raw_i, beta, root_p, m2v, ndc])

                recon = []

                # pixel_render, pixel_alpha, pixel_depth, pixel_normal, aux = Decoder.render_3dgs(decoded, m2v_, ndc_, H=H, W=W)
                # rim_ret = Decoder.render_3dgs(decoded, m2v_, ndc_, H=H, W=W)

                flame_params_bv = {k:v.unflatten(0, (-1, 1)) for k, v in renamed_params.items()}

                c2w_bv = flame_params_bv["c2w"]
                K_bv   = flame_params_bv["K"]
                
                rim_ret = Decoder.render_animate_gs(decoded, flame_params_bv, c2w_bv, K_bv, H=H, W=W)
                # pixel_render, pixel_alpha, pixel_depth, pixel_normal, aux = Decoder.render_animate_gs(decoded, flame_params_bv, c2w_bv, K_bv, H=H, W=W)

                recon.extend([
                    image.cpu(),
                    rim_ret[0].cpu(), 0.5+0.5*rim_ret[3].cpu(),  # 3dgs-image, 3dgs-normal
                    ]) # 1, 2*H, W 3
                
                rim_aux  = rim_ret[4]
                material = rim_aux["material"].cpu()
                if "diffuse" in rim_aux:
                    diffuse = rim_aux["diffuse"].cpu()

                    if "specular" in rim_aux:
                        specular = rim_aux["specular"].cpu()
                    else:
                        if material.size(-1) > 5:
                            diffuse = diffuse * material[..., -1:]

                        specular= (rim_ret[0].cpu() - diffuse).cpu()

                    recon.append(diffuse)
                    recon.append(specular)

                if "material" in rim_aux:
                    material = rim_aux["material"].cpu()
                    if material.size(-1) > 5:
                        albedo, roughness, metallic, occlusion = torch.split(material[..., :6], (3, 1, 1, 1), dim=-1)

                        recon.append(albedo.cpu())
                        recon.append(roughness.expand(-1,-1,-1,3).cpu())
                        recon.append(metallic.expand(-1,-1,-1,3).cpu())
                        recon.append(occlusion.expand(-1,-1,-1,3).cpu())
                    else:
                        albedo = material[..., :3]
                        recon.append(albedo.cpu())

                # if "material" in rim_ret[4]:
                #     im_mat = rim_ret[4]["material"]
                #     recon.append(im_mat[...,:3].cpu()) # RT-albedo

                if "env_map" in decoded:
                    recon.append(resize_2d(decoded["env_map"][...,:3], H=H, W=W).expand(bs,-1,-1,-1).cpu())

                    env_map           = decoded["env_map"]
                    # m2w               = batch_rodrigues(renamed_params["rotataion"])
                    # w2v, ndc          = renamed_params["m2v"], renamed_params["ndc"]
                    # m2v               = w2v @ m2w
                    # ray_ori, ray_dir  = get_primary_ray(m2v, ndc, H=H, W=W)
                    # ray_dir           = F.normalize(ray_dir, dim=-1)
                    ray_ori, ray_dir  = get_primary_ray_from_dict(renamed_params, H=H, W=W)
                    bg_im             = Decoder.renderer.get_background_image(env_map, ray_dir)
                    # bg_im             = bg_im * (1-mask_gt) + mask_gt

                    if "image_bg" in data:
                        recon.append(data["image_bg"].cpu())
                    recon.append(bg_im.cpu())

                if "env_nrm" in decoded:
                    recon.append(0.5+0.5*resize_2d(decoded["env_nrm"][...,:3], H=H, W=W).expand(bs,-1,-1,-1).cpu())

                detail = torch.cat(recon, dim=1) # B, n*H, W, 3
                return detail.clamp(0, 1)

            with nullcontext("group"):
                if valid_grp_loader is not None:
                    try:
                        data = next(valid_grp_iter)
                    except Exception as ex:
                        valid_img_iter = iter(valid_grp_loader)
                        data = next(valid_grp_iter)
                    
                    origin_data = {k:v for k,v in data.items()}

                    # save_image_dict["image"] = render_data(data, data["m2v"], data["ndc"], predicted_campose=True).transpose(0, 1).flatten(1, 2).detach().cpu().numpy()
                    # save_image_dict["image"] = render_data(data, data["m2v"], data["ndc"], predicted_campose=False).transpose(0, 1).flatten(1, 2).detach().cpu().numpy()
                    with torch.inference_mode():
                        B = data["image"].size(0)  # B=batch_size*group_size

                        # prm = Encoder(F.interpolate(data["raw_image"].permute(0, 3, 1, 2).to(device), (504, 504), mode="bilinear", align_corners=False))
                        # decoded = Decoder.decode_image_feature(prm, flame_params)

                    save_image_dict["group"] = render_data(data, data["m2v"], data["ndc"], predicted_campose=False).transpose(0, 1).flatten(1, 2).detach().cpu().numpy()

                    save_image_dict["group_detail"] = render_detail(data, data["m2v"], data["ndc"], predicted_campose=False).transpose(0, 1).flatten(1, 2).detach().cpu().numpy()
                    torch.cuda.empty_cache()

            with nullcontext("image"):
                if valid_img_loader is not None:
                    try:
                        data = next(valid_img_iter)
                    except Exception as ex:
                        valid_img_iter = iter(valid_img_loader)
                        data = next(valid_img_iter)
                    
                    origin_data = {k:v for k,v in data.items()}

                    # save_image_dict["image"] = render_data(data, data["m2v"], data["ndc"], predicted_campose=True).transpose(0, 1).flatten(1, 2).detach().cpu().numpy()
                    save_image_dict["image"] = render_data(data, data["m2v"], data["ndc"], predicted_campose=False).transpose(0, 1).flatten(1, 2).detach().cpu().numpy()

                    save_image_dict["image_detail"] = render_detail(data, data["m2v"], data["ndc"], predicted_campose=False).transpose(0, 1).flatten(1, 2).detach().cpu().numpy()

                    # with nullcontext("augment:neck"):
                    #     torch.cuda.empty_cache()
                    #     # expand_data = {"image": data["image"][:1].expand(len(rolled_m2v), -1, -1, -1)}
                    #     if data["image"].size(0) > 1:
                    #         neck_pose_data = {
                    #             "image":     data["image"    ][:1].expand(4, -1, -1, -1),
                    #             "raw_image": data["raw_image"][:1].expand(4, -1, -1, -1),
                    #             }
                    #         rolled_m2v = data["m2v"][:1].expand(4, -1, -1)
                    #         rolled_ndc = data["ndc"][:1].expand(4, -1, -1)
                    #         reset_dict = {"neck_pose": F.pad(torch.linspace(-torch.pi/2, torch.pi/2, 4, device=device).reshape(-1, 1), (1, 1), "constant", 0)}
                    #         print(reset_dict["neck_pose"].shape)
                    #         save_image_dict["aug_neck"] = render_data(neck_pose_data, rolled_m2v, rolled_ndc, reset_dict=reset_dict, seg_reg_from_render=True).transpose(0, 1).flatten(1, 2).detach().cpu().numpy()

                    # with nullcontext("augment:rot"):
                    #     torch.cuda.empty_cache()
                    #     if data["image"].size(0) > 1:
                    #         rolled = []
                    #         for i, deg in enumerate([-60, 30, 60, 90]):
                    #             r   = np.deg2rad(deg)
                    #             rot = np.array([
                    #                 [ np.cos(r), 0, np.sin(r),    0],
                    #                 [         0, 1,         0,    0],
                    #                 [-np.sin(r), 0, np.cos(r), -1.5],
                    #                 [         0, 0,         0,    1],
                    #             ])
                    #             rolled.append(rot)
                    #         rolled_m2v = torch.as_tensor(rolled, dtype=torch.float32, device=device)
                    #         rolled_m2v[:,:3,3] = 1.25*data["m2v"][:1,:3,3].expand(len(rolled_m2v), -1)
                    #         rolled_ndc = data["ndc"][:1].expand(len(rolled_m2v), -1, -1)

                    #         # expand_data = {k:v[:1].flatten(1).expand(len(rolled), -1).unflatten(1, v.shape[1:]) for k, v in data.items() if torch.is_tensor(v)}
                    #         expand_data = {
                    #             "image":     data[    "image"][:1].expand(len(rolled_m2v), -1, -1, -1),
                    #             "raw_image": data["raw_image"][:1].expand(len(rolled_m2v), -1, -1, -1),
                    #             }
                    #         reset_dict  = {"background": torch.ones_like(data["image"][:1], device=device).expand(len(rolled_m2v), -1, -1, -1)}
                    #         save_image_dict["aug_rot"] = render_data(expand_data, rolled_m2v, rolled_ndc, reset_dict=reset_dict, seg_reg_from_render=True).transpose(0, 1).flatten(1, 2).detach().cpu().numpy()

                    # with nullcontext("augment:t3d"):
                    #     origin = m2v.clone()
                    #     s      = 1.1 + 0.2*(2*torch.rand(origin.size(0), device=origin.device)-1)   # [0.9 - 1.3]
                    #     rolled = origin.clone()
                    #     rolled[:, :3, 3] = rolled[:, :3, 3]*s.reshape(-1, 1)    # copy modified t3d
                    #     m2v = rolled

                    #     save_image_dict["aug_t3d"] = render_data(data, m2v, data["ndc"]).transpose(0, 1).flatten(1, 2).detach().cpu().numpy()

                    # with nullcontext("generate"):
                    #     torch.cuda.empty_cache()
                    #     length = len(GEN_LATENT_POOL["latent"])
                    #     # index  = np.random.randint(0, length, (len(data["image"])))
                    #     index  = np.random.randint(0, length, LOCAL_BATCH_SIZE)

                    #     if RESCALE:
                    #         latent = GEN_LATENT_POOL["latent"][index].float()                      # B, C, h, w
                    #     else:
                    #         # latent = GEN_LATENT_POOL["denorm"][index].float()                      # B, C, h, w
                    #         latent = (GEN_LATENT_POOL["latent"][index].float() / Encoder.scaling_factor) + Encoder.shift_factor                      # B, C, h, w
                    #     image  = GEN_LATENT_POOL["decode"][index].float().permute(0, 2, 3, 1)  # B, H, W, 3

                    #     data["image"] = image

                    #     rot_list = []
                    #     for i, deg in enumerate(np.linspace(0, 180, len(index))):
                    #         r   = np.deg2rad(deg)
                    #         rot = np.array([
                    #             [ np.cos(r), 0, np.sin(r),    0],
                    #             [         0, 1,         0,    0],
                    #             [-np.sin(r), 0, np.cos(r),    0],
                    #             [         0, 0,         0,    1],
                    #         ])
                    #         rot_list.append(torch.as_tensor(rot, dtype=torch.float32, device=m2v.device))
                    #     rot = torch.stack(rot_list, dim=0)
                    #     rot[:, :3, 3] = m2v[:1, :3, 3]

                    #     ndc = data["ndc"][:1].expand(rot.size(0), -1, -1)
                    #     g_data = {k:v for k, v in data.items() if k not in ["mask", "seg_reg", "mp_lmk_478"]}
                    #     reset_dict  = {"background": torch.ones_like(data["image"][:1], device=device).expand(rot.size(0), -1, -1, -1)}
                    #     save_image_dict["generate"] = render_data(g_data, rot, ndc, latent=latent, predicted_campose=True, reset_dict=reset_dict).transpose(0, 1).flatten(1, 2).detach().cpu().numpy()

                if writer is not None:
                    for k, v in save_image_dict.items():
                        img = (255*v).astype(np.uint8).copy()
                        writer.add_image(k, img, step, dataformats="HWC")
                        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                        cv2.imwrite(os.path.join(SAVE_ROOT, f"{k}-{step}.png"), img)

                torch.cuda.empty_cache()

        @torch.no_grad()
        def eval_function():
            # return {}, None
            # TODO: color transformation 3x3
            # TODO: 3DGRT occlusion

            USE_ORIGIN_IMAGE = True

            sub_dirs = sorted(glob("Data/Datasets/vhap_2dvid_vfhqtest2/Clip+*"))

            if device_control.ddp_enabled:
                rank = device_control.get_rank()
                world_size = device_control.get_world_size()
                stride   = len(sub_dirs)//world_size
                sub_dirs = sub_dirs[rank*stride:rank*stride+stride]
            else:
                sub_dirs = sub_dirs[:4]

            print(sub_dirs)

            all_mse   = []
            all_ssim  = []
            all_psnr  = []
            all_lpips = []

            log_img = []

            def get_flame_params(vhap_frame_info, obsv_prm):
                c2w = np.array(vhap_frame_info["transform_matrix"]).astype(np.float32)
                w2c = np.linalg.inv(c2w)

                # if True:
                #     J = np.array([[-0.00155373, -0.14600852, -0.08243508]])

                #     rot33 = batch_rodrigues(torch.as_tensor(obsv_prm["rotation"]))[0].detach().cpu().numpy()
                #     t3d   = obsv_prm["translation"] + J[0] - J[0] @ rot33.T

                #     m2w = np.eye(4, dtype=np.float32)
                #     m2w[:3, :3] = rot33
                #     m2w[:3, 3]  = t3d
                #     m2v = w2c @ m2w
                m2v = w2c

                H = W = 512

                cx,   cy   = vhap_frame_info["cx"]/W,   vhap_frame_info["cy"]/H
                fl_x, fl_y = vhap_frame_info["fl_x"]/W, vhap_frame_info["fl_y"]/H

                K = np.array([
                                [fl_x, 0, cx, 0],
                                [0, fl_y, cy, 0],
                                [0,    0,  1, 0],
                                [0,    0,  0, 1],
                            ]).astype(np.float32)

                ndc  = np.eye(4, dtype=np.float32)
                fx, fy  = 2*K[0, 0], 2*K[1, 1]
                n, f, s = 0.1, 100, -1
                ndc[0, 0] = fx
                ndc[1, 1] = fy
                ndc[2, 2] = s*(f+n)/(f-n)  # [opencv camera] map 'f' to 1, instead of '-f' to 1
                ndc[2, 3] = -2*f*n/(f-n)
                ndc[3, 2] = s
                ndc[3, 3] = 0

                ndc[0, 2] = 2*(0.5 - K[0, 2])
                ndc[1, 2] = -2*(0.5 - K[1, 2])

                shape     = torch.as_tensor(obsv_prm["shape"],     device="cpu")[None]
                exp       = torch.as_tensor(obsv_prm["expr"],      device="cpu")
                root_pose = torch.as_tensor(obsv_prm["rotation"],  device="cpu")
                jaw_pose  = torch.as_tensor(obsv_prm["jaw_pose"],  device="cpu")
                neck_pose = torch.as_tensor(obsv_prm["neck_pose"], device="cpu")
                eye_pose  = torch.as_tensor(obsv_prm["eyes_pose"], device="cpu")

                drv_data = {
                    "m2v":       torch.as_tensor(m2v[None], dtype=torch.float32),
                    "ndc":       torch.as_tensor(ndc[None], dtype=torch.float32),
                    "betas":     shape,
                    "expr":      exp,
                    "neck_pose": neck_pose,
                    "jaw_pose":  jaw_pose,
                    "eyes_pose": eye_pose,
                    # "eyelid"
                    "rotation":     torch.as_tensor(obsv_prm["rotation"]),
                    "translation":  torch.as_tensor(obsv_prm["translation"]),
                }

                drv_data = {k: v.to(device, non_blocking=True) for k, v in drv_data.items()}

                c2w = torch.inverse(torch.as_tensor(m2v))
                c2w[:3, 1:3] *= -1

                K   = torch.eye(4)
                K[0, 0] = 256*ndc[0, 0]
                K[0, 2] = 256
                K[1, 1] = 256*ndc[1, 1]
                K[1, 2] = 256
                c2w, K = c2w.to(device), K.to(device)
                
                return c2w, K, drv_data


            export_name = "whiteBg_staticOffset_maskBelowLine"
            export_name = "whiteBg_maskBelowLine"
            for si, sub_dir in enumerate(sub_dirs):
                cam_file = os.path.join(sub_dir, export_name, "transforms.json")
                lmk_file = os.path.join(sub_dir, "landmark2d", "STAR.npz")

                with open(cam_file, "r") as f:
                    cam = json.load(f)
                lmk = np.load(lmk_file)

                first_frame = cam["frames"][cam["timestep_indices"][0]]
                fname       = os.path.basename(first_frame["file_path"]).split("_")[0]

                image = imageio.v3.imread(os.path.join(sub_dir, export_name, first_frame["file_path"]))
                mask  = imageio.v3.imread(os.path.join(sub_dir, export_name, first_frame["fg_mask_path"]))

                first_prm = np.load(os.path.join(sub_dir, export_name, "flame_param", f"{fname}.npz"))

                init_img  = torch.as_tensor(image[None].astype(np.float32)/255., device=device)

                image = torch.as_tensor(image[None].astype(np.float32)/255., device=device) # res=512

                # flame_param = {
                #     "betas":     torch.as_tensor(first_prm["shape"], device=device)[None],
                #     "expr":      torch.as_tensor(first_prm["expr"],  device=device)[None],
                #     "neck_pose": torch.as_tensor(first_prm["neck_pose"],  device=device)[None],
                #     "jaw_pose":  torch.as_tensor(first_prm["jaw_pose"],   device=device)[None],
                #     "eyes_pose": torch.as_tensor(first_prm["eyes_pose"],  device=device)[None],
                #     "rotation":     torch.as_tensor(first_prm["rotation"]),
                #     "translation":  torch.as_tensor(first_prm["translation"]),
                # }
                _, _, flame_params = get_flame_params(first_frame, first_prm)

                imgfeat = Encoder(F.interpolate(image.permute(0, 3, 1, 2), (DINO_IMAGE_RES, DINO_IMAGE_RES), **INTERP_KWARGS))

                decoded = Decoder.decode_image_feature(imgfeat, flame_params)
                # decoded["env_map"] = model_dict["EnvNet"](image, flame_params)
                decoded.update(model_dict["EnvNet"](image, flame_params))

                mse_list   = []
                ssim_list  = []
                lpips_list = []

                for idx in tqdm(cam["timestep_indices"], desc=os.path.basename(sub_dir)):
                    if lmk["bounding_box"][idx, 4] < 0:
                        # failed to detect landmark
                        continue

                    frame = cam["frames"][idx]

                    fname    = os.path.basename(frame["file_path"]).split("_")[0]

                    wbg_image = imageio.v3.imread(os.path.join(sub_dir, export_name, frame["file_path"]))
                    msk_image = imageio.v3.imread(os.path.join(sub_dir, export_name, frame["fg_mask_path"]))

                    if EVAL_DOWNSCALE > 1:
                        image = cv2.resize(wbg_image, None, fx=1/EVAL_DOWNSCALE, fy=1/EVAL_DOWNSCALE, interpolation=cv2.INTER_AREA)
                    else:
                        image = wbg_image
                    image = torch.as_tensor(image[None].astype(np.float32)/255., device=device)
                    mask  = torch.as_tensor(msk_image[None,...,None].astype(np.float32)/255., device=device)

                    obsv_prm = np.load(os.path.join(sub_dir, export_name, "flame_param", f"{fname}.npz"))

                    c2w, K, flame_params = get_flame_params(frame, obsv_prm)

                    c2w, K = c2w[None, None], K[None, None]
                    flame_params = {k:v[None] for k, v in flame_params.items()}

                    # print(c2w.shape, K.shape)
                    # for k, v in flame_params.items():
                    #     print("batch drive", k, v.shape)

                    with nullcontext("gaussian render"):
                        rdH, rdW = image.shape[1:3]
                        # pixel_render, pixel_alpha, pixel_depth, pixel_normal, aux = Decoder.render_3dgs(r_data, r_data["m2v"], r_data["ndc"], H=rdH, W=rdW)

                        pixel_render = Decoder.render_animate_gs(decoded, flame_params, c2w, K, H=rdH, W=rdW)[0]

                        # pixel_render = pixel_render + (1-pixel_alpha) # white background
                        pixel_render = pixel_render*mask + (1-mask)
                        pixel_render = pixel_render.clamp(0, 1)

                    # im_row_0 = torch.cat([init_img, image,        0.5+0.5*im_nrm      ], dim=2)
                    # im_row_1 = torch.cat([init_img, pixel_render, 0.5+0.5*pixel_normal], dim=2)

                    rd_img = pixel_render
                    gt_img = image

                    # mse = (rd_img - gt_img).square().flatten(1, 2).mean(1) # B,C
                    # mse_list.extend(mse.detach().cpu().numpy())
                    mse = (rd_img - gt_img).square().mean() # B,C
                    mse_list.append(mse.detach().cpu().numpy())

                    pd_img, gt_img = rd_img.permute(0, 3, 1, 2), gt_img.permute(0, 3, 1, 2)
                    ssim_val = torch.stack([ssim(p[None], g[None]) for p, g in zip(pd_img, gt_img)], dim=0)
                    # print("ssim", ssim_val.shape)
                    ssim_list.extend(ssim_val.detach().cpu().numpy())
                    lpips_val = eval_lpips(2*pd_img-1, 2*gt_img-1)
                    # print("lpips", lpips_val.shape)
                    lpips_list.extend(lpips_val.flatten().detach().cpu().numpy())

                    # im_log = torch.cat([image, rd_img, 0.5+0.5*pixel_normal], dim=2).flatten(0, 1).detach().cpu().numpy()
                    # log_img.append(im_log)
                    # if len(log_img) < 8:
                    if idx < 2:
                        im_log = torch.cat([image, pixel_render], dim=2).detach().cpu().numpy()
                        log_img.extend(im_log)

                psnr_list = [ (20 * np.log10(1.0 / np.sqrt(v))).mean() for v in mse_list ]

                metrics = {
                    "mse":   np.mean(mse_list),
                    "psnr":  np.mean(psnr_list),
                    "ssim":  np.mean(ssim_list),
                    "lpips": np.mean(lpips_list),
                }
                # for k, v in metrics.items():
                #     print(f"[{k:^30}] {v:.4f}")
                
                all_mse.extend(mse_list)
                all_psnr.extend(psnr_list)
                all_ssim.extend(ssim_list)
                all_lpips.extend(lpips_list)

            if device_control.ddp_enabled:
                all_mse   = list(itertools.chain(*device_control.gather(all_mse)))   # [ [a,a], [b,b,b] ] -> [a,a,b,b,b]
                all_psnr  = list(itertools.chain(*device_control.gather(all_psnr)))
                all_ssim  = list(itertools.chain(*device_control.gather(all_ssim)))
                all_lpips = list(itertools.chain(*device_control.gather(all_lpips)))

            all_metrics = {
                "mse":   np.mean(all_mse),
                "psnr":  np.mean(all_psnr),
                "ssim":  np.mean(all_ssim),
                "lpips": np.mean(all_lpips),
            }

            return all_metrics, np.concatenate(log_img, axis=0)

        def save_function(epoch, step, tag=None):
            import io
            import shutil
            from zipfile import ZipFile

            if device_control.get_rank() not in [0, -1]:
                return

            if tag is not None:
                filename = f"{epoch}-{step}-{tag}"
            else:
                filename = f"{epoch}-{step}"
            
            import io
            import yaml
            from zipfile import ZipFile
            with ZipFile(os.path.join(SAVE_ROOT, filename+".zip"), "w") as zf:
                pth_bits = io.BytesIO()
                opt_bits = io.BytesIO()
                trn_bits = io.BytesIO()

                state_dict = {}
                for k, m in model_dict.items():
                    if k in ["G", "Teacher", "Sapiens", "ICLight"]:
                        continue
                    state_dict[k] = m.state_dict()
                torch.save(state_dict, pth_bits)

                optim_dict = optm.state_dict()
                torch.save(optim_dict, opt_bits)

                train_dict = {"epoch": epoch, "step": step}
                torch.save(train_dict, trn_bits)

                zf.writestr("param.pth", pth_bits.getbuffer())
                zf.writestr("optim.pth", opt_bits.getbuffer())
                zf.writestr("state.pth", trn_bits.getbuffer())

                zf.writestr("config.yaml", yaml.dump(CONFIG, indent=2, sort_keys=True))

        resume_stat = {}
        if args.checkpoint is not None:
            if os.path.splitext(args.checkpoint)[-1] == ".zip":
                from zipfile import ZipFile
                with ZipFile(args.checkpoint, "r") as f:
                    with f.open("param.pth", "r") as pth_f:
                        _model_state = torch.load(pth_f, map_location="cpu")
                    with f.open("optim.pth", "r") as pth_f:
                        _optim_state = torch.load(pth_f, map_location="cpu")
                    with f.open("state.pth", "r") as pth_f:
                        _train_state = torch.load(pth_f, map_location="cpu")
            else:
                _model_state = torch.load(args.checkpoint)
                _optim_state = {}
                _train_state = {}
            
            REINIT_ALBEDO = False

            if hasattr(Decoder.renderer.gs_net.out_layers, "moe_skin"):
                shs_w = _model_state["Decoder"]["renderer.gs_net.out_layers.shs.weight"]
                shs_b = _model_state["Decoder"]["renderer.gs_net.out_layers.shs.bias"]

                moe_w = F.pad(shs_w, (0, 2), "constant", 0)
                moe_b = F.pad(shs_b, (0, 2), "constant", 0)
                moe_b[3:4] = inverse_sigmoid(0.5)
                # moe_b[4:5] = inverse_sigmoid(0.2) # 0.1 -> 0.2
                moe_b[4:5] = inverse_sigmoid(SKIN_MET_INIT) # 0.1 -> 0.2
                torch.nn.init.normal_(moe_w[3:5], 0, 0.01) # new add 1204

                if REINIT_ALBEDO == "yuv": # 3x3 matrix @ moe_w
                    moe_w[:3] = 0
                    moe_b[:3] = 0

                if "renderer.gs_net.out_layers.moe_skin.weight" not in _model_state["Decoder"]:
                    _model_state["Decoder"]["renderer.gs_net.out_layers.moe_skin.weight"] = moe_w
                    _model_state["Decoder"]["renderer.gs_net.out_layers.moe_skin.bias"]   = moe_b

            if REINIT_ALBEDO == "yuv":
                shs_w = _model_state["Decoder"]["renderer.gs_net.out_layers.shs.weight"]
                shs_b = _model_state["Decoder"]["renderer.gs_net.out_layers.shs.bias"]
                _model_state["Decoder"]["renderer.gs_net.out_layers.shs.weight"] = shs_w
                _model_state["Decoder"]["renderer.gs_net.out_layers.shs.bias"]   = shs_b

            # for mod, key in zip([Encoder, Decoder], ["Encoder", "Decoder"]):
            print(model_dict.keys())
            print(_model_state.keys())
            for key in ["Encoder", "Decoder", "Style_D", "EnvNet"]:
                if key in model_dict and key in _model_state:
                    mod         = model_dict[key]
                    src_state   = _model_state[key]
                    mod_state   = mod.state_dict()
                    mismatch    = { k for k, v in mod_state.items()                             if k in src_state and v.shape != src_state[k].shape }
                    state_dic   = OrderedDict([ [k, src_state[k]] for k, v in mod_state.items() if k in src_state and v.shape == src_state[k].shape ])

                    for k, tgt_v in mod_state.items():
                        if k in src_state and tgt_v.shape != src_state[k].shape:
                            src_v = src_state[k]
                            # only 1s are missing
                            if src_v.squeeze().shape == tgt_v.squeeze().shape:
                                print(k, src_v.shape, tgt_v.shape)
                                state_dic[k] = src_v.clone().reshape(tgt_v.shape).detach()

                                mismatch.discard(k)

                    missing, wrong = mod.load_state_dict(state_dic, strict=False)
                    print(f"load [{key}] missig:{missing} wrong:{wrong} mismatch:{mismatch}")

            if args.resume:
                if len(_optim_state) > 0:
                    try:
                        optm.load_state_dict(_optim_state)
                    except:
                        optm.zero_grad(set_to_none=True)
                        pass

                resume_stat.update(_train_state)
            
            _model_state.clear()
            _optim_state.clear()
            _train_state.clear()

            torch.cuda.synchronize()

            flame_convert = train_cfg.get("flame_convert", None)
            if flame_convert is not None:
                with open(os.path.join(ROOT, "Data", "FLAME2020", "generic_model.pkl"), "rb") as f:
                    flame2020 = pickle.load(f, encoding="latin1")
                with open(os.path.join(ROOT, "Data", "FLAME2023", "flame2023.pkl"), "rb") as f:
                    flame2023 = pickle.load(f, encoding="latin1")
                flame2020_shape_b = np.asarray(flame2020["shapedirs"][:,:,:300].reshape(-1, 300), dtype=np.float32)
                flame2023_shape_b = np.asarray(flame2023["shapedirs"][:,:,:300].reshape(-1, 300), dtype=np.float32)
                flame2020_exp_b   = np.asarray(flame2020["shapedirs"][:,:,300:].reshape(-1, 100), dtype=np.float32)
                flame2023_exp_b   = np.asarray(flame2023["shapedirs"][:,:,300:].reshape(-1, 100), dtype=np.float32)

                if flame_convert == "20to23":
                    cvt_dict = {
                        "shape": np.linalg.pinv(flame2023_shape_b) @ flame2020_shape_b,
                        "exp":   np.linalg.pinv(flame2023_exp_b)   @ flame2020_exp_b,
                    }
                elif flame_convert == "23to20":
                    cvt_dict = {
                        "shape": np.linalg.pinv(flame2020_shape_b) @ flame2023_shape_b,
                        "exp":   np.linalg.pinv(flame2020_exp_b)   @ flame2023_exp_b,
                    }
                
                def cvt_fc(mod, w):
                    pass
                    assert isinstance(mod, nn.Linear)

                    w = torch.as_tensor(w, dtype=mod.weight.dtype, device=mod.weight.device)

                    with torch.no_grad():
                        mod.weight.copy_(w @ mod.weight)
                        if mod.bias is not None:
                            mod.bias.copy_(w @ mod.bias)
                
                cvt_fc(Decoder.rec_3d_head["shape"][-1], cvt_dict["shape"])
                cvt_fc(Decoder.rec_3d_head["exp"][-1],   cvt_dict["exp"])

        else:
            has_occlusion = "occlusion" in Decoder.renderer.gs_net.out_layers

            shs_w = Decoder.renderer.gs_net.out_layers.shs.weight
            shs_b = Decoder.renderer.gs_net.out_layers.shs.bias

            _model_state = {}
            _model_state["Decoder"] = {}

            if hasattr(Decoder.renderer.gs_net.out_layers, "moe_skin"):
                # moe does not consider occlusion
                moe_w = F.pad(shs_w, (0, 0, 0, 2), "constant", 0)
                moe_b = F.pad(shs_b, (0, 2),       "constant", 0)
                moe_b[3:4] = inverse_sigmoid(0.5)
                # moe_b[4:5] = inverse_sigmoid(0.1)
                moe_b[4:5] = inverse_sigmoid(SKIN_MET_INIT)

                with torch.no_grad():
                    Decoder.renderer.gs_net.out_layers.moe_skin.weight[:shs_w.size(0)].copy_(shs_w)
                    Decoder.renderer.gs_net.out_layers.moe_skin.bias[:shs_b.size(0)].copy_(shs_b)

                _model_state["Decoder"]["renderer.gs_net.out_layers.moe_skin.weight"] = moe_w.clone().detach()
                _model_state["Decoder"]["renderer.gs_net.out_layers.moe_skin.bias"]   = moe_b.clone().detach()
            
            if has_occlusion and INIT_OCCLUSION == "shs":
                occ_w = 0.2*(0.299*shs_w[0:1] + 0.587*shs_w[1:2] + 0.114*shs_w[2:3])
                occ_b = 0.2*(0.299*shs_b[0:1] + 0.587*shs_b[1:2] + 0.114*shs_b[2:3]) + 0.6

                _model_state["Decoder"]["renderer.gs_net.out_layers.occlusion.weight"] = occ_w.clone().detach()
                _model_state["Decoder"]["renderer.gs_net.out_layers.occlusion.bias"]   = occ_b.clone().detach()
            
            # print("model_state", _model_state)
            
            for key in ["Encoder", "Decoder", "Style_D", "EnvNet"]:
                if key in model_dict and key in _model_state:
                    mod         = model_dict[key]
                    src_state   = _model_state[key]
                    mod_state   = mod.state_dict()
                    mismatch    = { k for k, v in mod_state.items()                             if k in src_state and v.shape != src_state[k].shape }
                    state_dic   = OrderedDict([ [k, src_state[k]] for k, v in mod_state.items() if k in src_state and v.shape == src_state[k].shape ])

                    for k, tgt_v in mod_state.items():
                        if k in src_state and tgt_v.shape != src_state[k].shape:
                            src_v = src_state[k]
                            # only 1s are missing
                            if src_v.squeeze().shape == tgt_v.squeeze().shape:
                                print(k, src_v.shape, tgt_v.shape)
                                state_dic[k] = src_v.clone().reshape(tgt_v.shape).detach()

                                mismatch.discard(k)

                    missing, wrong = mod.load_state_dict(state_dic, strict=False)
                    print(f"load [{key}] wrong:{wrong} mismatch:{mismatch}")

            _model_state.clear()
            torch.cuda.synchronize()
            
    # if CHANGE_F0:
    #     Decoder.ibl_renderer.F0.fill_(0.1) # 0.04 -> 0.1

    # Train Loop
    #---------------------------------------------#
    with nullcontext("Train Loop"):
        # epoch = step = 0
        step     = resume_stat.get("step",  0)
        E_BEG    = resume_stat.get("epoch", E_BEG)
        epoch    = E_BEG

        with record_function("evaluate"):
            # eval
            print(epoch, E_END)
            if epoch in EVALUATE_EPOCHS:
                Encoder.eval()
                Decoder.eval()
                # eval_result, log_img = eval_function()
                # for k, v in eval_result.items():
                #     print(f"[{k:^30}] {v:.4f}")
                eval_result, log_img = {}, None
                Encoder.train()
                Decoder.train()
                
                if writer is not None:
                    for k, v in eval_result.items():
                        writer.add_scalar(f"Metric/{k}", v, step)

                    if log_img is not None:
                        writer.add_image("Metric/vfhq", log_img, step, dataformats="HWC")

                        img = (255*log_img).astype(np.uint8).copy()
                        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                        cv2.imwrite(os.path.join(SAVE_ROOT, f"logimg-{step}.png"), img)

            save_function(epoch, step)

        Encoder.train()
        Decoder.train()
        if "Style_D" in model_dict:
            model_dict["Style_D"].train()

        magnitude_tracker = MagnitudeTracker()

        # eg_head = model_dict["Decoder"].gs_renderer

        # if hasattr(eg_head, "hair_xyz"):
        #     magnitude_tracker.track_weight(  eg_head.hair_xyz,  f"wgt_hair_xyz")
        # if hasattr(eg_head, "glass_xyz"):
        #     magnitude_tracker.track_weight(  eg_head.glass_xyz, f"wgt_glass_xyz")
        # if hasattr(eg_head, "hairg_xyz"):
        #     magnitude_tracker.track_weight(  eg_head.hairg_xyz, f"wgt_hairg_xyz")
        # magnitude_tracker.track_weight(  eg_head.teeth_xyz, f"wgt_teeth_xyz")
        # magnitude_tracker.track_weight(  eg_head.cloth_xyz, f"wgt_cloth_xyz")

        # if hasattr(eg_head, "hair_xyz"):
        #     magnitude_tracker.track_gradient(eg_head.hair_xyz,  f"grd_hair_xyz")
        # if hasattr(eg_head, "glass_xyz"):
        #     magnitude_tracker.track_gradient(eg_head.glass_xyz, f"grd_glass_xyz")
        # if hasattr(eg_head, "hairg_xyz"):
        #     magnitude_tracker.track_gradient(eg_head.hairg_xyz,  f"grd_hairg_xyz")

        # magnitude_tracker.track_gradient(eg_head.teeth_xyz, f"grd_teeth_xyz")
        # magnitude_tracker.track_gradient(eg_head.cloth_xyz, f"grd_cloth_xyz")

        torch.cuda.empty_cache()
        gc.collect()
        print_gpu_mem_usage(message="before train")
        for epoch in range(E_BEG, E_END):
            epoch_size = None
            if args.enable_ddp:
                if img_loader is not None and hasattr(img_loader.sampler, "set_epoch"):
                    img_loader.sampler.set_epoch(epoch)
                if grp_loader is not None and hasattr(grp_loader.sampler, "set_epoch"):
                    grp_loader.sampler.set_epoch(epoch)
                
            if img_loader is not None:
                print("image", epoch_size, len(img_loader))
                epoch_size = epoch_size if epoch_size is not None else len(img_loader)
            if grp_loader is not None:
                print("group", epoch_size, len(grp_loader))
                epoch_size = max(epoch_size, len(grp_loader)) if epoch_size is not None else len(grp_loader)

            progress = tqdm(desc=f"{EXP_NAME}-[{epoch}]", total=epoch_size, file=sys.stdout)

            for i in range(epoch_size):

                for phase in phases:
                    try:
                        data = next(phase.dataiter)
                    except Exception as ex:
                        phase.dataiter = iter(phase.dataloader)
                        data = next(phase.dataiter)

                    if i < 3:
                        device_control.local_print(f"checking dataset randomness, [epoch={epoch},iter={i}] data_id={data['index']}")

                    with record_function("load data"):
                        for k, v in data.items():
                            # print(k, type(v), len(v))
                            if isinstance(v, torch.Tensor):
                                data[k] = data[k].to(device, non_blocking=True, copy=True)
                        
                    with record_function("forward"), torch.amp.autocast("cuda", enabled=amp_scaler.is_enabled()):
                        loss_d = compute_loss(phase, data, step)
                    
                    with record_function("backward"):
                        # if LOG_LGRAD_STEPS is not None and \
                        #    step % LOG_LGRAD_STEPS == 0 and \
                        #    step % ACCUMULATE_ITER == 0:
                        #     loss_grad = {} 
                        #     # weight_d = weight_cfg
                        #     weight_d = weight_cfg.get(phase.name)
                        #     # optim_params, encoder_params, decoder_params = [], list(Encoder.parameters()), list(Decoder.parameters())
                        #     optim_params = []
                        #     for pg in optm.param_groups:
                        #         optim_params.extend(pg["params"])
                            
                        #     dec_trans_p  = list(Decoder.transformer.parameters())
                        #     dec_render_p = list(Decoder.renderer.parameters())
                        #     dec_other_p  = set(optim_params) - set(dec_trans_p) - set(dec_render_p)

                        #     for k, v in loss_d.items():
                        #         if k in ["all"]:
                        #             continue

                        #         if not torch.is_tensor(v):
                        #             continue

                        #         if v.grad_fn is None:
                        #             print(f"{k} {v.shape} does not have grad_fn")
                        #             continue

                        #         optm.zero_grad(set_to_none=True)   # clear other loss's gradient

                        #         (v*weight_d.get(k, 1)).backward(retain_graph=True)

                        #         optim_grad_norm   = get_grad_norm(optim_params)
                        #         # encoder_grad_norm = get_grad_norm(encoder_params)
                        #         # decoder_grad_norm = get_grad_norm(decoder_params)
                        #         d_trans_grad_norm  = get_grad_norm(dec_trans_p)
                        #         d_render_grad_norm = get_grad_norm(dec_render_p)
                        #         d_other_grad_norm  = get_grad_norm(dec_other_p)

                        #         loss_grad[k] = {
                        #             "norm":     optim_grad_norm,
                        #             # "enc_norm": encoder_grad_norm,
                        #             # "dec_norm": decoder_grad_norm,
                        #             "dec_transformer_norm": d_trans_grad_norm,
                        #             "dec_render_norm":      d_render_grad_norm,
                        #             "dec_other_norm":       d_other_grad_norm,
                        #         }

                        #     for k, v in loss_grad.items():
                        #         grad_norm = v["norm"].item()
                        #         # enc_norm  = v["enc_norm"].item()
                        #         # dec_norm  = v["dec_norm"].item()
                        #         # print(f"[{k:12}] grad_norm: {grad_norm:.4e}, enc_norm: {enc_norm:.4e} dec_norm: {dec_norm:.4e}")

                        #         dec_t_norm  = v["dec_transformer_norm"].item()
                        #         dec_r_norm  = v["dec_render_norm"].item()
                        #         dec_o_norm  = v["dec_other_norm"].item()
                        #         print(f"[{k:15}] grad_norm: {grad_norm:.4e}, dec_norm transformer/render/other: {dec_t_norm:.4e}/{dec_r_norm:.4e}/{dec_o_norm:.4e}")

                        #         if writer is not None:
                        #             writer.add_scalar(f"loss_grad/{phase.name}/{k}", grad_norm, step)

                        #     optm.zero_grad(set_to_none=True)   # clear other loss's gradient

                        #     for k, p in Decoder.transformer.named_parameters():
                        #         if p.grad is not None:
                        #             print(f"transformer.{k} grad is not None {torch.norm(p.grad)}")
                        #             p.grad = None
                        #     for k, p in Decoder.gs_renderer.named_parameters():
                        #         if p.grad is not None:
                        #             print(f"gs_renderer.{k} grad is not None {torch.norm(p.grad)}")
                        #             p.grad = None

                        amp_scaler.scale(loss_d["all"]/ACCUMULATE_ITER).backward() # make grad_acc equavalent to bigger batch_size
                        # amp_scaler.scale(loss_d["all"]).backward()

                    with record_function("update_weight"):
                        if (step + 1) % ACCUMULATE_ITER == 0:
                            amp_scaler.unscale_(optm)
                            # for pg in optm.param_groups:
                            #     params = pg['params']
                            #     for p in filter(lambda p: p.grad is not None, params):
                            #         p.grad.data.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                            # norm = torch.nn.utils.clip_grad_norm_(Decoder.parameters(), 10.0)

                            # broadcast gradient of parameter in optimizer
                            device_control.broadcast_optimizer(optm)

                            magnitude_tracker.manual_trigger_gradient() # track unchanged gradient

                            all_params = []
                            for pg in optm.param_groups:
                                params = pg['params']
                                for p in filter(lambda p: p.grad is not None, params):
                                    p.grad.data.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                                    all_params.append(p)

                            do_log_gn = (ACCUMULATE_ITER == 1 and step % LOG_STATE_STEPS == 0) or \
                                        (ACCUMULATE_ITER > 1  and step % LOG_STATE_STEPS == LOG_STATE_STEPS-1)
                            if GRAD_NORM is not None:
                                norm = torch.nn.utils.clip_grad_norm_(all_params, GRAD_NORM) # * ACCUMULATE_ITER)
                                # if writer is not None and step % LOG_STATE_STEPS == 0:
                                if writer is not None and do_log_gn:
                                    print("overall grad_norm:", norm.item())
                                    writer.add_scalar(f"grad_norm/{phase.name}", norm.item(), step)
                            else:
                                # if writer is not None and step % LOG_STATE_STEPS == 0:
                                if writer is not None and do_log_gn:
                                    with torch.no_grad():
                                        # https://github.com/pytorch/pytorch/blob/32727b98599b99ef2e9686df8ef53f71d48a8868/torch/nn/utils/clip_grad.py#L92

                                        # norm = get_grad_norm(all_params)

                                        norms = []
                                        for pg in optm.param_groups:
                                            pg_norms = [torch.linalg.vector_norm(p.grad, 2) for p in pg["params"] if p.grad is not None]
                                            if len(pg_norms) == 0:
                                                continue
                                            norm     = torch.linalg.vector_norm(torch.stack(pg_norms), 2).detach().cpu()
                                            print(pg["name"], "grad_norm:", norm.item())

                                            norms.extend(pg_norms)

                                        norm  = torch.linalg.vector_norm(torch.stack(norms), 2).detach().cpu()
                                        writer.add_scalar(f"grad_norm/{phase.name}", norm.item(), step)

                            amp_scaler.step(optm)
                            amp_scaler.update()
                            optm.zero_grad(set_to_none=True)

                            magnitude_tracker.manual_trigger_weight() # track changed weight

                            lr_schd = phase.get("lr_scheduler", None)
                            if lr_schd is not None:
                                lr_schd.step()

                        #     print("update", step)
                        # print("accumulate", step)

                    if step % LOG_STATE_STEPS == 0:
                        for k, v in loss_d.items():
                            if writer is not None and torch.is_tensor(v):
                                print(f"[{phase.name}] [{k:^10}] {v.item()}")
                                writer.add_scalar(f"loss/{phase.name}/{k}", v.item(), step)

                                if k == "img_mse":
                                    mse  = v
                                    psnr = -10.0 * np.log(mse.item()) / np.log(10.0)
                                    writer.add_scalar(f"psnr/{phase.name}/all", psnr, step)

                    del loss_d, data

                with record_function("update EMA"), torch.no_grad():
                    # G, G_ema = model_dict["G"], model_dict["G_ema"]
                    # with record_function('Gema'):
                    #     ema_nimg = EMA_KIMG * 1000
                    #     if EMA_RAMPUP is not None:
                    #         ema_nimg = min(ema_nimg, cur_nimg * EMA_RAMPUP)
                    #     ema_beta = 0.5 ** (GLOBAL_BATCH_SIZE / max(ema_nimg, 1e-8))
                    #     for p_ema, p in zip(G_ema.parameters(), G.parameters()):
                    #         p_ema.copy_(p.lerp(p_ema, ema_beta))
                    #     for b_ema, b in zip(G_ema.buffers(), G.buffers()):
                    #         b_ema.copy_(b)                
                    with torch.no_grad():
                        for k, ori_mod in model_dict.items():
                            if f"{k}_ema" in model_dict:
                                ema_beta = 0.5 ** (GLOBAL_BATCH_SIZE / max(1024, 1e-8))

                                ema_mod  = model_dict[f"{k}_ema"]   # ema model
                                for p_ema, p in zip(ema_mod.parameters(), ori_mod.parameters()):
                                    p_ema.copy_(p.lerp(p_ema, ema_beta))
                                for b_ema, b in zip(ema_mod.buffers(),    ori_mod.buffers()):
                                    b_ema.copy_(b)                

                with record_function("log_state"):
                    if step % LOG_STATE_STEPS == 0:
                        torch.cuda.empty_cache()
                        log_state_function(epoch, step)
                        torch.cuda.empty_cache()
                        gc.collect()

                        # for k in ["head", "free", "teeth"]:
                        #     for attr_name in ["opacity", "scale"]:
                        #         key = f"3DGS/{k}/{attr_name}"
                        #         if key not in stats_dict:
                        #             continue
                                
                        #         print(key)
                        #         value = stats_dict[key]
                        #         writer.add_scalar(f"3dgs/{k}/{attr_name}", value.mean, step)

                    if step % LOG_STATE_STEPS == 0:
                        avg_dict, cur_dict = magnitude_tracker.as_dict()
                        for k, v in avg_dict.items():
                            print(f"[magnitude] {k:^6} {v.item()}")
                            if writer is not None:
                                writer.add_scalar(f"magnitude/{k}", v.item(), step)
                        magnitude_tracker.clear()

                        avg_dict = tensor_tracker.as_dict()
                    # tensor_tracker.add("head_mse", error[head_m].mean())
                    # tensor_tracker.add("free_mse", error[free_m].mean())
                    # tensor_tracker.add("back_mse", error[back_m].mean())
                        for k, v in avg_dict.items():
                            # if k in ["bg_mse", "fg_mse"]:
                            if k in ["head_mse", "free_mse", "back_mse"]:
                                print(f"[tensor] {k:^6} {v.item()}")
                                if writer is not None:
                                    writer.add_scalar(f"state/{k}", v.item(), step)
                        tensor_tracker.clear()

                if i < 5:
                    print_gpu_mem_usage(message=f"train {i}")

                if step in SAVE_MODEL_STEPS:
                    save_function(epoch, step)

                progress.update()
                step += 1

                with record_function("evaluate"):
                    # eval
                    # print(epoch, E_END)
                    if step in EVALUATE_STEPS or \
                        (EVAL_INTERVAL > 0 and step % EVAL_INTERVAL == 0):
                        Encoder.eval()
                        Decoder.eval()
                        if "EnvNet" in model_dict:
                            model_dict["EnvNet"].eval()
                        eval_result, log_img = eval_function()
                        for k, v in eval_result.items():
                            print(f"[{k:^30}] {v:.4f}")
                        Encoder.train()
                        Decoder.train()
                        if "EnvNet" in model_dict:
                            model_dict["EnvNet"].train()

                        if writer is not None:
                            for k, v in eval_result.items():
                                writer.add_scalar(f"Metric/{k}", v, step)

                            if log_img is not None:
                                writer.add_image("Metric/vfhq", log_img, step, dataformats="HWC")

                                img = (255*log_img).astype(np.uint8).copy()
                                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                                cv2.imwrite(os.path.join(SAVE_ROOT, f"logimg-{step}.png"), img)

                        if "Style_D" in model_dict:
                            model_dict["Style_D"].train()

                        # if len(eval_result) > 0:
                        #     # save with metric
                        #     save_function(epoch, step, f"fid{fid:.4f}")


            progress.close()

            if (epoch+1 == E_END):
                save_function(epoch, step, "final")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("conf", type=str)
    # parser.add_argument("-bs", "--batch_size", default=64, type=int)
    parser.add_argument("-bs", "--batch_size", default=None, type=int)
    parser.add_argument("-nw", "--num_worker", default=None, type=int)
    parser.add_argument("-ec", "--extra_conf", type=str, default="")
    parser.add_argument("--checkpoint",  type=str, help='', required=False, default=None)
    parser.add_argument("--resume",      type=lambda x:bool(eval(x)), help='', required=False, default=False)
    parser.add_argument("--max_length",  type=int, default=None)

    parser.add_argument("--name_prefix", type=str, default=None)

    parser.add_argument("--profile", dest="is_profile", action="store_true", help='enable profile (default: False)')
    parser.add_argument("--amp",     dest="enable_amp", action="store_true", help='enable amp (default: False)')
    # parser.add_argument("--ddp",     dest="enable_ddp", action="store_true", help='enable ddp (default: False)')
    parser.add_argument("--enable_ddp", type=lambda x:bool(eval(x)), default=False, help='enable ddp (default: False)')

    parser.add_argument("--debug", action="store_true")

    args = parser.parse_args()
    train(args)