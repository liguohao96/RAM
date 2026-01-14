import os

import numpy as np
import torch
import torch.nn.functional as F
import cv2

# from pytorch3d.renderer import PerspectiveCameras
# from pytorch3d.transforms import rotation_6d_to_matrix

from glob import glob
from natsort import natsorted

def rotation_6d_to_matrix(d6):
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)

class INSTADataset(object):
    def __init__(self, data_root, mode="train", down_scale=1, use_predict=False):
        super().__init__()

        self.data_root = data_root
        self.args      = (down_scale, )

        file_list = natsorted(glob(os.path.join(data_root, "checkpoint", "*.frame")))

        n_frames = len(file_list)

        n_seg = 350 # use last 350 frames as test set
        n_extract_ratio = -1
        train_ids = []
        test_ids = []
        for ii in range(n_frames):
            if ii + n_seg >= n_frames:
                test_ids.append(ii)
            else:
                train_ids.append(ii)
        
        if mode == "train":
            # file_list = [file_list[i] for i in train_ids]
            self.index_list = train_ids
        else:
            # file_list = [file_list[i] for i in test_ids]
            self.index_list = test_ids
        
        self.file_list = file_list

        self.use_predict = use_predict

    def __len__(self):
        return len(self.index_list)
    
    def __getitem__(self, index):
        down_scale, = self.args

        id   = self.index_list[index]
        file = self.file_list[id]

        image = cv2.imread(os.path.join(self.data_root, "images", "%05d.png" % id), cv2.IMREAD_UNCHANGED)
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
        image = np.asarray(image, dtype=np.float32) / 255.
        image_mask = image[..., -1]
        image = image[..., :3]

        image_bg = cv2.imread(os.path.join(self.data_root, "input", "%05d.png" % id), cv2.IMREAD_UNCHANGED)
        image_bg = cv2.cvtColor(image_bg, cv2.COLOR_BGR2RGB)
        image_bg = np.asarray(image_bg, dtype=np.float32) / 255.

        H,W, _ = image.shape

        frame = torch.load(os.path.join(self.data_root, "checkpoint", "%05d.frame" % id))
        frame_flame  = frame['flame']
        frame_camera = frame['camera']
        frame_opencv = frame['opencv']

        # for k, v in frame_flame.items():
        #     print("flame", k, getattr(v, "shape", None))
        # for k, v in frame_camera.items():
        #     print("camera", k, getattr(v, "shape", None))
        # for k, v in frame_opencv.items():
        #     print("opencv", k, getattr(v, "shape", None))

        device = "cpu"
        # camera = PerspectiveCameras(
        #     device = device,
        #     principal_point= torch.from_numpy(frame_camera['pp']).to(device),
        #     focal_length= torch.from_numpy(frame_camera['fl']).to(device),
        #     R = rotation_6d_to_matrix(torch.from_numpy(frame_camera['R']).to(device)),
        #     T = torch.from_numpy(frame_camera['t']).to(device),
        #     image_size = [[H,W]]
        # )

        R = rotation_6d_to_matrix(torch.as_tensor(frame_camera["R"]))

        # print("camera R", R)
        # print("opencv R", frame_opencv["R"])

        R_eye = rotation_6d_to_matrix(torch.as_tensor(frame_flame["eyes"]).reshape(-1, 6)) # 2,3,3
        R_jaw = rotation_6d_to_matrix(torch.as_tensor(frame_flame[ "jaw"]).reshape(-1, 6)) # 1,3,3

        R_neck= torch.eye(3).unsqueeze(0)
        R_root= torch.eye(3).unsqueeze(0)

        m2v = np.zeros([4,4], dtype=np.float32)
        m2v[3,3] = 1
        m2v[:3,:3] = frame_opencv['R'][0]
        m2v[:3,3]  = frame_opencv['t'][0]

        znear = 0.01
        zfar = 100.0
        z_sign = 1.0
        proj = np.zeros([4,4], dtype=np.float32)
        proj[0,:2] = frame_opencv['K'][0,0,:2] * 2. / W
        proj[1,:2] = frame_opencv['K'][0,1,:2] * 2. / H
        proj[0,2]  = frame_opencv['K'][0,0,2] * 2. / W - 1.
        proj[1,2]  = frame_opencv['K'][0,1,2] * 2. / H - 1.
        proj[3,2]  = z_sign
        proj[2,2]  = z_sign * zfar / (zfar - znear)
        proj[2,3]  = -(zfar * znear) / (zfar - znear)

        FoVx = 2 * np.arctan(W * 0.5 / frame_opencv['K'][0,0,0])
        FoVy = 2 * np.arctan(H * 0.5 / frame_opencv['K'][0,1,1])

        ret = {
            "image":    image,
            "image_bg": image_bg,
            "mask":     image_mask[...,None],
            "shape":    frame_flame["shape"][0],
            "exp":      frame_flame["exp"][0, :50],
            "tex":      frame_flame["tex"][0],
            "eyelid":   frame_flame["eyelids"][0],
            # "eyes":     frame_flame["eyes"],
            # "jaw":      frame_flame["jaw"],
            "eye_pose": R_eye,
            "jaw_pose": R_jaw,
            "neck_pose":R_neck,
            "root_pose":R_root,
            "eyelids":  frame_flame["eyelids"],
            "m2v":      m2v,
            "ndc":      proj,
            # "fov":      np.asarray([FoVx, FoVy]),
        }

        if self.use_predict:
            predict = torch.load(os.path.join(self.data_root, "predict", "%05d.pth" % id))
            for k, v in predict.items():
                ret[k] = v

        return ret

class GBSDataset(object):
    def __init__(self, data_root, mode="train", down_scale=1):
        super().__init__()

        self.data_root = data_root
        self.args      = (down_scale, )

        file_list = natsorted(glob(os.path.join(data_root, "checkpoint", "*.frame")))

        n_frames = len(file_list)

        n_seg = 350 # use last 350 frames as test set
        n_extract_ratio = -1
        train_ids = []
        test_ids = []
        for ii in range(n_frames):
            if ii + n_seg >= n_frames:
                test_ids.append(ii)
            else:
                train_ids.append(ii)
        
        if mode == "train":
            # file_list = [file_list[i] for i in train_ids]
            self.index_list = train_ids
        else:
            # file_list = [file_list[i] for i in test_ids]
            self.index_list = test_ids
        
        self.file_list = file_list

    def __len__(self):
        return len(self.index_list)
    
    def __getitem__(self, index):
        down_scale, = self.args

        id   = self.index_list[index]
        file = self.file_list[id]

        image = cv2.imread(os.path.join(self.data_root, "images.HQ", "%05d.png" % id), cv2.IMREAD_UNCHANGED)
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
        image = np.asarray(image, dtype=np.float32) / 255.
        image_mask = image[..., -1]
        image = image[..., :3]

        H,W, _ = image.shape

        frame = torch.load(os.path.join(self.data_root, "checkpoint", "%05d.frame" % id))
        frame_flame  = frame['flame']
        frame_camera = frame['camera']
        frame_opencv = frame['opencv']

        device = "cpu"
        camera = PerspectiveCameras(
            device = device,
            principal_point= torch.from_numpy(frame_camera['pp']).to(device),
            focal_length= torch.from_numpy(frame_camera['fl']).to(device),
            R = rotation_6d_to_matrix(torch.from_numpy(frame_camera['R']).to(device)),
            T = torch.from_numpy(frame_camera['t']).to(device),
            image_size = [[H,W]]
        )

        R = rotation_6d_to_matrix(torch.as_tensor(frame_camera["R"]))

        # print("camera R", R)
        # print("opencv R", frame_opencv["R"])

        R_eye = rotation_6d_to_matrix(torch.as_tensor(frame_flame["eyes"]).reshape(-1, 6)) # 2,3,3
        R_jaw = rotation_6d_to_matrix(torch.as_tensor(frame_flame[ "jaw"]).reshape(-1, 6)) # 1,3,3

        R_neck= torch.eye(3).unsqueeze(0)
        R_root= torch.eye(3).unsqueeze(0)

        m2v = np.zeros([4,4], dtype=np.float32)
        m2v[3,3] = 1
        m2v[:3,:3] = frame_opencv['R'][0]
        m2v[:3,3]  = frame_opencv['t'][0]

        znear = 0.01
        zfar = 100.0
        z_sign = 1.0
        proj = np.zeros([4,4], dtype=np.float32)
        w,h = W/2.0, H/2.0
        proj[0,:2] = frame_opencv['K'][0,0,:2] * 2. / w
        proj[1,:2] = frame_opencv['K'][0,1,:2] * 2. / h
        proj[0,2]  = frame_opencv['K'][0,0,2] * 2. / w - 1.
        proj[1,2]  = frame_opencv['K'][0,1,2] * 2. / h - 1.
        proj[3,2]  = z_sign
        proj[2,2]  = z_sign * zfar / (zfar - znear)
        proj[2,3]  = -(zfar * znear) / (zfar - znear)

        FoVx = 2 * np.arctan(w * 0.5 / frame_opencv['K'][0,0,0])
        FoVy = 2 * np.arctan(h * 0.5 / frame_opencv['K'][0,1,1])

        ret = {
            "image":    image,
            "image_bg": image,
            "mask":     image_mask[...,None],
            "shape":    frame_flame["shape"][0],
            "exp":      frame_flame["exp"][0, :50],
            "tex":      frame_flame["tex"][0],
            "eyelid":   frame_flame["eyelids"][0],
            # "eyes":     frame_flame["eyes"],
            # "jaw":      frame_flame["jaw"],
            "eye_pose": R_eye,
            "jaw_pose": R_jaw,
            "neck_pose":R_neck,
            "root_pose":R_root,
            "eyelids":  frame_flame["eyelids"],
            "m2v":      m2v,
            "ndc":      proj,
            # "fov":      np.asarray([FoVx, FoVy]),
        }

        return ret

class NBSDataset(object):
    def __init__(self, data_root, mode="train", down_scale=1):
        super().__init__()

        self.data_root = data_root
        self.args      = (down_scale, )

        file_list = natsorted(glob(os.path.join(data_root, "checkpoint", "*.frame")))

        n_frames = len(file_list)

        n_seg = 500 # use last 500 frames as test set
        n_extract_ratio = -1
        train_ids = []
        test_ids = []
        for ii in range(n_frames):
            if ii + n_seg >= n_frames:
                test_ids.append(ii)
            else:
                train_ids.append(ii)
        
        if mode == "train":
            # file_list = [file_list[i] for i in train_ids]
            self.index_list = train_ids
        else:
            # file_list = [file_list[i] for i in test_ids]
            self.index_list = test_ids
        
        self.file_list = file_list

        # background image
        img = cv2.imread(os.path.join(data_root, "bc.jpg"))
        img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        img = np.asarray(img,dtype=np.float32)/255.
        img = torch.from_numpy(img)
        self.bkg = img

    def __len__(self):
        return len(self.index_list)
    
    def __getitem__(self, index):
        down_scale, = self.args

        id   = self.index_list[index]
        file = self.file_list[id]

        image = cv2.imread(os.path.join(self.data_root, "images/%05d.png" % id), cv2.IMREAD_UNCHANGED)
        image_mask = cv2.imread(os.path.join(self.data_root, "image_mask/mask_%05d.png" % id), cv2.IMREAD_UNCHANGED)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = np.asarray(image, dtype=np.float32) / 255.  # RGB,HxWx3
        image_mask = np.asarray(image_mask, dtype=np.float32) / 255.
        if image_mask.shape[-1] == 3:
            image_mask = image_mask[..., 0]  # HxW

        H,W, _ = image.shape

        frame = torch.load(os.path.join(self.data_root, "checkpoint", "%05d.frame" % id))
        frame_flame  = frame['flame']
        frame_camera = frame['camera']
        frame_opencv = frame['opencv']

        device = "cpu"
        camera = PerspectiveCameras(
            device = device,
            principal_point= torch.from_numpy(frame_camera['pp']).to(device),
            focal_length= torch.from_numpy(frame_camera['fl']).to(device),
            R = rotation_6d_to_matrix(torch.from_numpy(frame_camera['R']).to(device)),
            T = torch.from_numpy(frame_camera['t']).to(device),
            image_size = [[H,W]]
        )

        R = rotation_6d_to_matrix(torch.as_tensor(frame_camera["R"]))

        # print("camera R", R)
        # print("opencv R", frame_opencv["R"])

        R_eye = rotation_6d_to_matrix(torch.as_tensor(frame_flame["eyes"]).reshape(-1, 6)) # 2,3,3
        R_jaw = rotation_6d_to_matrix(torch.as_tensor(frame_flame[ "jaw"]).reshape(-1, 6)) # 1,3,3

        R_neck= torch.eye(3).unsqueeze(0)
        R_root= torch.eye(3).unsqueeze(0)

        m2v = np.zeros([4,4], dtype=np.float32)
        m2v[3,3] = 1
        m2v[:3,:3] = frame_opencv['R'][0]
        m2v[:3,3]  = frame_opencv['t'][0]

        znear = 0.01
        zfar = 100.0
        z_sign = 1.0
        proj = np.zeros([4,4], dtype=np.float32)
        w,h = W, H
        proj[0,:2] = frame_opencv['K'][0,0,:2] * 2. / w
        proj[1,:2] = frame_opencv['K'][0,1,:2] * 2. / h
        proj[0,2]  = frame_opencv['K'][0,0,2] * 2. / w - 1.
        proj[1,2]  = frame_opencv['K'][0,1,2] * 2. / h - 1.
        proj[3,2]  = z_sign
        proj[2,2]  = z_sign * zfar / (zfar - znear)
        proj[2,3]  = -(zfar * znear) / (zfar - znear)

        FoVx = 2 * np.arctan(w * 0.5 / frame_opencv['K'][0,0,0])
        FoVy = 2 * np.arctan(h * 0.5 / frame_opencv['K'][0,1,1])

        ret = {
            "image":    image,
            "image_bg": image,
            "mask":     image_mask[...,None],
            "shape":    frame_flame["shape"][0],
            "exp":      frame_flame["exp"][0, :50],
            "tex":      frame_flame["tex"][0],
            "eyelid":   frame_flame["eyelids"][0],
            # "eyes":     frame_flame["eyes"],
            # "jaw":      frame_flame["jaw"],
            "eye_pose": R_eye,
            "jaw_pose": R_jaw,
            "neck_pose":R_neck,
            "root_pose":R_root,
            "eyelids":  frame_flame["eyelids"],
            "m2v":      m2v,
            "ndc":      proj,
            # "fov":      np.asarray([FoVx, FoVy]),

            "bkg":      self.bkg
        }

        return ret

class INSTADatasetv2(object):
    def __init__(self, data_root, mode="train", down_scale=1):
        super().__init__()

        self.data_root = data_root
        self.args      = (down_scale, )

        file_list = natsorted(glob(os.path.join(data_root, "checkpoint", "*.frame")))

        n_frames = len(file_list)

        n_seg = 350 # use last 350 frames as test set
        n_extract_ratio = -1
        train_ids = []
        test_ids = []
        for ii in range(n_frames):
            if ii + n_seg >= n_frames:
                test_ids.append(ii)
            else:
                train_ids.append(ii)
        
        if mode == "train":
            # file_list = [file_list[i] for i in train_ids]
            self.index_list = train_ids
        else:
            # file_list = [file_list[i] for i in test_ids]
            self.index_list = test_ids
        
        self.file_list = file_list

    def __len__(self):
        return len(self.index_list)
    
    def __getitem__(self, index):
        down_scale, = self.args

        id   = self.index_list[index]
        file = self.file_list[id]

        image = cv2.imread(os.path.join(self.data_root, "images", "%05d.png" % id), cv2.IMREAD_UNCHANGED)
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
        image = np.asarray(image, dtype=np.float32) / 255.
        image_mask = image[..., -1]
        image = image[..., :3]

        image_bg = cv2.imread(os.path.join(self.data_root, "input", "%05d.png" % id), cv2.IMREAD_UNCHANGED)
        image_bg = cv2.cvtColor(image_bg, cv2.COLOR_BGR2RGB)
        image_bg = np.asarray(image_bg, dtype=np.float32) / 255.

        H,W, _ = image.shape

        frame = torch.load(os.path.join(self.data_root, "checkpoint", "%05d.frame" % id))
        frame_flame  = frame['flame']
        frame_camera = frame['camera']
        frame_opencv = frame['opencv']

        predict = torch.load(os.path.join(self.data_root, "predict", "%05d.pth" % id))

        # for k, v in frame_flame.items():
        #     print("flame", k, getattr(v, "shape", None))
        # for k, v in frame_camera.items():
        #     print("camera", k, getattr(v, "shape", None))
        # for k, v in frame_opencv.items():
        #     print("opencv", k, getattr(v, "shape", None))

        device = "cpu"
        # camera = PerspectiveCameras(
        #     device = device,
        #     principal_point= torch.from_numpy(frame_camera['pp']).to(device),
        #     focal_length= torch.from_numpy(frame_camera['fl']).to(device),
        #     R = rotation_6d_to_matrix(torch.from_numpy(frame_camera['R']).to(device)),
        #     T = torch.from_numpy(frame_camera['t']).to(device),
        #     image_size = [[H,W]]
        # )

        R = rotation_6d_to_matrix(torch.as_tensor(frame_camera["R"]))

        # print("camera R", R)
        # print("opencv R", frame_opencv["R"])

        R_eye = rotation_6d_to_matrix(torch.as_tensor(frame_flame["eyes"]).reshape(-1, 6)) # 2,3,3
        R_jaw = rotation_6d_to_matrix(torch.as_tensor(frame_flame[ "jaw"]).reshape(-1, 6)) # 1,3,3

        R_neck= torch.eye(3).unsqueeze(0)
        R_root= torch.eye(3).unsqueeze(0)

        m2v = np.zeros([4,4], dtype=np.float32)
        m2v[3,3] = 1
        m2v[:3,:3] = frame_opencv['R'][0]
        m2v[:3,3]  = frame_opencv['t'][0]

        znear = 0.01
        zfar = 100.0
        z_sign = 1.0
        proj = np.zeros([4,4], dtype=np.float32)
        proj[0,:2] = frame_opencv['K'][0,0,:2] * 2. / W
        proj[1,:2] = frame_opencv['K'][0,1,:2] * 2. / H
        proj[0,2]  = frame_opencv['K'][0,0,2] * 2. / W - 1.
        proj[1,2]  = frame_opencv['K'][0,1,2] * 2. / H - 1.
        proj[3,2]  = z_sign
        proj[2,2]  = z_sign * zfar / (zfar - znear)
        proj[2,3]  = -(zfar * znear) / (zfar - znear)

        FoVx = 2 * np.arctan(W * 0.5 / frame_opencv['K'][0,0,0])
        FoVy = 2 * np.arctan(H * 0.5 / frame_opencv['K'][0,1,1])

        ret = {
            "image":    image,
            "image_bg": image_bg,
            "mask":     image_mask[...,None],
            "shape":    frame_flame["shape"][0],
            "exp":      frame_flame["exp"][0, :50],
            "tex":      frame_flame["tex"][0],
            "eyelid":   frame_flame["eyelids"][0],
            # "eyes":     frame_flame["eyes"],
            # "jaw":      frame_flame["jaw"],
            "eye_pose": R_eye,
            "jaw_pose": R_jaw,
            "neck_pose":R_neck,
            "root_pose":R_root,
            "eyelids":  frame_flame["eyelids"],
            "m2v":      m2v,
            "ndc":      proj,
            # "fov":      np.asarray([FoVx, FoVy]),
        }

        return ret
