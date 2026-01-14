import os
import numpy as np
import zipfile
import PIL.Image
import imageio
import json
import cv2
import pyspng
import torch

# import pandas
from glob import glob
from collections import defaultdict
from contextlib  import nullcontext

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

class VFHQVHAPDataset(object):
    def __init__(self, data_root, mode="train", down_scale=1, use_predict=False, image_type="png", root_pose_to_m2v=False, ndc_sign=1, load_in_mem=False):
        super().__init__()

        self.data_root = data_root

        # sub_dirs = [os.path.join(ds_root, d) for d in os.listdir(ds_root)]
        # sub_dirs = filter(os.path.isdir, sub_dirs)
        # sub_dirs = sorted(list(sub_dirs))

        # load_in_mem = len(sub_dirs) < 100
        # load_in_mem = False
        
        item_list = []

        sub_dirs = sorted(glob(os.path.join(data_root, "Clip*")))
        
        flip_axes = np.diag(np.array([1,-1,-1,1], dtype=np.float32))

        pid_list    = []
        packed_dict = defaultdict(list)
        with nullcontext():
            export_name = "whiteBg_staticOffset_maskBelowLine"
            export_name = "whiteBg_maskBelowLine"
            for si, sub_dir in enumerate(sub_dirs):
                cam_file = os.path.join(sub_dir, export_name, "transforms.json")
                lmk_file = os.path.join(sub_dir, "landmark2d", "STAR.npz")

                if os.path.exists(cam_file) and os.path.exists(lmk_file):
                    pass
                else:
                    continue

                with open(cam_file, "r") as f:
                    cam = json.load(f)
                lmk = np.load(lmk_file)

                # frames = cam["frames"]
                # frames = sorted(frames, key=lambda d:(d["camera_index"], d["timestep_index"]))

                for idx in cam["timestep_indices"]:
                    if lmk["bounding_box"][idx, 4] < 0:
                        # failed to detect landmark
                        continue

                    try:
                        frame = cam["frames"][idx]

                        vhap_dir = os.path.join(sub_dir, export_name)

                        img_fname = os.path.join(vhap_dir, frame["file_path"])
                        msk_fname = os.path.join(vhap_dir, frame["fg_mask_path"])
                        prm_fname = os.path.join(vhap_dir, frame["flame_param_path"])

                        if False:
                            obsv_prm = np.load(prm_fname)

                            # camera
                            c2w = np.array(frame["transform_matrix"]).astype(np.float32)
                            w2c = np.linalg.inv(c2w)

                            if root_pose_to_m2v:
                                # use shared root joint position, maybe not the best choice
                                J   = np.array([[-0.00155373, -0.14600852, -0.08243508]])

                                rot33 = batch_rodrigues(torch.as_tensor(obsv_prm["rotation"]))[0].detach().cpu().numpy()
                                t3d   = obsv_prm["translation"] + J[0] - J[0] @ rot33.T

                                m2w = np.eye(4, dtype=np.float32)
                                m2w[:3, :3] = rot33
                                m2w[:3, 3]  = t3d
                                m2v = w2c @ m2w

                                rot = np.zeros(3, dtype=np.float32)
                                t3d = np.zeros(3, dtype=np.float32)
                            else:
                                # t3d   = obsv_prm["translation"]
                                # m2w = np.eye(4, dtype=np.float32)
                                # m2w[:3, 3]  = t3d
                                m2v = w2c

                                rot = obsv_prm["rotation"][0]
                                t3d = obsv_prm["translation"][0]

                            H, W = frame['h'], frame['w']

                            cx,   cy   = frame["cx"]/W,   frame["cy"]/H
                            fl_x, fl_y = frame["fl_x"]/W, frame["fl_y"]/H

                            K = np.array([
                                            [fl_x, 0, cx, 0],
                                            [0, fl_y, cy, 0],
                                            [0,    0,  1, 0],
                                            [0,    0,  0, 1],
                                        ]).astype(np.float32)

                            ndc  = np.eye(4, dtype=np.float32)
                            fx, fy  = 2*K[0, 0], 2*K[1, 1]
                            # n, f, s = 0.01, 100, 1
                            n, f, s = 0.01, 100, ndc_sign
                            ndc[0, 0] = fx
                            ndc[1, 1] = fy
                            ndc[2, 2] = s*(f+n)/(f-n)  # [opencv camera] map 'f' to 1, instead of '-f' to 1
                            ndc[2, 3] = -2*f*n/(f-n)
                            ndc[3, 2] = s
                            ndc[3, 3] = 0

                            ndc[0, 2] = 2*(0.5 - K[0, 2])
                            ndc[1, 2] = -2*(0.5 - K[1, 2])

                        item = {
                            "image": img_fname,
                            "mask":  msk_fname,
                            "param": prm_fname,

                            "idx":      idx,
                            "cam_file": cam_file,
                            "lmk_file": lmk_file,

                            # "frame": frame,
                            # "lmk":   lmk["face_landmark_2d"][idx].copy(),
                        }

                        if load_in_mem:
                            item["frame"] = frame
                            item["lmk"]   = lmk["face_landmark_2d"][idx].astype(np.float32).copy()

                            # print(item["lmk"].shape, item["lmk"].dtype)

                        # for k, v in data_dict.items():
                        #     packed_dict[k].append(v)
                        pid = si
                        item_list.append(item)
                        pid_list.append(pid)
                    except Exception as ex:
                        import traceback
                        print(traceback.format_exc())
                        print(sub_dir)
                        break

        # self.mpf_fpaths = np.array(fpath_list)
        # self.mpf_labels = {k:torch.stack(v) for k, v in packed_dict.items() if torch.is_tensor(v[0])}
        # self.mpf_labels.update({k: np.array(v) for k, v in packed_dict.items() if not torch.is_tensor(v[0])})

        self.pid_list  = pid_list
        self.item_list = np.array(item_list)

        self.args      = (down_scale, image_type, root_pose_to_m2v, ndc_sign)

    def __len__(self):
        return len(self.item_list)
    
    def __getitem__(self, idx):
        down_scale, image_type, root_pose_to_m2v, ndc_sign = self.args

        item = self.item_list[idx]

        image = imageio.imread(item["image"]).astype(np.float32)/255.
        mask  = (imageio.imread(item["mask"]) > 0).astype(np.float32)

        # print("before", image.shape, mask.shape)

        if mask.ndim == 3:
            mask = mask[..., 0]
        
        raw_image = image
        if down_scale > 1:
            image = cv2.resize(image, None, fx=1/down_scale, fy=1/down_scale, interpolation=cv2.INTER_AREA)
            mask  = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)

        if "shape" not in item:
            item = dict(item)
            obsv_prm = np.load(item["param"])

            item["shape"]     = obsv_prm["shape"].astype(np.float32)
            item["exp"]       = obsv_prm["expr"][0].astype(np.float32)

            item["jaw_pose"]  = obsv_prm["jaw_pose" ][0].astype(np.float32)
            item["neck_pose"] = obsv_prm["neck_pose"][0].astype(np.float32)
            item["eye_pose"]  = obsv_prm["eyes_pose"][0].astype(np.float32)

            idx      = item["idx"]
            cam_file = item["cam_file"]
            lmk_file = item["lmk_file"]
            if "frame" in item:
                frame = item.pop("frame")
            else:
                with open(cam_file, "r") as f:
                    cam = json.load(f)
                frame = cam["frames"][idx]

            if "lmk" not in item:
                item["lmk"]= np.load(lmk_file)["face_landmark_2d"][idx]

            # # camera
            c2w = np.array(frame["transform_matrix"]).astype(np.float32)
            w2c = np.linalg.inv(c2w)

            if root_pose_to_m2v:
                # use shared root joint position, maybe not the best choice
                J   = np.array([[-0.00155373, -0.14600852, -0.08243508]])

                rot33 = batch_rodrigues(torch.as_tensor(obsv_prm["rotation"]))[0].detach().cpu().numpy()
                t3d   = obsv_prm["translation"] + J[0] - J[0] @ rot33.T

                m2w = np.eye(4, dtype=np.float32)
                m2w[:3, :3] = rot33
                m2w[:3, 3]  = t3d
                m2v = w2c @ m2w

                rot = np.zeros(3, dtype=np.float32)
                t3d = np.zeros(3, dtype=np.float32)
            else:
                # t3d   = obsv_prm["translation"]
                # m2w = np.eye(4, dtype=np.float32)
                # m2w[:3, 3]  = t3d
                m2v = w2c

                rot = obsv_prm["rotation"][0]
                t3d = obsv_prm["translation"][0]

            H, W = frame['h'], frame['w']

            cx,   cy   = frame["cx"]/W,   frame["cy"]/H
            fl_x, fl_y = frame["fl_x"]/W, frame["fl_y"]/H

            K = np.array([
                            [fl_x, 0, cx, 0],
                            [0, fl_y, cy, 0],
                            [0,    0,  1, 0],
                            [0,    0,  0, 1],
                        ]).astype(np.float32)

            ndc  = np.eye(4, dtype=np.float32)
            fx, fy  = 2*K[0, 0], 2*K[1, 1]
            # n, f, s = 0.01, 100, 1
            n, f, s = 0.01, 100, ndc_sign
            ndc[0, 0] = fx
            ndc[1, 1] = fy
            ndc[2, 2] = s*(f+n)/(f-n)  # [opencv camera] map 'f' to 1, instead of '-f' to 1
            ndc[2, 3] = -2*f*n/(f-n)
            ndc[3, 2] = s
            ndc[3, 3] = 0

            ndc[0, 2] = 2*(0.5 - K[0, 2])
            ndc[1, 2] = -2*(0.5 - K[1, 2])

            item["m2v"] = m2v
            item["ndc"] = ndc
            item["rot"] = rot
            item["t3d"] = t3d

        # item["rotation"]    = item["rot"]
        # item["translation"] = item["t3d"]

        ret = {
            "raw_image":   raw_image,
            "image":       image,
            "mask":        mask[..., None],
            "rotation":    item["rot"],
            "translation": item["t3d"],
            "ib_lmk_68":   item["lmk"][:, :2],
            "ib_lmk_vld":  item["lmk"][:, 2:],
        }

        for k in ["m2v", "ndc", 
                  "root_pose", "neck_pose", "jaw_pose", "eye_pose", 
                  "shape", "exp"]:
            if k in item:
                ret[k] = item[k]
        
        return ret

class VFHQGroupedDataset(object):
    def __init__(self, ds_root, label_file, segment_root=None, zip_file=None, down_scale=1, image_type=None, augmentations="all", lazy_init=False, black_list=None, mask_remap_conf=None, dummy_image=False, group_key=None):
        super().__init__()

        self._args_repr = f"ds_root='{ds_root}', label_file='{label_file}', segment_root='{segment_root}', down_scale={down_scale}, image_type={image_type}, augmentations={augmentations}"

        image_type = image_type if image_type is not None else "rgba"
        ret = []

        data_root  = ds_root
        param_file = label_file

        self.zip_file = None
        if zip_file is not None:
            self.zip_file = zipfile.ZipFile(zip_file)
            lazy_init     = True

        labels = torch.load(self._open_file(param_file))["labels"]

        if augmentations == "all":
            pass
        else:
            valid_sampleid = []
            valid_augments = augmentations.split(",")
            for i, (file_path, v) in enumerate(labels):
                # get_augment
                file_name = os.path.split(file_path)[-1] # ID_aug.png.png ID.png.png
                file_name = file_name.split(".")[0]      # ID_aug         ID
                splited   = file_name.split("_")
                aug_name  = "" if len(splited) == 1 else splited[-1]

                if len(aug_name) > 0 and aug_name not in valid_augments:
                    pass
                else:
                    valid_sampleid.append(i)
            
            labels = [labels[i] for i in valid_sampleid]

        if black_list is not None:
            with open(black_list, "r") as f:
                black_list = [l.rstrip() for l in f.readlines()]
            black_list = set(black_list)
            print(black_list)
            
            valid_id = []
            for i, (file_path, v) in enumerate(labels):
                if file_path in black_list:
                    print(f"delet {file_path}")
                    continue
                valid_id.append(i)

            labels = [labels[i] for i in valid_id]

        # self.labels = labels
        # multiprocess friendly 'list' more detail in https://github.com/pytorch/pytorch/issues/13246
        index       = 0
        names       = dict()
        pid_list    = []
        fpath_list  = []
        packed_dict = defaultdict(list)
        for indx, (file_path, data_dict) in enumerate(labels):
            fpath_list.append(file_path)
            for k, v in data_dict.items():
                packed_dict[k].append(v)
            
            # Clip+0_06b9g_KX8+P0+C0+F122639-122877_F000.pth
            splited = os.path.splitext(os.path.basename(file_path))[0].split("_")

            vid = "_".join(splited[:-1]) # Clip+0_06b9g_KX8+P0+C0+F122639-122877
            fid = splited[-1]            # F000

            key = vid

            if key not in names:
                names[key] = len(names)
            pid_list.append(names[key])

        self.mpf_fpaths = np.array(fpath_list)
        self.mpf_labels = {k:torch.stack(v) for k, v in packed_dict.items() if torch.is_tensor(v[0])}
        self.mpf_labels.update({k: np.array(v) for k, v in packed_dict.items() if not torch.is_tensor(v[0])})

        # self.pid_list  = [d["id"] for d in item_list]
        self.pid_list  = pid_list

        self.data_root = data_root
        self.seg_root  = segment_root
        self.args      = (down_scale, image_type)

        self.dummy_image = dummy_image
        self.group_key   = group_key

        if lazy_init is True:
            # close already opened
            if self.zip_file is not None:
                self.zip_file.close()

            self.zip_file = zip_file
        
        self.mask_idset = [torch.as_tensor(d[0], dtype=torch.long) for d in mask_remap_conf]
        self.mask_color = torch.as_tensor([d[1] for d in mask_remap_conf], dtype=torch.float32)

    def _open_file(self, fname):
        if self.zip_file is not None:
            return self.zip_file.open(fname, "r")
        else:
            return open(fname, "rb")
    
    def __repr__(self):
        return f"DatasetV1({self._args_repr}) len={len(self)}"

    def __len__(self):
        # return len(self.labels)
        return len(self.mpf_fpaths)
    
    def read_single_item(self, index):
        if isinstance(self.zip_file, (str,)):
            print("lazy open zip file")
            self.zip_file = zipfile.ZipFile(self.zip_file)

        down_scale, image_type = self.args

        # file_path, v = self.labels[index]
        file_path = self.mpf_fpaths[index]

        img_path  = os.path.join(self.data_root, "image", file_path)
        img_ext   = os.path.splitext(img_path)[-1]
        if len(img_ext) == 0:
            img_path += ".png"
        
        if not os.path.exists(img_path):
            img_path = os.path.splitext(img_path)[0] + ".png"

        if self.dummy_image is False:
            with self._open_file(img_path) as f:
                # image = np.array(PIL.Image.open(f)).astype(np.float32) / 255.
                image = pyspng.load(f.read()).astype(np.float32) / 255.
        else:
            image = np.zeros((512, 512, 3), dtype=np.float32)

        H, W, C   = image.shape

        raw_image = image

        if down_scale > 1:
            image = cv2.resize(image, None, fx=1/down_scale, fy=1/down_scale, interpolation=cv2.INTER_AREA)

        ret = {
            "img_path":   img_path,
            # "image":      image.astype(np.float32), 
            "raw_image":  torch.as_tensor(raw_image.astype(np.float32)), 
            "image":      torch.as_tensor(image.astype(np.float32)), 
            "root_pose":  torch.eye(3).unsqueeze(0),
            # "shape":      v["shape"     ].detach(),
            # "exp":        v["exp"       ].detach(),
            # "jaw_pose":   v["jaw_pose"  ].detach(),
            # "eye_pose":   v["eye_pose"  ].detach(),
            # "neck_pose":  v["neck_pose" ].detach(),
            # "tex":        v["tex"       ].detach(),
            # "light":      v["light"     ].detach(),
            # "m2v":        v["m2v"       ].detach(),
            # "ndc":        v["ndc"       ].detach(),
            # "mp_lmk_478": v["mp_lmk_478"].detach(),
        }
        for k, v in self.mpf_labels.items():
            if torch.is_tensor(v):
                ret[k] = v[index].clone()
            else:
                ret[k] = v[index]

        if self.dummy_image is False and self.seg_root is not None:
            img_name = os.path.splitext(file_path)[0]
            seg_path = os.path.join(self.data_root, self.seg_root, f"{img_name}.png")

            with self._open_file(seg_path) as f:
                # segim = np.array(PIL.Image.open(f)).astype(np.float32) / 255.
                seg_cls = pyspng.load(f.read())

                if seg_cls.shape[:2] != image.shape[:2]:
                    # seg_cls = cv2.resize(seg_cls, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
                    seg_cls = cv2.resize(seg_cls, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

                seg_cls = torch.as_tensor(seg_cls, dtype=torch.long)

            
            if len(seg_cls.shape) == 3:
                seg_cls = seg_cls[..., 0]
            
            seg_cls = [torch.isin(seg_cls, cls_set) for cls_set in self.mask_idset]
            seg_cls = torch.stack(seg_cls, dim=-1)  # one-hot H,W,K
            seg_clr = torch.einsum("...k,kc", seg_cls.float(), self.mask_color)
            
            ret["seg_reg"] = seg_clr
            ret["seg_cls"] = seg_cls
        
        return ret

    def __getitem__(self, index):
        ret = self.read_single_item(index)
        return ret

    def close(self):
        try:
            if self.zip_file is not None:
                self.zip_file.close()
        finally:
            self.zip_file = None