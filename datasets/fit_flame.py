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
from collections import defaultdict

class DatasetV1(object):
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
        group_indx  = defaultdict(set)
        fpath_list  = []
        packed_dict = defaultdict(list)
        for indx, (file_path, data_dict) in enumerate(labels):
            fpath_list.append(file_path)
            for k, v in data_dict.items():
                packed_dict[k].append(v)

            if group_key is not None:
                group_indx[data_dict[group_key]].add(indx)

        self.mpf_fpaths = np.array(fpath_list)
        self.mpf_labels = {k:torch.stack(v) for k, v in packed_dict.items() if torch.is_tensor(v[0])}
        self.mpf_labels.update({k: np.array(v) for k, v in packed_dict.items() if not torch.is_tensor(v[0])})

        self.group_indx = dict({k: np.array(list(v)) for k, v in group_indx.items() })

        # self.pid_list  = [d["id"] for d in item_list]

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

        # group image
        if self.dummy_image is False and self.group_key is not None:
            grp_indx  = np.random.choice(self.group_indx[self.mpf_labels[self.group_key][index]])
            group_ret = self.read_single_item(grp_indx)

            for k, v in group_ret.items():
                ret[f"grp_{k}"] = v

            # file_path= self.mpf_fpaths[gim_indx]
            # gim_path = os.path.join(self.data_root, "image", file_path)

            # with self._open_file(gim_path) as f:
            #     group_img = pyspng.load(f.read()).astype(np.float32) / 255.

            # if down_scale > 1:
            #     group_img = cv2.resize(image, None, fx=1/down_scale, fy=1/down_scale, interpolation=cv2.INTER_AREA)

            # if self.seg_root is not None:
            #     img_name = os.path.splitext(file_path)[0]
            #     seg_path = os.path.join(self.data_root, self.seg_root, f"{img_name}.png")

            #     with self._open_file(seg_path) as f:
            #         seg_cls = pyspng.load(f.read())

            #         if seg_cls.shape[:2] != image.shape[:2]:
            #             seg_cls = cv2.resize(seg_cls, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

            #         seg_cls = torch.as_tensor(seg_cls, dtype=torch.long)
                
            #     if len(seg_cls.shape) == 3:
            #         seg_cls = seg_cls[..., 0]
                
            #     seg_cls = [torch.isin(seg_cls, cls_set) for cls_set in self.mask_idset]
            #     seg_cls = torch.stack(seg_cls, dim=-1)  # one-hot H,W,K
            #     seg_clr = torch.einsum("...k,kc", seg_cls.float(), self.mask_color)

            #     ret["grp_seg_reg"] = seg_clr
            #     ret["grp_seg_cls"] = seg_cls

            # ret["grp_img_path"] = gim_path
            # ret["grp_image"] = torch.as_tensor(image.astype(np.float32))
            # for k, v in self.mpf_labels.items():
            #     if torch.is_tensor(v):
            #         ret["grp_"+k] = v[index].clone()
            #     else:
            #         ret["grp_"+k] = v[index]

        return ret

    def close(self):
        try:
            if self.zip_file is not None:
                self.zip_file.close()
        finally:
            self.zip_file = None

class DatasetV2(DatasetV1):
    def __init__(self, ds_root, label_file, segment_root=None, zip_file=None, down_scale=1, image_type=None, augmentations="all", lazy_init=False, black_list=None, mask_remap_conf=None, dummy_image=False, group_key=None):
        super().__init__()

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

        if down_scale > 1:
            image = cv2.resize(image, None, fx=1/down_scale, fy=1/down_scale, interpolation=cv2.INTER_AREA)

        ret = {
            "img_path":   img_path,
            # "image":      image.astype(np.float32), 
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