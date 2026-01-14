# modified from https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/loss/mesh_laplacian_smoothing.py
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe


import torch

import kaolin
def laplacian_smoothing(ver, tri, norm: int = 2):
    diff = kaolin.metrics.trianglemesh.uniform_laplacian_smoothing(ver, tri) # bs, nv, 3
    return diff.norm(dim=-1, p=norm)

# from pytorch3d.ops import laplacian, cot_laplacian


# def laplacian_smoothing(ver, tri, method: str = "cot"):
#     N = len(ver)
#     verts_packed = ver # (sum(V_n), 3)
#     faces_packed = tri # (sum(F_n), 3)

#     weights = 1.0 / ver.size(1)

#     # We don't want to backprop through the computation of the Laplacian;
#     # just treat it as a magic constant matrix that is used to transform
#     # verts into normals
#     with torch.no_grad():
#         # if method == "uniform":
#         #     L = laplacian(ver, edge)
#         if method in ["cot", "cotcurv"]:
#             print(verts_packed.shape, faces_packed.shape)
#             L, inv_areas = cot_laplacian(verts_packed, faces_packed)
#             if method == "cot":
#                 norm_w = torch.sparse.sum(L, dim=1).to_dense().view(-1, 1)
#                 idx = norm_w > 0
#                 # pyre-fixme[58]: `/` is not supported for operand types `float` and
#                 #  `Tensor`.
#                 norm_w[idx] = 1.0 / norm_w[idx]
#             else:
#                 L_sum = torch.sparse.sum(L, dim=1).to_dense().view(-1, 1)
#                 norm_w = 0.25 * inv_areas
#         else:
#             raise ValueError("Method should be one of {uniform, cot, cotcurv}")

#     if method == "uniform":
#         loss = L.mm(verts_packed)
#     elif method == "cot":
#         # pyre-fixme[61]: `norm_w` is undefined, or not always defined.
#         loss = L.mm(verts_packed) * norm_w - verts_packed
#     elif method == "cotcurv":
#         # pyre-fixme[61]: `norm_w` may not be initialized here.
#         loss = (L.mm(verts_packed) - L_sum * verts_packed) * norm_w
#     loss = loss.norm(dim=1)

#     loss = loss * weights
#     return loss.sum() / N