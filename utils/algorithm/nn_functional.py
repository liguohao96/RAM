import os
import torch
# from .ext import knn
# from .ext import ShortestPath

from glob import glob
from torch.autograd import Function
from torch.utils.cpp_extension import load

def get_ext(name):
    EXT  = os.path.join(os.path.dirname(__file__), "ext")
    NAME = name

    src_list = []
    src_list += glob(os.path.join(EXT, NAME, "*.c"))
    src_list += glob(os.path.join(EXT, NAME, "*.cpp"))
    src_list += glob(os.path.join(EXT, NAME, "*.cu"))

    impl = load(name=NAME, sources=src_list, verbose=True)
    return impl

knn          = get_ext("knn")
ShortestPath = get_ext("ShortestPath")


def knn_search(
    query,
    target, 
    query_lengths=None,
    target_lengths=None,
    k=1
):
    assert k==1

    BS = query.shape[0]

    length_dtype = torch.int64
    if query_lengths is not None:
        length_dtype = query_lengths.dtype
    if target_lengths is not None:
        length_dtype = target_lengths.dtype
    

    query_lengths  = query_lengths if query_lengths is not None else \
        torch.full((BS,), query.shape[1], dtype=length_dtype, device=query.device)
    target_lengths = target_lengths if target_lengths is not None else \
        torch.full((BS,), target.shape[1], dtype=length_dtype, device=target.device)
    
    return knn.bf_nns(query, target, query_lengths, target_lengths)

def build_shortest_path(
    cost
):
    path = ShortestPath.floyd(cost)
    return path, cost
