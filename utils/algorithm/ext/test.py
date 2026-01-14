def old_code():
    import torch
    import sys

    import knn as knn_search

    a = torch.tensor([[[1, 1, 1], [-2, -2, -2]]]).double()
    b = torch.tensor([[[0, 1, 1], [-2, -1, 1], [1, 1, 1], [-2, -2, -2], [0, 0, 0], [0, 0, 0]]]).double()

    a_l = torch.tensor([2]).int()
    b_l = torch.tensor([4]).int()
    print(a.shape, a_l)
    print(b.shape, b_l)

    r = knn_search.bf_nns(
        a,   b, 
        a_l, b_l
    )
    print(r)

    r = knn_search.bf_nns(
        a.cuda(),   b.cuda(), 
        a_l.cuda(), b_l.cuda()
    )
    print(r)

import torch
import knn as knn_search

dev = torch.device("cuda:0")

a = torch.tensor([[[1, 1, 1], [-2, -2, -2]]]).float()
b = torch.tensor([[[0, 1, 1], [-2, -1, 1], [1, 1, 1], [-2, -2, -2], [0, 0, 0], [0, 0, 0]]]).float()

a_l = torch.tensor([2]).long()
b_l = torch.tensor([4]).long()

value_types = ["double", "float"]
index_types = ["int"]
# algo_versions = [0, 3]
algo_versions = [4]

r = knn_search.bf_nns(
    a,   b, 
    a_l, b_l,
)

gt = r.to(dev)

print(f"GT: {gt}")

def test_cuda_kernel(vt, it, ver=0):
    at = a.clone().to(vt).to(dev)
    bt = b.clone().to(vt).to(dev)
    alt = a_l.clone().to(it).to(dev)
    blt = b_l.clone().to(it).to(dev)

    r = knn_search.bf_nns(
        a.to(dev),   b.to(dev), 
        a_l.to(dev), b_l.to(dev),
    )
    pd = r
    return pd

# fixed sample
TEST_NAME = "Fixed Sample"
print(f"{TEST_NAME:=^40}")
for vt in value_types:
    for it in index_types:
        vt = getattr(torch, vt)
        it = getattr(torch, it)
        for av in algo_versions:

            pd = test_cuda_kernel(vt, it, av)

            if torch.allclose(pd, gt):
                print(f"[SUCC] ({vt}, {it}, {av})")
            else:
                print(f"[FAIL] ({vt}, {it}, {av}), got {pd}")

# random sample
TEST_NAME = "Random Sample"
print(f"{TEST_NAME:=^40}")

BS  = 128
QL  = 10000
TL  = 10000
DIM = 3
a = torch.rand((BS, QL, DIM)).float()
b = torch.rand((BS, TL, DIM)).float()

a_l = torch.tensor([QL]*BS).int()
b_l = torch.tensor([TL]*BS).int()
r = knn_search.bf_nns(
    a,   b, 
    a_l, b_l,
)

gt = r.to(dev)
print("Got GT")

for vt in value_types:
    for it in index_types:
        vt = getattr(torch, vt)
        it = getattr(torch, it)
        for av in algo_versions:

            start_event = torch.cuda.Event(enable_timing=True)
            end_event   = torch.cuda.Event(enable_timing=True)
            start_event.record()

            pd = test_cuda_kernel(vt, it, av)

            end_event.record()
            torch.cuda.synchronize()  # Wait for the events to be recorded!
            elapsed_time_ms = start_event.elapsed_time(end_event)

            diff_count = torch.sum(pd != gt).item()

            if diff_count == 0:
                print(f"[SUCC] ({vt}, {it}, {av}) in {elapsed_time_ms:.3f}ms")
            else:
                print(f"[FAIL] ({vt}, {it}, {av}) in {elapsed_time_ms:.3f}ms, got {diff_count} error")