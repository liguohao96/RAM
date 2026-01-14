import torch
import torch.nn as nn
import torch.nn.functional as F

class SharedExpertMoE(nn.Module):
    def __init__(self, n_experts, n_input, n_output, mod_fn, top_k=2):
        super().__init__()

        self.router = nn.Linear(n_input, n_experts)

        self.expert_list = nn.ModuleList(
            mod_fn() for _ in range(n_experts)
        )

        self.shared_expert = mod_fn()

        self.n_output = n_output
        self.top_k    = 2
    
    def forward(self, x):
        x_shape  = x.shape
        x        = x.reshape(-1, x.size(-1))

        logits   = self.router(x)

        logits   = F.softmax(logits, dim=-1)
        val, idx = torch.topk(logits, self.top_k, dim=-1)  # N,K N,K
        val      = val/val.sum(dim=-1, keepdim=True)       # N,K

        # sum_out = torch.zeros(*x.shape[:-1], self.n_output, dtype=x.dtype, device=x.device)
        sum_out = self.shared_expert(x)

        exp_msk = F.one_hot(idx, num_classes=len(self.expert_list)).permute(2, 1, 0) # Ne,K,N

        for ei, mod in enumerate(self.expert_list):

            k_i, x_i = torch.nonzero(exp_msk[ei], as_tuple=True)   # Ns in [0, K-1] | Ns in [0, N-1]
            exp_out  = mod(x[x_i])*val[x_i,k_i,None]
            sum_out.index_add_(0, x_i, exp_out)

        return sum_out.reshape(*x_shape[:-1], sum_out.size(-1))

def main(args):
    B = 2
    N = 3
    Ci = 8
    Co = 4

    moe  = SharedExpertMoE(4, Ci, Co, lambda :nn.Linear(Ci, Co))
    data = torch.randn(B, N, Ci)

    ret = moe(data)
    print(ret.shape)

if __name__ == "__main__":
    main(None)