import os
import torch
import torch.nn as nn

import numpy as np

# https://github.com/lucidrains/vector-quantize-pytorch/blob/master/vector_quantize_pytorch/lookup_free_quantization.py#L253

class LFQDecoder(nn.Module):
    def __init__(self,
        height,
        width,
        patch_size   = 2,
        embed_dim    = 512,
        out_channels = 3,
        
        # num_codebooks = 1
    
    ):
        super().__init__()

        codebook_size = default(codebook_size, lambda: 2 ** embed_dim)
        self.codebook_size = codebook_size

        codebook_dim = int(np.log2(codebook_size))

        self.register_buffer('mask', 2 ** torch.arange(codebook_dim - 1, -1, -1))
        self.register_buffer('zero', torch.tensor(0.), persistent = False)

        all_codes = torch.arange(codebook_size)
        bits = ((all_codes[..., None].int() & self.mask) != 0).float()
        codebook = self.bits_to_codes(bits)

        self.register_buffer('codebook', codebook.float(), persistent = False)

        self.project_in  = nn.Linear(embed_dim, codebook_dim)
        self.project_out = nn.Linear(codebook_dim, embed_dim)
    
    def indices_to_codes(self):
        pass

    def forward(self, x):
        pass

        x = self.project_in(x)

        codebook_value = torch.full_like(x, self.codebook_scale)
        quantized      = torch.where(x > 0, codebook_value, -codebook_value)
        indices        = torch.sum((quantized > 0) * self.mask, dim=-1)

        if self.training:
            x = self.activation(x)
            x = x + (quantized - x).detach()
        else:
            x = quantized

if __name__ == "__main__":
    pass