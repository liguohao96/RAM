# https://github.com/MishaLaskin/vqvae/blob/master/models/residual.py
# https://github.com/MishaLaskin/vqvae/blob/master/models/decoder.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
# from models.residual import ResidualStack

class ResidualLayer(nn.Module):
    """
    One residual layer inputs:
    - in_dim : the input dimension
    - h_dim : the hidden layer dimension
    - res_h_dim : the hidden dimension of the residual block
    """

    def __init__(self, in_dim, h_dim, res_h_dim):
        super(ResidualLayer, self).__init__()
        self.res_block = nn.Sequential(
            nn.ReLU(True),
            nn.Conv2d(in_dim, res_h_dim, kernel_size=3,
                      stride=1, padding=1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(res_h_dim, h_dim, kernel_size=1,
                      stride=1, bias=False)
        )

    def forward(self, x):
        x = x + self.res_block(x)
        return x


class ResidualStack(nn.Module):
    """
    A stack of residual layers inputs:
    - in_dim : the input dimension
    - h_dim : the hidden layer dimension
    - res_h_dim : the hidden dimension of the residual block
    - n_res_layers : number of layers to stack
    """

    def __init__(self, in_dim, h_dim, res_h_dim, n_res_layers):
        super(ResidualStack, self).__init__()
        self.n_res_layers = n_res_layers
        self.stack = nn.ModuleList(
            [ResidualLayer(in_dim, h_dim, res_h_dim)]*n_res_layers)

    def forward(self, x):
        for layer in self.stack:
            x = layer(x)
        x = F.relu(x)
        return x


class Decoder(nn.Module):
    """
    This is the p_phi (x|z) network. Given a latent sample z p_phi 
    maps back to the original space z -> x.

    Inputs:
    - in_dim : the input dimension
    - h_dim : the hidden layer dimension
    - res_h_dim : the hidden dimension of the residual block
    - n_res_layers : number of layers to stack

    """

    def __init__(self, in_dim, h_dim, n_res_layers, res_h_dim):
        super(Decoder, self).__init__()
        kernel = 4
        stride = 2

        self.inverse_conv_stack = nn.Sequential(
            nn.ConvTranspose2d(
                in_dim, h_dim, kernel_size=kernel-1, stride=stride-1, padding=1),
            ResidualStack(h_dim, h_dim, res_h_dim, n_res_layers),
            nn.ConvTranspose2d(h_dim, h_dim // 2,
                               kernel_size=kernel, stride=stride, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(h_dim//2, 3, kernel_size=kernel,
                               stride=stride, padding=1)
        )

    def forward(self, x):
        return self.inverse_conv_stack(x)


class VQDecoder__(nn.Module):
    """
    Discretization bottleneck part of the VQ-VAE.

    Inputs:
    - n_e : number of embeddings
    - e_dim : dimension of embedding
    - beta : commitment cost used in loss term, beta * ||z_e(x)-sg[e]||^2
    """

    def __init__(
        self, 
        height,
        width,
        patch_size   = 2,
        embed_dim    = 512,
        out_channels = 3,

        codebook_dim  = 512,
        codebook_size = 8192,
        beta = 1,
        ):
        super().__init__()
        self.height       = height
        self.width        = width
        self.patch_hw     = (height // patch_size, width // patch_size)
        self.patch_size   = patch_size
        self.out_channels = out_channels

        self.n_e   = codebook_size
        self.e_dim = codebook_dim
        self.beta  = beta

        self.project_in = nn.Linear(embed_dim, codebook_dim)

        self.embedding = nn.Embedding(codebook_size, codebook_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

        kernel = 4
        stride = 2
        h_dim  = codebook_dim
        res_h_dim    = h_dim
        n_res_layers = 2
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                codebook_dim, h_dim, kernel_size=kernel-1, stride=stride-1, padding=1),
            ResidualStack(h_dim, h_dim, res_h_dim, n_res_layers),
            nn.ConvTranspose2d(h_dim, h_dim // 2,
                               kernel_size=kernel, stride=stride, padding=1),   # x2
            nn.ReLU(),
            nn.ConvTranspose2d(h_dim//2, out_channels, kernel_size=kernel,
                               stride=stride, padding=1)                        # x2
        )

    def forward(self, x):
        """
        Inputs the output of the encoder network z and maps it to a discrete 
        one-hot vector that is the index of the closest embedding vector e_j

        x (continuous) -> x_q (discrete)

        x.shape = (batch, num_patch, channel)

        quantization pipeline:

            1. get encoder input (B,C,H,W)
            2. flatten input to (B*H*W,C)

        """
        # B      = latent.size(0)
        H, W   = self.height, self.width
        h, w   = self.patch_hw
        # P, C_  = self.patch_size, self.mid_channels

        x = self.project_in(x)

        x_flat = x.reshape(-1, x.size(-1))

        # distances from x to embeddings e_j
        d = torch.cdist(x_flat, self.embedding.weight)   # B*Np,Ne

        # find closest encodings
        embed_indx  = torch.argmin(d, dim=-1)            # B*Np
        # embed_ohot  = F.one_hot(embed_indx, num_classes=self.embedding.weight.size(0))   # B*Np,Ne

        # get quantized latent vectors
        x_q = F.embedding(embed_indx, self.embedding.weight)    # B*Np,C

        # compute loss for embedding
        loss = (x_q.detach() - x_flat).square().mean() + \
               self.beta * (x_q - x_flat.detach()).square().mean()

        # preserve gradients
        x_q = x_flat + (x_q - x_flat).detach()        # B*Np,C

        # perplexity
        # e_mean = torch.mean(embed_ohot, dim=0)        # Ne
        # perplexity = torch.exp(-torch.sum(e_mean * torch.log(e_mean + 1e-10)))

        x_q_bchw = x_q.reshape(x.size(0), h, w, -1).permute(0, 3, 1, 2)
        # Decoding
        ret = self.decoder(x_q_bchw)

        # return loss, z_q, perplexity, min_encodings, min_encoding_indices

        return ret, loss


class VQDecoder(nn.Module):
    def __init__(
        self,
        height,
        width,
        patch_size   = 2,
        embed_dim    = 512,
        out_channels = 3,

        bias         = True,
        learned_mean = False,

        conv_first   = False,
        conv_layer   = 1,
    ):
        super().__init__()
        self.height       = height
        self.width        = width
        self.patch_hw     = (height // patch_size, width // patch_size)
        self.patch_size   = patch_size
        self.out_channels = out_channels

        num_patches   = np.prod(self.patch_hw)

        mid_channels  = 2**int(1+np.ceil(np.log2(out_channels))) # round up to power of 2. 6->8*2 7->8*2 8->8*2 9->16*2
        self.mid_channels = mid_channels

        from diffusers import VQModel

        num_blocks = 1 + int(np.ceil(np.log2(patch_size)))
        
        block_channels = [256] * num_blocks

        vqmodel = VQModel(
            3, out_channels,
            ["DownEncoderBlock2D"]*num_blocks,
            ["UpDecoderBlock2D"]*num_blocks,
            block_out_channels = block_channels,
            num_vq_embeddings  = 8192,
            vq_embed_dim       = 512,
            latent_channels    = embed_dim,
            act_fn             = "silu",
        )

        self.quant_conv = vqmodel.quant_conv
        self.quantize   = vqmodel.quantize
        self.post_quant_conv = vqmodel.post_quant_conv

        self.decoder = vqmodel.decoder

        if learned_mean is True:
            if self.conv_first:
                self.register_parameter("learned_mean", nn.Parameter(0.01*torch.randn(1, out_channels, height, width)))
            else:
                self.register_parameter("learned_mean", nn.Parameter(0.01*torch.randn(1, mid_channels, height, width)))
        else:
            self.learned_mean = 0

    def forward(self, x):
        H, W   = self.height, self.width
        h, w   = self.patch_hw
        # P, C_  = self.patch_size, self.mid_channels

        # x = self.project_in(x)

        h = x.unflatten(1, (h, w)).permute(0, 3, 1, 2)

        quant, commit_loss, _ = self.quantize(h)
        print("quant", quant.shape, commit_loss.shape)

        quant2 = self.post_quant_conv(quant)
        print("quant2", quant2.shape)

        dec = self.decoder(quant2) # , quant if self.config.norm_type == "spatial" else None)

        return dec, commit_loss

if __name__ == "__main__":

    height = width = 512
    patch_size = 16


    decoder = VQDecoder(
        height,
        width,
        patch_size   = patch_size,
        embed_dim    = 768,
        out_channels = 32,
    )

    print(decoder)


    latent = torch.randn(2, height//patch_size*width//patch_size, 512)
    ret, l = decoder(latent)

    print(ret.shape)