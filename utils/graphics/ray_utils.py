import torch

def get_primary_ray(m2v, ndc, H:int=512, W:int=512):
    BS     = m2v.size(0)
    device = m2v.device

    # with torch.cuda.amp.autocast(enabled=False):
    yi, xi = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device))
    # yi, xi = map(lambda x:x.float().flatten(), [yi, xi])
    yi, xi = yi.float().flatten(), xi.float().flatten()
    xu, yv = (xi+0.5)/W, (yi+0.5)/H

    # cam_gl2cv = locals.get("cam_gl2cv", torch.diag(torch.as_tensor([1,-1,-1,1]).float()).to(device)) # opengl camera to opencv
    cam_gl2cv = torch.diag(torch.as_tensor([1,-1,-1,1], dtype=torch.float, device=device)) # opengl camera to opencv

    m2v_cv = cam_gl2cv.unsqueeze(0) @ m2v
    c2w    = torch.inverse(m2v_cv)

    fx, fy = ndc[:, 0, 0, None]/2, ndc[:, 1, 1, None]/2
    # cx = cy = 0.5
    cx, cy = 0.5-ndc[:, 0, 2, None]/2, ndc[:, 1, 2, None]/2+0.5
    sk = 0
    x, y = xu.unsqueeze(0).expand(BS,-1), yv.unsqueeze(0).expand(BS,-1)
    dirs = torch.stack([(x-cx + cy*sk/fy - sk*y/fy)/fx, (y-cy)/fy, torch.ones_like(x)], -1) # (BS,H*W,3)
    # Rotate ray directions from camera frame to the world frame
    rays_d = torch.einsum("bij,bnj->bni", c2w[..., :3,:3], dirs)
    rays_o = c2w[..., :3, -1]
    return rays_o.reshape(BS, 1, 1, 3), rays_d.reshape(BS, H, W, 3)