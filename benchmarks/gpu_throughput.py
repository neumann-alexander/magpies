"""Time the heavy registration steps in PyTorch, at the size of the MM volume."""

import argparse
import time

import torch
import torch.nn.functional as F

MM_SHAPE = (150, 1122, 1122)  # 40 Å voxels
HM_SHAPE = (150, 150, 150)  # about 600 nm wide at 40 Å


def timed(label, device, step, repeats):
    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    step()
    sync()
    start = time.perf_counter()
    for _ in range(repeats):
        step()
    sync()
    print(f"{label}: {(time.perf_counter() - start) / repeats * 1e3:.2f} ms")


def rotated(image, angles):
    theta = torch.zeros(len(angles), 2, 3, device=image.device)
    theta[:, 0, 0] = theta[:, 1, 1] = angles.cos()
    theta[:, 0, 1], theta[:, 1, 0] = -angles.sin(), angles.sin()
    batch = image.expand(len(angles), 1, *image.shape)
    grid = F.affine_grid(theta, batch.shape, align_corners=False)
    return F.grid_sample(batch, grid, align_corners=False)[:, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    device = parser.parse_args().device
    repeats = 10 if device == "cuda" else 2
    if device == "cuda":
        print(torch.cuda.get_device_name())
    print("torch", torch.__version__)

    mm = torch.randn(MM_SHAPE, device=device)
    hm = torch.randn(HM_SHAPE, device=device)
    mm_image, hm_image = mm.sum(0), hm.sum(0)

    size_2d = (1280, 1280)
    mm_ft = torch.fft.rfft2(mm_image, s=size_2d)
    angles = torch.deg2rad(torch.arange(0, 360, 1.0, device=device))

    def scan_2d():
        for chunk in angles.split(60):
            hm_ft = torch.fft.rfft2(rotated(hm_image, chunk), s=size_2d)
            torch.fft.irfft2(mm_ft * hm_ft.conj(), s=size_2d).amax((1, 2))

    size_3d = (300, 1280, 1280)
    mm_ft_3d = torch.fft.rfftn(mm, s=size_3d)

    def correlate_3d():
        hm_ft = torch.fft.rfftn(hm, s=size_3d)
        torch.fft.irfftn(mm_ft_3d * hm_ft.conj(), s=size_3d).max()

    theta = torch.eye(3, 4, device=device)[None].requires_grad_()

    def refine_step():
        grid = F.affine_grid(theta, (1, 1, *HM_SHAPE), align_corners=False)
        moved = F.grid_sample(hm[None, None], grid, align_corners=False)
        (moved * hm).mean().backward()

    timed("2D scan, 360 angles", device, scan_2d, repeats)
    timed("3D correlation, one orientation", device, correlate_3d, repeats)
    timed("refinement step with gradient", device, refine_step, repeats)
    if device == "cuda":
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
