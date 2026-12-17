"""Depth -> disparity, and the whole-cell latent shift that turns a left latent into a right one.

Everything here works on one video latent of shape ``(C, F, H, W)`` (channels, latent frames, latent
rows, latent columns) and is independent of the video backbone.

Conventions
-----------
* Depth maps follow the *larger = nearer* convention (relative inverse depth), one per decoded
  pixel frame. :class:`stereograft.core.depth.DepthEstimator` returns them that way.
* ``disp`` is the disparity of every latent cell, measured in latent cells (a cell spans ``s``
  output pixels, ``s`` = the VAE's spatial stride). A cell with disparity ``d`` moves
  ``round(d)`` columns to the LEFT in the right view (rounding is half-to-even, as ``torch.round``).
* Collisions are resolved near-wins: when several cells land on one position, the one with the
  largest shift (the nearest surface) is kept.
* Holes are the right-view cells that no left cell lands on (disocclusions, at latent resolution).
"""

from __future__ import annotations

import numpy as np
import torch

__all__ = [
    "clip_depth_range",
    "normalize_depth",
    "disparity_cells",
    "shift_cells",
    "hole_mask",
    "shift_video",
    "pad_right",
]


# --------------------------------------------------------------------------------------------- #
# Depth -> disparity on the latent grid
# --------------------------------------------------------------------------------------------- #
def clip_depth_range(depths) -> tuple[float, float]:
    """``(z_min, z_max)`` over every frame of a clip (finite values only).

    One range for the whole clip keeps the depth-to-disparity mapping identical across frames.
    """
    d = np.concatenate([np.asarray(x, dtype=np.float32).ravel() for x in depths])
    d = d[np.isfinite(d)]
    if d.size == 0:
        return 0.0, 1.0
    return float(d.min()), float(d.max())


def normalize_depth(depth, lo: float, hi: float) -> np.ndarray:
    """Map inverse depth to ``[0, 1]`` with 0 = farthest and 1 = nearest surface of the clip.

    A constant depth map maps to 0 everywhere (the ``1e-8`` guard), i.e. zero disparity.
    """
    d = np.asarray(depth, dtype=np.float32)
    n = (d - lo) / (hi - lo + 1e-8)
    return np.clip(n, 0.0, 1.0)


def _frame_for_latent(fl: int, f_lat: int, n_pix: int) -> int:
    """The decoded frame at the same relative position in time as latent frame ``fl``."""
    p = 0 if f_lat <= 1 else int(round(fl / (f_lat - 1) * (n_pix - 1)))
    return max(0, min(n_pix - 1, p))


def disparity_cells(depths, latent_grid, image_width: int, max_disparity_px: float) -> torch.Tensor:
    """Per-cell disparity ``(F, H, W)`` in latent cells, from per-frame depth maps.

    Implements ``delta(u) = d_max * (z(u) - z_min) / (z_max - z_min)`` (z = inverse depth, range taken
    over the whole clip), then reads ``delta`` at the centre of every latent cell by bilinear
    sampling and divides by the cell width ``s = image_width / W_lat``.

    Args:
        depths: list of ``(H_img, W_img)`` inverse-depth maps (larger = nearer), one per pixel frame.
        latent_grid: ``(F_lat, H_lat, W_lat)``.
        image_width: width in pixels of the frames the latent decodes to.
        max_disparity_px: ``d_max``, the disparity of the nearest surface, in output pixels.
    """
    f_lat, h_lat, w_lat = (int(v) for v in latent_grid)
    lo, hi = clip_depth_range(depths)
    scale = image_width / w_lat
    out = torch.zeros(f_lat, h_lat, w_lat, dtype=torch.float32)
    for fl in range(f_lat):
        n = normalize_depth(depths[_frame_for_latent(fl, f_lat, len(depths))], lo, hi)
        disp_px = np.ascontiguousarray(n * float(max_disparity_px), dtype=np.float32)
        grid = torch.nn.functional.interpolate(
            torch.from_numpy(disp_px)[None, None], size=(h_lat, w_lat), mode="bilinear", align_corners=False
        )[0, 0]
        out[fl] = grid / scale
    return out


def shift_cells(disp: torch.Tensor) -> torch.Tensor:
    """Whole cells every latent cell moves to the left: ``w(p) = round(disp(p))`` (long)."""
    return torch.round(disp).to(torch.long)


# --------------------------------------------------------------------------------------------- #
# The forward shift S and its holes H
# --------------------------------------------------------------------------------------------- #
def _destinations(w_hw: torch.Tensor):
    """Flat source / destination indices of every cell that stays inside the frame."""
    H, W = int(w_hw.shape[0]), int(w_hw.shape[1])
    n = H * W
    dx = -w_hw.reshape(n)
    idx = torch.arange(n, device=w_hw.device)
    py, px = idx // W, idx % W
    fdx = px + dx
    valid = (fdx >= 0) & (fdx < W)
    fdest = py * W + fdx.clamp(0, W - 1)
    return idx, dx, valid, fdest


def hole_mask(disp: torch.Tensor) -> torch.Tensor:
    """Holes ``H``: right-view cells no left cell lands on. ``(F, H, W)`` bool, from ``(F, H, W)`` disparity."""
    w = shift_cells(disp)
    out = []
    for f in range(int(w.shape[0])):
        H, W = int(w.shape[1]), int(w.shape[2])
        _, _, valid, fdest = _destinations(w[f])
        covered = torch.zeros(H * W, dtype=torch.bool, device=w.device)
        covered[fdest[valid]] = True
        out.append((~covered).reshape(H, W))
    return torch.stack(out)


def _nearest_covered_to_the_right(hole_hw: torch.Tensor) -> torch.Tensor:
    """Column of the nearest covered cell at or to the right of every cell (``W`` if there is none)."""
    H, W = hole_hw.shape
    col = torch.arange(W, device=hole_hw.device).expand(H, W)
    cand = torch.where(hole_hw, torch.full_like(col, W), col)
    return torch.flip(torch.cummin(torch.flip(cand, dims=[1]), dim=1).values, dims=[1])


@torch.no_grad()
def _shift_frame(latent: torch.Tensor, w_hw: torch.Tensor, background=None, sigma=None, generator=None):
    """Shift one latent frame ``(C, H, W)`` by whole cells; optionally fill its holes with a background guess.

    Every cell moves ``w`` columns left carrying its full latent vector; cells leaving the frame are
    dropped; collisions keep the largest shift (near wins). The winner is chosen with an
    order-independent ``amax`` reduction over ``(shift, source index)`` keys, so the result is
    deterministic.

    ``background`` (the clean latent ``x0_hat`` of the same frame) turns on the branch-time hole fill:
    a hole takes the shifted ``x0_hat`` of the nearest covered cell to its right in the same row
    (the background it reveals), or its own ``x0_hat`` when the row has no covered cell to its right,
    re-noised to ``sigma`` as ``(1 - sigma) * b + sigma * eps`` with ``eps`` drawn from ``generator``.
    Without it the holes keep meaningless values; the caller overwrites them.
    """
    C, H, W = latent.shape
    n = H * W
    device = latent.device
    flat = latent.to(torch.float32).reshape(C, n)
    idx, dx, valid, fdest = _destinations(w_hw)
    e_src, e_dst = idx[valid], fdest[valid]

    covered = torch.zeros(n, dtype=torch.bool, device=device)
    covered[e_dst] = True
    key = dx[valid].abs() * n + e_src                       # larger shift wins; ties -> larger source index
    best = torch.full((n,), -1, dtype=key.dtype, device=device)
    best.scatter_reduce_(0, e_dst, key, reduce="amax", include_self=True)
    win = key == best[e_dst]
    src_of_dest = torch.zeros(n, dtype=torch.long, device=device)
    src_of_dest[e_dst[win]] = e_src[win]

    out = flat[:, src_of_dest]
    hole = ~covered
    if background is None or not bool(hole.any()):
        return out.reshape(C, H, W)

    nb_col = _nearest_covered_to_the_right(hole.reshape(H, W))
    rows = idx // W
    nb_flat = rows * W + nb_col.reshape(n).clamp(max=W - 1)
    has_nb = (nb_col.reshape(n) < W) & hole
    edge = hole & ~has_nb
    sg = float(sigma)
    a = 1.0 - sg
    bg = background.to(device=device, dtype=torch.float32).reshape(C, n)
    bg_shifted = bg[:, src_of_dest]
    for sel, guess in ((has_nb, lambda m: bg_shifted[:, nb_flat[m]]), (edge, lambda m: bg[:, m])):
        n_sel = int(sel.sum())
        if not n_sel:
            continue
        z = torch.randn(C, n_sel, device=device, dtype=torch.float32, generator=generator)
        out[:, sel] = a * guess(sel) + sg * z
    return out.reshape(C, H, W)


@torch.no_grad()
def shift_video(latent: torch.Tensor, disp: torch.Tensor, background=None, sigma=None, seed: int = 0):
    """The forward shift ``S`` of a whole video latent ``(C, F, H, W)``, frame by frame -> float32.

    ``background`` (``(C, F, H, W)``, the clean prediction ``x0_hat``) and ``sigma`` enable the
    branch-time hole fill of :func:`_shift_frame`; frame ``f`` draws its noise from a generator seeded
    with ``seed + f`` on the latent's device.
    """
    C, F, H, W = latent.shape
    device = latent.device
    w = shift_cells(disp.to(device))
    out = torch.empty((C, F, H, W), device=device, dtype=torch.float32)
    for f in range(F):
        gen = torch.Generator(device=device).manual_seed(int(seed) + f)
        out[:, f] = _shift_frame(latent[:, f], w[f], None if background is None else background[:, f],
                                 sigma, gen)
    return out


def pad_right(hole: torch.Tensor, cells: int) -> torch.Tensor:
    """Boundary padding: the ``cells`` cells to the right of every hole, minus the holes themselves."""
    h = hole.bool()
    ext = h.clone()
    for d in range(1, int(cells) + 1):
        ext[..., d:] |= h[..., :-d]
    return ext & ~h
