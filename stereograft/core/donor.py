"""Branch creation and the donor-chain refresh, on unpatchified latents ``(1, C, F, H, W)``.

Notation (paper, Sec. 3.3): ``L`` / ``R`` are the noisy left / right latents after a sampling step
that reached noise level ``t``; ``L_hat`` / ``R_hat`` are the clean predictions made while taking it.

* :func:`branch`  -- the first warp at ``r0``:  ``R = S[L]`` outside the holes ``H``; inside them
  ``R = (1 - t) b + t eps`` with the background guess ``b`` (nearest covered cell to the right of the
  hole, in the shifted ``L_hat``).
* :func:`refresh` -- a refresh at ``r_i``: ``R = S[L]`` outside ``H+`` (``H`` grown by ``P`` cells to
  the right); inside it ``R = (1 - t) R_hat + t eps`` with fresh noise, so the right view is the
  donor of its own disocclusions.

Noise is drawn from torch generators on the latent's device, seeded from the run seed:
``seed + f`` per latent frame for the branch fill, ``seed + 555001 + 7919 * k`` for the holes and
``seed + 838001 + 7919 * k`` for the padding cells at the ``k``-th refresh (``k = 0, 1, ...``).
"""

from __future__ import annotations

import torch

from .geometry import hole_mask, pad_right, shift_video

__all__ = ["branch", "refresh", "HOLE_SEED_OFFSET", "PAD_SEED_OFFSET", "REFRESH_SEED_STRIDE"]

HOLE_SEED_OFFSET = 555001
PAD_SEED_OFFSET = 838001
REFRESH_SEED_STRIDE = 7919


@torch.no_grad()
def branch(left_state: torch.Tensor, left_x0: torch.Tensor, disp: torch.Tensor, sigma: float, seed: int,
           out_dtype: torch.dtype) -> torch.Tensor:
    """Create the right view from the left at the branch step.

    Args:
        left_state: ``(1, C, F, H, W)`` noisy left latent at ``sigma``.
        left_x0: ``(1, C, F, H, W)`` the left's clean prediction ``L_hat`` (the background-guess source).
        disp: ``(F, H, W)`` disparity in latent cells.
        sigma: the noise level ``t`` the warped latent sits at.
        out_dtype: dtype of the returned latent (the backbone's running-state dtype).
    """
    x = left_state[0].to(torch.float32)
    bg = left_x0.to(device=x.device, dtype=torch.float32)[0]
    return shift_video(x, disp, background=bg, sigma=float(sigma), seed=seed)[None].to(out_dtype)


@torch.no_grad()
def refresh(left_state: torch.Tensor, right_x0: torch.Tensor, disp: torch.Tensor, sigma: float, seed: int,
            k: int, padding: int, out_dtype: torch.dtype):
    """One refresh of the donor chain.

    Args:
        left_state: ``(1, C, F, H, W)`` noisy left latent at ``sigma`` (state after this step).
        right_x0: ``(1, C, F, H, W)`` the right view's own clean prediction ``R_hat`` at this step.
        disp: ``(F, H, W)`` disparity in latent cells (re-estimated at this step for text-to-stereo).
        sigma: noise level ``t`` after this step.
        k: refresh ordinal (0 for the first refresh after the branch), which separates the noise draws.
        padding: ``P``, cells to the right of every hole that are also taken from ``R_hat``.
        out_dtype: the backbone's running-state dtype; the latent is cast to it after the hole write
            and again after the padding write.

    Returns ``(latent, info)`` with the hole / padding cell counts.
    """
    x = shift_video(left_state[0].to(torch.float32), disp)[None].to(out_dtype)
    hole = hole_mask(disp.to(x.device)).to(x.device)
    n_hole = int(hole.sum())
    info = {"n_hole": n_hole, "n_pad": 0}
    if n_hole == 0:
        return x, info
    sg = float(sigma)
    c = x.shape[1]
    donor = right_x0.to(device=x.device, dtype=torch.float32)[0]

    x = x.to(torch.float32)
    gen = torch.Generator(device=x.device).manual_seed(int(seed) + HOLE_SEED_OFFSET + REFRESH_SEED_STRIDE * int(k))
    eps = torch.randn(c, n_hole, device=x.device, dtype=torch.float32, generator=gen)
    x[0][:, hole] = (1.0 - sg) * donor[:, hole].clone() + sg * eps
    x = x.to(out_dtype)

    if padding > 0:
        extra = pad_right(hole, padding)
        n_pad = int(extra.sum())
        info["n_pad"] = n_pad
        if n_pad:
            x = x.to(torch.float32)
            gen = torch.Generator(device=x.device).manual_seed(
                int(seed) + PAD_SEED_OFFSET + REFRESH_SEED_STRIDE * int(k))
            eps = torch.randn(c, n_pad, device=x.device, dtype=torch.float32, generator=gen)
            x[0][:, extra] = (1.0 - sg) * donor[:, extra] + sg * eps
            x = x.to(out_dtype)
    return x, info
