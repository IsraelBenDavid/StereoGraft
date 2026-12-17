"""Video depth with Depth Anything 3, returned as relative inverse depth (larger = nearer).

The whole clip is estimated jointly (DA3's multi-view inference shares one geometry across the frames
it sees together), in windows of ``window`` frames that overlap by ``overlap`` frames. Each later
window is affinely aligned (scale + shift, least squares on the overlap frames, in DA3's raw output
domain) to the frames already committed, and only then converted to inverse depth.
"""

from __future__ import annotations

import time

import numpy as np
import torch

__all__ = ["DepthEstimator", "frames_to_pil"]


def frames_to_pil(frames):
    """``(F, H, W, 3)`` uint8 -> list of PIL images."""
    from PIL import Image

    frames = np.asarray(frames)
    return [Image.fromarray(frames[i].astype(np.uint8)) for i in range(frames.shape[0])]


def _fit_affine(new_maps, ref_maps):
    """Least-squares ``(a, b)`` with ``a * new + b ~= ref`` over the pixels finite in both; identity if degenerate."""
    xs, ys = [], []
    for nw, rf in zip(new_maps, ref_maps):
        if nw is None or rf is None:
            continue
        m = np.isfinite(nw) & np.isfinite(rf)
        if not m.any():
            continue
        xs.append(np.asarray(nw, dtype=np.float32)[m].ravel())
        ys.append(np.asarray(rf, dtype=np.float32)[m].ravel())
    if not xs:
        return 1.0, 0.0
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    if x.size > 200_000:  # a fixed random subset keeps the fit fast and deterministic
        idx = np.random.default_rng(0).choice(x.size, 200_000, replace=False)
        x, y = x[idx], y[idx]
    a, b = np.linalg.lstsq(np.vstack([x, np.ones_like(x)]).T, y, rcond=None)[0]
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0:
        return 1.0, 0.0
    return float(a), float(b)


class DepthEstimator:
    """Depth Anything 3 (``depth-anything/da3-large`` in the paper) in joint video mode."""

    def __init__(self, model_id: str = "depth-anything/da3-large", device: str = "cuda", process_res: int = 504,
                 window: int = 32, overlap: int = 4):
        try:
            from depth_anything_3.api import DepthAnything3
        except ImportError as exc:  # pragma: no cover - import guard
            raise ImportError("Depth Anything 3 is required: pip install the depth-anything-3 package "
                              "(see README, 'Installation').") from exc
        self.model_id = model_id
        self.process_res = int(process_res)
        self.window = int(window)
        self.overlap = int(overlap)
        self.device = "cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu"
        t0 = time.time()
        self.model = DepthAnything3.from_pretrained(model_id).to(self.device)
        if hasattr(self.model, "eval"):
            self.model.eval()
        print(f"[depth] {model_id} loaded in {time.time() - t0:.1f}s", flush=True)

    @staticmethod
    def _resize_to(d, w, h):
        if d.shape == (h, w):
            return d
        t = torch.from_numpy(np.ascontiguousarray(d, dtype=np.float32))[None, None]
        return torch.nn.functional.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()

    @staticmethod
    def _to_inverse_depth(d):
        """DA3 predicts distance; invert it (non-finite or ~0 distances become 0 = farthest)."""
        inv = np.zeros_like(d)
        valid = np.isfinite(d) & (d > 1e-6)
        inv[valid] = 1.0 / d[valid]
        return inv

    @torch.no_grad()
    def _raw_batch(self, pils):
        pred = self.model.inference(list(pils), process_res=self.process_res)
        depth = pred.depth
        if isinstance(depth, torch.Tensor):
            depth = depth.detach().to(torch.float32).cpu().numpy()
        depth = np.asarray(depth, dtype=np.float32)
        return [self._resize_to(depth[i], *pil.size) for i, pil in enumerate(pils)]

    @property
    def module(self):
        """The underlying torch module (for placement-only offloading)."""
        return self.model

    @torch.no_grad()
    def __call__(self, frames) -> list:
        """Inverse depth for ``(F, H, W, 3)`` uint8 frames -> list of ``(H, W)`` float32 maps."""
        pils = frames_to_pil(frames)
        n = len(pils)
        if n == 0:
            return []
        win = self.window if self.window > 0 else n
        win = max(2, min(win, n))
        ov = max(0, min(self.overlap, win - 1))
        if n <= win:
            return [self._to_inverse_depth(r) for r in self._raw_batch(pils)]
        step = max(1, win - ov)
        committed = [None] * n
        start, first = 0, True
        while start < n:
            end = min(start + win, n)
            raws = self._raw_batch(pils[start:end])
            if first:
                a, b = 1.0, 0.0
                first = False
            else:
                a, b = _fit_affine([raws[k] for k in range(ov)], [committed[start + k] for k in range(ov)])
            for i, r in enumerate(raws):
                if committed[start + i] is None:  # the earlier window keeps the overlap frames
                    committed[start + i] = a * r + b
            if end >= n:
                break
            start += step
        return [self._to_inverse_depth(c) for c in committed]
