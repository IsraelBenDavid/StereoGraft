"""CPU unit tests of the core geometry (run ``pytest`` from the repository root)."""

import numpy as np
import torch

from stereograft.core.donor import refresh
from stereograft.core.geometry import disparity_cells, hole_mask, pad_right, shift_cells, shift_video


def _depths(n=9, h=48, w=80, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.random((h, w)).astype(np.float32)
    return [base + 0.1 * k for k in range(n)]


def test_disparity_range():
    d = disparity_cells(_depths(), (3, 6, 10), 80, 32.0)
    assert d.shape == (3, 6, 10)
    assert float(d.min()) >= 0.0 and float(d.max()) <= 32.0 / 8 + 1e-5


def test_constant_depth_gives_zero_disparity():
    d = disparity_cells([np.ones((16, 16), np.float32)] * 5, (2, 2, 2), 16, 40.0)
    assert float(d.abs().max()) == 0.0


def test_shift_moves_cells_left_and_near_wins():
    lat = torch.arange(6, dtype=torch.float32).reshape(1, 1, 1, 6)                  # (C=1, F=1, H=1, W=6)
    disp = torch.tensor([[[0.0, 0.0, 2.0, 2.0, 0.0, 0.0]]])                         # cells 2, 3 move 2 left
    out = shift_video(lat, disp)
    # destinations: 0<-{0, 2 (shift 2)} -> 2 wins (near); 1<-{1, 3} -> 3 wins; 4, 5 stay; 2, 3 are holes
    assert out[0, 0, 0, 0] == 2 and out[0, 0, 0, 1] == 3 and out[0, 0, 0, 4] == 4
    assert hole_mask(disp)[0, 0].tolist() == [False, False, True, True, False, False]
    assert pad_right(hole_mask(disp), 1)[0, 0].tolist() == [False, False, False, False, True, False]


def test_background_fill_reads_right_neighbour():
    c = 2
    lat = torch.zeros(c, 1, 1, 6)
    x0 = torch.arange(c * 6, dtype=torch.float32).reshape(c, 1, 1, 6)
    disp = torch.tensor([[[0.0, 0.0, 2.0, 2.0, 0.0, 0.0]]])
    out = shift_video(lat, disp, background=x0, sigma=0.0, seed=0)                  # sigma 0: the guess itself
    assert torch.equal(out[:, 0, 0, 2], x0[:, 0, 0, 4]) and torch.equal(out[:, 0, 0, 3], x0[:, 0, 0, 4])


def test_refresh_writes_exactly_holes_and_padding():
    torch.manual_seed(0)
    c, f, h, w = 4, 2, 3, 12
    left = torch.randn(1, c, f, h, w)
    donor = torch.randn(1, c, f, h, w)
    disp = torch.zeros(f, h, w)
    disp[:, :, 4:7] = 2.0
    fresh = shift_video(left[0], disp)[None]
    out, info = refresh(left, donor, disp, 0.5, 0, 0, 1, torch.float32)
    hole = hole_mask(disp)
    pad = pad_right(hole, 1)
    changed = (out != fresh).any(dim=1)[0]
    assert torch.equal(changed, hole | pad)
    assert info["n_hole"] == int(hole.sum()) and info["n_pad"] == int(pad.sum())
    assert shift_cells(disp).max() == 2
