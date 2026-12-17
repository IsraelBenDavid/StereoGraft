# Equivalence with the reference implementation

This package is a clean rewrite of the authors' research code, the implementation that produced the paper's
results (not part of this repository). Before release (2026-11-27), the two were compared end to end on both
backbones and both tasks. The requirement was bit-identity: `torch.equal` on every tensor and `==` on every
hole / padding count, with no tolerance anywhere.

## Setting

Both sides of a case ran in separate processes in the same batch job, on the same machine, GPU model and CPU
thread count, with the same weights (from the Hugging Face Hub, read offline from a local cache).

| | Wan 2.1 T2V-1.3B | LTX-2.3 22B dev (one stage) |
|---|---|---|
| text-to-stereo | 832x480x33, 50 UniPC steps, CFG 5, schedule 5,10,15,20 | 768x512x25 @ 24 fps, 50 Euler steps, LTX-2.3 guidance preset, schedule 10,15,...,35 |
| t2s cases (d_max px, P) | (32, 1), (48, 1), (32, 0) | (32, 1), (64, 1), (32, 0) |
| video-to-stereo | 512x512x33 input, 100 Euler steps, 2 fixed-point iterations, empty prompt, schedule 30,...,80 | 512x512x25 silent input @ 30 fps, 100 Euler steps, unguided, 3 fixed-point iterations, the clip's caption as prompt, schedule 30,...,80 |
| v2s cases (d_max px, P) | (24, 1), (40, 1), (24, 0) | (32, 1), (64, 1), (32, 0) |
| hardware | 1 x NVIDIA L40S, 8 CPU threads | 2 x NVIDIA L40S (transformer blocks split 20 / 28), 8 CPU threads |
| software | torch 2.9.1 (CUDA 12.8), diffusers 0.38.0, transformers 5.3.0, Depth Anything 3 0.1.1 | torch 2.9.1, ltx-core / ltx-pipelines 1.1.0 (LTX-2 commit 59ca828), transformers 5.3.0, Depth Anything 3 0.1.1 |

Items compared per case: the left view's states and clean predictions at every warp step (text-to-stereo) or
the inverted states and the encoded clip (video-to-stereo), the per-cell disparity at every warp, the final right
latent, the decoded right frames, the decoded left frames (text-to-stereo), and the hole / padding cell counts of
every refresh.

## Results

Each case was run twice, on two different machines with the same GPU model (run A and run B).

| case | items | run A | run B |
|---|---|---|---|
| Wan 2.1 text-to-stereo | 26 | 26 / 26 identical | 26 / 26 identical |
| Wan 2.1 video-to-stereo | 18 | 18 / 18 identical | 18 / 18 identical |
| LTX-2.3 text-to-stereo | 34 | 34 / 34 identical | 34 / 34 identical |
| LTX-2.3 video-to-stereo | 18 | 18 / 18 identical | 18 / 18 identical |

Additional checks:

* **Core functions (CPU)**: 24 random cases (cell sizes 8 and 32, 1-4 latent frames, d_max 8-100 px). Per-cell
  disparity, hole masks, the branch (shift + background guess, float32 and bfloat16 states) and the refresh
  (holes + padding P = 0-2, float32) are bit-identical to the reference.
* **Two-GPU placement** (`--two_gpu` together with `--offload_decode`, Wan 2.1 text-to-stereo, the setting above,
  2 x L40S, 8 CPU threads): left frames, left states and clean predictions, disparities, right latents and right
  frames for d_max 32 and 48 px are identical to the single-GPU release run (21 / 21 items).
* **Across machines**: the release's right latents from run A and run B are identical for all twelve
  (backbone, task, d_max, P) combinations.
* **Clean install**: a fresh install of exactly the versions pinned in the public `requirements-wan.txt` /
  `requirements-ltx.txt` (Python 3.11, including `addict` 2.4.0), on a machine neither run used, with the same GPU
  model and thread count, reproduced the release's text-to-stereo results above bit for bit on both backbones
  (Wan 2.1: 26 / 26 items; LTX-2.3: the left view, the right views at 32 and 64 px, and their hole / padding
  counts).

Hole / padding cells per refresh (identical on both sides):

| case | (holes, padding cells) at r1, r2, ... |
|---|---|
| Wan t2s, 32 px, P = 1 | (1640, 337), (1653, 707), (1619, 647) |
| Wan t2s, 48 px, P = 1 | (2656, 626), (2460, 964), (2716, 892) |
| Wan v2s, 24 px, P = 1 | (1565, 1070) at each of the 5 refreshes |
| Wan v2s, 40 px, P = 1 | (2203, 1317) at each of the 5 refreshes |
| LTX t2s, 32 px, P = 1 | (0, 0), (110, 62), (74, 33), (74, 37), (41, 15) |
| LTX t2s, 64 px, P = 1 | (48, 15), (122, 51), (103, 41), (102, 32), (103, 38) |
| LTX v2s, 32 px, P = 1 | (45, 41) at each of the 5 refreshes |
| LTX v2s, 64 px, P = 1 | (87, 51) at each of the 5 refreshes |

## Scope

Bit-identity holds for the same GPU model and CPU thread count. Across GPU models the arithmetic is the same but
kernels differ, so outputs differ slightly. The higher-resolution presets (`configs/*_720p.yaml`,
`configs/*_1080p.yaml`) were not part of this comparison; they run the same code paths at a larger size. The
comparison needs the reference implementation, so its scripts are not part of this repository; the CPU unit
tests in `tests/test_core.py` run on their own (`pytest` from the repository root).
