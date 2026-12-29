<h1 align="center">StereoGraft</h1>

<p align="center"><b>Training-Free Text-To-Stereo Video Generation Via Stereo Branching</b></p>

<p align="center">
Israel Ben David<sup>1</sup> &nbsp;·&nbsp; Noam Issachar<sup>1</sup> &nbsp;·&nbsp; Matan Levy<sup>2</sup> &nbsp;·&nbsp; Dani Lischinski<sup>1</sup><br>
<sup>1</sup>Hebrew University of Jerusalem &nbsp;&nbsp; <sup>2</sup>Cornell University
</p>

<p align="center">
<a href="https://arxiv.org/pdf/2612.29130"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/buttons/paper-dark.svg"><img src="assets/buttons/paper-light.svg" height="38" alt="Paper"></picture></a>
<a href="https://arxiv.org/abs/2612.29130"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/buttons/arxiv-dark.svg"><img src="assets/buttons/arxiv-light.svg" height="38" alt="arXiv"></picture></a>
<a href="https://huggingface.co/papers/2612.29130"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/buttons/huggingface-dark.svg"><img src="assets/buttons/huggingface-light.svg" height="38" alt="Hugging Face"></picture></a>
<a href="https://www.ibendavid.com/stereograft/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/buttons/web-dark.svg"><img src="assets/buttons/web-light.svg" height="38" alt="Project page"></picture></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/teaser.jpg">
    <img src="assets/teaser.gif" width="720" alt="StereoGraft text-to-stereo on LTX-2.3: a bronze knight statue against drifting clouds, shown as a red-cyan anaglyph">
  </picture>
  <br>
  <em>Text-to-stereo with LTX-2.3 (generated at 1280x704; downscaled excerpt), shown as a red-cyan anaglyph: view
  with red-cyan glasses.
  Full-quality and side-by-side videos are on the <a href="https://www.ibendavid.com/stereograft/">project page</a>.</em>
</p>

StereoGraft generates stereo videos from text, and converts existing videos to stereo, with a frozen
text-to-video diffusion model. It is training-free: no weights are changed and no layers are added.

* **Text-to-stereo.** The left view is sampled exactly like an ordinary video. Early in sampling, depth is
  estimated from the left view's clean prediction and the left latent is shifted by whole latent cells to form the
  right view (the *branch*); the disocclusion holes get a background guess. At a few later steps the right view is
  *refreshed*: shared surfaces are copied from the left again, while the holes keep what the right view has
  generated so far (the right view is the *donor* of its own disocclusions). The sequence of refreshes is the
  *donor chain*.
* **Video-to-stereo.** The input video is the left view. Its sampling trajectory is recovered by fixed-point Euler
  inversion up to the branch step, depth is estimated once on the input, and the right view is branched and
  refreshed from the inverted states.

Two backbones are supported: **Wan 2.1 T2V-1.3B** and **LTX-2.3 (22B)**. Depth comes from **Depth Anything 3**.

## Overview

<p align="center"><img src="assets/overview.png" width="100%" alt="Method overview: the left latent is denoised as usual; a depth-guided latent warp branches the right latent at r0 and refreshes it at r1 to rm, with the right view's own re-noised clean predictions filling its holes (the donor chain)"></p>

**Overview of StereoGraft** (text-to-stereo). *Top:* follow the sampling process from left to right. The left
latent `L` (red) is denoised from noise (`t = 1`) to video (`t = 0`). At `r0`, a depth-guided warp branches the
right latent `R` (cyan), copying shared content from `L` and leaving holes `H` (yellow outlines). These holes are initialized from
the nearest covered cell to their right (green), or from the corresponding left-view cell at the right edge
(purple), mixed with fresh noise. Both views then denoise concurrently. At each refresh `r1, ..., rm`, shared
content is updated from `L`, while the right view's clean prediction `R_hat` is re-noised and reused in the holes,
forming the *donor chain*. *Bottom:* the depth-guided warp, applied at the branch and at each refresh, estimates
the clean latent `L_hat` from the noisy `L`, decodes it (`D(L_hat)`), estimates inverse depth `z`, computes cell
shifts `w(p)` and applies the shift `S` to produce the warped latent `S[L]` with holes `H`. Grids illustrate
individual video latents. In video-to-stereo, the left trajectory is recovered by inverting the input video, and
depth is estimated once, on the input.

### How it works

Notation: `L` and `R` are the noisy left and right latents after a sampling step that reached noise level `t`;
`L_hat` and `R_hat` are the clean predictions `x0_hat = x_t - t * v` made during that step. Sampling steps are
counted from 0 to `N - 1`, and step `j` takes the state from `t_{N-j}` to `t_{N-j-1}`, so a warp "after step `r`"
sits at `t_{N-r-1}` (for example, the branch "after step 5" of a 50-step schedule comes after the sixth sampling
step).

1. **Depth to disparity.** Depth Anything 3 (video mode) on the decoded `L_hat` gives inverse depth `z`. With a
   clip-wide range, `delta = d_max * (z - z_min) / (z_max - z_min)`: the farthest surface gets zero disparity, the
   nearest gets `d_max` pixels.
2. **Shift.** Each latent frame is matched to the decoded frame at the same relative time; `delta` is sampled
   bilinearly at every latent cell centre and divided by the cell width `s`. Each cell moves `w = round(delta / s)`
   columns to the left with its full latent vector. Cells leaving the frame are dropped, and collisions keep the
   largest shift (the nearest surface). Cells nothing lands on are the holes `H`.
3. **Branch** (after step `r0`): `R = S[L]` outside `H`; in `H`, `R = (1 - t) b + t eps`, where `b` is the shifted
   `L_hat` of the nearest covered cell to the right in the same row (the background a hole reveals), or the hole's
   own `L_hat` when there is none.
4. **Refresh** (after steps `r1 .. rm`): depth is re-estimated, and `R = S[L]` outside `H+`, while inside `H+` (the
   holes grown by `P` cells to the right, the *boundary padding*) `R = (1 - t) R_hat + t eps` with fresh noise. On
   refresh steps this replaces the right view's own solver update, and the next step is first-order. After `rm`
   the right view finishes sampling alone.
5. **Video-to-stereo.** `x_0 = E(V)`; the reverse Euler step `x_k = x_{k-1} + (t_k - t_{k-1}) v(x_k, t_k)` is
   solved by `J` fixed-point iterations, starting from `(1 - t_1) x_0 + t_1 xi` for the first step and from the
   previous state otherwise. The inverted states replace `L` in steps 3-4, `E(V)` replaces `L_hat` in the
   background guess, and the disparity (from the input) is the same at every warp.

## Requirements

* Linux with one or more NVIDIA GPUs and a driver that supports CUDA 12.8 (the pinned PyTorch builds). Python 3.11 is the
  tested version (the package metadata allows 3.11 and 3.12).
* One Python environment per backbone (the two need different library stacks), about 9 GB each.
* Disk for the weights: about 31 GB for Wan 2.1 + Depth Anything 3, about 72 GB for LTX-2.3 + Gemma 3 + Depth
  Anything 3.

Measured on a clean install from the requirement files, with the paper configs, on NVIDIA L40S (48 GB) GPUs.
Times are end to end, including model loading from a warm disk cache.

| | Wan 2.1, text-to-stereo | LTX-2.3, text-to-stereo |
|---|---|---|
| run | `wan21_t2s_paper.yaml`: 832x480, 81 frames, one right view (32 px) | `ltx23_t2s_paper.yaml` with `--max_disparity 32,64`: 768x512, 49 frames, two right views |
| GPUs | 1 x L40S | 2 x L40S (`--devices auto`, transformer blocks split 20 / 28) |
| peak GPU memory | 17.7 GiB | 27.0 GiB + 22.6 GiB |
| peak host RAM | 41 GiB | 39 GiB |
| wall time | 7.6 min | 6.3 min |

* **Wan 2.1** at the paper size stays under 18 GiB, so a 24 GB GPU should be enough; only 48 GB GPUs were used in
  our runs. At 1080p (161 frames) use an H200-class GPU, or two 48 GB GPUs with `--two_gpu` (conditional and
  unconditional transformer passes on separate GPUs, and the VAE decoder split across both; use two GPUs of the
  same model). `--offload_decode` parks the transformer and the depth model on the CPU during VAE decodes. For the
  two-GPU 1080p setting, also `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before starting: without
  it the caching allocator's fragmentation can push the 161-frame VAE decode out of memory.
* **LTX-2.3** has a 22B transformer (over 40 GB in bfloat16; the checkpoint file is 46 GB). With `--devices auto`
  its blocks are spread over all visible GPUs in proportion to their free memory; two 48 GB GPUs are the tested
  setup. A single 80 GB GPU should hold it (the two-GPU peaks above add up to about 50 GiB), but this has **not been
  tested**. The transformer is rebuilt from the checkpoint for each pass (the left view, then one per disparity),
  so a fast local disk helps; the first run on a machine is slower (12 min in our test, for a shorter 25-frame clip)
  while the weights are read from disk for the first time.
* All of this is placement only and does not change the arithmetic. Results are reproducible bit for bit on the
  same GPU model and CPU thread count, but not across GPU models.
* `examples/slurm.sh` is a generic batch-job template (one GPU, 64 GB of host memory); for LTX-2.3, request two
  48 GB GPUs.

## Installation

From the repository root:

```bash
# Wan 2.1
python3.11 -m venv .venv-wan && source .venv-wan/bin/activate
pip install -r requirements-wan.txt
pip install --no-deps -e .

# LTX-2.3 (in a separate shell / environment)
python3.11 -m venv .venv-ltx && source .venv-ltx/bin/activate
pip install -r requirements-ltx.txt
pip install --no-deps -e .
```

With [uv](https://docs.astral.sh/uv/) the same steps are:

```bash
uv venv --python 3.11 .venv-wan
uv pip install --python .venv-wan/bin/python -r requirements-wan.txt
uv pip install --python .venv-wan/bin/python --no-deps -e .
# and likewise .venv-ltx with requirements-ltx.txt
```

The pinned versions are those of the environments in which this code was checked against the authors' reference
implementation (see [Tests](#tests)). Notes:

* `requirements-ltx.txt` installs Lightricks' `ltx-core` and `ltx-pipelines` 1.1.0 (LTX-2 commit 59ca828) from the
  LTX-2 repository. They use `transformers` 5.3, for which the backend applies a small Gemma-3 compatibility patch
  at import.
* Both files pin `addict==2.4.0` next to `depth-anything-3==0.1.1`: Depth Anything 3 imports `addict` without
  declaring it, and newer `open3d` releases no longer pull it in. If you install Depth Anything 3 some other way,
  add `addict` yourself.
* The package itself is installed with `--no-deps` because the two backbones need mutually incompatible stacks;
  the requirement files carry the dependencies.

## Models

Weights are fetched from the Hugging Face Hub on first use (or set `HF_HUB_OFFLINE=1` to use a pre-filled cache).

| component | Hub repository | used by | size | licence |
|---|---|---|---|---|
| Wan 2.1 T2V-1.3B (diffusers format) | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | `--backend wan21` | about 29 GB | Apache-2.0 |
| LTX-2.3 22B dev checkpoint | `Lightricks/LTX-2.3`, file `ltx-2.3-22b-dev.safetensors` | `--backend ltx23` | 46 GB | LTX-2 Community License Agreement |
| Gemma 3 12B (LTX-2.3 text encoder) | `google/gemma-3-12b-it` (**gated**) | `--backend ltx23` | about 24 GB | Gemma Terms of Use |
| Depth Anything 3 Large | `depth-anything/da3-large` | both | 1.6 GB | CC BY-NC 4.0 (**non-commercial**) |

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B-Diffusers
hf download depth-anything/da3-large
hf download Lightricks/LTX-2.3 ltx-2.3-22b-dev.safetensors
hf download google/gemma-3-12b-it
```

Gemma 3 is gated: accept its terms on its Hub page, then run `hf auth login` with that account (the same applies
to any model whose Hub page asks you to accept a licence). For LTX-2.3 you can also pass local paths with
`--checkpoint` and `--gemma_root`. `depth-anything/da3-large` is the depth model the paper used; the Hub serves it
as `depth-anything/DA3-LARGE`.

## Usage

Text-to-stereo:

```bash
stereograft-t2s --config configs/wan21_t2s_paper.yaml --out outputs/fox \
    --prompt "A red fox sitting in the foreground of a snowy forest clearing, pine trees behind it."

# several disparities from the same left view, and a prompt file (one prompt per line)
stereograft-t2s --config configs/ltx23_t2s_paper.yaml --max_disparity 32,64 --prompt_file prompts.txt --out outputs/ltx

# also write side-by-side and red-cyan anaglyph videos
stereograft-t2s --config configs/wan21_t2s_paper.yaml --out outputs/fox_3d --save_sbs --save_anaglyph \
    --prompt "A red fox sitting in the foreground of a snowy forest clearing, pine trees behind it."
```

Video-to-stereo (the input is resized to `--width` x `--height` and cut or padded to `--num_frames`):

```bash
stereograft-v2s --config configs/wan21_v2s_paper.yaml --input clip.mp4 --out outputs/clip_wan
stereograft-v2s --config configs/ltx23_v2s_paper.yaml --input clip.mp4 \
    --prompt "A short caption of the clip." --out outputs/clip_ltx
```

On LTX-2.3, pass a caption of the clip as `--prompt`; on Wan 2.1 the paper uses an empty prompt (the Wan configs
set `prompt: ""`). `--start_frame` and `--frame_stride` select which input frames are used.

Every flag can be set in the YAML file (same names, without the dashes) and overridden on the command line;
unknown keys in the file are rejected. `stereograft-t2s --help` and `stereograft-v2s --help` list all flags. The
ones that map to the method:

| flag | meaning | default |
|---|---|---|
| `--max_disparity` | `d_max` in output pixels; a comma list gives one right view per value, all from the same left view | 32 |
| `--schedule` | warp steps `r0,r1,...,rm` (branch at `r0`, refreshes after), or `start:stop:step` with `stop` included | per backbone and task (see [Settings](#settings)) |
| `--padding` | `P`, cells added to the right of every hole at refreshes | 1 |
| `--steps` | number of sampling steps `N` | per backbone and task |
| `--invert_iters` | `J`, fixed-point iterations per inversion step (video-to-stereo) | 2 on Wan 2.1, 3 on LTX-2.3 |
| `--depth_model`, `--depth_process_res` | Depth Anything 3 checkpoint and its processing resolution | `depth-anything/da3-large`, 504 |
| `--seed`, `--negative_prompt` | seed; negative prompt (unset: the backbone's default) | 0; unset |

### Outputs

```
<out>/left.mp4                   the left view (for video-to-stereo: the conformed input)
<out>/d<D>/right.mp4             the right view for d_max = D pixels
<out>/d<D>/sbs.mp4, anaglyph.mp4 with --save_sbs / --save_anaglyph
<out>/info.json                  settings, holes and shifts per warp, timings
```

With `--prompt_file`, each prompt gets its own folder `<out>/<NNN>_<first words>/`; blank lines and lines starting
with `#` are skipped. `stereograft-t2s` skips any output folder that already contains an `info.json`, so an
interrupted prompt file can be resumed by running the same command again.

## Python API

```python
from stereograft.backends import load_backend
from stereograft.core.depth import DepthEstimator

backend = load_backend("wan21")
depth = DepthEstimator("depth-anything/da3-large")
result = backend.text_to_stereo("A bonsai tree on a low wooden table ...", depth, max_disparity=[32.0])
left, right = result.left, result.rights[32.0]          # (F, H, W, 3) uint8 arrays
```

`load_backend("ltx23")` gives the LTX-2.3 backend with the same methods. `backend.video_to_stereo(frames, depth, ...)`
takes an `(F, H, W, 3)` uint8 clip, for example from `stereograft.core.video_io.read_video`, which also provides
`write_video`, `side_by_side` and `anaglyph`.

## Settings

The paper's settings (`configs/*_paper.yaml`):

| | Wan 2.1, text | Wan 2.1, video | LTX-2.3, text | LTX-2.3, video |
|---|---|---|---|---|
| size | 832x480x81, 16 fps | 512x512x81 | 768x512x49, 24 fps | 512x512x81 |
| sampler, steps | UniPC (flow shift 3), 50 | Euler, 100 | Euler, 50 (one stage) | Euler, 100 |
| guidance | CFG 5, Wan default negative prompt | right view CFG 5 (Wan default negative prompt), empty prompt | LTX-2.3 preset (CFG 3, STG 1, modality 3, rescale 0.7) | none; caption as prompt; audio off |
| warp schedule | 5 -> 10 -> 15 -> 20 | 30 -> 40 -> ... -> 80 | 10 -> 15 -> ... -> 35 | 30 -> 40 -> ... -> 80 |
| depth | DA3 at every warp | DA3 once, on the input | DA3 at every warp | DA3 once, on the input |
| inversion | - | 70 steps x 2 iterations, unguided | - | 70 steps x 3 iterations, unguided |
| latent cell | 8 px | 8 px | 32 px | 32 px |
| padding P | 1 | 1 | 1 | 1 |

The `*_paper.yaml` configs set `d_max` to 32 px; choose the disparity per run with `--max_disparity`.

Presets for higher resolutions: `configs/*_720p.yaml` (`d_max` 32 px) and `configs/*_1080p.yaml` (`d_max` 48 px),
10 s long for text-to-stereo (161 frames at 16 fps on Wan 2.1, 241 frames at 24 fps on LTX-2.3). Size limits:
Wan 2.1 needs width and height divisible by 16 and `4k + 1` frames; LTX-2.3 needs width and height divisible by 32
(at most 2048 px per side) and `8k + 1` frames. The first lines of each preset note the GPUs it was written for.

## Notes and limitations

* **Disparity is quantized to whole latent cells**: 8 px on Wan 2.1, 32 px on LTX-2.3. A `d_max` at or below half
  a cell gives no parallax at all. On LTX-2.3, 32 px moves the nearest surfaces by one cell and 64 px by up to two,
  while 48 px (the 1080p preset) in practice still rounds to at most one cell (only a cell sampled exactly at the
  clip's nearest depth reaches 1.5 cells, which rounds half-to-even to two). With the shipped LTX-2.3 configs (32 or
  48 px) every cell of the right view in practice moves by either 0 or 32 px: a single parallax level.
* `d_max` is the disparity of the nearest surface in output pixels; the farthest surface has zero disparity (the
  screen plane is at infinity). The depth range is taken over the whole clip.
* LTX-2.3 generates audio together with video. The left view's audio conditions the right view until the last
  refresh, but no audio is written. Video-to-stereo on LTX-2.3 runs with the audio modality off.
* Text-to-stereo on Wan 2.1 samples the two views one after the other on one GPU (the left first, keeping its
  states at the warp steps); the right view needs only those states, so the views could also run concurrently.
* On Wan 2.1, clips longer than 81 frames (the 161-frame 720p and 1080p presets) start with a short transient of
  about 0.5 s (a higher-contrast first frame, then a few washed-out frames), identical in both views. 81-frame clips
  do not show it.
* Video-to-stereo resizes the clip to the given size without keeping its aspect ratio (crop it first if needed),
  pads a short clip by repeating its last frame, and drops the input's audio. The output keeps the input frame rate
  (divided by `--frame_stride`), rounded to a whole number by the video writer.
* The 720p and 1080p presets run the same code paths at a larger size but were not part of the equivalence tests
  in `tests/RESULTS.md`.

## Troubleshooting

* **Harmless messages.** Depth Anything 3 prints ``Dependency `gsplat` is required for rendering 3DGS`` (3D Gaussian
  rendering is not used here) and an omegaconf `register_new_resolver() is deprecated` warning; `huggingface_hub`
  may warn that `local_dir_use_symlinks` is deprecated; on LTX-2.3, transformers notes that `Gemma3ImageProcessor`
  is now loaded as a fast processor; with `HF_HUB_OFFLINE=1`, "Couldn't connect to the Hub ... Will try to load
  from local cache" is expected.
* `[stereograft:ltx23] xformers has no masked kernel on this GPU; using PyTorch SDPA for it` (or the same message
  with `unmasked`) is expected on GPUs where xformers lacks that kernel; those attention calls then use PyTorch SDPA.
* `ModuleNotFoundError: No module named 'addict'` when Depth Anything 3 loads: install `addict==2.4.0` (see
  [Installation](#installation)).
* **HTTP 401 / 403 or a gated-repository error for Gemma 3**: accept the terms on the `google/gemma-3-12b-it` Hub
  page, then `hf auth login` with that account, or pass a local copy with `--gemma_root`.
* **Offline runs** (`HF_HUB_OFFLINE=1`) look weights up in the local cache under the repository name the code asks
  for. Download the depth model as `depth-anything/da3-large` (as above), or pass
  `--depth_model depth-anything/DA3-LARGE` if you downloaded it under that name.
* **Out of GPU memory.**
  Wan 2.1: add `--offload_decode`, use two GPUs with `--two_gpu`, and set
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for long, high-resolution decodes.
  LTX-2.3: make more GPUs visible (`--devices auto` uses all of them, or list them, e.g. `--devices cuda:0,cuda:1`),
  or rebalance the transformer blocks with `--layer_split` (48 blocks in total; the first GPU also runs the text
  encoder, the VAE and the depth model, so e.g. `--layer_split 16,32` moves blocks off it).
  On both, a smaller `--width`, `--height` or `--num_frames` reduces memory.
* **"exists, skipping"**: `stereograft-t2s` found an `info.json` in the output folder; remove the folder or choose
  another `--out` to run again.

## Tests

```bash
pip install pytest
pytest                     # from the repository root
```

This runs the CPU unit tests in `tests/test_core.py` (disparity, cell shift, background fill and refresh); they
need only `torch`, `numpy` and `pytest`. `tests/RESULTS.md` records how this code was checked against the authors'
internal reference implementation, the code that produced the paper's results: bit-identical outputs on both
backbones and both tasks, and a clean install from the public requirement files that reproduced the release's
text-to-stereo runs bit for bit.

## Repository layout

```
stereograft/core/       backbone-independent parts: geometry, donor chain, depth, schedules, video I/O
stereograft/backends/   Wan 2.1 and LTX-2.3 sampling loops (and Wan's two-GPU placement)
stereograft/cli/        the stereograft-t2s and stereograft-v2s commands
configs/                paper settings and 720p / 1080p presets
examples/slurm.sh       generic batch-job template
tests/                  CPU unit tests and the equivalence record
assets/                 figures for this README
```

## Citation

If you use this code or find the work useful, please cite the
[paper](https://arxiv.org/abs/2612.29130):

```bibtex
@article{david2026stereograft,
  title={StereoGraft: Training-Free Text-To-Stereo Video Generation Via Stereo Branching},
  author={Ben David, Israel and Issachar, Noam and Levy, Matan and Lischinski, Dani},
  journal={arXiv preprint arXiv:2612.29130},
  year={2026}
}
```

## License

The code in this repository is released under the [MIT License](LICENSE).

The models and libraries it runs are not part of this repository and keep their own licences, which apply when you
use them, including through this code:

* Wan 2.1 T2V-1.3B weights: Apache-2.0.
* LTX-2.3 weights, and the `ltx-core` / `ltx-pipelines` code at the pinned LTX-2 commit 59ca828 that
  `requirements-ltx.txt` installs: LTX-2 Community License Agreement, including its use restrictions (Attachment A),
  which also apply to its outputs, and its requirement that entities with annual revenue of USD 10M or more obtain a
  paid commercial licence. Later LTX-2 commits moved the code to Apache-2.0, but the pinned commit is under the
  Community License.
* Gemma 3 12B: Gemma Terms of Use (gated on the Hub).
* Depth Anything 3 Large weights (`depth-anything/da3-large`, the default `--depth_model`): CC BY-NC 4.0, which
  does not allow commercial use. The `depth-anything-3` code is Apache-2.0. `--depth_model` accepts other Depth
  Anything 3 checkpoints, which have their own licences; only `da3-large` was used and tested.
* diffusers: Apache-2.0.

`stereograft/backends/wan21.py` contains Wan 2.1's default negative prompt verbatim (from the Wan 2.1 repository,
Apache-2.0). The teaser in `assets/` (`teaser.gif`, `teaser.jpg`) was generated with LTX-2.3; its use remains subject
to the use restrictions of the LTX-2 Community License.

## Acknowledgements

* [Wan 2.1](https://github.com/Wan-Video/Wan2.1), used through
  [diffusers](https://github.com/huggingface/diffusers).
* [LTX-2](https://github.com/Lightricks/LTX-2) by Lightricks, with [Gemma 3](https://huggingface.co/google/gemma-3-12b-it)
  as its text encoder.
* [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3).
* The fixed-point inversion follows Pan et al., "Effective Real Image Editing with Accelerated Iterative Diffusion
  Inversion" (2023).
