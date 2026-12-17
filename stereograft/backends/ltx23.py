"""StereoGraft on LTX-2.3 (``ltx-2.3-22b-dev``, one stage, no upsampler), built on Lightricks' ``ltx-core`` /
``ltx-pipelines`` 1.1.0 packages (LTX-2 commit 59ca828).

The model denoises video and audio jointly. Latents are kept patchified ``(1, T, C)`` inside the sampling
loop and unpatchified to ``(1, C, F, H, W)`` for warping; one latent cell is 32 x 32 output pixels and 8
frames. Sampling is Euler on the LTX-2 sigma schedule (which stretches its last non-zero sigma to 0.1).

Text-to-stereo (paper defaults): 50 steps, the LTX-2.3 guidance preset (CFG 3, STG 1 at block 28, modality
guidance 3, rescale 0.7) with the LTX-2 default negative prompt, warp schedule 10 -> 15 -> ... -> 35. The
left pass keeps its video state at the warp steps, its clean prediction there, and its audio state at every
step up to the last warp. The right view is driven with the left's audio until the last warp and then
denoises its own audio from there. Depth is estimated on the decoded clean prediction at every warp.

Video-to-stereo (paper defaults): 100 Euler steps, no guidance anywhere (a single conditional pass with the
clip's caption as prompt), the audio modality off. The clip is encoded, inverted with 3 fixed-point
iterations per step up to the first warp step (the running latent is kept in float32, the network is
queried in bfloat16), and the inverted states are the left trajectory; the encoded clip is the left's clean
latent at every warp. Depth is estimated once, on the input clip.
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import torch

from . import _ltx_runtime as rt
from ..core.donor import branch as donor_branch, refresh as donor_refresh
from ..core.geometry import disparity_cells, hole_mask, shift_cells
from ..core.schedule import validate_schedule
from .wan21 import StereoOutput

rt.apply_gemma_compat()                       # before any ltx_core text-encoder import

import einops  # noqa: E402
from ltx_core.components.guiders import MultiModalGuiderParams, create_multimodal_guider_factory  # noqa: E402
from ltx_core.components.noisers import GaussianNoiser  # noqa: E402
from ltx_core.components.schedulers import LTX2Scheduler  # noqa: E402
from ltx_core.model.video_vae import SpatialTilingConfig, TemporalTilingConfig, TilingConfig  # noqa: E402
from ltx_pipelines.utils.blocks import DiffusionStage, ImageConditioner, PromptEncoder, VideoDecoder  # noqa: E402
from ltx_pipelines.utils.constants import DEFAULT_NEGATIVE_PROMPT, detect_params  # noqa: E402
from ltx_pipelines.utils.denoisers import FactoryGuidedDenoiser  # noqa: E402
from ltx_pipelines.utils.helpers import post_process_latent  # noqa: E402
from ltx_pipelines.utils.media_io import video_preprocess  # noqa: E402
from ltx_pipelines.utils.samplers import _step_state  # noqa: E402
from ltx_pipelines.utils.types import ModalitySpec  # noqa: E402

rt.apply_attention_fallback()

__all__ = ["LTX23Backend", "LTX_DEFAULT_NEGATIVE_PROMPT", "resolve_ltx_weights"]

LTX_DEFAULT_NEGATIVE_PROMPT = DEFAULT_NEGATIVE_PROMPT
INVERT_SEED_OFFSET = 424242
_TEMPORAL = TilingConfig.default().temporal_config
DEFAULT_TEMPORAL = ((_TEMPORAL.tile_size_in_frames, _TEMPORAL.tile_overlap_in_frames) if _TEMPORAL else (64, 16))


def _log(msg):
    print(f"[stereograft:ltx23] {msg}", flush=True)


def _unpatch(tokens, f, h, w):
    """``(1, f*h*w, C)`` -> ``(1, C, f, h, w)`` float32."""
    return einops.rearrange(tokens.to(torch.float32), "b (f h w) c -> b c f h w", f=f, h=h, w=w)


def _patch(latent_5d):
    """``(1, C, f, h, w)`` -> ``(1, f*h*w, C)``."""
    return einops.rearrange(latent_5d, "b c f h w -> b (f h w) c")


def resolve_ltx_weights(checkpoint: str | None = None, gemma_root: str | None = None,
                        repo: str = "Lightricks/LTX-2.3", filename: str = "ltx-2.3-22b-dev.safetensors",
                        gemma_repo: str = "google/gemma-3-12b-it"):
    """Local paths of the LTX-2.3 checkpoint and the Gemma-3 text encoder (downloaded if not given)."""
    from huggingface_hub import hf_hub_download, snapshot_download

    if checkpoint is None:
        checkpoint = hf_hub_download(repo_id=repo, filename=filename)
    if gemma_root is None:
        gemma_root = snapshot_download(repo_id=gemma_repo,
                                       allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"])
    return checkpoint, gemma_root


class _Abort(Exception):
    pass


class _Bf16Query:
    """A denoiser whose network sees bf16 states while the loop around it keeps float32 latents."""

    def __init__(self, inner, dtype):
        self._inner, self._dtype = inner, dtype

    def __call__(self, transformer, video_state, audio_state, *args, **kwargs):
        cast = (lambda s: s if s is None or s.latent.dtype == self._dtype
                else replace(s, latent=s.latent.to(self._dtype)))
        return self._inner(transformer, cast(video_state), cast(audio_state), *args, **kwargs)


class LTX23Backend:
    name = "ltx23"
    cell = 32
    frames_per_cell = 8

    def __init__(self, checkpoint: str | None = None, gemma_root: str | None = None, devices=None,
                 layer_split: str | None = None):
        t0 = time.time()
        self.checkpoint, self.gemma_root = resolve_ltx_weights(checkpoint, gemma_root)
        self.devices = rt.resolve_devices(devices)
        if not self.devices:
            raise RuntimeError("LTX-2.3 needs a CUDA device")
        self.device = self.devices[0]
        self.dtype = torch.bfloat16
        self.params = detect_params(self.checkpoint)
        self.prompt_encoder = PromptEncoder(self.checkpoint, self.gemma_root, self.dtype, self.device)
        self.video_decoder = VideoDecoder(self.checkpoint, self.dtype, self.device)
        self.video_encoder = ImageConditioner(self.checkpoint, self.dtype, self.device)
        if len(self.devices) > 1:
            cls = rt.split_stage_class(DiffusionStage)
            self.stage = cls(self.checkpoint, self.dtype, self.device).configure_split(self.devices, layer_split)
        else:
            self.stage = DiffusionStage(self.checkpoint, self.dtype, self.device)
        self._prompt_cache: dict = {}
        _log(f"ready in {time.time() - t0:.0f}s on {[str(d) for d in self.devices]}")

    # ------------------------------------------------------------------------------------------- #
    # geometry, prompts, guidance, sigmas
    # ------------------------------------------------------------------------------------------- #
    def latent_grid(self, height: int, width: int, num_frames: int):
        return (num_frames - 1) // self.frames_per_cell + 1, height // self.cell, width // self.cell

    def check_size(self, height: int, width: int, num_frames: int):
        if height % self.cell or width % self.cell:
            raise ValueError(f"LTX-2.3 needs width and height divisible by {self.cell}, got {width}x{height}")
        if max(height, width) > 2048:
            raise ValueError("one-stage LTX-2.3 supports up to 2048 px per side")
        if num_frames % self.frames_per_cell != 1:
            raise ValueError(f"LTX-2.3 needs num_frames = 8k + 1, got {num_frames}")

    def encode_prompt(self, prompt: str, negative_prompt: str):
        key = (prompt, negative_prompt)
        if key not in self._prompt_cache:
            ctx_p, ctx_n = self.prompt_encoder([prompt, negative_prompt], streaming_prefetch_count=None)
            self._prompt_cache[key] = (ctx_p, ctx_n)
        return self._prompt_cache[key]

    def sigmas(self, steps: int):
        return LTX2Scheduler().execute(steps=int(steps)).to(dtype=torch.float32).to(device=self.device)

    def _denoiser(self, ctx_p, ctx_n, guided: bool, audio: bool, f32_state: bool = False):
        """A fresh guided denoiser for one pass (``guided=False``: one conditional pass, no guidance)."""
        if guided:
            vp, ap = self.params.video_guider_params, self.params.audio_guider_params
        else:
            vp = ap = MultiModalGuiderParams()
        a_factory = (create_multimodal_guider_factory(params=ap, negative_context=ctx_n.audio_encoding) if audio
                     else create_multimodal_guider_factory(params=MultiModalGuiderParams()))
        den = FactoryGuidedDenoiser(
            v_context=ctx_p.video_encoding, a_context=ctx_p.audio_encoding if audio else None,
            video_guider_factory=create_multimodal_guider_factory(params=vp, negative_context=ctx_n.video_encoding),
            audio_guider_factory=a_factory)
        return _Bf16Query(den, self.dtype) if f32_state else den

    def _run(self, loop, *, seed, width, height, num_frames, fps, sigmas, denoiser, video, audio):
        """One pass of the diffusion stage (builds the transformer, runs ``loop``, frees it)."""
        noiser = GaussianNoiser(generator=torch.Generator(device=self.device).manual_seed(int(seed)))
        try:
            return self.stage(denoiser=denoiser, sigmas=sigmas, noiser=noiser, width=width, height=height,
                              frames=num_frames, fps=fps, video=video, audio=audio, loop=loop,
                              streaming_prefetch_count=None)
        except _Abort:
            return None

    # ------------------------------------------------------------------------------------------- #
    # VAE
    # ------------------------------------------------------------------------------------------- #
    def _tilings(self):
        """Spatially untiled first; shorter temporal chunks on OOM; spatial tiles only as a last resort."""
        frames, overlap = DEFAULT_TEMPORAL
        yield TilingConfig(spatial_config=None, temporal_config=TemporalTilingConfig(
            tile_size_in_frames=int(frames), tile_overlap_in_frames=int(overlap))), ""
        size = frames
        while size > 24:
            size = max(24, (size // 2 // self.frames_per_cell) * self.frames_per_cell)
            yield TilingConfig(spatial_config=None, temporal_config=TemporalTilingConfig(
                tile_size_in_frames=size, tile_overlap_in_frames=16)), f"{size}-frame chunks"
        yield TilingConfig(
            spatial_config=SpatialTilingConfig(tile_size_in_pixels=512, tile_overlap_in_pixels=64),
            temporal_config=TemporalTilingConfig(tile_size_in_frames=24, tile_overlap_in_frames=16),
        ), "SPATIAL TILES (memory): tile seams may be visible"

    @torch.inference_mode()
    def decode(self, latent_5d, seed: int = 0) -> np.ndarray:
        """``(1, C, f, h, w)`` latent -> ``(F, H, W, 3)`` uint8 (the decoder is seeded with ``seed``)."""
        latent = latent_5d.to(self.device, self.dtype)
        for cfg, note in self._tilings():
            try:
                gen = torch.Generator(device=self.device).manual_seed(int(seed))
                chunks = list(self.video_decoder(latent, cfg, gen))
                if note:
                    _log(f"decode: {note}")
                out = torch.cat([c.to("cpu") if c.dtype == torch.uint8 else
                                 c.to("cpu").to(torch.float32).clamp_(0, 1).mul_(255).round_().to(torch.uint8)
                                 for c in chunks], dim=0)
                return out.numpy()
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
        raise RuntimeError("VAE decode ran out of memory even with spatial tiles")

    @torch.inference_mode()
    def encode(self, frames, height: int, width: int):
        """``(F, H, W, 3)`` uint8 -> ``(1, C, f, h, w)`` float32 CPU latent."""
        frames = np.ascontiguousarray(frames)

        def gen():
            for fr in frames:
                yield torch.from_numpy(fr[None]).to(torch.uint8)

        pixels = video_preprocess(gen(), int(height), int(width), self.dtype, self.device)
        for cfg, note in self._tilings():
            try:
                latent = self.video_encoder(lambda enc: enc.tiled_encode(pixels, cfg))
                if note:
                    _log(f"encode: {note}")
                return latent.detach().to("cpu", torch.float32)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
        raise RuntimeError("VAE encode ran out of memory even with spatial tiles")

    # ------------------------------------------------------------------------------------------- #
    # warps on patchified states
    # ------------------------------------------------------------------------------------------- #
    def _branch_state(self, left_state, left_x0_tokens, disp, sigma, seed, grid):
        f, h, w = grid
        x = donor_branch(_unpatch(left_state.latent, f, h, w), _unpatch(left_x0_tokens, f, h, w), disp, sigma, seed,
                         torch.float32)
        return replace(left_state, latent=_patch(x).to(left_state.latent.dtype))

    def _refresh_fn(self, left_state, disp, seed, k, padding, grid, log, step):
        f, h, w = grid
        dtype = left_state.latent.dtype

        def fn(right_x0_tokens, sigma):
            x, rec = donor_refresh(_unpatch(left_state.latent, f, h, w), _unpatch(right_x0_tokens, f, h, w), disp,
                                   sigma, seed, k, padding, dtype)
            log.append({"step": step, "kind": "refresh", "sigma": float(sigma), **rec})
            return replace(left_state, latent=_patch(x).to(dtype))
        return fn

    def _right_view(self, left, rungs, disp, padding, *, seed, width, height, num_frames, fps, sigmas, denoiser,
                    video, audio):
        """Branch at ``r0`` from the left, refresh at ``r1..rm``, finish. ``left``: dict with the left's video
        state after each warp step (``v``), its clean tokens there (``x0``) and its audio state after every step
        up to the last warp (``a``, all ``None`` without audio)."""
        grid = self.latent_grid(height, width, num_frames)
        r0, last = rungs[0], rungs[-1]
        log = [{"step": r0, "kind": "branch", "n_hole": int(hole_mask(disp[r0]).sum()),
                "sigma": float(sigmas[r0 + 1])}]
        start = self._branch_state(left["v"][r0], left["x0"][r0], disp[r0], float(sigmas[r0 + 1]), seed, grid)
        edits = {r: self._refresh_fn(left["v"][r], disp[r], seed, k, padding, grid, log, r)
                 for k, r in enumerate(rungs[1:])}

        def loop(sigmas, video_state, audio_state, stepper, transformer, denoiser):
            # with a single warp (no refreshes) the right view takes the left's audio state from the branch on
            x, a = start, (left["a"][last] if r0 == last else None)
            for i in range(r0 + 1, len(sigmas) - 1):
                a_in = left["a"][i] if i <= last else a
                dv, da = denoiser(transformer, x, a_in, sigmas, i)
                x = _step_state(x, dv, stepper, sigmas, i)
                if i <= last:
                    if i in edits:
                        x = edits[i](dv, float(sigmas[i + 1]))
                    if i == last:
                        a = left["a"][last]
                else:
                    a = _step_state(a, da, stepper, sigmas, i)
            return x, a

        out = self._run(loop, seed=seed, width=width, height=height, num_frames=num_frames, fps=fps, sigmas=sigmas,
                        denoiser=denoiser, video=video, audio=audio)
        return out[0].latent, log

    @staticmethod
    def _shift_stats(disp):
        w = shift_cells(disp)
        return {"max_shift_cells": int(w.max()), "mean_shift_cells": float(w.float().mean())}

    # ------------------------------------------------------------------------------------------- #
    # text-to-stereo
    # ------------------------------------------------------------------------------------------- #
    @torch.inference_mode()
    def text_to_stereo(self, prompt: str, depth, *, negative_prompt: str | None = None, seed: int = 0,
                       height: int = 512, width: int = 768, num_frames: int = 49, fps: float = 24.0, steps: int = 50,
                       schedule=(10, 15, 20, 25, 30, 35), max_disparity=(32.0,), padding: int = 1,
                       keep_latents: bool = False) -> StereoOutput:
        negative_prompt = LTX_DEFAULT_NEGATIVE_PROMPT if negative_prompt is None else negative_prompt
        self.check_size(height, width, num_frames)
        rungs = validate_schedule(schedule, steps)
        disps = [float(d) for d in (max_disparity if isinstance(max_disparity, (list, tuple)) else [max_disparity])]
        grid = self.latent_grid(height, width, num_frames)
        f, h, w = grid
        last = rungs[-1]
        geom = dict(seed=seed, width=width, height=height, num_frames=num_frames, fps=fps)
        t_start = time.time()
        ctx_p, ctx_n = self.encode_prompt(prompt, negative_prompt)
        sigmas = self.sigmas(steps)

        def specs():
            return ModalitySpec(context=ctx_p.video_encoding), ModalitySpec(context=ctx_p.audio_encoding)

        # ---- the left view ----------------------------------------------------------------------------- #
        left = {"v": {}, "a": {}, "x0": {}}

        def left_loop(sigmas, video_state, audio_state, stepper, transformer, denoiser):
            for i in range(0, len(sigmas) - 1):
                dv, da = denoiser(transformer, video_state, audio_state, sigmas, i)
                if i in rungs and dv is not None:
                    left["x0"][i] = dv.detach().clone()
                video_state = _step_state(video_state, dv, stepper, sigmas, i)
                audio_state = _step_state(audio_state, da, stepper, sigmas, i)
                if i in rungs:
                    left["v"][i] = replace(video_state, latent=video_state.latent.detach().clone())
                if i <= last:
                    left["a"][i] = (None if audio_state is None
                                    else replace(audio_state, latent=audio_state.latent.detach().clone()))
            return video_state, audio_state

        _log(f"left view: {steps} steps @ {width}x{height}x{num_frames}")
        v_spec, a_spec = specs()
        v_fin, _ = self._run(left_loop, sigmas=sigmas, denoiser=self._denoiser(ctx_p, ctx_n, True, True),
                             video=v_spec, audio=a_spec, **geom)
        left_frames = self.decode(v_fin.latent, seed)
        t_left = time.time() - t_start

        # ---- per-step depth ----------------------------------------------------------------------------- #
        t0 = time.time()
        disp = {d: {} for d in disps}
        for r in rungs:
            dmaps = depth(self.decode(_unpatch(left["x0"][r], f, h, w), seed))
            for d in disps:
                disp[d][r] = disparity_cells(dmaps, grid, width, d)
        t_depth = time.time() - t0

        rights, info_d, trace = {}, {}, {"left_x0": left["x0"], "disp": disp, "right": {}, "left": left,
                                         "sigmas": sigmas, "left_states": {r: s.latent for r, s in left["v"].items()}}
        for d in disps:
            t0 = time.time()
            v_spec, a_spec = specs()
            r_lat, log = self._right_view(left, rungs, disp[d], padding, sigmas=sigmas,
                                          denoiser=self._denoiser(ctx_p, ctx_n, True, True), video=v_spec,
                                          audio=a_spec, **geom)
            rights[d] = self.decode(r_lat, seed)
            info_d[d] = {"warps": log, "seconds": round(time.time() - t0, 1),
                         "per_step": {str(r): self._shift_stats(disp[d][r]) for r in rungs}}
            if keep_latents:
                trace["right"][d] = r_lat.detach().to("cpu")
            _log(f"d_max {d:g} px: right view done in {info_d[d]['seconds']}s")
        info = {"backend": self.name, "model": "ltx-2.3-22b-dev", "task": "text_to_stereo", "prompt": prompt,
                "seed": int(seed), "width": width, "height": height, "num_frames": num_frames, "fps": fps,
                "steps": steps, "guidance": "LTX-2.3 preset", "schedule": rungs, "padding": int(padding),
                "cell_px": self.cell, "latent_grid": list(grid), "depth": "per-step (decoded x0_hat at each warp)",
                "disparities": {f"{d:g}": info_d[d] for d in disps},
                "seconds": {"left": round(t_left, 1), "depth": round(t_depth, 1),
                            "total": round(time.time() - t_start, 1)}}
        return StereoOutput(left=left_frames, rights=rights, info=info, trace=trace if keep_latents else None)

    # ------------------------------------------------------------------------------------------- #
    # video-to-stereo
    # ------------------------------------------------------------------------------------------- #
    @torch.inference_mode()
    def invert(self, x_clean, ctx_p, ctx_n, *, seed, width, height, num_frames, fps, sigmas, stop, iters=3,
               keep=None):
        """Fixed-point Euler inversion (unguided, float32 state), clean clip -> ``sigmas[stop]``.

        Returns ``(states, template)``: ``states[k]`` is the patchified float32 state at ``sigmas[k]`` for every
        ``k`` in ``keep`` (default: all), and ``template`` the pass's video ``LatentState`` (positions, masks).
        The velocity is ``v(z, t) = (z - x0_hat(z, t)) / t``; the last reverse step (out of the schedule's final
        projection to sigma 0) starts from ``(1 - t) x0 + t xi``.
        """
        rec = {"states": {}, "template": None}
        keep = None if keep is None else set(keep)
        x_init = _patch(x_clean.to(device=self.device, dtype=torch.float32))

        def loop(sigmas, video_state, audio_state, stepper, transformer, denoiser):
            video_state = replace(video_state, latent=x_init)
            s = [float(v) for v in sigmas]
            n = len(sigmas) - 1
            if s[n] != 0.0:
                raise RuntimeError("the inversion expects a schedule that ends at sigma 0")
            x0 = video_state.latent.to(torch.float32)
            gen = torch.Generator(device=x0.device).manual_seed(int(seed) + INVERT_SEED_OFFSET)
            eps = torch.randn(x0.shape, generator=gen, device=x0.device, dtype=torch.float32)
            start_guess = (1.0 - s[n - 1]) * x0 + s[n - 1] * eps
            rec["template"] = video_state
            if keep is None or n in keep:
                rec["states"][n] = x0.clone()
            z = x0
            for i in range(n - 1, stop - 1, -1):
                dt = s[i] - s[i + 1]
                cur = start_guess if i == n - 1 else z
                for _ in range(max(1, int(iters))):
                    st = replace(video_state, latent=cur.to(video_state.latent.dtype))
                    dv = denoiser(transformer, st, audio_state, sigmas, i)[0]
                    x0_hat = post_process_latent(dv, st.denoise_mask, st.clean_latent).to(torch.float32)
                    v = (cur - x0_hat) / s[i]
                    cur = z + dt * v
                z = cur
                if keep is None or i in keep:
                    rec["states"][i] = z.clone()
            return replace(video_state, latent=z.to(video_state.latent.dtype)), audio_state

        video = ModalitySpec(context=ctx_p.video_encoding, initial_latent=x_clean.to(device=self.device, dtype=self.dtype),
                             noise_scale=0.0, conditionings=[])
        self._run(loop, seed=seed, width=width, height=height, num_frames=num_frames, fps=fps, sigmas=sigmas,
                  denoiser=self._denoiser(ctx_p, ctx_n, False, False, f32_state=True), video=video, audio=None)
        return rec["states"], rec["template"]

    @torch.inference_mode()
    def video_to_stereo(self, frames, depth, *, prompt: str = "", negative_prompt: str | None = None, seed: int = 0,
                        fps: float = 30.0, steps: int = 100, schedule=(30, 40, 50, 60, 70, 80), max_disparity=(32.0,),
                        padding: int = 1, invert_iters: int = 3, keep_latents: bool = False) -> StereoOutput:
        """Convert a clip ``(F, H, W, 3)`` uint8 to stereo (the clip is the left view). ``prompt``: a caption of
        the clip (recommended). The audio modality is not used."""
        negative_prompt = LTX_DEFAULT_NEGATIVE_PROMPT if negative_prompt is None else negative_prompt
        frames = np.asarray(frames)
        num_frames, height, width = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        self.check_size(height, width, num_frames)
        rungs = validate_schedule(schedule, steps, first_allowed=1)
        disps = [float(d) for d in (max_disparity if isinstance(max_disparity, (list, tuple)) else [max_disparity])]
        grid = self.latent_grid(height, width, num_frames)
        geom = dict(seed=seed, width=width, height=height, num_frames=num_frames, fps=fps)
        t_start = time.time()
        ctx_p, ctx_n = self.encode_prompt(prompt, negative_prompt)
        sigmas = self.sigmas(steps)

        x_clean = self.encode(frames, height, width)
        states, template = self.invert(x_clean, ctx_p, ctx_n, sigmas=sigmas, stop=rungs[0], iters=invert_iters,
                                       keep={r + 1 for r in rungs}, **geom)
        t_inv = time.time() - t_start
        x0_tokens = _patch(x_clean.to(device=template.latent.device, dtype=torch.float32))
        left = {"v": {r: replace(template, latent=states[r + 1].to(template.latent.device, torch.float32).clone())
                      for r in rungs},
                "x0": {r: x0_tokens.clone() for r in rungs},
                "a": {i: None for i in range(steps)}}
        del states

        t0 = time.time()
        dmaps = depth(frames)
        t_depth = time.time() - t0
        rights, info_d, trace = {}, {}, {"left_states": {r: s.latent for r, s in left["v"].items()}, "disp": {},
                                         "right": {}, "left": left, "sigmas": sigmas, "x_clean": x_clean}
        for d in disps:
            t0 = time.time()
            dd = disparity_cells(dmaps, grid, width, d)
            trace["disp"][d] = dd
            r_lat, log = self._right_view(left, rungs, {r: dd for r in rungs}, padding, sigmas=sigmas,
                                          denoiser=self._denoiser(ctx_p, ctx_n, False, False, f32_state=True),
                                          video=ModalitySpec(context=ctx_p.video_encoding), audio=None, **geom)
            rights[d] = self.decode(r_lat, seed)
            info_d[d] = {"warps": log, "seconds": round(time.time() - t0, 1), **self._shift_stats(dd)}
            if keep_latents:
                trace["right"][d] = r_lat.detach().to("cpu")
            _log(f"d_max {d:g} px: right view done in {info_d[d]['seconds']}s")
        info = {"backend": self.name, "model": "ltx-2.3-22b-dev", "task": "video_to_stereo", "prompt": prompt,
                "seed": int(seed), "width": width, "height": height, "num_frames": num_frames, "fps": fps,
                "steps": steps, "guidance": "none", "schedule": rungs, "padding": int(padding),
                "invert_iters": int(invert_iters), "cell_px": self.cell, "latent_grid": list(grid),
                "depth": "once, on the input clip", "disparities": {f"{d:g}": info_d[d] for d in disps},
                "seconds": {"inversion": round(t_inv, 1), "depth": round(t_depth, 1),
                            "total": round(time.time() - t_start, 1)}}
        return StereoOutput(left=frames, rights=rights, info=info, trace=trace if keep_latents else None)
