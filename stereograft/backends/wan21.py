"""StereoGraft on Wan 2.1 (text-to-video, diffusers ``WanPipeline`` weights).

Model: ``Wan-AI/Wan2.1-T2V-1.3B-Diffusers`` (UniPC, flow shift 3.0 as shipped). The transformer and text
encoder run in bfloat16, the VAE in float32. One latent cell is 8 x 8 output pixels and 4 frames.

Text-to-stereo (paper defaults): 50 UniPC steps, CFG 5 with the Wan 2.1 default negative prompt, warp
schedule 5 -> 10 -> 15 -> 20. The left view is an ordinary sample; its state after every warp step and its
clean prediction at those steps are kept. At each warp step the clean prediction is decoded and its
depth estimated with DA3 (per-step depth). The right view is created at ``r0`` and refreshed at
``r1..rm``; every segment between two warps starts a fresh solver, so the first step after a warp is
first-order.

Video-to-stereo (paper defaults): 100 Euler steps (UniPC pinned to first order, corrector off), empty
prompt. The clip is encoded and inverted with fixed-point Euler inversion (2 iterations per step,
unguided) up to the first warp step; the inverted states are the left trajectory and the encoded clip
is the left's clean latent at every warp. Depth is estimated once, on the input clip. The right view
uses CFG 5 with the default negative prompt.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from ..core.donor import branch, refresh
from ..core.geometry import disparity_cells, hole_mask, shift_cells
from ..core.schedule import validate_schedule

__all__ = ["Wan21Backend", "WAN_DEFAULT_NEGATIVE_PROMPT", "StereoOutput"]

# Wan's stock negative prompt (upstream generate.py), kept verbatim in the original Chinese.
WAN_DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
    "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
    "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


@dataclass
class StereoOutput:
    """A stereo result: the left frames, one right view per disparity, and a record of the run."""

    left: np.ndarray
    rights: dict                      # max disparity (px) -> (F, H, W, 3) uint8
    info: dict = field(default_factory=dict)
    trace: dict | None = None         # latents for inspection / testing (keep_latents=True)


def _cache_context(model, name):
    fn = getattr(model, "cache_context", None)
    return fn(name) if callable(fn) else contextlib.nullcontext()


def _log(msg):
    print(f"[stereograft:wan21] {msg}", flush=True)


class Wan21Backend:
    """Wan 2.1 wrapper with the custom sampling loops StereoGraft needs."""

    name = "wan21"

    def __init__(self, model_id: str = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", device: str = "cuda",
                 guidance_scale: float = 5.0, flow_shift: float | None = None, offload_decode: bool = False):
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline

        t0 = time.time()
        vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
        pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)
        if flow_shift is not None:
            pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=flow_shift)
        pipe.to(device)
        self.pipe = pipe
        self.model_id = model_id
        self.device = torch.device(device)
        self.vae = pipe.vae
        cfg = pipe.vae.config
        self.cell = int(getattr(cfg, "scale_factor_spatial", None) or 2 ** len(cfg.temperal_downsample))
        self.frames_per_cell = int(getattr(cfg, "scale_factor_temporal", None) or 2 ** sum(cfg.temperal_downsample))
        self.z_dim = int(cfg.z_dim)
        self.guidance_scale = float(guidance_scale)
        self.transformer_dtype = pipe.transformer.dtype
        self.latents_mean = torch.tensor(cfg.latents_mean).view(1, self.z_dim, 1, 1, 1).to(self.device, torch.float32)
        self.latents_std = torch.tensor(cfg.latents_std).view(1, self.z_dim, 1, 1, 1).to(self.device, torch.float32)
        self.offload_decode = bool(offload_decode)
        self._prompt_cache: dict = {}
        self._parked: list = []          # extra modules to park on the CPU during decodes (e.g. the depth model)
        _log(f"loaded {model_id} in {time.time() - t0:.0f}s (cell {self.cell} px, flow_shift "
             f"{pipe.scheduler.config.get('flow_shift')})")

    # ------------------------------------------------------------------------------------------- #
    # geometry, prompts, solver, noise
    # ------------------------------------------------------------------------------------------- #
    def latent_grid(self, height: int, width: int, num_frames: int):
        return (num_frames - 1) // self.frames_per_cell + 1, height // self.cell, width // self.cell

    def check_size(self, height: int, width: int, num_frames: int):
        mult = 2 * self.cell
        if height % mult or width % mult:
            raise ValueError(f"Wan 2.1 needs width and height divisible by {mult}, got {width}x{height}")
        if num_frames % self.frames_per_cell != 1:
            raise ValueError(f"Wan 2.1 needs num_frames = 4k + 1, got {num_frames}")

    def encode_prompt(self, prompt: str, negative_prompt: str, guided: bool):
        """Text embeddings (cached). ``max_sequence_length=512`` as in ``WanPipeline.__call__``."""
        key = (prompt, negative_prompt, bool(guided))
        if key not in self._prompt_cache:
            te = self.pipe.text_encoder
            if te is not None and next(te.parameters()).device != self.device:
                te.to(self.device)
            pos, neg = self.pipe.encode_prompt(prompt=prompt, negative_prompt=negative_prompt,
                                               do_classifier_free_guidance=bool(guided), num_videos_per_prompt=1,
                                               max_sequence_length=512, device=self.device)
            pos = pos.to(self.transformer_dtype)
            neg = None if neg is None else neg.to(self.transformer_dtype)
            self._prompt_cache[key] = (pos, neg)
        return self._prompt_cache[key]

    def park_text_encoder(self):
        """Move the text encoder to the CPU once the embeddings are cached (placement only)."""
        te = self.pipe.text_encoder
        if te is not None:
            te.to("cpu")
            torch.cuda.empty_cache()

    def scheduler(self, steps: int, begin_index: int = 0, euler: bool = False):
        """A fresh solver. ``euler`` pins UniPC to first order with the corrector off (the Euler map)."""
        overrides = {"solver_order": 1, "disable_corrector": list(range(steps))} if euler else {}
        sched = type(self.pipe.scheduler).from_config(self.pipe.scheduler.config, **overrides)
        sched.set_timesteps(steps, device=self.device)
        sched.set_begin_index(begin_index)
        return sched

    def initial_noise(self, seed: int, height: int, width: int, num_frames: int):
        f, h, w = self.latent_grid(height, width, num_frames)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        return torch.randn((1, self.z_dim, f, h, w), generator=gen, dtype=torch.float32).to(self.device)

    # ------------------------------------------------------------------------------------------- #
    # one guided velocity
    # ------------------------------------------------------------------------------------------- #
    def velocity(self, latents, t, pos, neg, guidance: float):
        """Flow-matching velocity ``v = v_u + g (v_c - v_u)`` (``g <= 1``: the conditional one only)."""
        model = self.pipe.transformer
        x = latents.to(self.transformer_dtype)
        b = latents.shape[0]
        timestep = t.expand(b)
        with _cache_context(model, "cond"):
            v = model(hidden_states=x, timestep=timestep, encoder_hidden_states=pos.repeat(b, 1, 1),
                      return_dict=False)[0]
        if guidance > 1.0:
            with _cache_context(model, "uncond"):
                v_u = model(hidden_states=x, timestep=timestep, encoder_hidden_states=neg.repeat(b, 1, 1),
                            return_dict=False)[0]
            v = v_u + guidance * (v - v_u)
        return v.to(torch.float32)

    # ------------------------------------------------------------------------------------------- #
    # VAE
    # ------------------------------------------------------------------------------------------- #
    @contextlib.contextmanager
    def _decode_room(self):
        """Optionally park the transformer (and registered modules) on the CPU during a decode."""
        if not self.offload_decode:
            yield
            return
        mods = [m for m in [self.pipe.transformer, *self._parked] if m is not None]
        devs = [next(m.parameters()).device for m in mods]
        for m in mods:
            m.to("cpu")
        torch.cuda.empty_cache()
        try:
            yield
        finally:
            for m, d in zip(mods, devs):
                m.to(d)

    @torch.no_grad()
    def decode(self, latents) -> np.ndarray:
        """Normalized latent ``(1, C, f, h, w)`` -> ``(F, H, W, 3)`` uint8."""
        with self._decode_room():
            lat = latents.to(self.device, torch.float32) * self.latents_std + self.latents_mean
            frames = self.vae.decode(lat.to(self.vae.dtype), return_dict=False)[0]
            video = self.pipe.video_processor.postprocess_video(frames, output_type="np")[0]
        return np.clip(np.asarray(video) * 255.0, 0, 255).astype(np.uint8)

    @torch.no_grad()
    def encode(self, frames, height: int, width: int):
        """``(F, H, W, 3)`` uint8 -> normalized latent ``(1, C, f, h, w)`` on the device."""
        from PIL import Image

        resized = [np.asarray(Image.fromarray(f).resize((width, height), Image.LANCZOS)) for f in np.asarray(frames)]
        video = torch.from_numpy(np.stack(resized)).float() / 127.5 - 1.0
        video = video.permute(3, 0, 1, 2).unsqueeze(0)
        latent = self.vae.encode(video.to(self.device, self.vae.dtype)).latent_dist.mode().float()
        return (latent - self.latents_mean) / self.latents_std

    # ------------------------------------------------------------------------------------------- #
    # the right view: branch at r0, refresh at r1..rm, finish
    # ------------------------------------------------------------------------------------------- #
    @torch.no_grad()
    def _right_view(self, left_states, left_x0, disp, rungs, steps, pos, neg, seed, padding, euler):
        """``left_states[r]``: the left latent after step ``r``; ``left_x0[r]``: the left's clean latent at
        step ``r`` (used for the branch's background guess); ``disp[r]``: disparity at warp ``r``."""
        dev = self.device
        sig = self.scheduler(steps, euler=euler).sigmas
        g = self.guidance_scale
        r0 = rungs[0]
        x = branch(left_states[r0].to(dev), left_x0[r0].to(dev), disp[r0], float(sig[r0 + 1]), seed,
                   torch.float32)
        log = [{"step": r0, "kind": "branch", "n_hole": int(hole_mask(disp[r0]).sum()), "sigma": float(sig[r0 + 1])}]
        for k, (a, b) in enumerate(zip(rungs, rungs[1:])):
            sched = self.scheduler(steps, begin_index=a + 1, euler=euler)
            donor = None
            for i, t in enumerate(sched.timesteps[a + 1:b + 1], start=a + 1):
                v = self.velocity(x, t, pos, neg, g)
                if i == b:                      # the right's own clean prediction: the donor
                    donor = x - float(sig[i]) * v
                    break
                x = sched.step(v, t, x, return_dict=False)[0]
            x, rec = refresh(left_states[b].to(dev), donor, disp[b], float(sig[b + 1]), seed, k, padding,
                             torch.float32)
            log.append({"step": b, "kind": "refresh", "sigma": float(sig[b + 1]), **rec})
            del donor
        last = rungs[-1]
        sched = self.scheduler(steps, begin_index=last + 1, euler=euler)
        for i, t in enumerate(sched.timesteps[last + 1:], start=last + 1):
            v = self.velocity(x, t, pos, neg, g)
            x = sched.step(v, t, x, return_dict=False)[0]
        return x, log

    @staticmethod
    def _shift_stats(disp):
        w = shift_cells(disp)
        return {"max_shift_cells": int(w.max()), "mean_shift_cells": float(w.float().mean())}

    # ------------------------------------------------------------------------------------------- #
    # text-to-stereo
    # ------------------------------------------------------------------------------------------- #
    @torch.no_grad()
    def text_to_stereo(self, prompt: str, depth, *, negative_prompt: str | None = None, seed: int = 0,
                       height: int = 480, width: int = 832, num_frames: int = 81, steps: int = 50,
                       schedule=(5, 10, 15, 20), max_disparity=(32.0,), padding: int = 1,
                       keep_latents: bool = False) -> StereoOutput:
        """Generate a stereo video from text. ``max_disparity``: one or several ``d_max`` values (output px);
        each gives its own right view of the same left view."""
        negative_prompt = WAN_DEFAULT_NEGATIVE_PROMPT if negative_prompt is None else negative_prompt
        self.check_size(height, width, num_frames)
        rungs = validate_schedule(schedule, steps)
        disps = [float(d) for d in (max_disparity if isinstance(max_disparity, (list, tuple)) else [max_disparity])]
        grid = self.latent_grid(height, width, num_frames)
        t_start = time.time()
        pos, neg = self.encode_prompt(prompt, negative_prompt, guided=self.guidance_scale > 1.0)
        self.park_text_encoder()

        # ---- the left view: an ordinary sample, keeping its state and x0_hat at the warp steps -------- #
        sched = self.scheduler(steps)
        sigmas = sched.sigmas
        x = self.initial_noise(seed, height, width, num_frames)
        states, x0 = {}, {}
        _log(f"left view: {steps} steps @ {width}x{height}x{num_frames}")
        for i, t in enumerate(sched.timesteps):
            v = self.velocity(x, t, pos, neg, self.guidance_scale)
            if i in rungs:
                x0[i] = (x - float(sigmas[i]) * v).detach().to("cpu")
            x = sched.step(v, t, x, return_dict=False)[0]
            if i in rungs:
                states[i] = x.detach().to("cpu")
        left = self.decode(x)
        t_left = time.time() - t_start

        # ---- per-step depth: DA3 on the decoded x0_hat at every warp step --------------------------- #
        t0 = time.time()
        disp = {d: {} for d in disps}
        for r in rungs:
            dmaps = depth(self.decode(x0[r]))
            for d in disps:
                disp[d][r] = disparity_cells(dmaps, grid, width, d)
        t_depth = time.time() - t0

        rights, info_d, trace = {}, {}, {"left_states": states, "left_x0": x0, "disp": disp, "right": {}}
        for d in disps:
            t0 = time.time()
            r_lat, log = self._right_view(states, x0, disp[d], rungs, steps, pos, neg, seed, padding, euler=False)
            rights[d] = self.decode(r_lat)
            info_d[d] = {"warps": log, "seconds": round(time.time() - t0, 1),
                         "per_step": {str(r): self._shift_stats(disp[d][r]) for r in rungs}}
            if keep_latents:
                trace["right"][d] = r_lat.detach().to("cpu")
            _log(f"d_max {d:g} px: right view done in {info_d[d]['seconds']}s")
        info = {"backend": self.name, "model_id": self.model_id, "task": "text_to_stereo", "prompt": prompt,
                "seed": int(seed), "width": width, "height": height, "num_frames": num_frames, "steps": steps,
                "guidance_scale": self.guidance_scale, "schedule": rungs, "padding": int(padding),
                "cell_px": self.cell, "latent_grid": list(grid), "depth": "per-step (decoded x0_hat at each warp)",
                "disparities": {f"{d:g}": info_d[d] for d in disps},
                "seconds": {"left": round(t_left, 1), "depth": round(t_depth, 1),
                            "total": round(time.time() - t_start, 1)}}
        return StereoOutput(left=left, rights=rights, info=info, trace=trace if keep_latents else None)

    # ------------------------------------------------------------------------------------------- #
    # video-to-stereo
    # ------------------------------------------------------------------------------------------- #
    @torch.no_grad()
    def invert(self, x_clean, pos, seed: int, steps: int, stop: int, iters: int = 2):
        """Fixed-point Euler inversion of the unguided ODE, from the clean latent up to ``sigmas[stop]``.

        Returns ``{k: state at sigmas[k]}`` (CPU) for ``k = stop .. steps``; ``states[steps]`` is the clean
        latent. The first reverse step starts from ``(1 - t_1) x_0 + t_1 xi`` (``xi`` = the seed's noise),
        every later one from the previous state; each runs ``iters`` updates
        ``z <- x_{k-1} + (t_k - t_{k-1}) v(z, t_k)``.
        """
        sched = self.scheduler(steps, euler=True)
        timesteps, sigmas = sched.timesteps, sched.sigmas
        s = [float(v) for v in sigmas]
        n = len(timesteps)
        if s[n] != 0.0:
            raise RuntimeError("the inversion expects a schedule that ends at sigma 0")
        x0 = x_clean.to(self.device, torch.float32)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        xi = torch.randn(tuple(x0.shape), generator=gen, dtype=torch.float32).to(self.device)
        start_guess = (1.0 - s[n - 1]) * x0 + s[n - 1] * xi
        states = {n: x0.detach().to("cpu")}
        z = x0
        _log(f"inversion: {n - stop} reverse steps x {iters} iterations (unguided)")
        for i in range(n - 1, stop - 1, -1):
            dt = s[i] - s[i + 1]
            cur = start_guess if i == n - 1 else z
            for _ in range(max(1, int(iters))):
                v = self.velocity(cur, timesteps[i], pos, None, 1.0)
                cur = z + dt * v
            z = cur
            states[i] = z.detach().to("cpu")
        return states

    @torch.no_grad()
    def video_to_stereo(self, frames, depth, *, prompt: str = "", negative_prompt: str | None = None, seed: int = 0,
                        steps: int = 100, schedule=(30, 40, 50, 60, 70, 80), max_disparity=(32.0,),
                        padding: int = 1, invert_iters: int = 2, keep_latents: bool = False) -> StereoOutput:
        """Convert a clip ``(F, H, W, 3)`` uint8 to stereo: the clip is the left view, the right is generated."""
        negative_prompt = WAN_DEFAULT_NEGATIVE_PROMPT if negative_prompt is None else negative_prompt
        frames = np.asarray(frames)
        num_frames, height, width = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        self.check_size(height, width, num_frames)
        rungs = validate_schedule(schedule, steps)
        disps = [float(d) for d in (max_disparity if isinstance(max_disparity, (list, tuple)) else [max_disparity])]
        grid = self.latent_grid(height, width, num_frames)
        t_start = time.time()
        pos_u, _ = self.encode_prompt(prompt, negative_prompt, guided=False)
        pos, neg = self.encode_prompt(prompt, negative_prompt, guided=self.guidance_scale > 1.0)
        self.park_text_encoder()

        x_clean = self.encode(frames, height, width)
        inv = self.invert(x_clean, pos_u, seed, steps, stop=rungs[0], iters=invert_iters)
        t_inv = time.time() - t_start
        states = {r: inv[r + 1] for r in rungs}          # the left after step r = the state at sigmas[r + 1]
        x0 = {r: x_clean for r in rungs}                  # the left's clean latent is the clip itself
        del inv

        t0 = time.time()
        dmaps = depth(frames)                             # depth once, on the input clip
        t_depth = time.time() - t0
        rights, info_d, trace = {}, {}, {"left_states": states, "disp": {}, "right": {}}
        for d in disps:
            t0 = time.time()
            dd = disparity_cells(dmaps, grid, width, d)
            disp = {r: dd for r in rungs}
            trace["disp"][d] = dd
            r_lat, log = self._right_view(states, x0, disp, rungs, steps, pos, neg, seed, padding, euler=True)
            rights[d] = self.decode(r_lat)
            info_d[d] = {"warps": log, "seconds": round(time.time() - t0, 1), **self._shift_stats(dd)}
            if keep_latents:
                trace["right"][d] = r_lat.detach().to("cpu")
            _log(f"d_max {d:g} px: right view done in {info_d[d]['seconds']}s")
        info = {"backend": self.name, "model_id": self.model_id, "task": "video_to_stereo", "prompt": prompt,
                "seed": int(seed), "width": width, "height": height, "num_frames": num_frames, "steps": steps,
                "solver": "euler", "guidance_scale": self.guidance_scale, "schedule": rungs,
                "padding": int(padding), "invert_iters": int(invert_iters), "cell_px": self.cell,
                "latent_grid": list(grid), "depth": "once, on the input clip",
                "disparities": {f"{d:g}": info_d[d] for d in disps},
                "seconds": {"inversion": round(t_inv, 1), "depth": round(t_depth, 1),
                            "total": round(time.time() - t_start, 1)}}
        return StereoOutput(left=frames, rights=rights, info=info, trace=trace if keep_latents else None)
