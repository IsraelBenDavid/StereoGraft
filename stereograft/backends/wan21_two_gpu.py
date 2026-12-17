"""Optional two-GPU placement for Wan 2.1 at high resolution (e.g. 1920x1088, 161 frames on 2 x 48 GB).

Placement only -- the same operations, dtypes and order as on one GPU:

* CFG-parallel transformer: a bit-identical replica of the transformer lives on ``cuda:1``; each guided
  velocity runs the conditional forward on ``cuda:0`` and the unconditional one on ``cuda:1`` at the same
  time, then combines them on ``cuda:0`` exactly as :meth:`Wan21Backend.velocity` does.
* Split VAE decoder: the decoder's units keep their execution order; the full-resolution stage
  (from ``up_blocks.3.resnets.0`` on) runs on ``cuda:1``, where the decoded chunks are also concatenated.

Both GPUs should be the same model: outputs are reproducible across GPU *models* only approximately.
"""

from __future__ import annotations

import concurrent.futures as cf
import copy

import torch

from .wan21 import _cache_context

__all__ = ["enable_two_gpu"]

DEV0, DEV1 = torch.device("cuda", 0), torch.device("cuda", 1)
DEFAULT_VAE_SPLIT = "up_blocks.3.resnets.0"


def _decoder_units(dec):
    units = [("conv_in", dec.conv_in), ("mid_block", dec.mid_block)]
    for i, ub in enumerate(dec.up_blocks):
        for j, r in enumerate(ub.resnets):
            units.append((f"up_blocks.{i}.resnets.{j}", r))
        if ub.upsamplers is not None:
            for j, u in enumerate(ub.upsamplers):
                units.append((f"up_blocks.{i}.upsamplers.{j}", u))
    units += [("norm_out", dec.norm_out), ("conv_out", dec.conv_out)]
    if sum(p.numel() for _, m in units for p in m.parameters()) != sum(p.numel() for p in dec.parameters()):
        raise RuntimeError("the decoder unit list does not cover every decoder parameter")
    return units


def _split_decoder(vae, split: str = DEFAULT_VAE_SPLIT):
    units = _decoder_units(vae.decoder)
    names = [n for n, _ in units]
    if split not in names:
        raise ValueError(f"{split!r} is not a decoder unit: {names}")
    k = names.index(split)
    for i, (_, m) in enumerate(units):
        m.to(DEV1 if i >= k else DEV0)

    def to_dev1(mod, args, kwargs):
        return (args[0].to(DEV1),) + tuple(args[1:]), kwargs

    units[k][1].register_forward_pre_hook(to_dev1, with_kwargs=True)


class _CfgParallel:
    def __init__(self, backend):
        self.b = backend
        model = backend.pipe.transformer
        self.rep = copy.deepcopy(model).to(DEV1).eval()
        sd0, sd1 = model.state_dict(), self.rep.state_dict()
        if sd0.keys() != sd1.keys() or not all(torch.equal(sd0[k].to(DEV1), sd1[k]) for k in sd0):
            raise RuntimeError("the transformer replica is not bit-identical")
        b0, b1 = dict(model.named_buffers()), dict(self.rep.named_buffers())
        if b0.keys() != b1.keys() or not all(torch.equal(b0[k].to(DEV1), b1[k]) for k in b0):
            raise RuntimeError("the transformer replica's buffers are not bit-identical")
        self.pool = cf.ThreadPoolExecutor(max_workers=1, initializer=torch.cuda.set_device, initargs=(DEV1,))
        self.stock = backend.velocity

    def _uncond(self, x1, ts1, neg1):
        with torch.no_grad(), torch.cuda.device(DEV1), _cache_context(self.rep, "uncond"):
            v_u = self.rep(hidden_states=x1, timestep=ts1, encoder_hidden_states=neg1, return_dict=False)[0]
        torch.cuda.synchronize(DEV1)
        return v_u

    def velocity(self, latents, t, pos, neg, guidance):
        if guidance <= 1.0:
            return self.stock(latents, t, pos, neg, guidance)
        model = self.b.pipe.transformer
        x = latents.to(self.b.transformer_dtype)
        b = latents.shape[0]
        timestep = t.expand(b)
        fut = self.pool.submit(self._uncond, x.to(DEV1), timestep.to(DEV1), neg.repeat(b, 1, 1).to(DEV1))
        try:
            with _cache_context(model, "cond"):
                v = model(hidden_states=x, timestep=timestep, encoder_hidden_states=pos.repeat(b, 1, 1),
                          return_dict=False)[0]
            torch.cuda.synchronize(DEV0)
        finally:
            v_u = fut.result()
        v_u = v_u.to(v.device)
        v = v_u + guidance * (v - v_u)
        return v.to(torch.float32)


def enable_two_gpu(backend, split_vae: bool = True, cfg_parallel: bool = True):
    """Install the two-GPU placement on a :class:`Wan21Backend` living on ``cuda:0``."""
    if torch.cuda.device_count() < 2:
        raise RuntimeError("two-GPU mode needs two visible GPUs")
    if backend.device.index not in (None, 0):
        raise RuntimeError(f"the backend must live on cuda:0, not {backend.device}")
    if cfg_parallel:
        par = _CfgParallel(backend)
        backend.velocity = par.velocity
        backend._parked.append(par.rep)
    if split_vae:
        _split_decoder(backend.vae)
    torch.cuda.empty_cache()
    return backend
