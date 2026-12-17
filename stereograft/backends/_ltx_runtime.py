"""Runtime support for the LTX-2.3 backend: two compatibility patches and a multi-GPU block split.

* :func:`apply_gemma_compat` bridges ``ltx-core`` 1.1.0's Gemma-3 text encoder to the Gemma-3 rotary
  embedding API of ``transformers`` 5.x (pinned in ``requirements-ltx.txt``). Apply it before the text
  encoder is built.
* :func:`apply_attention_fallback` lets attention calls that xformers has no kernel for on the current
  GPU (masked attention on some newer architectures) fall back to PyTorch SDPA. On GPUs where xformers
  serves every call nothing changes.
* :func:`split_stage_class` returns a ``DiffusionStage`` subclass that places the transformer's blocks
  on several GPUs (blocks ``0..k`` on the first, the rest on the next, ...). Pure placement: the same
  weights, dtype and block order as on one large GPU; it lets 2 x 48 GB GPUs hold the 22B model.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import time
from contextlib import contextmanager

import torch
from torch import nn

GIB = 1024 ** 3
_APPLIED = {"gemma": False, "attention": False}


# --------------------------------------------------------------------------------------------- #
# Gemma-3 / transformers 5.x compatibility
# --------------------------------------------------------------------------------------------- #
def apply_gemma_compat() -> None:
    if _APPLIED["gemma"]:
        return
    from transformers.models.gemma3 import Gemma3TextConfig
    from transformers.models.gemma3.modeling_gemma3 import Gemma3RotaryEmbedding, Gemma3TextModel

    if not hasattr(Gemma3TextConfig, "rope_local_base_freq"):
        def get_rope_local_base_freq(self):
            if hasattr(self, "rope_scaling") and isinstance(self.rope_scaling, dict):
                if "sliding_attention" in self.rope_scaling:
                    return self.rope_scaling["sliding_attention"].get("rope_theta", 10000.0)
            return 10000.0

        Gemma3TextConfig.rope_local_base_freq = property(get_rope_local_base_freq)

    orig_init = Gemma3TextConfig.__init__

    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if hasattr(self, "rope_scaling") and isinstance(self.rope_scaling, dict) \
                and "full_attention" in self.rope_scaling:
            for k, v in self.rope_scaling["full_attention"].items():
                if k not in self.rope_scaling:
                    self.rope_scaling[k] = v

    Gemma3TextConfig.__init__ = patched_init

    class RotaryProxy:
        """Redirect a rotary sub-module's buffer registrations onto the real rope module."""

        def __init__(self, real_rope, layer_type):
            self.real_rope = real_rope
            self.layer_type = layer_type

        def register_buffer(self, name, tensor, persistent=True):
            if name == "inv_freq":
                self.real_rope.register_buffer(f"{self.layer_type}_inv_freq", tensor, persistent)
                self.real_rope.register_buffer(f"{self.layer_type}_original_inv_freq", tensor.clone(), persistent)
            else:
                self.real_rope.register_buffer(name, tensor, persistent)

        def __getattr__(self, name):
            return getattr(self.real_rope, name)

    Gemma3TextModel.rotary_emb_local = property(lambda self: RotaryProxy(self.rotary_emb, "sliding_attention"))
    orig_reg = Gemma3RotaryEmbedding.register_buffer

    def patched_reg(self, name, tensor, persistent=True):
        if name == "inv_freq":
            orig_reg(self, "full_attention_inv_freq", tensor, persistent)
            orig_reg(self, "full_attention_original_inv_freq", tensor.clone(), persistent)
        else:
            orig_reg(self, name, tensor, persistent)

    Gemma3RotaryEmbedding.register_buffer = patched_reg
    _APPLIED["gemma"] = True


# --------------------------------------------------------------------------------------------- #
# xformers -> SDPA fallback
# --------------------------------------------------------------------------------------------- #
def apply_attention_fallback() -> None:
    if _APPLIED["attention"]:
        return
    try:
        from ltx_core.model.transformer.attention import PytorchAttention, XFormersAttention
    except ImportError:
        _APPLIED["attention"] = True
        return
    xformers_call = XFormersAttention.__call__
    sdpa = PytorchAttention()
    refused: set = set()

    def call(self, q, k, v, heads, mask=None):
        variant = mask is None
        if variant not in refused:
            try:
                return xformers_call(self, q, k, v, heads, mask)
            except NotImplementedError:
                refused.add(variant)
                print(f"[stereograft:ltx23] xformers has no {'un' if variant else ''}masked kernel on this GPU; "
                      f"using PyTorch SDPA for it", flush=True)
        return sdpa(q, k, v, heads, mask)

    XFormersAttention.__call__ = call
    _APPLIED["attention"] = True


# --------------------------------------------------------------------------------------------- #
# Multi-GPU block placement
# --------------------------------------------------------------------------------------------- #
def resolve_devices(spec) -> list[torch.device]:
    """``None`` / ``"auto"`` (every visible GPU) / ``"cuda:0,cuda:1"`` -> device list."""
    if spec is None or (isinstance(spec, str) and spec.strip() in ("", "auto")):
        return [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
    parts = spec if isinstance(spec, (list, tuple)) else [p for p in spec.replace(" ", "").split(",") if p]
    out = []
    for p in parts:
        d = p if isinstance(p, torch.device) else torch.device(p if not str(p).isdigit() else f"cuda:{p}")
        out.append(torch.device(f"cuda:{d.index or 0}") if d.type == "cuda" and d.index is None else d)
    return out


def _move(obj, device):
    """Move every tensor inside ``obj`` (tensors, dataclasses, lists, tuples, dicts) to ``device``."""
    if torch.is_tensor(obj):
        return obj if obj.device == device else obj.to(device)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        changed = {}
        for f in dataclasses.fields(obj):
            if not f.init:
                continue
            value = getattr(obj, f.name)
            moved = _move(value, device)
            if moved is not value:
                changed[f.name] = moved
        return dataclasses.replace(obj, **changed) if changed else obj
    if isinstance(obj, (list, tuple)):
        moved = [_move(v, device) for v in obj]
        if all(a is b for a, b in zip(moved, obj)):
            return obj
        if isinstance(obj, tuple):
            return type(obj)(*moved) if hasattr(obj, "_fields") else tuple(moved)
        return moved
    if isinstance(obj, dict):
        moved = {k: _move(v, device) for k, v in obj.items()}
        return obj if all(moved[k] is v for k, v in obj.items()) else moved
    return obj


def plan_layer_split(num_layers: int, devices, explicit=None, head_reserve_gib: float = 12.0,
                     tail_reserve_gib: float = 3.0) -> list[int]:
    """Consecutive blocks per device, proportional to free memory (``explicit`` "21,27" overrides)."""
    n_dev = len(devices)
    if explicit:
        counts = [int(x) for x in explicit.split(",")] if isinstance(explicit, str) else list(explicit)
        if len(counts) != n_dev or sum(counts) != num_layers or min(counts) < 0:
            raise ValueError(f"layer split {counts} does not partition {num_layers} blocks over {n_dev} devices")
        return counts
    budgets = []
    for i, dev in enumerate(devices):
        free = torch.cuda.mem_get_info(dev)[0] / GIB
        budgets.append(max(free - (head_reserve_gib if i == 0 else tail_reserve_gib), 0.0))
    total = sum(budgets)
    if total <= 0:
        raise RuntimeError(f"no free GPU memory to place {num_layers} blocks on {devices}")
    exact = [num_layers * b / total for b in budgets]
    counts = [int(e) for e in exact]
    for i in sorted(range(n_dev), key=lambda j: exact[j] - counts[j], reverse=True)[: num_layers - sum(counts)]:
        counts[i] += 1
    while min(counts) == 0:
        counts[counts.index(max(counts))] -= 1
        counts[counts.index(0)] += 1
    return counts


@contextmanager
def sharded_model(model: nn.Module, layers_attr: str, devices, counts):
    """Place ``model``'s blocks over ``devices`` (non-block tensors on ``devices[0]``) and hook the boundaries."""
    layers = model
    for part in layers_attr.split("."):
        layers = getattr(layers, part)
    home = [dev for dev, c in zip(devices, counts) for _ in range(c)]
    block_ids = {id(t) for layer in layers for t in itertools.chain(layer.parameters(), layer.buffers())}
    for t in itertools.chain(model.parameters(), model.buffers()):
        if id(t) not in block_ids:
            t.data = t.data.to(devices[0])
    for layer, dev in zip(layers, home):
        for t in itertools.chain(layer.parameters(), layer.buffers()):
            t.data = t.data.to(dev)

    def pre(module, args, kwargs, *, dev):
        torch.cuda.set_device(dev)
        return _move(args, dev), _move(kwargs, dev)

    def post(module, args, kwargs, output, *, dev):
        torch.cuda.set_device(dev)
        return _move(output, dev)

    hooks = []
    for i in range(len(layers)):
        upstream = home[i - 1] if i else devices[0]
        if home[i] != upstream or home[i] != devices[0]:
            hooks.append(layers[i].register_forward_pre_hook(functools.partial(pre, dev=home[i]), with_kwargs=True))
    hooks.append(layers[-1].register_forward_hook(functools.partial(post, dev=devices[0]), with_kwargs=True))
    print("[stereograft:ltx23] transformer blocks: " + ", ".join(f"{d}: {c}" for d, c in zip(devices, counts)),
          flush=True)
    try:
        yield model
    finally:
        for h in hooks:
            h.remove()
        torch.cuda.set_device(devices[0])
        for dev in devices:
            with torch.cuda.device(dev):
                torch.cuda.synchronize()
        model.to("meta")
        for dev in devices:
            with torch.cuda.device(dev):
                torch.cuda.empty_cache()


def split_stage_class(base_cls):
    """A ``DiffusionStage`` subclass whose transformer blocks live on several GPUs."""

    class SplitDiffusionStage(base_cls):
        def configure_split(self, devices, layer_split=None):
            self._devices, self._layer_split, self._counts = list(devices), layer_split, None
            return self

        def _transformer_ctx(self, streaming_prefetch_count=None, **kwargs):
            t0 = time.time()
            model = self._build_transformer(device=torch.device("cpu"), **kwargs)
            print(f"[stereograft:ltx23] transformer built on CPU in {time.time() - t0:.0f}s", flush=True)
            if self._counts is None:       # plan once, so every pass uses the same placement
                n = len(model.velocity_model.transformer_blocks)
                self._counts = plan_layer_split(n, self._devices, explicit=self._layer_split)
            return sharded_model(model, "velocity_model.transformer_blocks", self._devices, self._counts)

    return SplitDiffusionStage
