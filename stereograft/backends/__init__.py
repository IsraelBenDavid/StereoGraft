"""Video backbones. Each backend exposes ``text_to_stereo`` and ``video_to_stereo``."""

from __future__ import annotations

__all__ = ["load_backend", "BACKENDS"]

BACKENDS = ("wan21", "ltx23")


def load_backend(name: str, **kw):
    """Build a backend by name. Keyword arguments are backend-specific (see the CLI's ``--help``)."""
    if name == "wan21":
        from .wan21 import Wan21Backend

        two_gpu = kw.pop("two_gpu", False)
        backend = Wan21Backend(**kw)
        if two_gpu:
            from .wan21_two_gpu import enable_two_gpu

            enable_two_gpu(backend)
        return backend
    if name == "ltx23":
        from .ltx23 import LTX23Backend

        return LTX23Backend(**kw)
    raise ValueError(f"unknown backend {name!r}; choose one of {BACKENDS}")
