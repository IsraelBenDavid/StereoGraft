"""Argument parsing shared by ``stereograft-t2s`` and ``stereograft-v2s``.

Every CLI flag can also be set in a YAML file passed with ``--config`` (same key names, without the leading
dashes); flags given on the command line override the file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

__all__ = ["base_parser", "parse_with_config", "build_backend", "build_depth", "write_outputs", "float_list"]


def float_list(spec) -> list[float]:
    if isinstance(spec, (int, float)):
        return [float(spec)]
    if isinstance(spec, (list, tuple)):
        return [float(x) for x in spec]
    return [float(x) for x in str(spec).replace(" ", "").split(",") if x]


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--config", help="YAML file with default values for any flag below")
    p.add_argument("--backend", choices=["wan21", "ltx23"], default="wan21")
    p.add_argument("--out", required=False, help="output directory")
    g = p.add_argument_group("sampling")
    g.add_argument("--negative_prompt", default=None, help="unset uses the backbone's own default negative prompt")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--steps", type=int, default=None)
    g.add_argument("--schedule", default=None,
                   help="warp steps r0,r1,...,rm (branch at r0, refreshes after); also start:stop:step")
    g.add_argument("--max_disparity", default="32",
                   help="d_max in output pixels (disparity of the nearest surface); a comma list gives one right "
                        "view per value from the same left view")
    g.add_argument("--padding", type=int, default=1, help="P: cells grown to the right of every hole at refreshes")
    g = p.add_argument_group("depth")
    g.add_argument("--depth_model", default="depth-anything/da3-large")
    g.add_argument("--depth_process_res", type=int, default=504)
    g = p.add_argument_group("Wan 2.1")
    g.add_argument("--model_id", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    g.add_argument("--guidance_scale", type=float, default=5.0)
    g.add_argument("--flow_shift", type=float, default=None,
                   help="override the scheduler's shift; unset keeps the shipped value")
    g.add_argument("--offload_decode", action="store_true",
                   help="park the transformer and depth model on the CPU during VAE decodes (saves memory)")
    g.add_argument("--two_gpu", action="store_true",
                   help="CFG-parallel transformer + split VAE decoder over cuda:0 and cuda:1")
    g = p.add_argument_group("LTX-2.3")
    g.add_argument("--checkpoint", default=None,
                   help="local ltx-2.3-22b-dev.safetensors; unset downloads it from the Hub")
    g.add_argument("--gemma_root", default=None,
                   help="local google/gemma-3-12b-it directory; unset downloads it from the Hub")
    g.add_argument("--devices", default="auto", help="GPUs to spread the transformer over, e.g. cuda:0,cuda:1")
    g.add_argument("--layer_split", default=None, help="explicit block counts per GPU, e.g. 20,28")
    g = p.add_argument_group("output")
    g.add_argument("--save_sbs", action="store_true", help="also write a side-by-side [left | right] video")
    g.add_argument("--save_anaglyph", action="store_true", help="also write a red-cyan anaglyph video")
    return p


def parse_with_config(p: argparse.ArgumentParser, argv=None):
    argv = sys.argv[1:] if argv is None else argv
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    known, _ = pre.parse_known_args(argv)
    if known.config:
        import yaml

        with open(known.config) as fh:
            cfg = yaml.safe_load(fh) or {}
        valid = {a.dest for a in p._actions}
        unknown = sorted(set(cfg) - valid)
        if unknown:
            raise SystemExit(f"{known.config}: unknown keys {unknown}")
        p.set_defaults(**cfg)
    args = p.parse_args(argv)
    if args.out is None:
        raise SystemExit("--out is required")
    args.max_disparity = float_list(args.max_disparity)
    return args


def build_backend(args):
    from ..backends import load_backend

    if args.backend == "wan21":
        return load_backend("wan21", model_id=args.model_id, guidance_scale=args.guidance_scale,
                            flow_shift=args.flow_shift, offload_decode=args.offload_decode, two_gpu=args.two_gpu)
    return load_backend("ltx23", checkpoint=args.checkpoint, gemma_root=args.gemma_root, devices=args.devices,
                        layer_split=args.layer_split)


def build_depth(args, backend):
    from ..core.depth import DepthEstimator

    depth = DepthEstimator(args.depth_model, device="cuda", process_res=args.depth_process_res)
    if getattr(backend, "offload_decode", False):
        backend._parked.append(depth.module)
    return depth


def write_outputs(out_dir: str, result, fps: float, args):
    """``left.mp4``, ``d<D>/right.mp4`` per disparity (+ optional ``sbs.mp4`` / ``anaglyph.mp4``), ``info.json``."""
    from ..core.video_io import anaglyph, side_by_side, write_video

    os.makedirs(out_dir, exist_ok=True)
    write_video(result.left, os.path.join(out_dir, "left.mp4"), fps)
    for d, right in result.rights.items():
        sub = os.path.join(out_dir, f"d{d:g}".replace(".", "p"))
        write_video(right, os.path.join(sub, "right.mp4"), fps)
        if args.save_sbs:
            write_video(side_by_side(result.left, right), os.path.join(sub, "sbs.mp4"), fps)
        if args.save_anaglyph:
            write_video(anaglyph(result.left, right), os.path.join(sub, "anaglyph.mp4"), fps)
    with open(os.path.join(out_dir, "info.json"), "w") as fh:
        json.dump(result.info, fh, indent=1, ensure_ascii=False)
    print(f"[stereograft] wrote {out_dir}", flush=True)
