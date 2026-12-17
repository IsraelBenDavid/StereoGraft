"""``stereograft-t2s``: text -> stereo video.

    stereograft-t2s --config configs/wan21_t2s_paper.yaml --prompt "A red fox ..." --out out/fox
    stereograft-t2s --config configs/ltx23_t2s_1080p.yaml --prompt_file prompts.txt --out out/ltx
"""

from __future__ import annotations

import os
import re

from ..core.schedule import parse_schedule
from .common import base_parser, build_backend, build_depth, parse_with_config, write_outputs

# backbone defaults (the paper's settings)
DEFAULTS = {
    "wan21": {"width": 832, "height": 480, "num_frames": 81, "fps": 16, "steps": 50, "schedule": "5,10,15,20"},
    "ltx23": {"width": 768, "height": 512, "num_frames": 49, "fps": 24, "steps": 50, "schedule": "10:35:5"},
}


def _slug(text: str, i: int) -> str:
    words = re.sub(r"[^a-z0-9 ]+", "", text.lower()).split()[:6]
    return f"{i:03d}_" + ("_".join(words) or "prompt")


def main(argv=None):
    p = base_parser("StereoGraft text-to-stereo")
    p.add_argument("--prompt", default=None)
    p.add_argument("--prompt_file", default=None, help="one prompt per line (outputs in <out>/<NNN_words>/)")
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--num_frames", type=int, default=None)
    p.add_argument("--fps", type=float, default=None)
    args = parse_with_config(p, argv)
    for k, v in DEFAULTS[args.backend].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.prompt_file:
        with open(args.prompt_file) as fh:
            prompts = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
        jobs = [(p_, os.path.join(args.out, _slug(p_, i))) for i, p_ in enumerate(prompts)]
    elif args.prompt:
        jobs = [(args.prompt, args.out)]
    else:
        raise SystemExit("give --prompt or --prompt_file")

    backend = build_backend(args)
    depth = build_depth(args, backend)
    kw = dict(negative_prompt=args.negative_prompt, seed=args.seed, height=args.height, width=args.width,
              num_frames=args.num_frames, steps=args.steps, schedule=parse_schedule(args.schedule),
              max_disparity=args.max_disparity, padding=args.padding)
    if args.backend == "ltx23":
        kw["fps"] = args.fps
    for prompt, out in jobs:
        if os.path.exists(os.path.join(out, "info.json")):
            print(f"[stereograft] {out} exists, skipping", flush=True)
            continue
        result = backend.text_to_stereo(prompt, depth, **kw)
        result.info["fps"] = args.fps
        write_outputs(out, result, args.fps, args)


if __name__ == "__main__":
    main()
