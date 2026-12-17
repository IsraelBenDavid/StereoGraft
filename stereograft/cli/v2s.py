"""``stereograft-v2s``: an existing (monocular) video -> stereo video; the input is kept as the left view.

    stereograft-v2s --config configs/wan21_v2s_paper.yaml --input clip.mp4 --out out/clip
    stereograft-v2s --config configs/ltx23_v2s_720p.yaml --input clip.mp4 --prompt "caption of the clip" --out out/clip
"""

from __future__ import annotations

from ..core.schedule import parse_schedule
from ..core.video_io import read_video, video_fps
from .common import base_parser, build_backend, build_depth, parse_with_config, write_outputs

DEFAULTS = {
    "wan21": {"width": 512, "height": 512, "num_frames": 81, "steps": 100, "schedule": "30:80:10", "invert_iters": 2},
    "ltx23": {"width": 512, "height": 512, "num_frames": 81, "steps": 100, "schedule": "30:80:10", "invert_iters": 3},
}


def main(argv=None):
    p = base_parser("StereoGraft video-to-stereo")
    p.add_argument("--input", required=False, help="input video")
    p.add_argument("--prompt", default="",
                   help="text prompt for the right view; the paper uses an empty prompt on Wan 2.1 and a caption of "
                        "the clip on LTX-2.3")
    p.add_argument("--width", type=int, default=None, help="the clip is resized to width x height")
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--num_frames", type=int, default=None, help="frames used (cut, or padded with the last frame)")
    p.add_argument("--start_frame", type=int, default=0)
    p.add_argument("--frame_stride", type=int, default=1)
    p.add_argument("--fps", type=float, default=None,
                   help="output frame rate; unset uses the input's frame rate divided by the stride")
    p.add_argument("--invert_iters", type=int, default=None, help="fixed-point iterations per inversion step")
    args = parse_with_config(p, argv)
    if not args.input:
        raise SystemExit("--input is required")
    for k, v in DEFAULTS[args.backend].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    frames = read_video(args.input, args.width, args.height, args.num_frames, start_frame=args.start_frame,
                        stride=args.frame_stride)
    if args.fps is None:
        args.fps = (video_fps(args.input) or 24.0) / max(1, args.frame_stride)

    backend = build_backend(args)
    depth = build_depth(args, backend)
    kw = dict(prompt=args.prompt, negative_prompt=args.negative_prompt, seed=args.seed, steps=args.steps,
              schedule=parse_schedule(args.schedule), max_disparity=args.max_disparity, padding=args.padding,
              invert_iters=args.invert_iters)
    if args.backend == "ltx23":
        kw["fps"] = args.fps
    result = backend.video_to_stereo(frames, depth, **kw)
    result.info.update({"input": args.input, "fps": args.fps})
    write_outputs(args.out, result, args.fps, args)


if __name__ == "__main__":
    main()
