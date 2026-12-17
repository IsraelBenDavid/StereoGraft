"""Reading input clips and writing stereo outputs."""

from __future__ import annotations

import os

import numpy as np

__all__ = ["read_video", "video_fps", "write_video", "side_by_side", "anaglyph"]


def video_fps(path: str) -> float:
    """Frame rate stored in a video container (0 if unknown)."""
    import cv2

    cap = cv2.VideoCapture(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    return fps


def read_video(path: str, width: int, height: int, num_frames: int | None = None, start_frame: int = 0,
               stride: int = 1) -> np.ndarray:
    """Load a clip as ``(F, height, width, 3)`` uint8 RGB.

    Frames are resized with area interpolation when their size differs. With ``num_frames`` the clip is
    cut to that length, or padded by repeating its last frame.
    """
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"could not open {path}")
    stride = max(1, int(stride))
    frames, idx = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if idx < start_frame or (idx - start_frame) % stride:
            idx += 1
            continue
        idx += 1
        fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        if (fr.shape[1], fr.shape[0]) != (width, height):
            fr = cv2.resize(fr, (width, height), interpolation=cv2.INTER_AREA)
        frames.append(fr.astype(np.uint8))
        if num_frames and len(frames) >= num_frames:
            break
    cap.release()
    if not frames:
        raise ValueError(f"{path} yielded no frames")
    if num_frames:
        while len(frames) < num_frames:
            frames.append(frames[-1])
        frames = frames[:num_frames]
    return np.stack(frames, axis=0)


def write_video(frames, path: str, fps: float, quality: int = 8) -> str:
    """Write ``(F, H, W, 3)`` uint8 frames to an H.264 mp4 (written to a temporary name, then renamed)."""
    import imageio

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    frames = np.asarray(frames).astype(np.uint8)
    root, ext = os.path.splitext(path)
    tmp = f"{root}.part.{os.getpid()}{ext or '.mp4'}"
    with imageio.get_writer(tmp, fps=int(round(fps)), quality=quality, macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(frame)
    os.replace(tmp, path)
    return path


def side_by_side(left, right) -> np.ndarray:
    """``[left | right]`` along the width (cross-eyed viewing: swap the arguments)."""
    return np.concatenate([np.asarray(left), np.asarray(right)], axis=2)


def anaglyph(left, right) -> np.ndarray:
    """Red-cyan anaglyph: red channel from the left view, green and blue from the right."""
    left, right = np.asarray(left), np.asarray(right)
    return np.stack([left[..., 0], right[..., 1], right[..., 2]], axis=-1)
