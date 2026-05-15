from __future__ import annotations

from pathlib import Path


def open_video_capture(path: str | Path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video input: {path}")
    return cap


def make_video_writer(path: str | Path, fps: float, frame_size: tuple[int, int]):
    import cv2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, frame_size)
    if not writer.isOpened():
        raise RuntimeError(f"Unable to create video writer: {path}")
    return writer
