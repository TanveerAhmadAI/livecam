from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class FacePacket:
    bbox: tuple[int, int, int, int]
    score: float
    kps5: np.ndarray | None = None
    landmarks: np.ndarray | None = None
    yaw_pitch_roll: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quality: float = 0.0
    embedding: np.ndarray | None = None
    similarity: float = 0.0
    mask: np.ndarray | None = None
    aligned_face: np.ndarray | None = None
    swapped_face: np.ndarray | None = None


@dataclass
class FramePacket:
    frame_bgr: np.ndarray
    frame_idx: int
    timestamp: float
    faces: list[FacePacket] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TemporalState:
    embedding_ema: np.ndarray | None = None
    landmarks_ema: np.ndarray | None = None
    mask_ema: np.ndarray | None = None
    previous_frame: np.ndarray | None = None
