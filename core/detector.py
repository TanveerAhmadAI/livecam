from __future__ import annotations

from pathlib import Path

import numpy as np

from core.onnx import OnnxSession
from core.types import FacePacket


class SCRFDDetector:
    def __init__(self, model_path: str | Path, device: str = "cpu") -> None:
        self.model_path = Path(model_path)
        self.session = OnnxSession(self.model_path, device=device)

    def detect(self, frame_bgr: np.ndarray) -> list[FacePacket]:
        # TODO: Implement SCRFD preprocessing and decode.
        # Stub fallback: treat entire frame as a single face candidate for skeleton flow.
        h, w = frame_bgr.shape[:2]
        return [FacePacket(bbox=(0, 0, w, h), score=0.1)]
