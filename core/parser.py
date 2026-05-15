from __future__ import annotations

from pathlib import Path

import numpy as np

from core.onnx import OnnxSession


class FaceParser:
    def __init__(self, model_path: str | Path, device: str = "cpu") -> None:
        self.model_path = Path(model_path)
        self.session = OnnxSession(self.model_path, device=device)

    def parse(self, aligned_face: np.ndarray) -> np.ndarray:
        # TODO: Implement BiSeNet parsing forward pass and label decoding.
        h, w = aligned_face.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h / 2.0, w / 2.0
        r = min(h, w) * 0.45
        return (((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r).astype(np.float32)
