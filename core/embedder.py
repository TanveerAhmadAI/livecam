from __future__ import annotations

from pathlib import Path

import numpy as np

from core.onnx import OnnxSession


class ArcFaceEmbedder:
    def __init__(self, model_path: str | Path, device: str = "cpu") -> None:
        self.model_path = Path(model_path)
        self.session = OnnxSession(self.model_path, device=device)

    def embed(self, face_bgr: np.ndarray) -> np.ndarray:
        # TODO: Implement ArcFace preprocessing and ONNX I/O.
        vec = np.mean(face_bgr, axis=(0, 1), dtype=np.float32)
        emb = np.pad(vec, (0, max(0, 512 - vec.shape[0])), mode="constant")[:512]
        norm = np.linalg.norm(emb) + 1e-6
        return emb / norm
