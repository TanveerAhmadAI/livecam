from __future__ import annotations

from pathlib import Path

import numpy as np

from core.onnx import OnnxSession


class BaseSwapper:
    def __init__(self, model_path: str | Path, device: str = "cpu") -> None:
        self.model_path = Path(model_path)
        self.session = OnnxSession(self.model_path, device=device)

    def swap(self, source_face: np.ndarray, target_face: np.ndarray) -> np.ndarray:
        # TODO: Implement model-specific ONNX input/output mapping.
        alpha = 0.6
        return np.clip(alpha * source_face + (1.0 - alpha) * target_face, 0, 255).astype(np.uint8)


class SwapRouter:
    def __init__(self, frontal_swapper: BaseSwapper, profile_swapper: BaseSwapper, yaw_threshold: float = 25.0) -> None:
        self.frontal_swapper = frontal_swapper
        self.profile_swapper = profile_swapper
        self.yaw_threshold = yaw_threshold

    def choose(self, yaw: float) -> BaseSwapper:
        return self.profile_swapper if abs(yaw) >= self.yaw_threshold else self.frontal_swapper
