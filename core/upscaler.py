from __future__ import annotations

import numpy as np


class RealESRGANUpscaler:
    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled

    def upscale(self, frame_bgr: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return frame_bgr
        # TODO: call RealESRGAN model.
        return frame_bgr
