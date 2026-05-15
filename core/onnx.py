from __future__ import annotations

from pathlib import Path
from typing import Any


def _require_onnxruntime():
    try:
        import onnxruntime as ort
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "onnxruntime is required. Install dependencies with `pip install -e .`"
        ) from exc
    return ort


def choose_providers(device: str = "cpu") -> list[str]:
    ort = _require_onnxruntime()
    available = set(ort.get_available_providers())
    if device.lower() == "cuda" and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class OnnxSession:
    def __init__(self, model_path: str | Path, device: str = "cpu") -> None:
        self.model_path = Path(model_path)
        self.device = device
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Missing model: {self.model_path}. Place required model files under models/."
            )
        ort = _require_onnxruntime()
        self.providers = choose_providers(device)
        self.session = ort.InferenceSession(str(self.model_path), providers=self.providers)

    def run(self, output_names: list[str] | None, feeds: dict[str, Any]) -> list[Any]:
        return self.session.run(output_names, feeds)
