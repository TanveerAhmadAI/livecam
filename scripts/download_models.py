from __future__ import annotations

from pathlib import Path


PLACEHOLDER_MODELS = {
    "models/insightface/scrfd.onnx": "SCRFD detector",
    "models/insightface/arcface.onnx": "ArcFace embedder",
    "models/insightface/face_parser.onnx": "BiSeNet face parser",
    "models/hyperswap/hyperswap_1a_256.onnx": "HyperSwap",
    "models/reswapper/reswapper_256.onnx": "ReSwapper",
}


def main() -> None:
    print("Model download helper placeholder.")
    print("Add your own authenticated model download logic here.")
    for rel, name in PLACEHOLDER_MODELS.items():
        print(f"- {name}: {Path(rel)}")


if __name__ == "__main__":
    main()
