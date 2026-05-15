# livecam (Python-only Face Swap Pipeline Skeleton)

This repository provides a high-fidelity face swapping **pipeline skeleton** for:

- Offline video processing
- Realtime webcam processing

It is designed to run with pretrained ONNX models and be extensible for production-grade integration.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
pip install -U pip
pip install -e .
```

## Model Placement

Put model files under `models/`:

- `models/insightface/scrfd.onnx`
- `models/insightface/arcface.onnx`
- `models/insightface/face_parser.onnx`
- `models/hyperswap/hyperswap_1a_256.onnx`
- `models/reswapper/reswapper_256.onnx`
- Optional stubs: `models/gfpgan/`, `models/codeformer/`, `models/realesrgan/`

If models are missing, the pipeline raises clear actionable errors showing the missing path.

## Usage

### Offline video

```bash
python -m app.cli video --input in.mp4 --source source.jpg --output out.mp4
```

### Realtime webcam

```bash
python -m app.cli webcam --source source.jpg
```

### Useful flags

- `--device {cpu,cuda}`
- `--disable-parsing`
- `--enable-restoration`
- `--enable-upscaling`
- `--enable-color-match`
- `--yaw-threshold 25`
- `--embedding-alpha 0.7 --landmarks-alpha 0.8 --mask-alpha 0.85`

## Pipeline Stages

1. Detect faces (SCRFD wrapper)
2. Analyze identity (ArcFace embedding)
3. Estimate landmarks + pose
4. Align face (2-stage placeholder)
5. Parse face mask (BiSeNet wrapper)
6. Route swapper by yaw (ReSwapper frontal, HyperSwap profile)
7. Blend with Laplacian pyramid and adaptive feather mask
8. Optional restoration routing (GFPGAN/CodeFormer stubs)
9. Optional upscaling (RealESRGAN stub)
10. Temporal smoothing (embedding/landmarks/mask + optical flow hook TODO)
11. Optional LAB color matching

## Where to Extend

- `core/detector.py`: SCRFD decode and NMS
- `core/embedder.py`: ArcFace ONNX I/O and normalization details
- `core/landmarks.py`: 68/106 landmarks + robust pose estimation
- `core/parser.py`: BiSeNet label decoding and class-specific masks
- `core/swapper.py`: model-specific input/output plumbing
- `core/restoration.py`: GFPGAN/CodeFormer policy routing
- `core/upscaler.py`: RealESRGAN integration

## Ethical & Legal Note

Use this project only with explicit consent and in compliance with applicable laws, platform policies, and privacy/identity rights. Avoid deceptive or harmful use.
