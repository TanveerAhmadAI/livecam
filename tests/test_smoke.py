import importlib
import unittest


MODULES = [
    "core.types",
    "core.onnx",
    "core.detector",
    "core.embedder",
    "core.landmarks",
    "core.aligner",
    "core.parser",
    "core.swapper",
    "core.blender",
    "core.restoration",
    "core.temporal",
    "core.upscaler",
    "pipeline.offline_video",
    "pipeline.realtime",
    "utils.ffmpeg",
    "utils.masks",
    "utils.color",
    "utils.video",
    "app.config",
    "app.cli",
]


class SmokeImportTest(unittest.TestCase):
    def test_imports(self) -> None:
        for name in MODULES:
            with self.subTest(module=name):
                importlib.import_module(name)
