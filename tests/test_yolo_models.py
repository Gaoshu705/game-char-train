"""离线验证模型选择、文件解析和训练参数传递。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml
from ultralytics.nn.tasks import guess_model_task, yaml_model_load
from ultralytics.utils.downloads import GITHUB_ASSETS_NAMES

from src.train import train
from src.yolo_models import MODEL_SIZES, PRESETS, configured_model, preset_file, resolve_model


class ModelSelectionTests(unittest.TestCase):
    def test_presets_match_detection_models(self):
        for version, sizes in MODEL_SIZES.items():
            for size in sizes:
                with self.subTest(version=version, size=size):
                    weights = preset_file(version, size, True)
                    architecture = preset_file(version, size, False)
                    self.assertIn(weights, GITHUB_ASSETS_NAMES)
                    self.assertEqual(PRESETS[weights], (version, size, True))
                    self.assertEqual(PRESETS[architecture], (version, size, False))
                    cfg = yaml_model_load(architecture)
                    self.assertEqual(guess_model_task(cfg), "detect")
                    if "scales" in cfg:
                        self.assertIn(size, cfg["scales"])

    def test_size_and_pretraining(self):
        self.assertEqual(preset_file("YOLOv5u", "s", True), "yolov5su.pt")
        self.assertEqual(preset_file("YOLOv10", "b", True), "yolov10b.pt")
        self.assertEqual(configured_model({"model": "yolov5su.pt", "pretrained": False}), "yolov5s.yaml")
        with self.assertRaises(ValueError):
            preset_file("YOLOv9", "n", True)

    def test_local_files_and_download_location(self):
        with TemporaryDirectory() as folder, patch("src.utils.PROJECT_ROOT", Path(folder)):
            root = Path(folder)
            self.assertEqual(resolve_model("yolo11s.pt"), str(root / "models/yolo11s.pt"))
            self.assertEqual(resolve_model("yolo11s.yaml"), "yolo11s.yaml")
            for name in ("yolo11s.pt", "best.pt", "custom.yaml"):
                (root / name).touch()
                self.assertEqual(resolve_model(name), str(root / name))
            with self.assertRaises(FileNotFoundError):
                resolve_model("missing/best.pt")
            with self.assertRaises(ValueError):
                resolve_model("best.onnx")

    @patch("src.train.setup_logging")
    @patch("src.train.YOLO")
    def test_override_ignores_resume_and_leaves_config_intact(self, yolo, _logging):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = root / "train.yaml"
            data = root / "dataset.yaml"
            data.write_text("nc: 1\n", encoding="utf-8")
            checkpoint = root / "last.pt"
            checkpoint.touch()
            original = yaml.safe_dump({"model": "yolov8n.pt", "data": str(data),
                                       "resume": str(checkpoint), "pretrained": "old.pt"})
            cfg.write_text(original, encoding="utf-8")
            yolo.return_value.task = "detect"
            yolo.return_value.train.return_value.save_dir = root
            yolo.return_value.train.return_value.box = unittest.mock.Mock(map50=0.8, map=0.5)

            train(str(cfg), model="yolo26n.yaml")
            yolo.assert_called_once_with("yolo26n.yaml")
            args = yolo.return_value.train.call_args.kwargs
            self.assertFalse(args["resume"])
            self.assertFalse(args["pretrained"])
            self.assertEqual(cfg.read_text(encoding="utf-8"), original)

            train(str(cfg))
            yolo.assert_called_with(str(checkpoint))
            self.assertTrue(yolo.return_value.train.call_args.kwargs["resume"])
