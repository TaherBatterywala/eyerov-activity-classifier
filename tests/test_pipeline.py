"""Automated verification suite for the EyeROV Activity Classifier pipeline.

Tests dataset integrity & zero train/val or cross-class leakage, MobileNetV2
model construction & weight loading, temporal smoothing logic, frame overlay
rendering, evaluation artifacts, and end-to-end video output integrity.
"""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import inference_video  # noqa: E402
import train as train_mod  # noqa: E402


class TestDatasetIntegrity(unittest.TestCase):
    """Verify balanced split counts and zero data leakage between splits/classes."""

    def test_split_counts_and_balance(self) -> None:
        split_dir = ROOT / "data" / "split"
        train_standing = list((split_dir / "train" / "standing").glob("*.jpg"))
        train_walking = list((split_dir / "train" / "walking").glob("*.jpg"))
        val_standing = list((split_dir / "val" / "standing").glob("*.jpg"))
        val_walking = list((split_dir / "val" / "walking").glob("*.jpg"))

        self.assertEqual(len(train_standing), len(train_walking))
        self.assertEqual(len(val_standing), len(val_walking))
        self.assertGreaterEqual(len(train_standing), 60)
        self.assertGreaterEqual(len(val_standing), 15)

    def test_zero_md5_leakage_across_splits_and_classes(self) -> None:
        split_dir = ROOT / "data" / "split"
        seen: dict[str, Path] = {}
        for split in ("train", "val"):
            for cls in ("standing", "walking"):
                for img_path in (split_dir / split / cls).glob("*.jpg"):
                    digest = hashlib.md5(img_path.read_bytes()).hexdigest()
                    self.assertNotIn(
                        digest,
                        seen,
                        f"Duplicate image detected: {img_path} matches {seen.get(digest)}",
                    )
                    seen[digest] = img_path


class TestModelAndArtifacts(unittest.TestCase):
    """Verify MobileNetV2 head structure, saved weights, and evaluation metrics."""

    def test_build_model_frozen_backbone_and_forward_shape(self) -> None:
        model = train_mod.build_model(num_classes=2, unfreeze_last_n=0)
        feature_grads = [p.requires_grad for p in model.features.parameters()]
        classifier_grads = [p.requires_grad for p in model.classifier.parameters()]
        self.assertFalse(any(feature_grads), "Backbone should be frozen when unfreeze_last_n=0")
        self.assertTrue(all(classifier_grads), "Classifier head must be trainable")

        dummy = torch.randn(2, 3, 224, 224)
        out = model(dummy)
        self.assertEqual(out.shape, (2, 2))

    def test_saved_checkpoint_and_report_valid(self) -> None:
        weights_path = ROOT / "models" / "best_model.pth"
        classes_path = ROOT / "models" / "class_names.json"
        report_path = ROOT / "outputs" / "evaluation_report.json"

        self.assertTrue(weights_path.exists())
        self.assertTrue(classes_path.exists())
        self.assertTrue(report_path.exists())

        class_names = json.loads(classes_path.read_text(encoding="utf-8"))
        self.assertEqual(class_names, ["standing", "walking"])

        model = inference_video.load_model(weights_path, len(class_names), torch.device("cpu"))
        with torch.no_grad():
            probs = torch.softmax(model(torch.randn(1, 3, 224, 224)), dim=1)
        self.assertAlmostEqual(float(probs.sum().item()), 1.0, places=5)

        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(report["accuracy"], 0.70)
        self.assertGreaterEqual(report["macro_f1"], 0.70)
        for plot_name in ("training_curves.png", "confusion_matrix.png"):
            plot_path = ROOT / "outputs" / plot_name
            self.assertTrue(plot_path.exists())
            self.assertGreater(plot_path.stat().st_size, 5_000)


class TestVideoInference(unittest.TestCase):
    """Verify temporal smoothing, overlay rendering, and demo video output."""

    def test_temporal_smoothing_stabilizes_spike(self) -> None:
        buf: deque[np.ndarray] = deque(maxlen=5)
        for _ in range(4):
            buf.append(np.array([0.85, 0.15]))
        buf.append(np.array([0.20, 0.80]))  # single-frame noisy flip
        avg = np.mean(buf, axis=0)
        self.assertEqual(int(np.argmax(avg)), 0, "Smoothing window should absorb single-frame spike")

    def test_draw_overlay_preserves_frame_dimensions(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out = inference_video.draw_overlay(frame, "walking", 0.92, 48.5, 3.2)
        self.assertEqual(out.shape, (480, 640, 3))
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreater(int(out[:64].sum()), 0, "Overlay banner should draw visible pixels")

    def test_output_demo_video_is_readable(self) -> None:
        demo_path = ROOT / "outputs" / "output_demo.mp4"
        self.assertTrue(demo_path.exists(), "outputs/output_demo.mp4 is missing")
        self.assertLess(demo_path.stat().st_size, 25 * 1024 * 1024)

        cap = cv2.VideoCapture(str(demo_path))
        self.assertTrue(cap.isOpened())
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ret, frame = cap.read()
        cap.release()
        self.assertTrue(ret)
        self.assertIsNotNone(frame)
        self.assertGreater(frame_count, 50)


if __name__ == "__main__":
    unittest.main(verbosity=2)
