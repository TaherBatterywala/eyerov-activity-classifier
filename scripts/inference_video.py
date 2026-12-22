"""Real-time OpenCV video inference with temporal probability smoothing."""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = ROOT / "models" / "best_model.pth"
DEFAULT_CLASSES = ROOT / "models" / "class_names.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "output_demo.mp4"


def load_model(weights_path: Path, num_classes: int, device: torch.device) -> nn.Module:
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def draw_overlay(
    frame: np.ndarray,
    label: str,
    confidence: float,
    fps: float,
    timestamp_sec: float,
) -> np.ndarray:
    h, w = frame.shape[:2]
    is_walking = label.lower() == "walking"
    # BGR: green for Standing, orange/red-ish for Walking
    color = (30, 140, 255) if is_walking else (40, 180, 70)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 64), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv2.rectangle(frame, (0, 0), (10, 64), color, -1)

    text_main = f"{label.capitalize()}  {confidence * 100:.1f}%"
    cv2.putText(frame, text_main, (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)

    meta = f"FPS: {fps:.1f} | Time: {timestamp_sec:05.1f}s"
    text_size = cv2.getTextSize(meta, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
    cv2.putText(
        frame,
        meta,
        (max(20, w - text_size[0] - 18), 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Video inference for activity classifier")
    parser.add_argument("--source", type=str, default=str(ROOT / "data" / "test_video.mp4"))
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--classes", type=str, default=str(DEFAULT_CLASSES))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--smooth_window", type=int, default=12)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    # Prevent OpenCV + PyTorch OpenMP thread-pool contention on CPU
    cv2.setNumThreads(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.classes, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    model = load_model(Path(args.weights), len(class_names), device)
    # Warm up inference runtime so initial kernel allocation doesn't skew FPS
    with torch.inference_mode():
        _ = model(torch.zeros(1, 3, 224, 224, device=device))
    tfm = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    source = 0 if args.source == "0" else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if src_fps <= 0 or src_fps > 120:
        src_fps = 25.0

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, src_fps, (width, height))

    prob_buffer: deque[np.ndarray] = deque(maxlen=max(1, args.smooth_window))
    counts = {c: 0 for c in class_names}
    total_frames = 0
    total_infer_time = 0.0

    print(f"[inference] Running on {args.source} | device={device} | smooth_window={args.smooth_window}")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = tfm(Image.fromarray(rgb)).unsqueeze(0).to(device)
        with torch.inference_mode():
            probs = torch.softmax(model(tensor), dim=1).squeeze(0).cpu().numpy()
        elapsed = time.perf_counter() - t0
        total_infer_time += elapsed

        prob_buffer.append(probs)
        avg_probs = np.mean(prob_buffer, axis=0)
        pred_idx = int(np.argmax(avg_probs))
        pred_label = class_names[pred_idx]
        conf = float(avg_probs[pred_idx])
        counts[pred_label] += 1

        total_frames += 1
        avg_fps = total_frames / max(1e-6, total_infer_time)
        ts = total_frames / src_fps

        annotated = draw_overlay(frame, pred_label, conf, avg_fps, ts)
        writer.write(annotated)

        if args.show:
            cv2.imshow("EyeROV Activity Classifier", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    avg_fps = total_frames / max(1e-6, total_infer_time)
    print("\n=== Inference Summary ===")
    print(f"  Output video : {out_path}")
    print(f"  Total frames : {total_frames}")
    print(f"  Average FPS  : {avg_fps:.2f}")
    for cls, cnt in counts.items():
        pct = 100.0 * cnt / max(1, total_frames)
        print(f"  {cls.capitalize():10s}: {cnt} frames ({pct:.1f}%)")


if __name__ == "__main__":
    main()
