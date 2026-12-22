# EyeROV Activity Classifier (Standing vs. Walking)

End-to-end Computer Vision pipeline for classifying human activity into **Standing (Static)** and **Walking** using transfer learning with **MobileNetV2** and real-time **OpenCV** video stream inference with temporal probability smoothing. Built for the **EyeROV AI/ML Internship Assessment**.

## Problem Statement

Develop a deep learning model to classify human activity into two categories: **Standing (Static)** and **Walking**, trained on a balanced dataset (~100 images per class) and demonstrated on a real-time video stream.

## Project Structure

```text
eyerov-activity-classifier/
├── data/
│   ├── raw/{standing,walking}/           # Downloaded CC-licensed images (gitignored)
│   └── split/{train,val}/{standing,walking}/  # 80/20 stratified split (gitignored)
├── models/
│   ├── best_model.pth                    # Best MobileNetV2 checkpoint
│   └── class_names.json                  # Class index mapping
├── outputs/
│   ├── training_curves.png               # Train vs. val loss & accuracy
│   ├── confusion_matrix.png              # Validation confusion matrix
│   ├── evaluation_report.json            # Per-class & macro metrics
│   └── output_demo.mp4                   # Annotated video inference demo
├── scripts/
│   ├── download_data.py                  # Automated Wikimedia Commons + fallback video script
│   ├── prepare_dataset.py                # Integrity check, perceptual dedupe, balanced 80/20 split
│   ├── train.py                          # MobileNetV2 transfer learning & evaluation
│   └── inference_video.py                # OpenCV real-time inference with temporal smoothing
├── .gitignore
├── requirements.txt
└── README.md
```

## Automated Dataset Pipeline & Leakage Prevention

1. **Acquisition (`scripts/download_data.py`)**: Automatically queries the **Wikimedia Commons API** for CC-licensed photos across diverse `standing` and `walking` queries with zero paid APIs. Enforces cross-class URL and MD5 deduplication at download time.
2. **Cleanup & Splitting (`scripts/prepare_dataset.py`)**: Removes corrupt, tiny (`<100x100`), non-RGB-convertible, and perceptually duplicate images (`imagehash.phash`, Hamming distance `<= 4`) **across both classes** to prevent cross-class leakage.
   - An initial `icrawler` Bing crawl returned 48 identical MD5 images across both classes; switching to Wikimedia Commons with cross-class deduplication eliminated that leakage completely.
3. **Final Balanced Dataset Counts (seed=42)**:
   - `train`: 66 `standing`, 66 `walking` (**132 total**)
   - `val`: 16 `standing`, 16 `walking` (**32 total**)
   - **Total**: **164** unique, verified RGB images

## Model Rationale: MobileNetV2

**MobileNetV2** was chosen for its inverted residual blocks and depthwise separable convolutions, making it lightweight (`best_model.pth` is **8.72 MB**) and well-suited for edge/robotics real-time video streams such as EyeROV surface/underwater platforms.

- Frozen pretrained ImageNet backbone (`--unfreeze_last_n` supported for fine-tuning)
- Classifier head: `Dropout(0.3) + Linear(in_features, 2)`
- Optimizer: `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), `CosineAnnealingLR`, early stopping (`patience=5`)
- Augmentations (train): `RandomResizedCrop(224)`, `RandomHorizontalFlip()`, `RandomRotation(10)`, `ColorJitter(0.2, 0.2)`

## Actual Validation Results

From [`outputs/evaluation_report.json`](outputs/evaluation_report.json) (best checkpoint selected by macro F1, early stopping at epoch 9 on CPU):

| Metric | Standing | Walking | Macro Avg |
| :--- | :---: | :---: | :---: |
| **Precision** | 0.9375 | 0.9375 | **0.9375** |
| **Recall** | 0.9375 | 0.9375 | **0.9375** |
| **F1-score** | 0.9375 | 0.9375 | **0.9375** |
| **Support** | 16 | 16 | 32 |

- **Validation Accuracy**: **93.75%**
- **Validation Loss**: **0.3830**

![Training Curves](outputs/training_curves.png)

![Confusion Matrix](outputs/confusion_matrix.png)

## Real-Time Video Inference & Temporal Smoothing

`scripts/inference_video.py` runs frame-by-frame inference and averages softmax probabilities across a sliding `collections.deque(maxlen=smooth_window)` (default `12`) to prevent frame-to-frame flicker. It overlays a color-coded class banner, smoothed confidence %, live FPS, and frame timestamp.

**Demo Run (`data/test_video.mp4` -> `outputs/output_demo.mp4`):**
- **Total Frames**: 296
- **Average Inference FPS (CPU)**: **52.14 FPS**
- **Class Distribution**: Standing `115 frames (38.9%)`, Walking `181 frames (61.1%)`

## How to Run (PowerShell)

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset & build test video
python scripts/download_data.py --skip-video
python scripts/prepare_dataset.py
python scripts/download_data.py --fallback-video-only

# 3. Train MobileNetV2
python scripts/train.py --epochs 15 --batch_size 16 --lr 1e-3 --patience 5

# 4. Run video inference (use --source 0 for webcam)
python scripts/inference_video.py --source data/test_video.mp4 --output outputs/output_demo.mp4 --smooth_window 12
```

## Limitations & Future Improvements

- **Single-frame spatial features**: Frame-level CNNs distinguish posture well, but struggle with ambiguous mid-stride frames.
- **Small dataset**: 164 balanced images provide a strong proof of concept; expanding with multi-angle maritime/shoreline footage would improve generalization.
- **Future upgrades**:
  - Replace/augment frame classifier with **YOLOv8-pose** or **MediaPipe Pose** keypoints for explicit joint-angle and stride-velocity features.
  - Add temporal sequence modeling (**LSTM** / **3D-CNN** / **Video Transformer**) for motion-aware action recognition.
  - Export to **ONNX / TensorRT** for deployment on embedded Jetson/edge hardware.
