# EyeROV Activity Classifier (Standing vs. Walking)

End-to-end Computer Vision pipeline for classifying human activity into **Standing (Static)** and **Walking** using transfer learning with **MobileNetV2** and real-time **OpenCV** video stream inference with temporal probability smoothing. Built for the **EyeROV AI/ML Internship Assessment**.

## Problem Statement

Develop a deep learning model to classify human activity into two categories: **Standing (Static)** and **Walking**, trained on a balanced dataset (~100 images per class) and demonstrated on a real-time video stream.

## Pipeline Architecture

```mermaid
flowchart LR
    A["Wikimedia Commons API<br/>(CC-licensed images)"] --> B["download_data.py<br/>Title filter + MD5 dedupe"]
    B --> C["prepare_dataset.py<br/>PIL verify + pHash dedupe<br/>80/20 stratified split"]
    C --> D["train.py<br/>MobileNetV2 (last 3 blocks)<br/>AdamW + CosineAnnealingLR"]
    D --> E["models/best_model.pth<br/>models/class_names.json"]
    D --> F["outputs/evaluation_report.json<br/>training_curves.png & confusion_matrix.png"]
    C --> G["inference_video.py<br/>cv2.setNumThreads(1) + deque(12)<br/>47.41 FPS CPU"]
    H["data/test_video.mp4<br/>(OpenCV vtest.avi 25s street clip)"] --> G
    G --> I["outputs/output_demo.mp4"]
```

## Project Structure

```text
eyerov-activity-classifier/
├── data/
│   ├── raw/{standing,walking}/              # Downloaded CC-licensed images (gitignored)
│   └── split/{train,val}/{standing,walking}/ # 80/20 stratified split (gitignored)
├── models/
│   ├── best_model.pth                       # Best MobileNetV2 checkpoint (8.72 MB)
│   └── class_names.json                     # Class index mapping
├── outputs/
│   ├── training_curves.png                  # Train vs. val loss & accuracy
│   ├── confusion_matrix.png                 # Validation confusion matrix
│   ├── evaluation_report.json               # Per-class & macro metrics
│   └── output_demo.mp4                      # Annotated video inference demo (6.68 MB)
├── scripts/
│   ├── download_data.py                     # Automated Wikimedia + street test clip script
│   ├── prepare_dataset.py                   # Integrity check, pHash dedupe, 80/20 split
│   ├── train.py                             # MobileNetV2 transfer learning & evaluation
│   └── inference_video.py                   # OpenCV real-time inference + temporal smoothing
├── tests/
│   └── test_pipeline.py                     # 7 automated verification tests
├── .gitignore
├── requirements.txt
└── README.md
```

## Automated Dataset Pipeline & Leakage Prevention

1. **Acquisition (`scripts/download_data.py`)**: Automatically queries curated SFW **Wikimedia Commons categories** (`Category:People_standing`, `Category:Pedestrians`, `Category:People_walking_on_roads`, `Category:People_walking_on_sidewalks`, etc.) with zero paid APIs. Inspects every file's title and Wikimedia categories against a strict SFW/non-photo blocklist and enforces cross-class URL and MD5 deduplication at download time.
2. **Cleanup & Splitting (`scripts/prepare_dataset.py`)**: Removes corrupt, tiny (`<100x100`), non-RGB-convertible, and perceptually duplicate images (`imagehash.phash`, Hamming distance `<= 4`) **across both classes** to prevent cross-class or train/val leakage.
   - An initial `icrawler` Bing crawl returned 48 identical MD5 images across both classes, and generic text search returned unwanted archival/non-street noise; switching to curated SFW Wikimedia Commons categories with category-level filtering + MD5/pHash deduplication eliminated both issues completely.
3. **Final Balanced Dataset Counts (`seed=42`)**:
   - Raw cleaned pool: `130` standing (`dup=0`), `130` walking (`dup=0`), `corrupt=0`, `small=0`
   - `train`: `80` standing, `80` walking (**160 total**)
   - `val`: `20` standing, `20` walking (**40 total**)
   - **Total**: **200** unique, verified SFW RGB images (**100 per class**)

## Model Rationale: MobileNetV2

**MobileNetV2** was selected for its inverted residual blocks and depthwise separable convolutions, keeping the serialized model lightweight (**8.72 MB**) and capable of real-time inference on CPU or edge robotics hardware (e.g., EyeROV surface/underwater platforms).

- Pretrained ImageNet backbone with optional partial unfreezing (`--unfreeze_last_n 3` fine-tunes the final 3 inverted residual blocks for posture/stride sensitivity)
- Classifier head: `Dropout(0.3) + Linear(1280, 2)`
- Optimizer: `AdamW` (`lr=3e-4`, `weight_decay=1e-4`), `CosineAnnealingLR`, early stopping (`patience=6`)
- Augmentations (train): `RandomResizedCrop(224)`, `RandomHorizontalFlip()`, `RandomRotation(10)`, `ColorJitter(0.2, 0.2)`

## Actual Validation Results

From [`outputs/evaluation_report.json`](outputs/evaluation_report.json) (20 epochs, `--unfreeze_last_n 3`, CPU):

| Metric | Standing | Walking | Macro Avg |
| :--- | :---: | :---: | :---: |
| **Precision** | 0.9524 | 1.0000 | **0.9762** |
| **Recall** | 1.0000 | 0.9500 | **0.9750** |
| **F1-score** | 0.9756 | 0.9744 | **0.9750** |
| **Support** | 20 | 20 | 40 |

- **Validation Accuracy**: **97.50%** (`39 / 40`)
- **Validation Loss**: **0.1537**
- **Confusion Matrix Counts**: Standing→Standing `20`, Standing→Walking `0`, Walking→Standing `1`, Walking→Walking `19`.

![Training Curves](outputs/training_curves.png)

![Confusion Matrix](outputs/confusion_matrix.png)

## Real-Time Video Inference & Thread-Contention Fix

`scripts/inference_video.py` averages softmax probabilities across a sliding `collections.deque(maxlen=smooth_window)` (default `12`) to suppress frame-to-frame flicker and overlays a color-coded class banner, smoothed confidence %, live FPS, and frame timestamp.

- **Performance engineering**: Profiling revealed OpenCV's internal thread pool and PyTorch's OpenMP threads were thrashing on CPU (`3.99 FPS`). Adding `cv2.setNumThreads(1)`, `torch.inference_mode()`, and a 1-frame warmup boosted CPU throughput by **~11.9x** to **47.41 FPS**.
- **Demo Run (`data/test_video.mp4` — 25s OpenCV pedestrian street clip `vtest.avi` -> `outputs/output_demo.mp4`)**:
  - **Total Frames**: `250`
  - **Average Inference FPS (CPU)**: **47.41 FPS**
  - **Class Distribution**: Standing `0 frames (0.0%)`, Walking `250 frames (100.0%)` (continuous street pedestrian motion across the frame)

## Automated Verification (`tests/test_pipeline.py`)

7 automated `unittest` checks verify dataset balance, zero MD5 leakage across splits/classes, MobileNetV2 frozen-backbone behavior and output shape, valid checkpoint/report artifacts, temporal smoothing spike suppression, overlay frame preservation, and readable `output_demo.mp4` output.

```text
python -m unittest discover -s tests -v

test_split_counts_and_balance ... ok
test_zero_md5_leakage_across_splits_and_classes ... ok
test_build_model_frozen_backbone_and_forward_shape ... ok
test_saved_checkpoint_and_report_valid ... ok
test_draw_overlay_preserves_frame_dimensions ... ok
test_output_demo_video_is_readable ... ok
test_temporal_smoothing_stabilizes_spike ... ok

----------------------------------------------------------------------
Ran 7 tests in 0.473s

OK
```

## How to Run (PowerShell)

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset (100+ per class) & real street test clip
python scripts/download_data.py
python scripts/prepare_dataset.py

# 3. Train MobileNetV2 (fine-tuning last 3 blocks)
python scripts/train.py --epochs 20 --batch_size 16 --lr 3e-4 --patience 6 --unfreeze_last_n 3

# 4. Run real-time video inference (use --source 0 for webcam)
python scripts/inference_video.py --source data/test_video.mp4 --output outputs/output_demo.mp4 --smooth_window 12

# 5. Run automated test suite
python -m unittest discover -s tests -v
```

## Limitations & Future Improvements

- **Full-frame classification vs. multi-person tracking**: The current classifier predicts one global activity label per frame. In crowded scenes (e.g., `vtest.avi`), a single walking pedestrian causes the whole frame to read `Walking`. Pairing a person detector (e.g., YOLOv8n) with per-track cropping solves multi-person scenes.
- **Single-frame spatial cues**: Static frames can look ambiguous mid-stride; incorporating **YOLOv8-pose** / **MediaPipe Pose** keypoints or temporal sequence models (**LSTM** / **3D-CNN** / **Video Transformer**) captures explicit limb kinematics and motion velocity.
- **Edge deployment**: Export `best_model.pth` to **ONNX / TensorRT** (FP16/INT8) for deployment on embedded Jetson / ROV companion computers.
