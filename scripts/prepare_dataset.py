"""Dataset cleanup, deduplication, balancing, and 80/20 stratified split."""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import imagehash
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
SPLIT_DIR = ROOT / "data" / "split"

CLASSES = ["standing", "walking"]
TARGET_PER_CLASS = 100
TRAIN_RATIO = 0.8
SEED = 42
MIN_DIM = 100
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def clean_class(class_name: str, seen_hashes: set[imagehash.ImageHash]) -> list[Path]:
    src = RAW_DIR / class_name
    if not src.exists():
        raise FileNotFoundError(f"Missing raw directory: {src}")

    clean: list[Path] = []
    removed_corrupt = 0
    removed_small = 0
    removed_dup = 0

    for p in sorted(src.iterdir()):
        if not p.is_file() or p.suffix.lower() not in VALID_EXTS:
            continue
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                if w < MIN_DIM or h < MIN_DIM:
                    removed_small += 1
                    continue
                hval = imagehash.phash(rgb)
                # Treat near-identical hashes (Hamming distance <= 4) as duplicates
                if any((hval - sh) <= 4 for sh in seen_hashes):
                    removed_dup += 1
                    continue
                seen_hashes.add(hval)
                clean.append(p)
        except Exception:
            removed_corrupt += 1

    print(
        f"[clean] {class_name}: {len(clean)} clean "
        f"(corrupt={removed_corrupt}, small={removed_small}, dup={removed_dup})"
    )
    return clean


def copy_rgb(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im.convert("RGB").save(dst, format="JPEG", quality=92)


def main() -> None:
    rng = random.Random(SEED)
    seen_hashes: set[imagehash.ImageHash] = set()

    if SPLIT_DIR.exists():
        shutil.rmtree(SPLIT_DIR)

    cleaned: dict[str, list[Path]] = {}
    for cls in CLASSES:
        imgs = clean_class(cls, seen_hashes)
        rng.shuffle(imgs)
        cleaned[cls] = imgs

    min_avail = min(len(v) for v in cleaned.values())
    balance_count = min(TARGET_PER_CLASS, min_avail)
    print(f"[balance] Using {balance_count} images per class (seed={SEED})")

    summary: dict[str, dict[str, int]] = {"train": {}, "val": {}}
    for cls in CLASSES:
        selected = cleaned[cls][:balance_count]
        split_idx = int(round(len(selected) * TRAIN_RATIO))
        train_imgs = selected[:split_idx]
        val_imgs = selected[split_idx:]

        for i, p in enumerate(train_imgs, start=1):
            copy_rgb(p, SPLIT_DIR / "train" / cls / f"{cls}_{i:04d}.jpg")
        for i, p in enumerate(val_imgs, start=1):
            copy_rgb(p, SPLIT_DIR / "val" / cls / f"{cls}_{i:04d}.jpg")

        summary["train"][cls] = len(train_imgs)
        summary["val"][cls] = len(val_imgs)

    print("\n=== Final Dataset Counts ===")
    for split in ("train", "val"):
        total = sum(summary[split].values())
        print(f"  {split:5s}: {summary[split]}  (total={total})")
    grand_total = sum(sum(v.values()) for v in summary.values())
    print(f"  TOTAL: {grand_total} images")


if __name__ == "__main__":
    main()
