"""Automated, strictly-SFW dataset & test video downloader (no paid APIs).

Downloads ~130 distinct, clothed, real-world CC-licensed photos per class
(standing, walking) from curated Wikimedia Commons categories while inspecting
each file's title AND Wikimedia categories to reject any NSFW, anatomical,
statue, painting, or signage images. Enforces cross-class URL & MD5 dedupe.

For data/test_video.mp4:
1. Tries yt-dlp for a short Creative Commons clip (capped at 720p).
2. Falls back to OpenCV's official pedestrian street surveillance sample
   (vtest.avi), trimmed to 25 seconds and transcoded to data/test_video.mp4.
3. If offline, assembles a smooth 20s clip from held-out images.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
TEST_VIDEO_PATH = ROOT / "data" / "test_video.mp4"

USER_AGENT = "EyeROV-Activity-Classifier/1.0 (https://github.com/TaherBatterywala)"

SFW_CATEGORIES: dict[str, list[str]] = {
    "standing": [
        "Category:People_standing",
        "Category:Standing_people_by_location",
        "Category:Standing_people_by_setting",
        "Category:People_standing_by_country",
        "Category:Groups_of_standing_people",
        "Category:People_standing_by_continent",
    ],
    "walking": [
        "Category:Pedestrians",
        "Category:People_walking_on_roads",
        "Category:People_walking_on_sidewalks",
        "Category:Pedestrians_by_city",
        "Category:Pedestrians_by_country",
        "Category:Walking",
    ],
}

# Reject any file whose title or category contains these terms (NSFW + non-photo)
BLOCKED_TERMS = (
    "nude",
    "nudity",
    "naked",
    "naturism",
    "naturist",
    "erotic",
    "porn",
    "nsfw",
    "topless",
    "underwear",
    "lingerie",
    "swimsuit",
    "bikini",
    "bathing",
    "shower",
    "anatomy",
    "art model",
    "figure drawing",
    "fetish",
    "bodypainting",
    "medical",
    "corpse",
    "statue",
    "sculpture",
    "monument",
    "bronze",
    "marble",
    "bust",
    "painting",
    "drawing",
    "sketch",
    "engraving",
    "illustration",
    "cartoon",
    "logo",
    "icon",
    "sign",
    "crossing",
    "map",
    "poster",
    "plaque",
    "grave",
    "tomb",
    "lccn",
    "vintage",
    "mannequin",
    "figurine",
    "doll",
    "diagram",
    "stamp",
    "coin",
    "in art",
    "animation",
    "animal",
    "dog",
    "horse",
    "bird",
)

VIDEO_SEARCH_QUERIES = [
    "ytsearch3:person walking street creative commons short clip",
    "ytsearch3:pedestrians walking standing sidewalk stock video free",
]

OPENCV_SAMPLE_VIDEO_URL = "https://github.com/opencv/opencv/raw/4.x/samples/data/vtest.avi"
TARGET_RAW_PER_CLASS = 130


def count_images(folder: Path) -> int:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts)


def _is_clean_text(text: str) -> bool:
    low = text.lower()
    return not any(tok in low for tok in BLOCKED_TERMS)


def _api_get(params: dict[str, object]) -> dict:
    url = f"https://commons.wikimedia.org/w/api.php?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_category_members(cat_title: str, limit: int = 80) -> tuple[list[str], list[str]]:
    """Return (subcategories, file_titles) for a Wikimedia Commons category."""
    try:
        data = _api_get({
            "action": "query",
            "list": "categorymembers",
            "cmtitle": cat_title,
            "cmtype": "subcat|file",
            "cmlimit": limit,
            "format": "json",
        })
    except Exception as exc:
        print(f"[warn] Category list failed for '{cat_title}': {exc}")
        return [], []

    subcats: list[str] = []
    files: list[str] = []
    for item in data.get("query", {}).get("categorymembers", []):
        title = item.get("title", "")
        if not _is_clean_text(title):
            continue
        if item.get("ns") == 14:
            subcats.append(title)
        elif item.get("ns") == 6:
            files.append(title)
    return subcats, files


def fetch_safe_urls_for_files(file_titles: list[str]) -> list[str]:
    """Verify each file's categories & imageinfo and return safe thumbnail URLs."""
    urls: list[str] = []
    for i in range(0, len(file_titles), 25):
        batch = file_titles[i : i + 25]
        try:
            data = _api_get({
                "action": "query",
                "titles": "|".join(batch),
                "prop": "imageinfo|categories",
                "iiprop": "url|size|mime",
                "iiurlwidth": 640,
                "cllimit": 50,
                "format": "json",
            })
        except Exception:
            continue

        for page in data.get("query", {}).get("pages", {}).values():
            title = page.get("title", "")
            if not _is_clean_text(title):
                continue
            cats = " ".join(c.get("title", "") for c in page.get("categories", []))
            if not _is_clean_text(cats):
                continue
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            if info.get("mime", "") not in ("image/jpeg", "image/png", "image/webp"):
                continue
            if info.get("width", 0) < 200 or info.get("height", 0) < 200:
                continue
            thumb = info.get("thumburl") or info.get("url")
            if thumb:
                urls.append(thumb)
    return urls


def download_class_sfw(
    class_name: str,
    root_categories: list[str],
    seen_urls: set[str],
    seen_md5: set[str],
    target: int = TARGET_RAW_PER_CLASS,
) -> None:
    out_dir = RAW_DIR / class_name
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = count_images(out_dir)

    queue = list(root_categories)
    visited_cats: set[str] = set()

    while queue and saved < target:
        cat = queue.pop(0)
        if cat in visited_cats or not _is_clean_text(cat):
            continue
        visited_cats.add(cat)

        subcats, files = list_category_members(cat, limit=80)
        for sc in subcats:
            if sc not in visited_cats and len(visited_cats) + len(queue) < 40:
                queue.append(sc)

        if not files:
            continue

        print(f"[download] ({class_name}) {cat} -> {len(files)} files (have {saved}/{target})...")
        urls = fetch_safe_urls_for_files(files)
        for url in urls:
            if saved >= target:
                break
            if url in seen_urls:
                continue
            seen_urls.add(url)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    raw = resp.read()
                if len(raw) < 6000:
                    continue
                md5 = hashlib.md5(raw).hexdigest()
                if md5 in seen_md5:
                    continue
                seen_md5.add(md5)
                ext = ".png" if url.lower().endswith(".png") else ".jpg"
                out_path = out_dir / f"{class_name}_{saved + 1:04d}{ext}"
                out_path.write_bytes(raw)
                saved += 1
            except Exception:
                continue

    print(f"[download] {class_name}: total SFW raw images = {saved}")


def download_test_video() -> bool:
    if TEST_VIDEO_PATH.exists() and TEST_VIDEO_PATH.stat().st_size > 100_000:
        print(f"[video] Existing test video found at {TEST_VIDEO_PATH}")
        return True

    TEST_VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)
    for query in VIDEO_SEARCH_QUERIES:
        print(f"[video] Trying yt-dlp: {query}")
        cmd = [
            sys.executable,
            "-m",
            "yt_dlp",
            "--no-playlist",
            "--max-downloads",
            "1",
            "--match-filter",
            "duration >= 10 & duration <= 90",
            "-f",
            "best[height<=720][ext=mp4]/best[height<=720]/best",
            "-o",
            str(TEST_VIDEO_PATH),
            query,
        ]
        try:
            subprocess.run(cmd, timeout=60, check=False)
            if TEST_VIDEO_PATH.exists() and TEST_VIDEO_PATH.stat().st_size > 100_000:
                print(f"[video] Downloaded test video to {TEST_VIDEO_PATH}")
                return True
        except Exception as exc:
            print(f"[warn] yt-dlp failed: {exc}")

    print("[video] Downloading real pedestrian street clip from OpenCV samples...")
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            avi_path = Path(tmpdir) / "vtest.avi"
            req = urllib.request.Request(OPENCV_SAMPLE_VIDEO_URL, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=45) as resp:
                avi_path.write_bytes(resp.read())

            cap = cv2.VideoCapture(str(avi_path))
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                max_frames = int(fps * 25)
                writer = cv2.VideoWriter(
                    str(TEST_VIDEO_PATH),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (w, h),
                )
                count = 0
                while count < max_frames:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    writer.write(frame)
                    count += 1
                cap.release()
                writer.release()
                if TEST_VIDEO_PATH.exists() and TEST_VIDEO_PATH.stat().st_size > 100_000:
                    print(f"[video] Saved 25s real street clip ({count} frames) -> {TEST_VIDEO_PATH}")
                    return True
    except Exception as exc:
        print(f"[warn] OpenCV sample clip download failed: {exc}")

    return False


def assemble_fallback_video(duration_sec: int = 20, fps: int = 15) -> None:
    """Assemble a smooth 20s MP4 from held-out validation images (standing + walking)."""
    print("[video] Building fallback test_video.mp4 from validation images...")
    val_dir = ROOT / "data" / "split" / "val"
    standing = sorted((val_dir / "standing").glob("*")) if (val_dir / "standing").exists() else []
    walking = sorted((val_dir / "walking").glob("*")) if (val_dir / "walking").exists() else []

    if not standing or not walking:
        standing = sorted((RAW_DIR / "standing").glob("*"))[:5]
        walking = sorted((RAW_DIR / "walking").glob("*"))[:5]

    selected = standing[:4] + walking[:4]
    if not selected:
        raise RuntimeError("No images available to build fallback test video.")

    width, height = 640, 480
    total_frames = duration_sec * fps
    frames_per_img = max(1, total_frames // len(selected))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(TEST_VIDEO_PATH), fourcc, fps, (width, height))

    loaded_frames = []
    for p in selected:
        try:
            im = Image.open(p).convert("RGB").resize((width, height))
            loaded_frames.append(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))
        except Exception:
            continue

    if not loaded_frames:
        writer.release()
        raise RuntimeError("Failed to load any images for fallback video.")

    for i, frame in enumerate(loaded_frames):
        for f in range(frames_per_img):
            scale = 1.0 + 0.05 * (f / max(1, frames_per_img - 1))
            nh, nw = int(height * scale), int(width * scale)
            zoomed = cv2.resize(frame, (nw, nh))
            y0 = (nh - height) // 2
            x0 = (nw - width) // 2
            crop = zoomed[y0 : y0 + height, x0 : x0 + width]
            if f > frames_per_img - 6 and i + 1 < len(loaded_frames):
                alpha = (frames_per_img - f) / 6.0
                crop = cv2.addWeighted(crop, alpha, loaded_frames[i + 1], 1.0 - alpha, 0)
            writer.write(crop)

    writer.release()
    print(f"[video] Fallback video saved to {TEST_VIDEO_PATH} ({TEST_VIDEO_PATH.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    if "--fallback-video-only" in sys.argv:
        assemble_fallback_video()
        return

    seen_urls: set[str] = set()
    seen_md5: set[str] = set()
    for cls, cats in SFW_CATEGORIES.items():
        download_class_sfw(cls, cats, seen_urls, seen_md5, TARGET_RAW_PER_CLASS)

    if "--skip-video" not in sys.argv:
        ok = download_test_video()
        if not ok:
            print("[video] Could not download clip. Falling back to image-assembled clip...")
            assemble_fallback_video()


if __name__ == "__main__":
    main()
