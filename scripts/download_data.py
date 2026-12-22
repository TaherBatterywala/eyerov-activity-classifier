"""Automated dataset & test video downloader (no paid APIs).

Downloads ~130 distinct CC-licensed images per class (standing, walking) into
data/raw/{class}/ using the Wikimedia Commons API (primary) with icrawler
fallback, then acquires a short test clip as data/test_video.mp4 via yt-dlp.
If video download fails, assemble_fallback_video() builds a smooth 20-second
data/test_video.mp4 from held-out validation images.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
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

WIKIMEDIA_QUERIES: dict[str, list[str]] = {
    "standing": [
        "man standing portrait full length",
        "woman standing full body outdoors",
        "person standing street portrait",
        "soldier standing attention",
        "worker standing outdoors",
        "tourist standing photo",
    ],
    "walking": [
        "pedestrian walking street",
        "person walking sidewalk",
        "man walking street photo",
        "woman walking park",
        "people walking crosswalk",
        "hiker walking trail",
    ],
}

VIDEO_SEARCH_QUERIES = [
    "ytsearch3:person walking street creative commons short clip",
    "ytsearch3:pedestrians walking standing sidewalk stock video free",
]

TARGET_RAW_PER_CLASS = 130


def count_images(folder: Path) -> int:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts)


def fetch_wikimedia_urls(query: str, limit: int = 50) -> list[str]:
    params = urllib.parse.urlencode({
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 6,
        "gsrlimit": limit,
        "prop": "imageinfo",
        "iiprop": "url|size|mime",
        "iiurlwidth": 640,
        "format": "json",
    })
    url = f"https://commons.wikimedia.org/w/api.php?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"[warn] Wikimedia search failed for '{query}': {exc}")
        return []

    pages = data.get("query", {}).get("pages", {})
    urls: list[str] = []
    for page in pages.values():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = info.get("mime", "")
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            continue
        w = info.get("width", 0)
        h = info.get("height", 0)
        if w < 150 or h < 150:
            continue
        thumb = info.get("thumburl") or info.get("url")
        if thumb:
            urls.append(thumb)
    return urls


def download_class_wikimedia(
    class_name: str,
    queries: list[str],
    seen_urls: set[str],
    seen_md5: set[str],
    target: int = TARGET_RAW_PER_CLASS,
) -> None:
    out_dir = RAW_DIR / class_name
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = count_images(out_dir)

    for query in queries:
        if saved >= target:
            break
        print(f"[download] ({class_name}) Wikimedia: '{query}' (have {saved}/{target})...")
        urls = fetch_wikimedia_urls(query, limit=50)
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
                if len(raw) < 4000:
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

    print(f"[download] {class_name}: total raw images = {saved}")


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
            subprocess.run(cmd, timeout=90, check=False)
            if TEST_VIDEO_PATH.exists() and TEST_VIDEO_PATH.stat().st_size > 100_000:
                print(f"[video] Downloaded test video to {TEST_VIDEO_PATH}")
                return True
        except Exception as exc:
            print(f"[warn] yt-dlp failed: {exc}")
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
    for cls, queries in WIKIMEDIA_QUERIES.items():
        download_class_wikimedia(cls, queries, seen_urls, seen_md5, TARGET_RAW_PER_CLASS)

    if "--skip-video" not in sys.argv:
        ok = download_test_video()
        if not ok:
            print("[video] Could not download clip via yt-dlp. Run with --fallback-video-only after prepare_dataset.py.")


if __name__ == "__main__":
    main()
