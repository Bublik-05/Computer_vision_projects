"""Regenerate the README screenshots by running every demo on official sample images.

    python tools/make_screenshots.py

Sample images come from the Ultralytics and MediaPipe example assets and are cached in
samples/ (not committed). Each demo is run headless with --source <image> --save <png>,
so the screenshots show exactly what the app draws.
"""

import subprocess
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
OUT = ROOT / "docs" / "screenshots"

SHOTS = [
    # (output name, demo script, sample URL, extra args[, crop as x0, y0, x1, y1 fractions])
    ("object_detection", "projects/object_detection/main.py",
     "https://ultralytics.com/images/bus.jpg", []),
    ("depthai_detection", "projects/depthai_detection/main.py",
     "https://ultralytics.com/images/zidane.jpg", []),
    ("face_landmarks", "projects/face_landmarks/main.py",
     "https://storage.googleapis.com/mediapipe-assets/business-person.png", [], (0.0, 0.0, 1.0, 0.42)),
    ("hand_tracking", "projects/hand_tracking/main.py",
     "https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg", []),
    ("virtual_mouse", "projects/virtual_mouse/main.py",
     "https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/pointing_up.jpg", ["--margin", "0.05"]),
]


def fetch(url: str) -> Path:
    SAMPLES.mkdir(exist_ok=True)
    path = SAMPLES / url.rsplit("/", 1)[-1]
    if not path.exists():
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, path)
    return path


def crop(path: Path, box: tuple[float, float, float, float]) -> Path:
    """Crop a sample so the subject fills more of the frame."""
    out = path.with_name(f"{path.stem}_crop{path.suffix}")
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    cv2.imwrite(str(out), img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)])
    return out


def collage(paths: list[Path], target: Path, cols: int = 3, tile_w: int = 640) -> None:
    """Grid of screenshots for the top of the README."""
    tiles = []
    for p in paths:
        img = cv2.imread(str(p))
        tiles.append(cv2.resize(img, (tile_w, tile_w * img.shape[0] // img.shape[1]), interpolation=cv2.INTER_AREA))
    tile_h, gap = tiles[0].shape[0], 8
    rows = -(-len(tiles) // cols)
    canvas = np.full((rows * tile_h + (rows + 1) * gap, cols * tile_w + (cols + 1) * gap, 3), 14, np.uint8)
    # centre an incomplete last row
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        in_row = min(cols, len(tiles) - r * cols)
        x0 = (canvas.shape[1] - (in_row * tile_w + (in_row - 1) * gap)) // 2
        x, y = x0 + c * (tile_w + gap), gap + r * (tile_h + gap)
        canvas[y:y + tile_h, x:x + tile_w] = tile
    cv2.imwrite(str(target), canvas)
    print(f"Saved {target}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = []
    for name, script, url, extra, *box in SHOTS:
        out = OUT / f"{name}.png"
        print(f"\n== {name}")
        source = crop(fetch(url), box[0]) if box else fetch(url)
        subprocess.run([sys.executable, str(ROOT / script), "--source", str(source),
                        "--save", str(out), *extra], check=True)
        outputs.append(out)
    collage(outputs, ROOT / "docs" / "preview.png")


if __name__ == "__main__":
    main()
