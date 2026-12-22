"""Camera, HUD and timing utilities shared by every demo."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
SCREENSHOTS_DIR = ROOT / "screenshots"

# BGR colours used across the demos
WHITE = (255, 255, 255)
GREEN = (80, 220, 100)
RED = (60, 60, 235)
BLUE = (235, 160, 60)
YELLOW = (60, 220, 235)
MUTED = (170, 170, 170)


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BACKGROUND = (24, 24, 24)


def base_parser(description: str) -> argparse.ArgumentParser:
    """Argument parser with the options every demo shares."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--source", default="0",
                        help="webcam index, or path to an image / video file (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="frame width")
    parser.add_argument("--height", type=int, default=720, help="frame height")
    parser.add_argument("--save", metavar="PATH",
                        help="render without a window and save the final frame to PATH")
    return parser


def letterbox(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Fit an image into width x height, padding with a dark background."""
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    resized = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
                         if scale < 1 else cv2.INTER_CUBIC)
    canvas = np.full((height, width, 3), BACKGROUND, np.uint8)
    y, x = (height - resized.shape[0]) // 2, (width - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


class FrameSource:
    """Frames from a webcam, a video file, or a still image (repeated like a video).

    Only webcam frames are mirrored, so that moving your hand right moves it right on screen.
    """

    def __init__(self, source: str, width: int = 1280, height: int = 720, mirror: bool = True) -> None:
        self.is_camera = source.isdigit()
        self.mirror = mirror and self.is_camera
        self.size = (width, height)
        self._image = None
        self._cap = None

        if self.is_camera:
            self._cap = open_camera(int(source), width, height)
        elif Path(source).suffix.lower() in IMAGE_EXTS:
            image = cv2.imread(source)
            if image is None:
                raise SystemExit(f"Cannot read image: {source}")
            self._image = letterbox(image, width, height)
        else:
            self._cap = cv2.VideoCapture(source)
            if not self._cap.isOpened():
                raise SystemExit(f"Cannot open video: {source}")

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._image is not None:
            return True, self._image.copy()
        ok, frame = self._cap.read()
        if not ok:
            return False, None
        if not self.is_camera:
            frame = letterbox(frame, *self.size)
        return True, cv2.flip(frame, 1) if self.mirror else frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()


class App:
    """Owns the frame source and the output window (or the --save target).

    Typical loop:
        app = App(args, "Window title")
        for frame in app.frames():
            ...draw on frame...
            if app.show(frame) is None:
                break
        app.close()
    """

    # A still image is processed this many times before saving, so trackers
    # settle and the FPS counter shows a real, warmed-up value.
    WARMUP_FRAMES = 30

    def __init__(self, args: argparse.Namespace, window: str, mirror: bool = True, open_source: bool = True) -> None:
        self.window = window
        self.save_path = Path(args.save) if args.save else None
        self.source = FrameSource(args.source, args.width, args.height, mirror) if open_source else None
        self.is_camera = args.source.isdigit()
        self.is_still = Path(args.source).suffix.lower() in IMAGE_EXTS
        self._shown = 0
        self._last = None
        if self.save_path is None:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            print(f"{window} started. Press Q to quit.")

    @property
    def mirrored(self) -> bool:
        return self.source.mirror if self.source else False

    def frames(self):
        while True:
            ok, frame = self.source.read()
            if not ok:
                return
            yield frame

    def show(self, frame: np.ndarray) -> int | None:
        """Display (or record) a frame. Returns None when the app should stop, else the key pressed."""
        self._shown += 1
        self._last = frame
        if self.save_path is not None:
            # still image: stop after warm-up; video: run to the end, the last frame is saved
            return None if self.is_still and self._shown >= self.WARMUP_FRAMES else -1
        cv2.imshow(self.window, frame)
        key = handle_keys(frame)
        if key is None or window_closed(self.window):
            return None
        return key

    def close(self) -> None:
        if self.source:
            self.source.release()
        if self.save_path is not None and self._last is not None:
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.save_path), self._last)
            print(f"Saved {self.save_path}")
        cv2.destroyAllWindows()


def open_camera(index: int = 0, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    """Open a webcam, preferring DirectShow on Windows for faster startup."""
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera #{index}. Try another index with --camera.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


class FPSCounter:
    """Exponentially smoothed frames-per-second counter."""

    def __init__(self, smoothing: float = 0.9) -> None:
        self.smoothing = smoothing
        self.fps = 0.0
        self._last = time.perf_counter()

    def tick(self) -> float:
        now = time.perf_counter()
        dt = now - self._last
        self._last = now
        if dt > 0:
            instant = 1.0 / dt
            self.fps = instant if self.fps == 0 else self.smoothing * self.fps + (1 - self.smoothing) * instant
        return self.fps


class MonotonicClock:
    """Strictly increasing millisecond timestamps, as MediaPipe VIDEO mode requires."""

    def __init__(self) -> None:
        self._start = time.monotonic()
        self._last = -1

    def now_ms(self) -> int:
        ts = int((time.monotonic() - self._start) * 1000)
        ts = max(ts, self._last + 1)
        self._last = ts
        return ts


def draw_panel(
    frame: np.ndarray,
    title: str,
    lines: list[tuple[str, tuple[int, int, int]]] | None = None,
    origin: tuple[int, int] = (16, 16),
    footer: str | None = "Q quit  |  S screenshot",
) -> None:
    """Draw a translucent info panel with a title, coloured lines and a key hint."""
    lines = lines or []
    font = cv2.FONT_HERSHEY_SIMPLEX
    pad, line_h = 12, 28
    rows = [(title, WHITE, 0.7, 2)] + [(t, c, 0.6, 1) for t, c in lines]
    if footer:
        rows.append((footer, MUTED, 0.45, 1))

    width = max(cv2.getTextSize(t, font, s, th)[0][0] for t, _, s, th in rows) + 2 * pad
    height = len(rows) * line_h + pad
    x, y = origin
    x2, y2 = min(x + width, frame.shape[1] - 1), min(y + height, frame.shape[0] - 1)

    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x2, y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.rectangle(frame, (x, y), (x2, y2), (90, 90, 90), 1)

    cy = y + pad
    for text, colour, scale, thickness in rows:
        cy += line_h - 6
        cv2.putText(frame, text, (x + pad, cy), font, scale, colour, thickness, cv2.LINE_AA)
        cy += 6


def handle_keys(frame: np.ndarray, delay: int = 1) -> int | None:
    """Process common hotkeys. Returns None when the user wants to quit, else the key code."""
    key = cv2.waitKey(delay) & 0xFF
    if key in (ord("q"), 27):  # q or Esc
        return None
    if key == ord("s"):
        SCREENSHOTS_DIR.mkdir(exist_ok=True)
        path = SCREENSHOTS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}.png"
        cv2.imwrite(str(path), frame)
        print(f"Saved screenshot: {path}")
    return key


def window_closed(name: str) -> bool:
    """True if the user closed the OpenCV window with the X button."""
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True
