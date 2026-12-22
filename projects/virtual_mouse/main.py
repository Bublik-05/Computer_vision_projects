"""Control the system mouse with hand gestures (MediaPipe Hand Landmarker + PyAutoGUI).

Gestures
  * Index finger            - move the cursor
  * Pinch thumb + index     - press; release to click, keep pinched to drag
  * Index + middle together - scroll mode: move the hand up / down to scroll
Keys: P pause/resume control, S screenshot, Q quit.
Safety: slam the cursor into a screen corner to trigger PyAutoGUI's fail-safe.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from common import MODELS_DIR, App, FPSCounter, MonotonicClock, base_parser, draw_panel
from common.utils import BLUE, GREEN, MUTED, RED, YELLOW

WINDOW = "Virtual Mouse | MediaPipe"
MODEL_PATH = MODELS_DIR / "hand_landmarker.task"

HAND_CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]
WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP = 0, 4, 5, 8, 9, 12

# Thresholds are relative to hand size (wrist -> middle knuckle), so they work at any distance.
PINCH_ON, PINCH_OFF = 0.25, 0.35      # hysteresis avoids flickering clicks
SCROLL_ON = 0.30
SCROLL_GAIN = 2500                   # scroll clicks per unit of normalised hand movement
SCROLL_DEADZONE = 0.004

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True


class MouseController:
    """Moves the real cursor. With enabled=False it only tracks state (used for photos / videos)."""

    def __init__(self, margin: float, smoothing: float, enabled: bool = True) -> None:
        self.enabled = enabled
        self.screen_w, self.screen_h = pyautogui.size()
        self.margin = margin
        self.smoothing = smoothing
        self.x, self.y = self.screen_w / 2, self.screen_h / 2
        self.pressed = False
        self.scroll_anchor: float | None = None

    def move(self, nx: float, ny: float) -> None:
        tx = np.interp(nx, [self.margin, 1 - self.margin], [0, self.screen_w - 1])
        ty = np.interp(ny, [self.margin, 1 - self.margin], [0, self.screen_h - 1])
        self.x += (tx - self.x) * self.smoothing
        self.y += (ty - self.y) * self.smoothing
        if self.enabled:
            pyautogui.moveTo(int(self.x), int(self.y))

    def press(self) -> None:
        if not self.pressed:
            if self.enabled:
                pyautogui.mouseDown()
            self.pressed = True

    def release(self) -> None:
        if self.pressed:
            if self.enabled:
                pyautogui.mouseUp()
            self.pressed = False

    def scroll(self, ny: float) -> None:
        if self.scroll_anchor is None:
            self.scroll_anchor = ny
            return
        delta = self.scroll_anchor - ny
        if abs(delta) > SCROLL_DEADZONE and self.enabled:
            pyautogui.scroll(int(delta * SCROLL_GAIN))
            self.scroll_anchor = ny

    def reset(self) -> None:
        self.release()
        self.scroll_anchor = None


def draw_minimap(frame, mouse: "MouseController", colour, width: int = 220) -> None:
    """Small picture of the monitor in the bottom-right corner with the cursor position."""
    h, w = frame.shape[:2]
    mh = int(width * mouse.screen_h / mouse.screen_w)
    x0, y0 = w - width - 16, h - mh - 16
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + width, y0 + mh), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + width, y0 + mh), (200, 200, 200), 1)
    cv2.putText(frame, "SCREEN", (x0 + 8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, MUTED, 1, cv2.LINE_AA)
    cx = x0 + int(mouse.x / mouse.screen_w * width)
    cy = y0 + int(mouse.y / mouse.screen_h * mh)
    # arrow-shaped cursor
    arrow = np.array([[cx, cy], [cx, cy + 16], [cx + 4, cy + 12], [cx + 8, cy + 19], [cx + 10, cy + 18],
                      [cx + 7, cy + 11], [cx + 12, cy + 11]], np.int32)
    cv2.fillPoly(frame, [arrow], (255, 255, 255))
    cv2.polylines(frame, [arrow], True, colour, 1, cv2.LINE_AA)


def dist(a, b) -> float:
    return float(np.hypot(a.x - b.x, a.y - b.y))


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--smoothing", type=float, default=0.25, help="0..1, lower is smoother but laggier")
    parser.add_argument("--margin", type=float, default=0.15, help="frame border ignored when mapping to the screen")
    args = parser.parse_args()

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )

    app = App(args, WINDOW)
    clock, fps = MonotonicClock(), FPSCounter()
    # Only a live webcam drives the real cursor; photos and videos are a dry run
    mouse = MouseController(args.margin, args.smoothing, enabled=app.is_camera and not args.save)
    paused = False

    with vision.HandLandmarker.create_from_options(options) as detector:
        try:
            for frame in app.frames():
                h, w = frame.shape[:2]

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = detector.detect_for_video(mp_image, clock.now_ms())

                # Active area: finger positions inside this box map to the whole screen
                m = args.margin
                cv2.rectangle(frame, (int(w * m), int(h * m)), (int(w * (1 - m)), int(h * (1 - m))), MUTED, 1)

                mode, mode_colour = "NO HAND", MUTED
                if paused:
                    mode, mode_colour = "PAUSED", RED
                    mouse.reset()
                elif result.hand_landmarks:
                    hand = result.hand_landmarks[0]
                    size = dist(hand[WRIST], hand[MIDDLE_MCP]) or 1e-6
                    pinch = dist(hand[THUMB_TIP], hand[INDEX_TIP]) / size
                    fingers_together = dist(hand[INDEX_TIP], hand[MIDDLE_TIP]) / size
                    middle_up = hand[MIDDLE_TIP].y < hand[MIDDLE_MCP].y

                    tip = hand[INDEX_TIP]
                    tip_px = (int(tip.x * w), int(tip.y * h))
                    pts = [(int(p.x * w), int(p.y * h)) for p in hand]
                    for a, b in HAND_CONNECTIONS:
                        cv2.line(frame, pts[a], pts[b], (200, 200, 200), 2, cv2.LINE_AA)
                    for p in pts:
                        cv2.circle(frame, p, 3, (255, 255, 255), -1, cv2.LINE_AA)

                    pinching = pinch < (PINCH_OFF if mouse.pressed else PINCH_ON)
                    scrolling = not pinching and middle_up and fingers_together < SCROLL_ON

                    if scrolling:
                        mouse.release()
                        mouse.scroll(tip.y)
                        mode, mode_colour = "SCROLL", BLUE
                        mid = hand[MIDDLE_TIP]
                        cv2.circle(frame, (int(mid.x * w), int(mid.y * h)), 10, BLUE, -1)
                    else:
                        mouse.scroll_anchor = None
                        mouse.move(tip.x, tip.y)
                        if pinching:
                            mouse.press()
                            mode, mode_colour = "CLICK / DRAG", RED
                            th = hand[THUMB_TIP]
                            cv2.line(frame, tip_px, (int(th.x * w), int(th.y * h)), RED, 3)
                        else:
                            mouse.release()
                            mode, mode_colour = "MOVE", GREEN

                    cv2.circle(frame, tip_px, 10, mode_colour, -1)
                    cv2.circle(frame, tip_px, 14, (255, 255, 255), 2)
                else:
                    mouse.reset()

                draw_minimap(frame, mouse, mode_colour)
                draw_panel(frame, "Virtual Mouse", [
                    (f"FPS: {fps.tick():.1f}", GREEN),
                    (f"Mode: {mode}" + ("" if mouse.enabled else "  (preview)"), mode_colour),
                    (f"Cursor: {int(mouse.x)}, {int(mouse.y)}", MUTED),
                    ("pinch = click/drag | 2 fingers = scroll", YELLOW),
                ], footer="P pause | S shot | Q quit")

                key = app.show(frame)
                if key is None:
                    break
                if key == ord("p"):
                    paused = not paused
        finally:
            mouse.reset()

    app.close()


if __name__ == "__main__":
    main()
