"""Two-hand skeleton tracking and finger counting with MediaPipe Hand Landmarker."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from common import MODELS_DIR, App, FPSCounter, MonotonicClock, base_parser, draw_panel
from common.utils import BLUE, GREEN, MUTED, WHITE, YELLOW

WINDOW = "Hand Tracking | MediaPipe"
MODEL_PATH = MODELS_DIR / "hand_landmarker.task"

# Bones of the 21-point hand model
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),
]
FINGER_TIPS = (8, 12, 16, 20)
FINGER_PIPS = (6, 10, 14, 18)
WRIST, THUMB_IP, THUMB_TIP, PINKY_MCP = 0, 3, 4, 17


def _dist(a, b) -> float:
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


def count_fingers(hand) -> int:
    """Count extended fingers, independent of how the hand is rotated.

    A finger is extended when its tip is further from the wrist than its middle joint;
    the thumb when its tip is further from the pinky knuckle than its last joint.
    """
    wrist = hand[WRIST]
    fingers = sum(_dist(hand[tip], wrist) > _dist(hand[pip], wrist) for tip, pip in zip(FINGER_TIPS, FINGER_PIPS))
    thumb = _dist(hand[THUMB_TIP], hand[PINKY_MCP]) > _dist(hand[THUMB_IP], hand[PINKY_MCP])
    return fingers + int(thumb)


def draw_label(frame, text: str, anchor: tuple[int, int], colour) -> None:
    """Text on a filled tag so it stays readable over any background."""
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x, y = max(anchor[0], 0), max(anchor[1], th + 12)
    cv2.rectangle(frame, (x, y - th - 12), (x + tw + 14, y), colour, -1)
    cv2.putText(frame, text, (x + 7, y - 6), font, scale, (20, 20, 20), thickness, cv2.LINE_AA)


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--hands", type=int, default=2, help="max number of hands")
    args = parser.parse_args()

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=args.hands,
    )

    app = App(args, WINDOW)
    clock, fps = MonotonicClock(), FPSCounter()

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        for frame in app.frames():
            h, w = frame.shape[:2]

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(mp_image, clock.now_ms())

            lines = [(f"FPS: {fps.tick():.1f}", GREEN), (f"Hands: {len(result.hand_landmarks)}", MUTED)]
            total = 0

            for hand, handedness in zip(result.hand_landmarks, result.handedness):
                raw_label = handedness[0].category_name
                # MediaPipe assumes a mirrored (selfie) image; swap labels for photos and videos
                label = raw_label if app.mirrored else {"Left": "Right", "Right": "Left"}[raw_label]
                pts = [(int(p.x * w), int(p.y * h)) for p in hand]
                colour = BLUE if label == "Left" else YELLOW

                for a, b in CONNECTIONS:
                    cv2.line(frame, pts[a], pts[b], colour, 2, cv2.LINE_AA)
                for i, p in enumerate(pts):
                    cv2.circle(frame, p, 6 if i in FINGER_TIPS + (4,) else 4, WHITE, -1, cv2.LINE_AA)

                fingers = count_fingers(hand)
                total += fingers
                xs, ys = zip(*pts)
                draw_label(frame, f"{label}: {fingers}", (min(xs), min(ys) - 10), colour)
                lines.append((f"{label} hand: {fingers} fingers", colour))

            if result.hand_landmarks:
                lines.append((f"Total: {total}", WHITE))

            draw_panel(frame, "Hand Landmarker", lines)
            if app.show(frame) is None:
                break

    app.close()


if __name__ == "__main__":
    main()
