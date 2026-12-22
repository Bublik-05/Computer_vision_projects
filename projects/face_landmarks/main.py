"""Face mesh, blink counter and mouth-open detection with MediaPipe Face Landmarker.

Eye and mouth state use aspect ratios (height / width of the landmark contour),
which stay stable when you move closer to or further from the camera.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from common import MODELS_DIR, App, FPSCounter, MonotonicClock, base_parser, draw_panel
from common.utils import BLUE, GREEN, MUTED, RED, WHITE, YELLOW

WINDOW = "Face Landmarks | MediaPipe"
MODEL_PATH = MODELS_DIR / "face_landmarker.task"

# Landmark indices (MediaPipe 478-point face mesh)
RIGHT_EYE = (33, 133, 159, 145)    # outer corner, inner corner, top, bottom
LEFT_EYE = (362, 263, 386, 374)
MOUTH = (61, 291, 13, 14)          # left corner, right corner, upper lip, lower lip
NOSE_TIP = 1

_C = vision.FaceLandmarksConnections
TESSELATION = [(c.start, c.end) for c in _C.FACE_LANDMARKS_TESSELATION]
# (connections, BGR colour) drawn on top of the mesh
FEATURES = [
    (_C.FACE_LANDMARKS_FACE_OVAL, (200, 200, 200)),
    (_C.FACE_LANDMARKS_LEFT_EYE + _C.FACE_LANDMARKS_RIGHT_EYE, YELLOW),
    (_C.FACE_LANDMARKS_LEFT_IRIS + _C.FACE_LANDMARKS_RIGHT_IRIS, YELLOW),
    (_C.FACE_LANDMARKS_LEFT_EYEBROW + _C.FACE_LANDMARKS_RIGHT_EYEBROW, BLUE),
    (_C.FACE_LANDMARKS_LIPS, RED),
]

EYE_CLOSED_RATIO = 0.20
MOUTH_OPEN_RATIO = 0.35


def aspect_ratio(points: np.ndarray, idx: tuple[int, int, int, int]) -> float:
    """Vertical / horizontal distance for a 4-point contour (corner, corner, top, bottom)."""
    a, b, top, bottom = (points[i] for i in idx)
    width = np.linalg.norm(a - b)
    return float(np.linalg.norm(top - bottom) / width) if width else 0.0


def draw_face(frame, px: np.ndarray, show_mesh: bool) -> None:
    """Thin translucent tesselation plus coloured feature contours."""
    if show_mesh:
        mesh = frame.copy()
        for a, b in TESSELATION:
            cv2.line(mesh, tuple(px[a]), tuple(px[b]), (180, 230, 180), 1, cv2.LINE_AA)
        cv2.addWeighted(mesh, 0.45, frame, 0.55, 0, frame)
    for connections, colour in FEATURES:
        for c in connections:
            if c.start < len(px) and c.end < len(px):
                cv2.line(frame, tuple(px[c.start]), tuple(px[c.end]), colour, 2, cv2.LINE_AA)
    cv2.circle(frame, tuple(px[NOSE_TIP]), 4, WHITE, -1, cv2.LINE_AA)


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--faces", type=int, default=1, help="max number of faces")
    args = parser.parse_args()

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=args.faces,
    )

    app = App(args, WINDOW)
    clock, fps = MonotonicClock(), FPSCounter()
    show_mesh = True
    blinks, eyes_were_closed = 0, False

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        for frame in app.frames():
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, clock.now_ms())

            lines = [(f"FPS: {fps.tick():.1f}", GREEN), (f"Faces: {len(result.face_landmarks)}", MUTED)]

            for face_idx, face in enumerate(result.face_landmarks):
                points = np.array([(p.x * w, p.y * h) for p in face], dtype=np.float32)
                draw_face(frame, points.round().astype(np.int32), show_mesh)

                ear = (aspect_ratio(points, RIGHT_EYE) + aspect_ratio(points, LEFT_EYE)) / 2
                mar = aspect_ratio(points, MOUTH)
                eyes_closed = ear < EYE_CLOSED_RATIO
                mouth_open = mar > MOUTH_OPEN_RATIO

                if face_idx == 0:
                    if eyes_closed and not eyes_were_closed:
                        blinks += 1
                    eyes_were_closed = eyes_closed

                    lines += [
                        ("Eyes: CLOSED" if eyes_closed else "Eyes: open", RED if eyes_closed else GREEN),
                        ("Mouth: OPEN" if mouth_open else "Mouth: closed", RED if mouth_open else GREEN),
                        (f"Blinks: {blinks}", YELLOW),
                        (f"EAR {ear:.2f}  |  MAR {mar:.2f}", MUTED),
                    ]

            draw_panel(frame, "Face Landmarker", lines, footer="M mesh | R reset | S shot | Q quit")
            key = app.show(frame)
            if key is None:
                break
            if key == ord("m"):
                show_mesh = not show_mesh
            elif key == ord("r"):
                blinks = 0

    app.close()


if __name__ == "__main__":
    main()
