"""Real-time object detection on a webcam, video or image with Ultralytics YOLO."""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ultralytics import YOLO

from common import MODELS_DIR, App, FPSCounter, base_parser, draw_panel
from common.utils import GREEN, MUTED, YELLOW

WINDOW = "Object Detection | YOLO"


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--model", default="yolo26n.pt", help="YOLO weights (downloaded automatically)")
    parser.add_argument("--conf", type=float, default=0.5, help="confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="inference image size")
    args = parser.parse_args()

    weights = MODELS_DIR / args.model if not Path(args.model).is_absolute() else Path(args.model)
    model = YOLO(str(weights))
    app = App(args, WINDOW, mirror=False)
    fps = FPSCounter()

    for frame in app.frames():
        result = model(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        annotated = result.plot()

        counts = Counter(result.names[int(c)] for c in result.boxes.cls)
        lines = [
            (f"FPS: {fps.tick():.1f}", GREEN),
            (f"Inference: {result.speed['inference']:.1f} ms", MUTED),
            (f"Objects: {sum(counts.values())}", YELLOW),
        ]
        lines += [(f"  {name}: {n}", YELLOW) for name, n in counts.most_common(5)]
        draw_panel(annotated, f"YOLO  ({Path(args.model).stem})", lines)

        if app.show(annotated) is None:
            break

    app.close()


if __name__ == "__main__":
    main()
