"""YOLO detection on frames routed through a DepthAI v3 pipeline.

A host-side node reads the webcam and publishes frames into the DepthAI
pipeline, so the same code path can later be pointed at an OAK camera.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import depthai as dai
from ultralytics import YOLO

from common import MODELS_DIR, App, FPSCounter, FrameSource, base_parser, draw_panel
from common.utils import GREEN, MUTED, YELLOW

WINDOW = "DepthAI + YOLO"


class HostCamera(dai.node.ThreadedHostNode):
    """Publishes frames from a webcam / video / image as DepthAI ImgFrame messages."""

    def __init__(self):
        super().__init__()
        self.output = self.createOutput()
        self._args = ("0", 1280, 720)

    def configure(self, source: str, width: int, height: int) -> None:
        self._args = (source, width, height)

    def run(self):
        cap = FrameSource(*self._args, mirror=False)
        try:
            while self.isRunning():
                ok, frame = cap.read()
                if not ok:
                    break
                img = dai.ImgFrame()
                img.setData(frame)
                img.setWidth(frame.shape[1])
                img.setHeight(frame.shape[0])
                img.setType(dai.ImgFrame.Type.BGR888i)
                self.output.send(img)
        finally:
            cap.release()


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO weights (downloaded automatically)")
    parser.add_argument("--conf", type=float, default=0.4, help="confidence threshold")
    parser.add_argument("--imgsz", type=int, default=256, help="inference image size")
    args = parser.parse_args()

    model = YOLO(str(MODELS_DIR / args.model))
    fps = FPSCounter()
    app = App(args, WINDOW, open_source=False)

    with dai.Pipeline(createImplicitDevice=False) as pipeline:
        camera = pipeline.create(HostCamera)
        camera.configure(args.source, args.width, args.height)
        queue = camera.output.createOutputQueue()

        pipeline.start()

        while pipeline.isRunning():
            frame = queue.get().getCvFrame()
            result = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            annotated = result.plot()

            draw_panel(annotated, "DepthAI pipeline + YOLO", [
                (f"FPS: {fps.tick():.1f}", GREEN),
                (f"Inference: {result.speed['inference']:.1f} ms @ {args.imgsz}px", MUTED),
                (f"Objects: {len(result.boxes)}", YELLOW),
                (f"DepthAI v{dai.__version__}", MUTED),
            ])

            if app.show(annotated) is None:
                pipeline.stop()
                break

    app.close()


if __name__ == "__main__":
    main()
