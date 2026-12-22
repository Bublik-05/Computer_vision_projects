# Computer Vision Projects

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![YOLO](https://img.shields.io/badge/Ultralytics-YOLO26-00FFFF)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks-0097A7?logo=google&logoColor=white)
![DepthAI](https://img.shields.io/badge/DepthAI-v3-FF6B00)

A collection of real-time computer vision demos that run on an ordinary webcam:
object detection, face and hand landmarks, and a touch-free virtual mouse.
Every demo shares the same on-screen HUD (FPS, live stats, hotkeys) and the same
command-line options, works on a webcam, a video or a photo, and can be started from one launcher.

![All demos](docs/preview.png)

## Projects

| Demo | What it does | Stack |
|---|---|---|
| [Object Detection](projects/object_detection/main.py) | Detects 80 COCO classes in real time and shows per-class counts and inference time | YOLO26, OpenCV |
| [DepthAI + YOLO](projects/depthai_detection/main.py) | Routes webcam frames through a DepthAI v3 pipeline via a custom host node, then runs YOLO; the same pipeline can be pointed at an OAK camera | DepthAI v3, YOLO11 |
| [Face Landmarks](projects/face_landmarks/main.py) | 478-point face mesh, eye/mouth state from aspect ratios (EAR / MAR), blink counter | MediaPipe Face Landmarker |
| [Hand Tracking](projects/hand_tracking/main.py) | Skeletons for up to two hands, left/right labels, raised-finger counting | MediaPipe Hand Landmarker |
| [Virtual Mouse](projects/virtual_mouse/main.py) | Moves the system cursor with your index finger; pinch to click or drag, two fingers to scroll | MediaPipe, PyAutoGUI |

## Screenshots

<table>
  <tr>
    <td width="50%"><b>Object Detection</b><br><img src="docs/screenshots/object_detection.png" alt="YOLO object detection"></td>
    <td width="50%"><b>DepthAI + YOLO</b><br><img src="docs/screenshots/depthai_detection.png" alt="DepthAI pipeline with YOLO"></td>
  </tr>
  <tr>
    <td><b>Face Landmarks</b><br><img src="docs/screenshots/face_landmarks.png" alt="Face mesh with eye and mouth state"></td>
    <td><b>Hand Tracking</b><br><img src="docs/screenshots/hand_tracking.png" alt="Two-hand skeleton with finger count"></td>
  </tr>
  <tr>
    <td><b>Virtual Mouse</b><br><img src="docs/screenshots/virtual_mouse.png" alt="Virtual mouse in move mode with screen minimap"></td>
    <td valign="top"><br>All screenshots are produced by the demos themselves, run on sample
    images with <code>--source</code> and <code>--save</code>. Rebuild them with
    <code>python tools/make_screenshots.py</code>.<br><br>
    For photos and videos the Virtual Mouse runs in <b>preview</b> mode and never moves
    the real cursor.</td>
  </tr>
</table>

## Quick start

```bash
git clone https://github.com/Bublik-05/Computer_vision_projects.git
cd Computer_vision_projects

python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python launcher.py          # pick a demo from the menu
python launcher.py mouse    # or launch one directly: yolo, depthai, face, hands, mouse
```

Each demo also runs on its own, for example `python projects/face_landmarks/main.py`.
YOLO weights are downloaded into `models/` on the first run; the MediaPipe models are included.

## Controls

| Key | Action |
|---|---|
| `Q` / `Esc` | Quit |
| `S` | Save a screenshot to `screenshots/` |
| `M` | Face Landmarks: toggle the full mesh |
| `R` | Face Landmarks: reset the blink counter |
| `P` | Virtual Mouse: pause / resume cursor control |

### Virtual Mouse gestures

| Gesture | Action |
|---|---|
| Index finger | Move the cursor (the grey frame on screen maps to the whole display) |
| Pinch thumb + index | Mouse down; release to click, hold and move to drag |
| Index + middle finger together | Scroll mode: move your hand up or down |

Thresholds are measured relative to the size of your hand, so gestures work at any
distance from the camera. Throwing the cursor into a screen corner triggers
PyAutoGUI's fail-safe and stops the script.

## Command-line options

All demos accept:

| Option | Meaning |
|---|---|
| `--source 0` | Webcam index, or a path to an image or video file |
| `--width 1280` `--height 720` | Frame size (photos and videos are fitted into it) |
| `--save out.png` | Run without a window and save the final frame |

Additional options:

| Demo | Options |
|---|---|
| Object Detection | `--model yolo26n.pt` `--conf 0.5` `--imgsz 640` |
| DepthAI + YOLO | `--model yolo11n.pt` `--conf 0.4` `--imgsz 256` |
| Face Landmarks | `--faces 1` |
| Hand Tracking | `--hands 2` |
| Virtual Mouse | `--smoothing 0.25` `--margin 0.15` |

Examples:

```bash
python launcher.py yolo --model yolo26s.pt --conf 0.35       # larger, more accurate model
python launcher.py hands --source my_video.mp4               # run on a video file
python launcher.py face --source photo.jpg --save result.png # process a photo headless
```

## Project structure

```
.
├── launcher.py              # menu to start any demo
├── common/
│   └── utils.py             # frame sources, FPS counter, HUD panel, hotkeys
├── docs/                    # README screenshots
├── tools/
│   └── make_screenshots.py  # regenerates docs/ from sample images
├── models/                  # MediaPipe .task models (YOLO weights are downloaded here)
└── projects/
    ├── object_detection/
    ├── depthai_detection/
    ├── face_landmarks/
    ├── hand_tracking/
    └── virtual_mouse/
```

## How it works

- **Face state.** Instead of comparing raw landmark coordinates, the eye aspect ratio
  (eye height / eye width) and mouth aspect ratio are computed. They do not depend on
  how far you are from the camera, so one threshold works for everyone.
  A blink is counted on each open → closed transition.
- **Virtual mouse.** Fingertip coordinates are mapped from an inner region of the frame
  to the full screen and smoothed with an exponential moving average to remove jitter.
  Clicks use hysteresis (separate press and release thresholds), so the button does not
  flicker when your fingers hover at the boundary.
- **DepthAI.** `HostCamera` is a `ThreadedHostNode` that turns OpenCV frames into
  `dai.ImgFrame` messages, showing how a host-side source plugs into a DepthAI v3 pipeline.
- **Hand tracking.** A finger counts as raised when its tip is further from the wrist than
  its middle joint, so counting works however the hand is rotated. MediaPipe labels
  handedness assuming a mirrored selfie image; labels are swapped for photos and videos.

## Credits

Sample images in the screenshots come from the public example assets of
[Ultralytics](https://github.com/ultralytics/ultralytics) and
[MediaPipe](https://github.com/google-ai-edge/mediapipe).
