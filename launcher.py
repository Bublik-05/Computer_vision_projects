"""Interactive menu to launch any demo in this repository.

    python launcher.py            # pick from a menu
    python launcher.py hands      # launch directly by key
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DEMOS = {
    "yolo": ("Object Detection", "projects/object_detection/main.py", "YOLO26 real-time detection"),
    "depthai": ("DepthAI + YOLO", "projects/depthai_detection/main.py", "YOLO inside a DepthAI v3 pipeline"),
    "face": ("Face Landmarks", "projects/face_landmarks/main.py", "478-point mesh, blink & mouth detection"),
    "hands": ("Hand Tracking", "projects/hand_tracking/main.py", "two-hand skeleton + finger counting"),
    "mouse": ("Virtual Mouse", "projects/virtual_mouse/main.py", "control the cursor with gestures"),
}


def run(key: str, extra: list[str]) -> int:
    name, script, _ = DEMOS[key]
    print(f"\n>>> Launching {name}  (press Q in the window to quit)\n")
    return subprocess.call([sys.executable, str(ROOT / script), *extra])


def menu() -> str | None:
    keys = list(DEMOS)
    print("\n  Computer Vision Projects\n  " + "-" * 24)
    for i, key in enumerate(keys, 1):
        name, _, desc = DEMOS[key]
        print(f"  {i}. {name:<18} {desc}")
    print("  0. Exit\n")
    choice = input("  Select a demo: ").strip().lower()
    if choice in DEMOS:
        return choice
    if choice.isdigit() and 1 <= int(choice) <= len(keys):
        return keys[int(choice) - 1]
    return None


def main() -> None:
    if len(sys.argv) > 1:
        key = sys.argv[1].lower()
        if key not in DEMOS:
            sys.exit(f"Unknown demo '{key}'. Choose from: {', '.join(DEMOS)}")
        sys.exit(run(key, sys.argv[2:]))

    while (key := menu()) is not None:
        run(key, [])


if __name__ == "__main__":
    main()
