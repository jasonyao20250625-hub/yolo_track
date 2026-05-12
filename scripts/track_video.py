from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO detection + tracking on videos.")
    parser.add_argument("--weights", type=Path, required=True, help="Best detector weights, e.g. runs/.../best.pt")
    parser.add_argument("--source", required=True, help="Video file, folder, camera id, or RTSP URL.")
    parser.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml or botsort.yaml")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs/sow_piglet")
    parser.add_argument("--name", default="track")
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    model.track(
        source=args.source,
        tracker=args.tracker,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        project=args.project,
        name=args.name,
        save=True,
        save_txt=True,
        persist=True,
    )


if __name__ == "__main__":
    main()
