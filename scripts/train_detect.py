from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO detector for sow and piglet.")
    parser.add_argument("--data", type=Path, default=Path("configs/sow_piglet.yaml"))
    parser.add_argument("--model", default="yoloV26.pt", help="Pretrained .pt or model .yaml.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="GPU id, 'cpu', or comma-separated GPU ids.")
    parser.add_argument("--project", default="runs/sow_piglet")
    parser.add_argument("--name", default="detector")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=30,
        close_mosaic=10,
        workers=8,
    )


if __name__ == "__main__":
    main()
