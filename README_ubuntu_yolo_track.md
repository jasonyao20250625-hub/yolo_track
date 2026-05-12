# Ubuntu YOLO Sow/Piglet Detection + Tracking

This project assumes your annotation has already been exported in YOLO format.

## 1. Dataset layout

Put the dataset on Ubuntu like this:

```text
/home/ubuntu/datasets/sow_piglet/
  images/train/
  images/val/
  images/test/
  labels/train/
  labels/val/
  labels/test/
```

Each label row should be:

```text
class_id x_center y_center width height
```

Values must be normalized to `0..1`.

Default classes:

```text
0 sow
1 piglet
```

Edit `configs/sow_piglet.yaml` if your dataset path or class order is different.

## 2. Install

```bash
cd ~/yolo_track
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Check CUDA:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 3. Check labels

```bash
python scripts/check_dataset.py --data configs/sow_piglet.yaml
```

## 4. Train detector

Use your YOLOV26 pretrained weights or model config:

```bash
python scripts/train_detect.py \
  --data configs/sow_piglet.yaml \
  --model yoloV26.pt \
  --epochs 100 \
  --imgsz 960 \
  --batch 16 \
  --device 0
```

The best weights are usually saved under:

```text
runs/sow_piglet/detector/weights/best.pt
```

## 5. Track video

```bash
python scripts/track_video.py \
  --weights runs/sow_piglet/detector/weights/best.pt \
  --source /path/to/video.mp4 \
  --tracker bytetrack.yaml \
  --imgsz 960 \
  --conf 0.25 \
  --device 0
```

Try `--tracker botsort.yaml` if identities switch often.

## Practical training notes

- If piglets are small and dense, start with `--imgsz 960` or `1280`.
- If GPU memory is not enough, reduce `--batch`.
- If many piglets are occluded, label partially visible piglets consistently.
- Keep validation videos/farms separate from training when possible, so mAP reflects real deployment.
- For tracking, tune confidence first: too low creates false tracks, too high drops occluded piglets.
