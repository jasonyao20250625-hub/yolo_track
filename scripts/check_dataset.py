from __future__ import annotations

import argparse
from pathlib import Path

import yaml


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_data_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_split(root: Path, split_value: str) -> Path:
    split = Path(split_value)
    return split if split.is_absolute() else root / split


def check_split(root: Path, image_dir: Path, split_name: str) -> tuple[int, int, list[str]]:
    issues: list[str] = []
    images = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    missing = 0

    for image in images:
        rel = image.relative_to(root)
        parts = list(rel.parts)
        if "images" in parts:
            parts[parts.index("images")] = "labels"
        label = root.joinpath(*parts).with_suffix(".txt")
        if not label.exists():
            missing += 1
            if len(issues) < 10:
                issues.append(f"{split_name}: missing label for {image}")
            continue

        for line_no, line in enumerate(label.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                issues.append(f"{label}:{line_no}: expected 5 fields, got {len(fields)}")
                break
            try:
                cls, x, y, w, h = map(float, fields)
            except ValueError:
                issues.append(f"{label}:{line_no}: non-numeric YOLO row")
                break
            if int(cls) != cls or min(x, y, w, h) < 0 or max(x, y, w, h) > 1:
                issues.append(f"{label}:{line_no}: class must be int and boxes normalized to 0..1")
                break

    return len(images), missing, issues


def main() -> None:
    parser = argparse.ArgumentParser(description="Check YOLO dataset image/label pairing.")
    parser.add_argument("--data", type=Path, default=Path("configs/sow_piglet.yaml"))
    args = parser.parse_args()

    data = load_data_yaml(args.data)
    root = Path(data["path"]).expanduser()
    all_issues: list[str] = []

    for split_name in ("train", "val", "test"):
        if split_name not in data:
            continue
        image_dir = resolve_split(root, data[split_name])
        if not image_dir.exists():
            if split_name != "test":
                all_issues.append(f"{split_name}: image dir does not exist: {image_dir}")
            continue
        count, missing, issues = check_split(root, image_dir, split_name)
        print(f"{split_name}: {count} images, {missing} missing labels")
        all_issues.extend(issues)

    if all_issues:
        print("\nIssues:")
        for issue in all_issues[:30]:
            print(f"- {issue}")
        raise SystemExit(1)

    print("Dataset check passed.")


if __name__ == "__main__":
    main()
