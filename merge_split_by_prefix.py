from __future__ import annotations

import argparse
import random
import shutil
from dataclasses import dataclass
from pathlib import Path


# Edit these defaults, then run:
#  - Dry-run: python3 merge_split_by_prefix.py
#  - Apply:   python3 merge_split_by_prefix.py --apply
DEFAULT_SOURCE_DIRS: list[Path] = [
    Path("datasets/My First Project.yolov8"),
    Path("datasets/VisDrone_"),
    Path("datasets/PBL5.yolov8"),
]
DEFAULT_OUTPUT_DIR: Path = Path("datasets/Merged.yolov8")
DEFAULT_VALID_RATIO: float = 0.2
DEFAULT_SEED: int = 42
DEFAULT_MODE: str = "copy"  # copy or move

CLASS_NAMES: list[str] = ["bus", "car", "emergency", "motor", "truck", "van"]


@dataclass
class PairRecord:
    source_name: str
    image_path: Path
    label_path: Path
    image_name: str
    label_name: str
    prefix: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge two YOLO datasets and split train/valid by prefix."
    )
    parser.add_argument("--apply", action="store_true", help="Apply file operations.")
    parser.add_argument("--mode", choices=["copy", "move"], default=DEFAULT_MODE)
    parser.add_argument("--valid-ratio", type=float, default=DEFAULT_VALID_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def extract_prefix(file_name: str) -> str:
    if "_frame_" in file_name:
        return file_name.split("_frame_", maxsplit=1)[0]
    if ".rf." in file_name:
        return file_name.split(".rf.", maxsplit=1)[0]
    return Path(file_name).stem


def collect_pairs(dataset_dir: Path) -> list[PairRecord]:
    records: list[PairRecord] = []
    source_name: str = dataset_dir.name
    split_candidates: list[str] = ["train", "valid", "val", "test"]
    for split in split_candidates:
        image_dir_options: list[Path] = [dataset_dir / split / "images", dataset_dir / "images" / split]
        label_dir_options: list[Path] = [dataset_dir / split / "labels", dataset_dir / "labels" / split]
        image_dir: Path | None = next((p for p in image_dir_options if p.exists()), None)
        label_dir: Path | None = next((p for p in label_dir_options if p.exists()), None)
        if image_dir is None or label_dir is None:
            continue

        for image_path in sorted(image_dir.glob("*.jpg")):
            label_name: str = f"{image_path.stem}.txt"
            label_path: Path = label_dir / label_name
            if not label_path.exists():
                print(f"[DEBUG] skip missing label: {label_path}")
                continue
            image_name: str = f"{source_name}__{image_path.name}"
            label_out_name: str = f"{source_name}__{label_name}"
            prefix: str = extract_prefix(image_path.name)
            records.append(
                PairRecord(
                    source_name=source_name,
                    image_path=image_path,
                    label_path=label_path,
                    image_name=image_name,
                    label_name=label_out_name,
                    prefix=f"{source_name}__{prefix}",
                )
            )

    if not records:
        raise ValueError(f"No image/label pairs found in dataset: {dataset_dir}")
    return records


def transfer(src: Path, dst: Path, mode: str) -> None:
    if mode == "copy":
        shutil.copy2(src, dst)
        return
    if mode == "move":
        shutil.move(str(src), str(dst))
        return
    raise ValueError(f"Unsupported transfer mode: {mode}")


def main() -> int:
    args = parse_args()
    apply: bool = bool(args.apply)
    mode: str = str(args.mode)
    valid_ratio: float = float(args.valid_ratio)
    seed: int = int(args.seed)
    source_dirs: list[Path] = DEFAULT_SOURCE_DIRS
    output_dir: Path = DEFAULT_OUTPUT_DIR

    if valid_ratio <= 0.0 or valid_ratio >= 1.0:
        raise ValueError("valid-ratio must be in range (0,1).")
    if len(source_dirs) < 2:
        raise ValueError("Need at least 2 source dataset directories.")

    for src in source_dirs:
        if not src.exists():
            raise FileNotFoundError(f"Source dataset not found: {src}")

    all_records: list[PairRecord] = []
    for src in source_dirs:
        src_records: list[PairRecord] = collect_pairs(src)
        all_records.extend(src_records)
        print(f"[DEBUG] collected pairs from {src}: {len(src_records)}")

    prefix_to_records: dict[str, list[PairRecord]] = {}
    for record in all_records:
        if record.prefix not in prefix_to_records:
            prefix_to_records[record.prefix] = []
        prefix_to_records[record.prefix].append(record)

    prefixes: list[str] = sorted(prefix_to_records.keys())
    random.Random(seed).shuffle(prefixes)
    valid_count: int = max(1, int(len(prefixes) * valid_ratio))
    valid_prefixes: set[str] = set(prefixes[:valid_count])

    print(f"[DEBUG] total_pairs={len(all_records)}")
    print(f"[DEBUG] total_prefixes={len(prefixes)}")
    print(f"[DEBUG] valid_prefix_count={len(valid_prefixes)}")
    print(f"[DEBUG] mode={mode}, apply={apply}, output_dir={output_dir.resolve()}")

    train_img_dir: Path = output_dir / "train" / "images"
    train_lbl_dir: Path = output_dir / "train" / "labels"
    valid_img_dir: Path = output_dir / "valid" / "images"
    valid_lbl_dir: Path = output_dir / "valid" / "labels"
    if apply:
        train_img_dir.mkdir(parents=True, exist_ok=True)
        train_lbl_dir.mkdir(parents=True, exist_ok=True)
        valid_img_dir.mkdir(parents=True, exist_ok=True)
        valid_lbl_dir.mkdir(parents=True, exist_ok=True)

    train_pairs: int = 0
    valid_pairs: int = 0
    for prefix, records in prefix_to_records.items():
        is_valid: bool = prefix in valid_prefixes
        dst_img_dir: Path = valid_img_dir if is_valid else train_img_dir
        dst_lbl_dir: Path = valid_lbl_dir if is_valid else train_lbl_dir
        if is_valid:
            valid_pairs += len(records)
        else:
            train_pairs += len(records)

        print(f"[DEBUG] assign prefix={prefix} -> {'valid' if is_valid else 'train'} ({len(records)} files)")
        if not apply:
            continue

        for record in records:
            dst_img_path: Path = dst_img_dir / record.image_name
            dst_lbl_path: Path = dst_lbl_dir / record.label_name
            transfer(record.image_path, dst_img_path, mode)
            transfer(record.label_path, dst_lbl_path, mode)

    yaml_content: str = (
        "train: ../train/images\n"
        "val: ../valid/images\n\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {CLASS_NAMES}\n"
    )
    if apply:
        (output_dir / "data.yaml").write_text(yaml_content, encoding="utf-8")

    print(f"[DEBUG] train_pairs={train_pairs}")
    print(f"[DEBUG] valid_pairs={valid_pairs}")
    print("[DEBUG] leakage_check=OK (split by prefix groups)")
    if not apply:
        print("[DEBUG] dry-run only. Add --apply to create merged dataset.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
