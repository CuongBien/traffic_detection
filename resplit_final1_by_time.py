from __future__ import annotations

import argparse
import re
import shutil
from dataclasses import dataclass
from pathlib import Path


IMAGE_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
SPLIT_ORDER: dict[str, int] = {"train": 0, "valid": 1, "val": 1, "test": 2}


@dataclass(frozen=True)
class PairRecord:
    image_path: Path
    label_path: Path
    image_name: str
    label_name: str
    sort_key: tuple[str, int, str, int, str]


def parse_args() -> argparse.Namespace:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Merge Final1 splits and re-split by time order (older->train, newer->val/test)."
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/Work.yolov8"))
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/Work2.yolov8"))
    # If train is augmented x3, this default keeps effective contribution near 80/10/10.
    parser.add_argument("--train-ratio", type=float, default=0.57)
    parser.add_argument("--val-ratio", type=float, default=0.215)
    parser.add_argument("--test-ratio", type=float, default=0.215)
    parser.add_argument("--apply", action="store_true", help="Write files. Without this flag: dry-run only.")
    return parser.parse_args()


def extract_prefix(file_name: str) -> str:
    stem: str = Path(file_name).stem
    stem = re.sub(r"\.rf\..*$", "", stem, flags=re.IGNORECASE)
    if "_frame_" in stem:
        return stem.split("_frame_", maxsplit=1)[0].lower()
    if "_img_" in stem:
        return stem.split("_img_", maxsplit=1)[0].lower()
    if "_" in stem:
        parts: list[str] = stem.split("_")
        return "_".join(parts[:2]).lower()
    return stem.lower()


def extract_time_key(file_name: str, split_name: str) -> tuple[str, int, str, int, str]:
    stem: str = Path(file_name).stem
    stem_lower: str = stem.lower()

    # Common camera naming: 20260320_10_31_43, 2026-03-20_10-31-43, etc.
    timestamp_match = re.search(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})[-_]?(\d{2})[-_]?(\d{2})[-_]?(\d{2})", stem)
    if timestamp_match is None:
        timestamp_key: str = "99999999999999"
    else:
        timestamp_key = "".join(timestamp_match.groups())

    frame_match = re.search(r"(?:frame|img|image)[-_]?(\d+)", stem_lower)
    if frame_match is None:
        tail_num_match = re.search(r"(\d+)$", stem_lower)
        frame_index: int = int(tail_num_match.group(1)) if tail_num_match is not None else -1
    else:
        frame_index = int(frame_match.group(1))

    split_rank: int = SPLIT_ORDER[split_name]
    return (timestamp_key, frame_index, stem_lower, split_rank, file_name.lower())


def collect_pairs(dataset_dir: Path) -> list[PairRecord]:
    all_pairs: list[PairRecord] = []
    split_candidates: list[str] = ["train", "valid", "val", "test"]

    for split_name in split_candidates:
        images_dir: Path = dataset_dir / split_name / "images"
        labels_dir: Path = dataset_dir / split_name / "labels"
        if not images_dir.is_dir() or not labels_dir.is_dir():
            print(f"[debug] skip split (missing images/labels): {split_name}")
            continue

        for label_path in sorted(labels_dir.glob("*.txt"), key=lambda p: p.name.lower()):
            stem: str = label_path.stem
            image_path: Path | None = None
            for ext in IMAGE_EXTS:
                candidate: Path = images_dir / f"{stem}{ext}"
                if candidate.is_file():
                    image_path = candidate
                    break
            if image_path is None:
                print(f"[debug] missing image for label: {label_path}")
                continue

            image_name: str = f"{split_name}__{image_path.name}"
            label_name: str = f"{split_name}__{label_path.name}"
            sort_key: tuple[str, int, str, int, str] = extract_time_key(image_path.name, split_name)
            all_pairs.append(
                PairRecord(
                    image_path=image_path,
                    label_path=label_path,
                    image_name=image_name,
                    label_name=label_name,
                    sort_key=sort_key,
                )
            )

    if len(all_pairs) == 0:
        raise ValueError(f"No image/label pairs found in {dataset_dir}")
    return sorted(all_pairs, key=lambda p: p.sort_key)


def split_each_prefix_by_time(
    records: list[PairRecord], train_ratio: float, val_ratio: float, test_ratio: float
) -> dict[str, str]:
    ratio_sum: float = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-9:
        raise ValueError(f"Ratios must sum to 1.0, got {ratio_sum}")

    groups: dict[str, list[PairRecord]] = {}
    for record in records:
        prefix: str = extract_prefix(record.image_path.name)
        if prefix not in groups:
            groups[prefix] = []
        groups[prefix].append(record)

    assignment: dict[str, str] = {}
    for prefix, group_records in groups.items():
        ordered: list[PairRecord] = sorted(group_records, key=lambda p: p.sort_key)
        n_total: int = len(ordered)
        if n_total == 1:
            assignment[ordered[0].image_name] = "train"
            print(f"[debug] small_prefix={prefix} size=1 -> train=1 val=0 test=0")
            continue
        if n_total == 2:
            assignment[ordered[0].image_name] = "train"
            assignment[ordered[1].image_name] = "test"
            print(f"[debug] small_prefix={prefix} size=2 -> train=1 val=0 test=1")
            continue

        n_train: int = int(n_total * train_ratio)
        n_val: int = int(n_total * val_ratio)
        n_test: int = n_total - n_train - n_val

        if n_train <= 0 or n_val <= 0 or n_test <= 0:
            n_train = max(1, n_train)
            n_val = max(1, n_val)
            n_test = n_total - n_train - n_val
            if n_test <= 0:
                n_test = 1
                n_val = max(1, n_total - n_train - n_test)
            if n_total - n_train - n_val - n_test != 0:
                n_train = n_total - n_val - n_test
            if n_train <= 0 or n_val <= 0 or n_test <= 0:
                raise ValueError(
                    f"Invalid per-prefix split for '{prefix}': train={n_train}, val={n_val}, test={n_test}."
                )

        for idx, record in enumerate(ordered):
            if idx < n_train:
                assignment[record.image_name] = "train"
            elif idx < n_train + n_val:
                assignment[record.image_name] = "val"
            else:
                assignment[record.image_name] = "test"

    print(f"[debug] prefix_groups={len(groups)}")
    return assignment


def split_indices(total_count: int, train_ratio: float, val_ratio: float, test_ratio: float) -> tuple[int, int]:
    ratio_sum: float = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-9:
        raise ValueError(f"Ratios must sum to 1.0, got {ratio_sum}")

    train_end: int = int(total_count * train_ratio)
    val_end: int = train_end + int(total_count * val_ratio)
    if train_end <= 0 or val_end <= train_end or val_end >= total_count:
        raise ValueError(
            f"Invalid split boundaries with total={total_count}: train_end={train_end}, val_end={val_end}. "
            "Adjust ratios or use more data."
        )
    return (train_end, val_end)


def write_dataset(
    records: list[PairRecord],
    output_dir: Path,
    assignment: dict[str, str],
    apply: bool,
) -> None:
    split_to_dirs: dict[str, tuple[Path, Path]] = {
        "train": (output_dir / "train" / "images", output_dir / "train" / "labels"),
        "val": (output_dir / "val" / "images", output_dir / "val" / "labels"),
        "test": (output_dir / "test" / "images", output_dir / "test" / "labels"),
    }
    split_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    if apply:
        if output_dir.exists():
            raise FileExistsError(f"Output already exists, please remove first: {output_dir}")
        for image_dir, label_dir in split_to_dirs.values():
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)

    for record in records:
        split_name: str = assignment[record.image_name]
        split_counts[split_name] += 1

        if not apply:
            continue
        image_dir, label_dir = split_to_dirs[split_name]
        shutil.copy2(record.image_path, image_dir / record.image_name)
        shutil.copy2(record.label_path, label_dir / record.label_name)

    print(f"[debug] total_pairs={len(records)}")
    print(f"[debug] train_count={split_counts['train']}, val_count={split_counts['val']}, test_count={split_counts['test']}")
    print(f"[debug] first_file={records[0].image_path.name}")
    print(f"[debug] last_file={records[-1].image_path.name}")

    if apply:
        data_yaml: Path = output_dir / "data.yaml"
        data_yaml.write_text(
            "train: ../train/images\n"
            "val: ../val/images\n"
            "test: ../test/images\n\n"
            "nc: 4\n"
            "names: ['bus', 'car', 'motor', 'truck']\n",
            encoding="utf-8",
        )
        print(f"[debug] wrote: {data_yaml}")
        print(f"[debug] done: {output_dir}")
    else:
        print("[debug] dry-run only. Add --apply to write files.")


def main() -> int:
    args: argparse.Namespace = parse_args()
    dataset_dir: Path = args.dataset_dir.resolve()
    output_dir: Path = args.output_dir.resolve()
    train_ratio: float = float(args.train_ratio)
    val_ratio: float = float(args.val_ratio)
    test_ratio: float = float(args.test_ratio)
    apply: bool = bool(args.apply)

    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset dir not found: {dataset_dir}")

    print(f"[debug] dataset_dir={dataset_dir}")
    print(f"[debug] output_dir={output_dir}")
    print(f"[debug] ratios train/val/test = {train_ratio}/{val_ratio}/{test_ratio}")
    print(f"[debug] apply={apply}")

    records: list[PairRecord] = collect_pairs(dataset_dir)
    assignment: dict[str, str] = split_each_prefix_by_time(records, train_ratio, val_ratio, test_ratio)
    write_dataset(records, output_dir, assignment, apply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
