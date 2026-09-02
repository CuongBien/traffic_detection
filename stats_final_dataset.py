from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path


IMAGE_SUFFIXES: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})


@dataclass(frozen=True)
class SplitStats:
    split_name: str
    image_paths: list[Path]
    label_paths: list[Path]
    objects_per_class: dict[int, int]
    total_objects: int
    empty_label_files: int
    images_without_label_file: int
    label_files_without_image: int


@dataclass(frozen=True)
class DatasetReport:
    dataset_root: Path
    class_count: int
    class_names: list[str]
    splits: dict[str, SplitStats]


def parse_args() -> argparse.Namespace:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Statistics for YOLO-format dataset (e.g. datasets/Work3.yolov8)."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("datasets/Work3.yolov8"),
        help="Root folder containing train/valid (and optionally test) with images/ and labels/.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Which splits to scan (only existing folders are used).",
    )
    return parser.parse_args()


def _parse_int_after_key(text: str, key: str) -> int | None:
    pattern: str = rf"^{re.escape(key)}\s*:\s*(\d+)\s*$"
    match_obj: re.Match[str] | None = re.search(pattern, text, flags=re.MULTILINE)
    if match_obj is None:
        return None
    return int(match_obj.group(1))


def _parse_names_list(text: str) -> list[str] | None:
    match_obj: re.Match[str] | None = re.search(
        r"^names\s*:\s*(\[.*\])\s*$", text, flags=re.MULTILINE | re.DOTALL
    )
    if match_obj is None:
        return None
    raw: str = match_obj.group(1).strip()
    # Expect YAML-like list: ['a', 'b'] or [a, b]
    inner: str = raw.strip("[]")
    if not inner:
        return []
    parts: list[str] = []
    for chunk in inner.split(","):
        token: str = chunk.strip().strip("'\"")
        if token:
            parts.append(token)
    return parts


def load_class_info_from_yaml(yaml_path: Path) -> tuple[int, list[str]]:
    print(f"[debug] Reading class info from {yaml_path}")
    text: str = yaml_path.read_text(encoding="utf-8")
    nc_val: int | None = _parse_int_after_key(text, "nc")
    names_val: list[str] | None = _parse_names_list(text)
    if nc_val is None:
        raise ValueError(f"Could not parse 'nc' in {yaml_path}")
    if names_val is None:
        names_val = []
    if len(names_val) > 0 and len(names_val) != nc_val:
        print(
            f"[debug] Warning: nc={nc_val} but names has {len(names_val)} entries; "
            "using min length for display."
        )
    return nc_val, names_val


def list_images(images_dir: Path) -> list[Path]:
    if not images_dir.is_dir():
        return []
    result: list[Path] = []
    for p in images_dir.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() in IMAGE_SUFFIXES:
            result.append(p)
    result.sort(key=lambda x: x.name.lower())
    return result


def label_path_for_image(image_path: Path, labels_dir: Path) -> Path:
    return labels_dir / f"{image_path.stem}.txt"


def parse_yolo_label_line(line: str, label_file: Path, line_no: int) -> int:
    stripped: str = line.strip()
    if not stripped or stripped.startswith("#"):
        raise ValueError(f"Empty or comment-only line should be skipped before parse: {label_file}:{line_no}")
    parts: list[str] = stripped.split()
    if len(parts) < 1:
        raise ValueError(f"Invalid label line at {label_file}:{line_no}")
    class_id_text: str = parts[0]
    try:
        class_id: int = int(class_id_text)
    except ValueError as exc:
        raise ValueError(f"Invalid class id at {label_file}:{line_no}") from exc
    return class_id


def count_objects_in_label_file(label_path: Path) -> dict[int, int]:
    counts: dict[int, int] = {}
    text: str = label_path.read_text(encoding="utf-8")
    line_no: int = 0
    for line in text.splitlines():
        line_no += 1
        stripped: str = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        class_id: int = parse_yolo_label_line(stripped, label_path, line_no)
        counts[class_id] = counts.get(class_id, 0) + 1
    return counts


def build_split_stats(
    dataset_root: Path,
    split_name: str,
    class_count: int,
) -> SplitStats | None:
    split_root: Path = dataset_root / split_name
    images_dir: Path = split_root / "images"
    labels_dir: Path = split_root / "labels"
    if not split_root.is_dir():
        print(f"[debug] Skip missing split folder: {split_root}")
        return None
    if not images_dir.is_dir():
        print(f"[debug] Skip split without images dir: {images_dir}")
        return None
    if not labels_dir.is_dir():
        print(f"[debug] Skip split without labels dir: {labels_dir}")
        return None

    image_paths: list[Path] = list_images(images_dir)
    objects_per_class: dict[int, int] = {}
    total_objects: int = 0
    empty_label_files: int = 0
    images_without_label: int = 0
    label_paths_seen: set[Path] = set()

    for img_path in image_paths:
        lp: Path = label_path_for_image(img_path, labels_dir)
        if not lp.is_file():
            images_without_label += 1
            print(f"[debug] No label file for image: {img_path.name}")
            continue
        label_paths_seen.add(lp)
        counts: dict[int, int] = count_objects_in_label_file(lp)
        if len(counts) == 0:
            empty_label_files += 1
        for cid, n in counts.items():
            if cid < 0 or cid >= class_count:
                raise ValueError(
                    f"Class id {cid} out of range [0, {class_count - 1}] in {lp}"
                )
            objects_per_class[cid] = objects_per_class.get(cid, 0) + n
            total_objects += n

    all_label_files: list[Path] = sorted(
        [p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"],
        key=lambda x: x.name.lower(),
    )
    label_paths_without_image: int = 0
    for lp in all_label_files:
        if lp in label_paths_seen:
            continue
        label_paths_without_image += 1
        print(f"[debug] Label without matching image in images/: {lp.name}")

    return SplitStats(
        split_name=split_name,
        image_paths=image_paths,
        label_paths=all_label_files,
        objects_per_class=dict(sorted(objects_per_class.items())),
        total_objects=total_objects,
        empty_label_files=empty_label_files,
        images_without_label_file=images_without_label,
        label_files_without_image=label_paths_without_image,
    )


def build_report(
    dataset_root: Path,
    requested_splits: list[str],
) -> DatasetReport:
    dataset_root = dataset_root.resolve()
    yaml_path: Path = dataset_root / "data.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Missing data.yaml at {yaml_path}")
    class_count: int
    class_names: list[str]
    class_count, class_names = load_class_info_from_yaml(yaml_path)

    splits: dict[str, SplitStats] = {}
    for split_name in requested_splits:
        stats: SplitStats | None = build_split_stats(dataset_root, split_name, class_count)
        if stats is not None:
            splits[split_name] = stats
    return DatasetReport(
        dataset_root=dataset_root,
        class_count=class_count,
        class_names=class_names,
        splits=splits,
    )


def class_display_name(class_names: list[str], class_id: int) -> str:
    if 0 <= class_id < len(class_names):
        return class_names[class_id]
    return f"class_{class_id}"


def print_report(report: DatasetReport) -> None:
    print("")
    print("=== YOLO dataset statistics ===")
    print(f"Root: {report.dataset_root}")
    print(f"Classes (nc): {report.class_count}")
    if report.class_names:
        print("Names: " + ", ".join(f"{i}:{report.class_names[i]}" for i in range(len(report.class_names))))
    print("")

    grand_total_images: int = 0
    grand_total_objects: int = 0
    grand_per_class: dict[int, int] = {}

    for split_name in sorted(report.splits.keys()):
        st: SplitStats = report.splits[split_name]
        grand_total_images += len(st.image_paths)
        grand_total_objects += st.total_objects
        for cid, n in st.objects_per_class.items():
            grand_per_class[cid] = grand_per_class.get(cid, 0) + n

        print(f"--- Split: {split_name} ---")
        print(f"  Images: {len(st.image_paths)}")
        print(f"  Label files (.txt): {len(st.label_paths)}")
        print(f"  Total objects: {st.total_objects}")
        print(f"  Empty label files: {st.empty_label_files}")
        print(f"  Images without .txt label: {st.images_without_label_file}")
        print(f"  Label files without image: {st.label_files_without_image}")
        if st.objects_per_class:
            print("  Objects per class:")
            for cid in sorted(st.objects_per_class.keys()):
                name: str = class_display_name(report.class_names, cid)
                print(f"    {cid} ({name}): {st.objects_per_class[cid]}")
        else:
            print("  Objects per class: (none)")
        print("")

    print("--- All scanned splits combined ---")
    print(f"  Total images: {grand_total_images}")
    print(f"  Total objects: {grand_total_objects}")
    if grand_per_class:
        print("  Objects per class (sum over splits):")
        for cid in sorted(grand_per_class.keys()):
            name = class_display_name(report.class_names, cid)
            print(f"    {cid} ({name}): {grand_per_class[cid]}")
    print("")


def main() -> None:
    args: argparse.Namespace = parse_args()
    dataset_dir: Path = args.dataset_dir
    requested: list[str] = list(args.splits)
    print(f"[debug] dataset_dir={dataset_dir.resolve()}")
    print(f"[debug] splits={requested}")
    report: DatasetReport = build_report(dataset_dir, requested)
    print_report(report)


if __name__ == "__main__":
    main()
