from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ConvertStats:
    files_scanned: int
    files_changed: int
    lines_total: int
    lines_converted: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert YOLO segmentation labels to YOLO OD bbox labels."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("datasets/My First Project.yolov8"),
        help="Path to dataset root, e.g. datasets/My First Project.yolov8",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train"],
        help="Splits to process.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write changes to files. Without this flag, run in dry-run mode.",
    )
    return parser.parse_args()


def polygon_to_bbox(parts: list[str], file_path: Path, line_no: int) -> str:
    if len(parts) < 7:
        raise ValueError(
            f"Invalid segmentation line (too few values) at {file_path}:{line_no}"
        )
    if (len(parts) - 1) % 2 != 0:
        raise ValueError(
            f"Invalid segmentation line (odd coordinate count) at {file_path}:{line_no}"
        )

    class_id_text: str = parts[0]
    try:
        class_id: int = int(float(class_id_text))
    except ValueError as exc:
        raise ValueError(
            f"Invalid class id '{class_id_text}' at {file_path}:{line_no}"
        ) from exc

    coords: list[float] = []
    for value in parts[1:]:
        try:
            coords.append(float(value))
        except ValueError as exc:
            raise ValueError(
                f"Invalid coordinate '{value}' at {file_path}:{line_no}"
            ) from exc

    xs: list[float] = coords[0::2]
    ys: list[float] = coords[1::2]
    x_min: float = min(xs)
    x_max: float = max(xs)
    y_min: float = min(ys)
    y_max: float = max(ys)

    x_center: float = (x_min + x_max) / 2.0
    y_center: float = (y_min + y_max) / 2.0
    width: float = x_max - x_min
    height: float = y_max - y_min
    if width <= 0.0 or height <= 0.0:
        raise ValueError(f"Degenerate bbox at {file_path}:{line_no}")

    return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"


def convert_file(label_path: Path) -> tuple[str, int, int]:
    lines: list[str] = label_path.read_text(encoding="utf-8").splitlines()
    out_lines: list[str] = []
    converted_count: int = 0

    for idx, line in enumerate(lines, start=1):
        text: str = line.strip()
        if text == "":
            continue
        parts: list[str] = text.split()

        if len(parts) == 5:
            out_lines.append(text)
            continue
        if len(parts) > 5:
            out_lines.append(polygon_to_bbox(parts, label_path, idx))
            converted_count += 1
            continue

        raise ValueError(f"Malformed label line at {label_path}:{idx} -> '{text}'")

    output: str = "\n".join(out_lines)
    if output != "":
        output += "\n"
    return output, len(lines), converted_count


def process_split(
    dataset_dir: Path,
    split: str,
    apply: bool,
    stats: ConvertStats,
) -> None:
    labels_dir: Path = dataset_dir / split / "labels"
    if not labels_dir.exists():
        raise FileNotFoundError(f"Missing labels dir: {labels_dir}")

    label_files: list[Path] = sorted(labels_dir.glob("*.txt"))
    print(f"[DEBUG] split={split} files={len(label_files)} path={labels_dir}")

    for label_path in label_files:
        stats.files_scanned += 1
        converted_text, line_count, converted_count = convert_file(label_path)
        stats.lines_total += line_count
        stats.lines_converted += converted_count

        original_text: str = label_path.read_text(encoding="utf-8")
        if converted_text != original_text:
            stats.files_changed += 1
            if apply:
                label_path.write_text(converted_text, encoding="utf-8")
                print(f"[DEBUG] updated {label_path}")


def main() -> int:
    args = parse_args()
    dataset_dir: Path = args.dataset_dir
    splits: list[str] = args.splits
    apply: bool = bool(args.apply)

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset dir not found: {dataset_dir}")

    stats = ConvertStats(
        files_scanned=0,
        files_changed=0,
        lines_total=0,
        lines_converted=0,
    )
    print(f"[DEBUG] dataset_dir={dataset_dir.resolve()}")
    print(f"[DEBUG] splits={splits}")
    print(f"[DEBUG] apply={apply}")

    for split in splits:
        process_split(dataset_dir=dataset_dir, split=split, apply=apply, stats=stats)

    print("[DEBUG] ===== summary =====")
    print(f"[DEBUG] files_scanned={stats.files_scanned}")
    print(f"[DEBUG] files_changed={stats.files_changed}")
    print(f"[DEBUG] lines_total={stats.lines_total}")
    print(f"[DEBUG] lines_converted={stats.lines_converted}")
    if not apply:
        print("[DEBUG] dry-run mode, use --apply to write files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
