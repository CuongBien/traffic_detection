from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ValidationCounts:
    files_scanned: int
    bbox_lines_scanned: int
    empty_files: int
    malformed_lines: int
    out_of_range_class: int
    out_of_range_coords: int


def parse_args() -> argparse.Namespace:
    p: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Validate YOLOv8 detection labels (*.txt) for training."
    )
    p.add_argument("--dataset-dir", type=Path, default=Path("datasets/Work.yolov8"))
    p.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    p.add_argument("--max-errors", type=int, default=20, help="Stop after this many errors printed.")
    return p.parse_args()


def load_class_names(dataset_dir: Path) -> list[str]:
    yaml_path: Path = dataset_dir / "data.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Missing data.yaml: {yaml_path}")

    names_line: str = ""
    for line in yaml_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.strip().startswith("names:"):
            names_line = line
            break
    if names_line == "":
        raise ValueError(f"'names:' not found in {yaml_path}")

    names_text: str = names_line.split(":", maxsplit=1)[1].strip()
    names_obj: object = ast.literal_eval(names_text)
    if not isinstance(names_obj, list) or len(names_obj) == 0:
        raise ValueError(f"Invalid names list in {yaml_path}")
    return [str(v) for v in names_obj]


def is_in_0_1(v: float) -> bool:
    return 0.0 <= v <= 1.0


def validate_label_line(parts: list[str], nc: int, file_path: Path, line_no: int) -> tuple[bool, str]:
    if len(parts) != 5:
        return False, f"Malformed: expected 5 values, got {len(parts)} at {file_path}:{line_no}"

    try:
        cls: int = int(float(parts[0]))
        x: float = float(parts[1])
        y: float = float(parts[2])
        w: float = float(parts[3])
        h: float = float(parts[4])
    except ValueError as exc:
        return False, f"Malformed: non-numeric value at {file_path}:{line_no} ({exc})"

    if cls < 0 or cls >= nc:
        return False, f"Class out of range: cls={cls} (nc={nc}) at {file_path}:{line_no}"

    if not (is_in_0_1(x) and is_in_0_1(y) and is_in_0_1(w) and is_in_0_1(h)):
        return False, f"Coords out of range [0,1]: x,y,w,h={x},{y},{w},{h} at {file_path}:{line_no}"

    if w <= 0.0 or h <= 0.0:
        return False, f"Invalid bbox size: w,h must be >0, got {w},{h} at {file_path}:{line_no}"

    return True, ""


def validate_split(labels_dir: Path, nc: int, max_errors: int) -> ValidationCounts:
    files_scanned: int = 0
    bbox_lines_scanned: int = 0
    empty_files: int = 0
    malformed_lines: int = 0
    out_of_range_class: int = 0
    out_of_range_coords: int = 0
    printed_errors: int = 0

    label_files: list[Path] = sorted(
        [p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"],
        key=lambda p: p.name.lower(),
    )

    for lp in label_files:
        files_scanned += 1
        text: str = lp.read_text(encoding="utf-8", errors="ignore")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if len(lines) == 0:
            empty_files += 1
            continue

        for i, ln in enumerate(lines, start=1):
            bbox_lines_scanned += 1
            parts: list[str] = ln.split()
            ok, msg = validate_label_line(parts, nc, lp, i)
            if ok:
                continue

            malformed_lines += 1
            if "Class out of range" in msg:
                out_of_range_class += 1
            if "Coords out of range" in msg or "Invalid bbox size" in msg:
                out_of_range_coords += 1

            if printed_errors < max_errors:
                print(f"[error] {msg}")
                printed_errors += 1
            if printed_errors >= max_errors:
                print(f"[debug] Reached --max-errors={max_errors}, stopping early.")
                return ValidationCounts(
                    files_scanned=files_scanned,
                    bbox_lines_scanned=bbox_lines_scanned,
                    empty_files=empty_files,
                    malformed_lines=malformed_lines,
                    out_of_range_class=out_of_range_class,
                    out_of_range_coords=out_of_range_coords,
                )

    return ValidationCounts(
        files_scanned=files_scanned,
        bbox_lines_scanned=bbox_lines_scanned,
        empty_files=empty_files,
        malformed_lines=malformed_lines,
        out_of_range_class=out_of_range_class,
        out_of_range_coords=out_of_range_coords,
    )


def main() -> None:
    args: argparse.Namespace = parse_args()
    dataset_dir: Path = args.dataset_dir.resolve()
    splits: list[str] = list(args.splits)
    class_names: list[str] = load_class_names(dataset_dir)
    nc: int = len(class_names)

    print(f"[debug] dataset_dir={dataset_dir}")
    print(f"[debug] splits={splits}")
    print(f"[debug] nc={nc} names={class_names}")

    total_files: int = 0
    total_bbox: int = 0
    total_empty: int = 0
    total_malformed: int = 0
    total_cls_oob: int = 0
    total_coord_oob: int = 0

    for split in splits:
        labels_dir: Path = dataset_dir / split / "labels"
        if not labels_dir.is_dir():
            print(f"[debug] skip split (no labels dir): {labels_dir}")
            continue
        print(f"\n=== split: {split} ===")
        c = validate_split(labels_dir, nc, int(args.max_errors))
        print(f"[info] files_scanned={c.files_scanned}")
        print(f"[info] bbox_lines_scanned={c.bbox_lines_scanned}")
        print(f"[info] empty_files={c.empty_files}")
        print(f"[info] errors_total={c.malformed_lines}")
        print(f"[info] class_out_of_range={c.out_of_range_class}")
        print(f"[info] coords_or_size_out_of_range={c.out_of_range_coords}")

        total_files += c.files_scanned
        total_bbox += c.bbox_lines_scanned
        total_empty += c.empty_files
        total_malformed += c.malformed_lines
        total_cls_oob += c.out_of_range_class
        total_coord_oob += c.out_of_range_coords

    print("\n=== TOTAL ===")
    print(f"[info] files_scanned={total_files}")
    print(f"[info] bbox_lines_scanned={total_bbox}")
    print(f"[info] empty_files={total_empty}")
    print(f"[info] errors_total={total_malformed}")
    print(f"[info] class_out_of_range={total_cls_oob}")
    print(f"[info] coords_or_size_out_of_range={total_coord_oob}")

    if total_malformed == 0 and total_empty == 0:
        print("[info] OK: labels look valid for YOLOv8 training.")
    elif total_malformed == 0:
        print("[info] OK (with warning): no malformed lines, but some empty label files exist.")
    else:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

