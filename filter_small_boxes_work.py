from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Stats:
    files_scanned: int
    files_changed: int
    boxes_total: int
    boxes_removed: int
    empty_after_filter: int


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Filter out very small YOLO boxes in Work.yolov8 labels.\n"
            "Default is dry-run. Use --apply to overwrite label files."
        )
    )
    p.add_argument("--dataset-dir", type=Path, default=Path("datasets/Final.yolov8"))
    p.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    p.add_argument("--min-w", type=float, default=0.01, help="Min normalized width to keep.")
    p.add_argument("--min-h", type=float, default=0.01, help="Min normalized height to keep.")
    p.add_argument("--min-area", type=float, default=0.0001, help="Min normalized area (w*h) to keep.")
    p.add_argument(
        "--delete-empty",
        action="store_true",
        help="Delete label file if all boxes are removed.",
    )
    p.add_argument("--apply", action="store_true")
    return p.parse_args()


def filter_label_text(
    text: str,
    file_path: Path,
    min_w: float,
    min_h: float,
    min_area: float,
) -> tuple[str, int, int]:
    out_lines: list[str] = []
    total: int = 0
    removed: int = 0

    for i, raw in enumerate(text.splitlines(), start=1):
        line: str = raw.strip()
        if line == "" or line.startswith("#"):
            continue
        parts: list[str] = line.split()
        if len(parts) < 5:
            raise ValueError(f"Malformed YOLO line at {file_path}:{i} -> {line}")
        try:
            # Keep class id as text, only parse geometry.
            _ = int(float(parts[0]))
            w = float(parts[3])
            h = float(parts[4])
        except ValueError as exc:
            raise ValueError(f"Invalid numeric value at {file_path}:{i} -> {line}") from exc

        total += 1
        area = w * h
        if w < min_w or h < min_h or area < min_area:
            removed += 1
            continue
        out_lines.append(" ".join(parts))

    new_text = "\n".join(out_lines)
    if new_text:
        new_text += "\n"
    return new_text, total, removed


def run_split(
    labels_dir: Path,
    min_w: float,
    min_h: float,
    min_area: float,
    delete_empty: bool,
    apply: bool,
) -> Stats:
    files_scanned = 0
    files_changed = 0
    boxes_total = 0
    boxes_removed = 0
    empty_after_filter = 0

    label_files: list[Path] = sorted(
        [p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"],
        key=lambda x: x.name.lower(),
    )
    for lp in label_files:
        files_scanned += 1
        original: str = lp.read_text(encoding="utf-8", errors="ignore")
        new_text, total, removed = filter_label_text(original, lp, min_w, min_h, min_area)
        boxes_total += total
        boxes_removed += removed

        changed = new_text != original
        if changed:
            files_changed += 1
        if new_text == "":
            empty_after_filter += 1

        if not apply:
            continue

        if not changed:
            continue
        if delete_empty and new_text == "":
            lp.unlink(missing_ok=True)
            print(f"[debug] deleted empty label: {lp}")
        else:
            lp.write_text(new_text, encoding="utf-8")

    return Stats(
        files_scanned=files_scanned,
        files_changed=files_changed,
        boxes_total=boxes_total,
        boxes_removed=boxes_removed,
        empty_after_filter=empty_after_filter,
    )


def main() -> None:
    args = parse_args()
    dataset_dir: Path = args.dataset_dir.resolve()
    print(f"[debug] dataset_dir={dataset_dir}")
    print(f"[debug] splits={list(args.splits)}")
    print(f"[debug] min_w={args.min_w} min_h={args.min_h} min_area={args.min_area}")
    print(f"[debug] apply={args.apply} delete_empty={args.delete_empty}")

    total_files_scanned = 0
    total_files_changed = 0
    total_boxes = 0
    total_removed = 0
    total_empty = 0

    for split in args.splits:
        labels_dir: Path = dataset_dir / split / "labels"
        if not labels_dir.is_dir():
            print(f"[debug] skip missing labels dir: {labels_dir}")
            continue
        print(f"\n=== split: {split} ===")
        st = run_split(
            labels_dir=labels_dir,
            min_w=float(args.min_w),
            min_h=float(args.min_h),
            min_area=float(args.min_area),
            delete_empty=bool(args.delete_empty),
            apply=bool(args.apply),
        )
        print(f"[info] files_scanned={st.files_scanned}")
        print(f"[info] files_changed={st.files_changed}")
        print(f"[info] boxes_total={st.boxes_total}")
        print(f"[info] boxes_removed={st.boxes_removed}")
        print(f"[info] empty_after_filter={st.empty_after_filter}")

        total_files_scanned += st.files_scanned
        total_files_changed += st.files_changed
        total_boxes += st.boxes_total
        total_removed += st.boxes_removed
        total_empty += st.empty_after_filter

    print("\n=== TOTAL ===")
    print(f"[info] files_scanned={total_files_scanned}")
    print(f"[info] files_changed={total_files_changed}")
    print(f"[info] boxes_total={total_boxes}")
    print(f"[info] boxes_removed={total_removed}")
    print(f"[info] empty_after_filter={total_empty}")
    if not args.apply:
        print("[info] dry-run only. Re-run with --apply to write changes.")


if __name__ == "__main__":
    main()

