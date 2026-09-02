from __future__ import annotations

import argparse
import re
from pathlib import Path

# Roboflow VisDrone 5-class (bus,car,motor,truck,van) -> Final 6-class
# (bus,car,emergency,motor,truck,van). No emergency in source; insert gap at index 2.
ROBOFLOW5_TO_FINAL6: dict[int, int] = {
    0: 0,  # bus -> bus
    1: 1,  # car -> car
    2: 3,  # motor -> motor (not emergency=2)
    3: 4,  # truck -> truck
    4: 5,  # van -> van
}

FINAL_NC_LINE: str = "nc: 6"
FINAL_NAMES_LINE: str = "names: ['bus', 'car', 'emergency', 'motor', 'truck', 'van']"


def parse_args() -> argparse.Namespace:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description=(
            "Remap YOLO labels from Roboflow 5-class VisDrone to Final 6-class "
            "(emergency at index 2). "
            "Use --remap-all to process every *.txt under each split's labels/ (for datasets/Visdrone.yolov8). "
            "Or use --stems-file + --split for a subset inside a merged dataset."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Dataset root with <split>/labels/*.txt (e.g. datasets/Hia.yolov8).",
    )
    parser.add_argument(
        "--remap-all",
        action="store_true",
        help="Remap all label files under each --splits/*/labels/ (whole VisDrone 5-class folder).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "valid", "test"],
        help="With --remap-all: which split folders to scan (default: train valid test).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="",
        help="With --stems-file: single split name (e.g. train).",
    )
    parser.add_argument(
        "--stems-file",
        type=Path,
        default=None,
        help="With subset mode: one stem per line (not used with --remap-all).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write remapped labels. Without this, dry-run only.",
    )
    parser.add_argument(
        "--sync-data-yaml",
        action="store_true",
        help="With --apply: set nc=6 and names to Final list in dataset-dir/data.yaml.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.remap_all:
        if args.split != "" or args.stems_file is not None:
            raise ValueError("Do not pass --split or --stems-file together with --remap-all.")
        return
    if args.split == "":
        raise ValueError("Without --remap-all, you must pass --split.")
    if args.stems_file is None:
        raise ValueError("Without --remap-all, you must pass --stems-file.")


def load_stems(path: Path) -> list[str]:
    lines: list[str] = path.read_text(encoding="utf-8").splitlines()
    stems: list[str] = []
    for line in lines:
        s: str = line.strip()
        if not s or s.startswith("#"):
            continue
        stems.append(Path(s).stem)
    return stems


def remap_label_text(text: str, label_path: Path) -> tuple[str, int]:
    """Returns (new_text, bbox_lines_with_id_changed)."""
    out_lines: list[str] = []
    changed: int = 0
    line_no: int = 0
    for raw in text.splitlines():
        line_no += 1
        line: str = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts: list[str] = line.split()
        if len(parts) < 5:
            raise ValueError(f"Too few values at {label_path}:{line_no}")
        try:
            old_id: int = int(float(parts[0]))
        except ValueError as exc:
            raise ValueError(f"Bad class id at {label_path}:{line_no}") from exc
        if old_id > 4:
            raise ValueError(
                f"Class id {old_id} at {label_path}:{line_no}: expected Roboflow 5-class ids 0-4 only. "
                "If already remapped to Final (e.g. van=5), skip this file."
            )
        if old_id not in ROBOFLOW5_TO_FINAL6:
            raise ValueError(f"Unexpected class id {old_id} at {label_path}:{line_no}")
        new_id: int = ROBOFLOW5_TO_FINAL6[old_id]
        if new_id != old_id:
            changed += 1
        parts[0] = str(new_id)
        out_lines.append(" ".join(parts))
    new_text: str = "\n".join(out_lines)
    if out_lines:
        new_text += "\n"
    return new_text, changed


def list_label_files(labels_dir: Path) -> list[Path]:
    if not labels_dir.is_dir():
        return []
    files: list[Path] = [p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"]
    files.sort(key=lambda x: x.name.lower())
    return files


def patch_data_yaml(yaml_path: Path) -> None:
    print(f"[debug] Patching {yaml_path}")
    text: str = yaml_path.read_text(encoding="utf-8")
    new_text: str = re.sub(r"(?m)^nc:\s*\d+\s*$", FINAL_NC_LINE, text)
    new_text = re.sub(
        r"(?m)^names:\s*\[.*\]\s*$",
        FINAL_NAMES_LINE,
        new_text,
    )
    if new_text == text:
        print("[debug] data.yaml nc/names already match Final, or pattern did not match.")
    yaml_path.write_text(new_text, encoding="utf-8")


def process_one_file(lp: Path, apply: bool) -> tuple[bool, int]:
    original: str = lp.read_text(encoding="utf-8")
    new_text: str
    line_changes: int
    new_text, line_changes = remap_label_text(original, lp)
    if apply:
        lp.write_text(new_text, encoding="utf-8")
    file_changed: bool = new_text != original
    return file_changed, line_changes


def run_remap_all(dataset_dir: Path, splits: list[str], apply: bool) -> tuple[int, int, int]:
    total_files: int = 0
    changed_files: int = 0
    total_line_changes: int = 0
    for split_name in splits:
        labels_dir: Path = dataset_dir / split_name / "labels"
        if not labels_dir.is_dir():
            print(f"[debug] Skip split (no labels dir): {labels_dir}")
            continue
        label_paths: list[Path] = list_label_files(labels_dir)
        print(f"[debug] split={split_name} label files: {len(label_paths)}")
        for lp in label_paths:
            total_files += 1
            file_changed_bool: bool
            line_changes: int
            file_changed_bool, line_changes = process_one_file(lp, apply)
            if file_changed_bool:
                changed_files += 1
            total_line_changes += line_changes
    return total_files, changed_files, total_line_changes


def run_remap_stems(
    dataset_dir: Path,
    split_name: str,
    stems_file: Path,
    apply: bool,
) -> tuple[int, int, int]:
    labels_dir: Path = dataset_dir / split_name / "labels"
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Missing labels dir: {labels_dir}")
    stems: list[str] = load_stems(stems_file.resolve())
    total_files: int = 0
    changed_files: int = 0
    total_line_changes: int = 0
    for stem in stems:
        lp: Path = labels_dir / f"{stem}.txt"
        if not lp.is_file():
            raise FileNotFoundError(f"Missing label file for stem {stem!r}: {lp}")
        total_files += 1
        file_changed_bool: bool
        line_changes: int
        file_changed_bool, line_changes = process_one_file(lp, apply)
        if file_changed_bool:
            changed_files += 1
        total_line_changes += line_changes
    return total_files, changed_files, total_line_changes


def main() -> None:
    args: argparse.Namespace = parse_args()
    validate_args(args)
    dataset_dir: Path = args.dataset_dir.resolve()
    print(f"[debug] dataset_dir={dataset_dir}")
    print(f"[debug] apply={args.apply}")
    print(f"[debug] sync_data_yaml={args.sync_data_yaml}")

    total_files: int = 0
    changed_files: int = 0
    total_line_changes: int = 0

    if args.remap_all:
        print(f"[debug] mode=remap-all splits={list(args.splits)}")
        total_files, changed_files, total_line_changes = run_remap_all(
            dataset_dir,
            list(args.splits),
            bool(args.apply),
        )
    else:
        print(f"[debug] mode=stems-file split={args.split} stems={args.stems_file}")
        total_files, changed_files, total_line_changes = run_remap_stems(
            dataset_dir,
            args.split,
            args.stems_file,
            bool(args.apply),
        )

    print(f"[info] Processed label files: {total_files}")
    print(f"[info] Files with content change: {changed_files}")
    print(f"[info] Bbox lines with class id remapped: {total_line_changes}")

    if args.sync_data_yaml:
        if not args.apply:
            raise ValueError("--sync-data-yaml requires --apply (refuse to patch yaml during dry-run).")
        yaml_path: Path = dataset_dir / "data.yaml"
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Missing data.yaml: {yaml_path}")
        patch_data_yaml(yaml_path)

    if not args.apply:
        print("[info] Dry-run: no label files written. Re-run with --apply.")


if __name__ == "__main__":
    main()
