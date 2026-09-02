from __future__ import annotations

import argparse
import ast
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description=(
            "Merge multiple YOLO classes into one target class and optionally update data.yaml "
            "with new class names/order."
        )
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--merge-class-names", nargs="+", default=["car", "van", "emergency"])
    parser.add_argument(
        "--target-class-name",
        type=str,
        default="car",
        help="Target class name to keep after merge (must be in --merge-class-names).",
    )
    parser.add_argument("--apply", action="store_true", help="Write changes to label files and data.yaml.")
    return parser.parse_args()


def load_names(yaml_path: Path) -> list[str]:
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Missing data.yaml: {yaml_path}")
    lines: list[str] = yaml_path.read_text(encoding="utf-8").splitlines()
    names_line: str = ""
    for line in lines:
        if line.strip().startswith("names:"):
            names_line = line
            break
    if names_line == "":
        raise ValueError(f"'names:' not found in {yaml_path}")
    names_text: str = names_line.split(":", maxsplit=1)[1].strip()
    names_obj = ast.literal_eval(names_text)
    if not isinstance(names_obj, list) or len(names_obj) == 0:
        raise ValueError(f"Invalid names list in {yaml_path}")
    return [str(v) for v in names_obj]


def build_old_to_new_id_map(names: list[str], merge_names: list[str], target_name: str) -> tuple[dict[int, int], list[str]]:
    missing: list[str] = [n for n in merge_names if n not in names]
    if len(missing) > 0:
        raise ValueError(f"Classes not found in data.yaml names: {missing}")
    if target_name not in merge_names:
        raise ValueError("--target-class-name must be one of --merge-class-names")

    merge_ids: set[int] = {names.index(n) for n in merge_names}
    target_old_id: int = names.index(target_name)

    new_names: list[str] = []
    for idx, name in enumerate(names):
        if idx in merge_ids and idx != target_old_id:
            continue
        new_names.append(name)

    old_to_new: dict[int, int] = {}
    for old_id, name in enumerate(names):
        if old_id in merge_ids:
            old_to_new[old_id] = new_names.index(target_name)
            continue
        old_to_new[old_id] = new_names.index(name)
    return old_to_new, new_names


def remap_label_text(text: str, old_to_new: dict[int, int], label_path: Path) -> tuple[str, int]:
    out_lines: list[str] = []
    changed_lines: int = 0
    line_no: int = 0
    for raw in text.splitlines():
        line_no += 1
        stripped: str = raw.strip()
        if stripped == "" or stripped.startswith("#"):
            continue
        parts: list[str] = stripped.split()
        if len(parts) < 5:
            raise ValueError(f"Malformed YOLO line at {label_path}:{line_no}")
        try:
            old_id: int = int(float(parts[0]))
        except ValueError as exc:
            raise ValueError(f"Invalid class id at {label_path}:{line_no}") from exc
        if old_id not in old_to_new:
            raise ValueError(f"Class id {old_id} out of range at {label_path}:{line_no}")
        new_id: int = old_to_new[old_id]
        if new_id != old_id:
            changed_lines += 1
        parts[0] = str(new_id)
        out_lines.append(" ".join(parts))
    new_text: str = "\n".join(out_lines)
    if len(out_lines) > 0:
        new_text += "\n"
    return new_text, changed_lines


def update_yaml_text(text: str, new_names: list[str]) -> str:
    lines: list[str] = text.splitlines()
    out: list[str] = []
    nc_done: bool = False
    names_done: bool = False
    for line in lines:
        stripped: str = line.strip()
        if stripped.startswith("nc:"):
            out.append(f"nc: {len(new_names)}")
            nc_done = True
            continue
        if stripped.startswith("names:"):
            out.append(f"names: {new_names}")
            names_done = True
            continue
        out.append(line)
    if not nc_done:
        out.append(f"nc: {len(new_names)}")
    if not names_done:
        out.append(f"names: {new_names}")
    return "\n".join(out) + "\n"


def main() -> None:
    args: argparse.Namespace = parse_args()
    dataset_dir: Path = args.dataset_dir.resolve()
    yaml_path: Path = dataset_dir / "data.yaml"
    names: list[str] = load_names(yaml_path)
    merge_names: list[str] = [str(v) for v in args.merge_class_names]
    target_name: str = str(args.target_class_name)
    old_to_new, new_names = build_old_to_new_id_map(names, merge_names, target_name)

    print(f"[debug] dataset_dir={dataset_dir}")
    print(f"[debug] splits={list(args.splits)}")
    print(f"[debug] merge_class_names={merge_names}")
    print(f"[debug] target_class_name={target_name}")
    print(f"[debug] old_names={names}")
    print(f"[debug] new_names={new_names}")
    print(f"[debug] old_to_new={old_to_new}")
    print(f"[debug] apply={args.apply}")

    files_scanned: int = 0
    files_changed: int = 0
    bbox_lines_changed: int = 0
    for split in args.splits:
        labels_dir: Path = dataset_dir / split / "labels"
        if not labels_dir.is_dir():
            print(f"[debug] skip split (no labels dir): {labels_dir}")
            continue
        label_files: list[Path] = sorted(
            [p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"],
            key=lambda p: p.name.lower(),
        )
        print(f"[debug] split={split}, label_files={len(label_files)}")
        for lp in label_files:
            files_scanned += 1
            original: str = lp.read_text(encoding="utf-8")
            new_text, line_changes = remap_label_text(original, old_to_new, lp)
            if new_text != original:
                files_changed += 1
            bbox_lines_changed += line_changes
            if args.apply:
                lp.write_text(new_text, encoding="utf-8")

    yaml_changed: bool = False
    if args.apply:
        old_yaml: str = yaml_path.read_text(encoding="utf-8")
        new_yaml: str = update_yaml_text(old_yaml, new_names)
        yaml_changed = new_yaml != old_yaml
        yaml_path.write_text(new_yaml, encoding="utf-8")

    print(f"[info] files_scanned={files_scanned}")
    print(f"[info] files_changed={files_changed}")
    print(f"[info] bbox_lines_changed={bbox_lines_changed}")
    print(f"[info] yaml_changed={yaml_changed}")
    if not args.apply:
        print("[info] Dry-run only. Re-run with --apply to write labels and data.yaml.")


if __name__ == "__main__":
    main()
