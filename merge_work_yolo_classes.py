from __future__ import annotations

import argparse
import ast
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description=(
            "For datasets/Work.yolov8: merge classes in YOLO labels and update data.yaml.\n"
            "Merges: motor + motorcyclist -> motor; and (van + emergency + car) -> car."
        )
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/Work.yolov8"))
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--apply", action="store_true", help="Write label files and data.yaml.")
    parser.add_argument("--backup", action="store_true", help="Create .bak for changed label files (only with --apply).")
    return parser.parse_args()


def load_yaml_names(yaml_path: Path) -> list[str]:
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
    names_obj: object = ast.literal_eval(names_text)
    if not isinstance(names_obj, list) or len(names_obj) == 0:
        raise ValueError(f"Invalid names list in {yaml_path}")
    return [str(v) for v in names_obj]


def quote_yaml_list_str(strings: list[str]) -> str:
    # Keep output compatible with typical YOLO YAML: names: ['a', 'b']
    def q(s: str) -> str:
        return "'" + s.replace("'", "''") + "'"

    return "[" + ", ".join(q(s) for s in strings) + "]"


def patch_data_yaml(yaml_path: Path, new_names: list[str]) -> None:
    new_nc_line: str = f"nc: {len(new_names)}"
    new_names_line: str = f"names: {quote_yaml_list_str(new_names)}"

    lines: list[str] = yaml_path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    nc_done: bool = False
    names_done: bool = False
    for line in lines:
        if line.strip().startswith("nc:"):
            out.append(new_nc_line)
            nc_done = True
            continue
        if line.strip().startswith("names:"):
            out.append(new_names_line)
            names_done = True
            continue
        out.append(line)

    if not nc_done:
        out.append(new_nc_line)
    if not names_done:
        out.append(new_names_line)

    yaml_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def find_indices(names: list[str]) -> tuple[int, int, int, int, int, int]:
    # Return indices in the original class list for:
    # bus, car, emergency, motor, motorcycle_with_motorcyclist, truck, van
    def find_exact(target: str) -> int:
        matches: list[int] = [i for i, n in enumerate(names) if n == target]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly 1 occurrence of name={target!r} in {names}, got {matches}")
        return matches[0]

    bus_idx: int = find_exact("bus")
    car_idx: int = find_exact("car")
    emergency_idx: int = find_exact("emergency")
    motor_idx: int = find_exact("motor")
    truck_idx: int = find_exact("truck")
    van_idx: int = find_exact("van")

    motorcyclist_candidates: list[int] = [
        i
        for i, n in enumerate(names)
        if i != motor_idx and ("motorcycle" in n.lower() or "motorcyclist" in n.lower())
    ]
    if len(motorcyclist_candidates) != 1:
        raise ValueError(
            f"Expected exactly 1 motorcyclist-like class name in {names}, got indices={motorcyclist_candidates}"
        )
    motorcyclist_idx: int = motorcyclist_candidates[0]
    return bus_idx, car_idx, emergency_idx, motor_idx, motorcyclist_idx, truck_idx, van_idx


def build_old_to_new_map(
    bus_idx: int,
    car_idx: int,
    emergency_idx: int,
    motor_idx: int,
    motorcyclist_idx: int,
    truck_idx: int,
    van_idx: int,
) -> tuple[dict[int, int], list[str]]:
    # New class order:
    # 0 bus
    # 1 car (merged from car/emergency/van)
    # 2 motor (merged from motor/motorcyclist)
    # 3 truck
    new_names: list[str] = [
        "bus",
        "car",
        "motor",
        "truck",
    ]
    old_to_new: dict[int, int] = {
        bus_idx: 0,
        car_idx: 1,
        emergency_idx: 1,
        van_idx: 1,
        motor_idx: 2,
        motorcyclist_idx: 2,
        truck_idx: 3,
    }
    return old_to_new, new_names


def remap_label_text(text: str, old_to_new: dict[int, int], label_path: Path) -> tuple[str, int]:
    out_lines: list[str] = []
    changed_bbox_lines: int = 0
    line_no: int = 0
    for raw in text.splitlines():
        line_no += 1
        stripped: str = raw.strip()
        if stripped == "" or stripped.startswith("#"):
            continue
        parts: list[str] = stripped.split()
        if len(parts) < 5:
            raise ValueError(f"Malformed YOLO label line at {label_path}:{line_no}")
        try:
            old_id: int = int(float(parts[0]))
        except ValueError as exc:
            raise ValueError(f"Invalid class id at {label_path}:{line_no}") from exc
        if old_id not in old_to_new:
            raise ValueError(f"Unknown class id {old_id} at {label_path}:{line_no}")
        new_id: int = old_to_new[old_id]
        if new_id != old_id:
            changed_bbox_lines += 1
        parts[0] = str(new_id)
        out_lines.append(" ".join(parts))

    new_text: str = "\n".join(out_lines)
    if len(out_lines) > 0:
        new_text += "\n"
    return new_text, changed_bbox_lines


def main() -> None:
    args: argparse.Namespace = parse_args()
    dataset_dir: Path = args.dataset_dir.resolve()
    yaml_path: Path = dataset_dir / "data.yaml"

    print(f"[debug] dataset_dir={dataset_dir}")
    print(f"[debug] apply={args.apply}")
    print(f"[debug] backup={args.backup}")
    print(f"[debug] splits={list(args.splits)}")

    names: list[str] = load_yaml_names(yaml_path)
    (
        bus_idx,
        car_idx,
        emergency_idx,
        motor_idx,
        motorcyclist_idx,
        truck_idx,
        van_idx,
    ) = find_indices(names)

    old_to_new, new_names = build_old_to_new_map(
        bus_idx=bus_idx,
        car_idx=car_idx,
        emergency_idx=emergency_idx,
        motor_idx=motor_idx,
        motorcyclist_idx=motorcyclist_idx,
        truck_idx=truck_idx,
        van_idx=van_idx,
    )

    print(f"[debug] old names={names}")
    print(f"[debug] new names={new_names}")
    print(f"[debug] old_to_new={old_to_new}")

    total_files: int = 0
    changed_files: int = 0
    changed_bbox_lines: int = 0

    for split in args.splits:
        labels_dir: Path = dataset_dir / split / "labels"
        if not labels_dir.is_dir():
            print(f"[debug] skip split (missing labels dir): {labels_dir}")
            continue
        label_files: list[Path] = sorted(
            [p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"],
            key=lambda p: p.name.lower(),
        )
        print(f"[debug] split={split} label_files={len(label_files)}")
        for lp in label_files:
            total_files += 1
            original: str = lp.read_text(encoding="utf-8")
            new_text, per_file_changed = remap_label_text(original, old_to_new, lp)
            changed_bbox_lines += per_file_changed
            if new_text != original:
                changed_files += 1
                if args.apply:
                    if args.backup:
                        bak: Path = lp.with_suffix(lp.suffix + ".bak")
                        if not bak.exists():
                            shutil.copy2(lp, bak)
                    lp.write_text(new_text, encoding="utf-8")

    if args.apply:
        patch_data_yaml(yaml_path, new_names)
    else:
        print("[info] Dry-run: labels and data.yaml not written. Re-run with --apply.")

    print(f"[info] total_label_files_scanned={total_files}")
    print(f"[info] label_files_with_changes={changed_files}")
    print(f"[info] total_bbox_lines_with_id_change={changed_bbox_lines}")


if __name__ == "__main__":
    main()

