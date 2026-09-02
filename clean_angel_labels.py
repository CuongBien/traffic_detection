from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FileDecision:
    delete_pair: bool
    new_label_text: str
    total_boxes: int
    removed_boxes: int
    kept_boxes: int


def parse_args() -> argparse.Namespace:
    p: argparse.ArgumentParser = argparse.ArgumentParser(
        description=(
            "For Angel.yolov8: remove bicycle/person labels, and delete image+label pairs "
            "when these classes dominate the annotation."
        )
    )
    p.add_argument("--dataset-dir", type=Path, default=Path("datasets/Angel.yolov8"))
    p.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    p.add_argument(
        "--dominant-threshold",
        type=float,
        default=0.6,
        help="Delete pair if (bicycle+person boxes / total boxes) >= threshold.",
    )
    p.add_argument("--apply", action="store_true", help="Apply file changes. Default is dry-run.")
    return p.parse_args()


def load_names(yaml_path: Path) -> list[str]:
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Missing data.yaml: {yaml_path}")
    names_line: str = ""
    for line in yaml_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.strip().startswith("names:"):
            names_line = line
            break
    if names_line == "":
        raise ValueError(f"'names:' not found in {yaml_path}")
    names_obj = ast.literal_eval(names_line.split(":", maxsplit=1)[1].strip())
    if not isinstance(names_obj, list) or len(names_obj) == 0:
        raise ValueError(f"Invalid names list in {yaml_path}")
    return [str(x) for x in names_obj]


def update_yaml(yaml_path: Path, new_names: list[str]) -> None:
    lines = yaml_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out: list[str] = []
    has_nc: bool = False
    has_names: bool = False
    for line in lines:
        s = line.strip()
        if s.startswith("nc:"):
            out.append(f"nc: {len(new_names)}")
            has_nc = True
            continue
        if s.startswith("names:"):
            out.append(f"names: {new_names}")
            has_names = True
            continue
        out.append(line)
    if not has_nc:
        out.append(f"nc: {len(new_names)}")
    if not has_names:
        out.append(f"names: {new_names}")
    yaml_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def build_class_maps(names: list[str]) -> tuple[set[int], dict[int, int], list[str]]:
    required = ["bicycle", "person", "bus", "car", "motorbike"]
    missing = [x for x in required if x not in names]
    if missing:
        raise ValueError(f"Missing classes in data.yaml names: {missing}; names={names}")

    bicycle_id: int = names.index("bicycle")
    person_id: int = names.index("person")
    remove_ids: set[int] = {bicycle_id, person_id}

    keep_names: list[str] = ["bus", "car", "motorbike"]
    old_to_new: dict[int, int] = {
        names.index("bus"): 0,
        names.index("car"): 1,
        names.index("motorbike"): 2,
    }
    return remove_ids, old_to_new, keep_names


def analyze_and_transform_label(
    text: str,
    file_path: Path,
    remove_ids: set[int],
    old_to_new_keep: dict[int, int],
    dominant_threshold: float,
) -> FileDecision:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    total_boxes: int = len(lines)
    if total_boxes == 0:
        return FileDecision(delete_pair=False, new_label_text="", total_boxes=0, removed_boxes=0, kept_boxes=0)

    removed_boxes: int = 0
    kept_boxes: int = 0
    out_lines: list[str] = []

    for i, ln in enumerate(lines, start=1):
        parts = ln.split()
        if len(parts) < 5:
            raise ValueError(f"Malformed label line at {file_path}:{i} -> {ln}")
        try:
            cls_old: int = int(float(parts[0]))
        except ValueError as exc:
            raise ValueError(f"Invalid class id at {file_path}:{i} -> {parts[0]}") from exc

        if cls_old in remove_ids:
            removed_boxes += 1
            continue

        if cls_old not in old_to_new_keep:
            raise ValueError(f"Unexpected class id {cls_old} at {file_path}:{i}")

        cls_new: int = old_to_new_keep[cls_old]
        parts[0] = str(cls_new)
        out_lines.append(" ".join(parts))
        kept_boxes += 1

    removed_ratio: float = removed_boxes / max(total_boxes, 1)
    delete_pair: bool = removed_ratio >= dominant_threshold
    new_text: str = ("\n".join(out_lines) + ("\n" if out_lines else ""))
    return FileDecision(
        delete_pair=delete_pair,
        new_label_text=new_text,
        total_boxes=total_boxes,
        removed_boxes=removed_boxes,
        kept_boxes=kept_boxes,
    )


def image_path_for_label(labels_dir: Path, images_dir: Path, label_path: Path) -> Path | None:
    stem = label_path.stem
    for ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"]:
        p = images_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def main() -> None:
    args: argparse.Namespace = parse_args()
    dataset_dir: Path = args.dataset_dir.resolve()
    yaml_path: Path = dataset_dir / "data.yaml"
    names: list[str] = load_names(yaml_path)
    remove_ids, old_to_new_keep, keep_names = build_class_maps(names)

    print(f"[debug] dataset_dir={dataset_dir}")
    print(f"[debug] splits={list(args.splits)}")
    print(f"[debug] remove_ids={sorted(remove_ids)}")
    print(f"[debug] old_to_new_keep={old_to_new_keep}")
    print(f"[debug] keep_names={keep_names}")
    print(f"[debug] dominant_threshold={args.dominant_threshold}")
    print(f"[debug] apply={args.apply}")

    files_scanned: int = 0
    files_rewritten: int = 0
    pairs_deleted: int = 0
    total_boxes: int = 0
    total_removed: int = 0

    for split in args.splits:
        labels_dir: Path = dataset_dir / split / "labels"
        images_dir: Path = dataset_dir / split / "images"
        if not labels_dir.is_dir() or not images_dir.is_dir():
            print(f"[debug] skip split missing images/labels: {split}")
            continue

        label_files = sorted([p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"])
        print(f"[debug] split={split} label_files={len(label_files)}")
        for lp in label_files:
            files_scanned += 1
            original = lp.read_text(encoding="utf-8", errors="ignore")
            decision = analyze_and_transform_label(
                text=original,
                file_path=lp,
                remove_ids=remove_ids,
                old_to_new_keep=old_to_new_keep,
                dominant_threshold=float(args.dominant_threshold),
            )

            total_boxes += decision.total_boxes
            total_removed += decision.removed_boxes

            if decision.delete_pair:
                pairs_deleted += 1
                img_path = image_path_for_label(labels_dir, images_dir, lp)
                print(
                    f"[debug] delete pair ({split}): {lp.name}, "
                    f"removed/total={decision.removed_boxes}/{decision.total_boxes}"
                )
                if args.apply:
                    lp.unlink(missing_ok=True)
                    if img_path is not None:
                        img_path.unlink(missing_ok=True)
                continue

            if decision.new_label_text != original:
                files_rewritten += 1
                if args.apply:
                    lp.write_text(decision.new_label_text, encoding="utf-8")

    if args.apply:
        update_yaml(yaml_path, keep_names)

    print("\n=== RESULT ===")
    print(f"[info] files_scanned={files_scanned}")
    print(f"[info] files_rewritten={files_rewritten}")
    print(f"[info] pairs_deleted={pairs_deleted}")
    print(f"[info] total_boxes={total_boxes}")
    print(f"[info] removed_boxes={total_removed}")
    if not args.apply:
        print("[info] dry-run only. Re-run with --apply to write changes.")


if __name__ == "__main__":
    main()

