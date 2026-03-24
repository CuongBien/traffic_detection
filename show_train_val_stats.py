from __future__ import annotations

import argparse
import ast
from collections import Counter
from pathlib import Path


DEFAULT_DATASET_DIR: Path = Path("datasets/Merged.yolov8")
DEFAULT_SPLITS: list[str] = ["train", "valid"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Show detailed stats for YOLO train/val splits.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--splits", nargs="+", default=DEFAULT_SPLITS)
    parser.add_argument("--top-prefix", type=int, default=10)
    return parser.parse_args()


def extract_prefix(file_name: str) -> str:
    if "_frame_" in file_name:
        return file_name.split("_frame_", maxsplit=1)[0]
    if ".rf." in file_name:
        return file_name.split(".rf.", maxsplit=1)[0]
    return Path(file_name).stem


def load_class_names(dataset_dir: Path) -> dict[int, str]:
    yaml_path: Path = dataset_dir / "data.yaml"
    if not yaml_path.exists():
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

    class_map: dict[int, str] = {idx: str(name) for idx, name in enumerate(names_obj)}
    return class_map


def main() -> int:
    args = parse_args()
    dataset_dir: Path = args.dataset_dir
    splits: list[str] = args.splits
    top_prefix: int = int(args.top_prefix)

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    class_names: dict[int, str] = load_class_names(dataset_dir)
    print(f"[DEBUG] dataset_dir={dataset_dir.resolve()}")
    print(f"[DEBUG] splits={splits}")
    print(f"[DEBUG] class_names={class_names}")

    total_images: int = 0
    total_labels: int = 0
    total_pairs: int = 0
    total_orphan_images: int = 0
    total_orphan_labels: int = 0
    total_boxes: int = 0
    total_class_counter: Counter[int] = Counter()

    for split in splits:
        image_dir: Path = dataset_dir / split / "images"
        label_dir: Path = dataset_dir / split / "labels"
        if not image_dir.exists() or not label_dir.exists():
            raise FileNotFoundError(f"Missing split folders for '{split}': {image_dir} or {label_dir}")

        image_files: list[Path] = sorted(image_dir.glob("*.jpg"))
        label_files: list[Path] = sorted(label_dir.glob("*.txt"))
        image_stems: set[str] = {p.stem for p in image_files}
        label_stems: set[str] = {p.stem for p in label_files}

        paired_stems: set[str] = image_stems & label_stems
        orphan_images: set[str] = image_stems - label_stems
        orphan_labels: set[str] = label_stems - image_stems

        class_counter: Counter[int] = Counter()
        prefix_counter: Counter[str] = Counter()
        boxes_count: int = 0

        for stem in sorted(paired_stems):
            label_path: Path = label_dir / f"{stem}.txt"
            image_name: str = f"{stem}.jpg"
            prefix_counter[extract_prefix(image_name)] += 1
            for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                text: str = line.strip()
                if text == "":
                    continue
                parts: list[str] = text.split()
                if len(parts) < 5:
                    print(f"[DEBUG] malformed label ignored: {label_path.name} -> '{text}'")
                    continue
                class_id: int = int(float(parts[0]))
                class_counter[class_id] += 1
                boxes_count += 1

        total_images += len(image_files)
        total_labels += len(label_files)
        total_pairs += len(paired_stems)
        total_orphan_images += len(orphan_images)
        total_orphan_labels += len(orphan_labels)
        total_boxes += boxes_count
        total_class_counter.update(class_counter)

        print("\n" + "=" * 70)
        print(f"[{split}]")
        print(f"[DEBUG] images={len(image_files)} labels={len(label_files)} pairs={len(paired_stems)}")
        print(f"[DEBUG] orphan_images={len(orphan_images)} orphan_labels={len(orphan_labels)}")
        print(f"[DEBUG] total_boxes={boxes_count}")
        print(f"[DEBUG] unique_prefixes={len(prefix_counter)}")
        print(f"[DEBUG] top_{top_prefix}_prefixes={prefix_counter.most_common(top_prefix)}")
        print("[DEBUG] class_distribution:")
        for cls_id in sorted(class_names.keys()):
            count: int = int(class_counter.get(cls_id, 0))
            print(f"  - {cls_id} ({class_names[cls_id]}): {count}")

    print("\n" + "=" * 70)
    print("[TOTAL]")
    print(f"[DEBUG] images={total_images} labels={total_labels} pairs={total_pairs}")
    print(f"[DEBUG] orphan_images={total_orphan_images} orphan_labels={total_orphan_labels}")
    print(f"[DEBUG] total_boxes={total_boxes}")
    print("[DEBUG] class_distribution:")
    for cls_id in sorted(class_names.keys()):
        count = int(total_class_counter.get(cls_id, 0))
        print(f"  - {cls_id} ({class_names[cls_id]}): {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
