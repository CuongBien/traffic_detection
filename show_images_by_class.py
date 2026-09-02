from __future__ import annotations

import argparse
import ast
from pathlib import Path

import cv2


IMAGE_SUFFIXES: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_args() -> argparse.Namespace:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Show images that contain a selected YOLO class."
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/Final.yolov8"))
    parser.add_argument("--split", type=str, default="valid")
    parser.add_argument("--class-name", type=str, default="emergency")
    parser.add_argument("--class-id", type=int, default=-1)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="Only print matched files, do not open image windows.",
    )
    return parser.parse_args()


def load_class_names(dataset_dir: Path) -> list[str]:
    yaml_path: Path = dataset_dir / "data.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Missing data.yaml: {yaml_path}")
    names_line: str = ""
    for line in yaml_path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("names:"):
            names_line = line
            break
    if names_line == "":
        raise ValueError(f"'names:' not found in {yaml_path}")
    names_text: str = names_line.split(":", maxsplit=1)[1].strip()
    names_obj = ast.literal_eval(names_text)
    if not isinstance(names_obj, list) or len(names_obj) == 0:
        raise ValueError(f"Invalid names in {yaml_path}")
    names: list[str] = [str(v) for v in names_obj]
    return names


def resolve_target_class_id(class_names: list[str], class_name: str, class_id: int) -> int:
    if class_id >= 0:
        if class_id >= len(class_names):
            raise ValueError(f"--class-id {class_id} out of range [0, {len(class_names) - 1}]")
        return class_id
    if class_name not in class_names:
        raise ValueError(f"Class {class_name!r} not found in names: {class_names}")
    return class_names.index(class_name)


def has_target_class(label_path: Path, target_class_id: int) -> bool:
    text: str = label_path.read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        stripped: str = line.strip()
        if stripped == "" or stripped.startswith("#"):
            continue
        parts: list[str] = stripped.split()
        if len(parts) < 5:
            continue
        try:
            class_id: int = int(float(parts[0]))
        except ValueError as exc:
            raise ValueError(f"Invalid class id in {label_path}: {stripped}") from exc
        if class_id == target_class_id:
            return True
    return False


def find_image_by_stem(images_dir: Path, stem: str) -> Path | None:
    for suffix in IMAGE_SUFFIXES:
        candidate: Path = images_dir / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def collect_matching_images(dataset_dir: Path, split: str, target_class_id: int, limit: int) -> list[Path]:
    labels_dir: Path = dataset_dir / split / "labels"
    images_dir: Path = dataset_dir / split / "images"
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Missing labels dir: {labels_dir}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing images dir: {images_dir}")

    matched: list[Path] = []
    label_paths: list[Path] = sorted(
        [p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"],
        key=lambda p: p.name.lower(),
    )
    print(f"[debug] label files to scan: {len(label_paths)}")
    for label_path in label_paths:
        if not has_target_class(label_path, target_class_id):
            continue
        image_path: Path | None = find_image_by_stem(images_dir, label_path.stem)
        if image_path is None:
            print(f"[debug] skip, no image for label: {label_path.name}")
            continue
        matched.append(image_path)
        if len(matched) >= limit:
            break
    return matched


def show_images(image_paths: list[Path], class_name: str, class_id: int) -> None:
    if len(image_paths) == 0:
        print("[info] no image matched.")
        return
    window_name: str = "Images by class"
    for idx, image_path in enumerate(image_paths, start=1):
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"[debug] cannot read image: {image_path}")
            continue
        title: str = f"{idx}/{len(image_paths)} | class={class_name}({class_id}) | {image_path.name}"
        cv2.putText(image, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(window_name, image)
        key: int = int(cv2.waitKey(0))
        if key == 27 or key == ord("q"):
            print("[debug] viewer stopped by user.")
            break
    cv2.destroyAllWindows()


def main() -> None:
    args: argparse.Namespace = parse_args()
    dataset_dir: Path = args.dataset_dir.resolve()
    class_names: list[str] = load_class_names(dataset_dir)
    target_class_id: int = resolve_target_class_id(class_names, args.class_name, args.class_id)
    target_class_name: str = class_names[target_class_id]
    print(f"[debug] dataset_dir={dataset_dir}")
    print(f"[debug] split={args.split}")
    print(f"[debug] target_class={target_class_name} ({target_class_id})")
    print(f"[debug] limit={args.limit}")
    matched: list[Path] = collect_matching_images(
        dataset_dir=dataset_dir,
        split=args.split,
        target_class_id=target_class_id,
        limit=int(args.limit),
    )
    print(f"[info] matched images: {len(matched)}")
    for image_path in matched:
        print(f"[info] {image_path}")
    if not args.print_only:
        show_images(matched, target_class_name, target_class_id)


if __name__ == "__main__":
    main()
