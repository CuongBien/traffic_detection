from __future__ import annotations

import argparse
import shutil
from pathlib import Path


IMAGE_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def parse_args() -> argparse.Namespace:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description=(
            "Merge train/valid/test of a YOLO dataset into one single train split "
            "(copy image+label pairs into output/train/images and output/train/labels)."
        )
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/Final.yolov8"))
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/Final_merged_train.yolov8"))
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--apply", action="store_true", help="Write files. Without this flag: dry-run only.")
    return parser.parse_args()


def list_label_files(labels_dir: Path) -> list[Path]:
    if not labels_dir.is_dir():
        return []
    files: list[Path] = [p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"]
    files.sort(key=lambda x: x.name.lower())
    return files


def find_image_for_stem(images_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        p: Path = images_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def unique_name(split: str, file_name: str) -> str:
    # Prefix split to avoid collisions between train/valid/test with same stem.
    return f"{split}__{file_name}"


def update_data_yaml(src_yaml: Path, dst_yaml: Path) -> None:
    text: str = src_yaml.read_text(encoding="utf-8", errors="ignore")
    lines: list[str] = text.splitlines()
    out: list[str] = []
    for line in lines:
        s: str = line.strip()
        if s.startswith("train:"):
            out.append("train: ../train/images")
            continue
        if s.startswith("val:"):
            out.append("val: ../train/images")
            continue
        if s.startswith("test:"):
            out.append("test: ../train/images")
            continue
        out.append(line)
    dst_yaml.write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> None:
    args: argparse.Namespace = parse_args()
    dataset_dir: Path = args.dataset_dir.resolve()
    output_dir: Path = args.output_dir.resolve()
    splits: list[str] = [str(x) for x in args.splits]

    src_yaml: Path = dataset_dir / "data.yaml"
    if not src_yaml.is_file():
        raise FileNotFoundError(f"Missing data.yaml: {src_yaml}")

    out_images: Path = output_dir / "train" / "images"
    out_labels: Path = output_dir / "train" / "labels"

    print(f"[debug] dataset_dir={dataset_dir}")
    print(f"[debug] output_dir={output_dir}")
    print(f"[debug] splits={splits}")
    print(f"[debug] apply={args.apply}")

    files_copied: int = 0
    files_skipped_missing_image: int = 0
    files_scanned: int = 0

    for split in splits:
        images_dir: Path = dataset_dir / split / "images"
        labels_dir: Path = dataset_dir / split / "labels"
        if not images_dir.is_dir() or not labels_dir.is_dir():
            print(f"[debug] skip split missing images/labels: {split}")
            continue

        label_files: list[Path] = list_label_files(labels_dir)
        print(f"[debug] split={split} labels={len(label_files)}")
        for lp in label_files:
            files_scanned += 1
            stem: str = lp.stem
            img: Path | None = find_image_for_stem(images_dir, stem)
            if img is None:
                files_skipped_missing_image += 1
                print(f"[debug] missing image for label: {split}/{lp.name}")
                continue

            dst_img_name: str = unique_name(split, img.name)
            dst_lbl_name: str = unique_name(split, lp.name)
            dst_img: Path = out_images / dst_img_name
            dst_lbl: Path = out_labels / dst_lbl_name

            if args.apply:
                out_images.mkdir(parents=True, exist_ok=True)
                out_labels.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img, dst_img)
                shutil.copy2(lp, dst_lbl)
            files_copied += 1

    if args.apply:
        update_data_yaml(src_yaml, output_dir / "data.yaml")

    print("\n=== RESULT ===")
    print(f"[info] files_scanned={files_scanned}")
    print(f"[info] files_copied={files_copied}")
    print(f"[info] files_skipped_missing_image={files_skipped_missing_image}")
    if not args.apply:
        print("[info] dry-run only. Re-run with --apply to create merged dataset.")
    else:
        print(f"[info] merged dataset ready at: {output_dir}")


if __name__ == "__main__":
    main()

