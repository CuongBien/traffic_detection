from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


IMAGE_EXTS_DEFAULT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass(frozen=True)
class SplitPaths:
    images_dir: Path
    labels_dir: Path


def collect_image_stems(images_dir: Path, exts: tuple[str, ...]) -> set[str]:
    stems: set[str] = set()
    if not images_dir.exists():
        return stems

    exts_lower = {e.lower() for e in exts}
    for p in images_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts_lower:
            stems.add(p.stem)
    return stems


def collect_label_files(labels_dir: Path) -> list[Path]:
    if not labels_dir.exists():
        return []
    return [p for p in labels_dir.rglob("*.txt") if p.is_file()]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Xóa label .txt không có ảnh tương ứng trong images/<split>.\n"
            "Mặc định dry-run (không xóa). Thêm --apply để xóa thật."
        )
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=Path("datasets/VisDrone_"),
        help="Thư mục gốc dataset (mặc định: datasets/VisDrone)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Các split cần xử lý (mặc định: train val)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Xóa thật các label thừa (nếu không có flag này thì chỉ in ra).",
    )
    parser.add_argument(
        "--exts",
        nargs="+",
        default=list(IMAGE_EXTS_DEFAULT),
        help="Danh sách đuôi ảnh để match (mặc định: jpg jpeg png bmp webp)",
    )

    args = parser.parse_args()
    base: Path = args.base
    splits: list[str] = args.splits
    apply_changes: bool = args.apply
    exts = tuple(args.exts)

    print(f"Base: {base.resolve()}")
    print(f"Splits: {splits}")
    print(f"Apply: {apply_changes}")
    print(f"Image extensions: {exts}")

    total_deleted = 0
    total_labels = 0
    total_images = 0

    for split in splits:
        paths = SplitPaths(
            images_dir=base / "images" / split,
            labels_dir=base / "labels" / split,
        )

        image_stems = collect_image_stems(paths.images_dir, exts)
        label_files = collect_label_files(paths.labels_dir)

        total_images += len(image_stems)
        total_labels += len(label_files)

        extras = [p for p in label_files if p.stem not in image_stems]
        missing = sorted(image_stems - {p.stem for p in label_files})

        print("\n" + "=" * 60)
        print(f"Split: {split}")
        print(f"- images: {len(image_stems)}")
        print(f"- labels: {len(label_files)}")
        print(f"- extra labels (sẽ xóa): {len(extras)}")
        print(f"- missing labels (ảnh không có label): {len(missing)}")

        if extras:
            for p in extras[:20]:
                print(f"  EXTRA: {p}")
            if len(extras) > 20:
                print(f"  ... và {len(extras) - 20} file khác")

        if missing:
            for stem in missing[:20]:
                print(f"  MISSING: {stem}.txt")
            if len(missing) > 20:
                print(f"  ... và {len(missing) - 20} ảnh khác")

        if apply_changes and extras:
            for p in extras:
                p.unlink(missing_ok=True)
            total_deleted += len(extras)

    print("\n" + "=" * 60)
    if apply_changes:
        print(f"Đã xóa: {total_deleted} label thừa.")
    else:
        print("Dry-run: chưa xóa file nào. Dùng --apply để xóa thật.")
    print(f"Tổng images (theo stem): {total_images}")
    print(f"Tổng label .txt: {total_labels}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

