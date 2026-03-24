"""
Xóa vĩnh viễn file trong thư mục trash do view_visdrone.py tạo (datasets/VisDrone_/deleted/...).
Không đụng tới images/labels train|val|test bình thường.

Mặc định chỉ liệt kê (dry-run). Thêm --apply để xóa thật.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Purge view_visdrone 'deleted' trash folder (dry-run unless --apply)."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Thư mục gốc project (mặc định: chỗ đặt script).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="VisDrone_",
        help="Tên thư mục dataset dưới datasets/ (mặc định: VisDrone_).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="",
        help="Nếu có (train|val|test): chỉ xóa deleted/<split>. Để trống: xóa cả thư mục deleted.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Thực sự xóa. Không có flag này thì chỉ in danh sách.",
    )
    args = parser.parse_args()

    project_root: Path = args.project_root.resolve()
    ds_name: str = args.dataset.strip("/").strip("\\")
    split: str = args.split.strip()
    if split and split not in {"train", "val", "test"}:
        raise ValueError("--split must be one of: train, val, test")

    deleted_base: Path = project_root / "datasets" / ds_name / "deleted"
    if split:
        target: Path = (deleted_base / split).resolve()
    else:
        target = deleted_base.resolve()

    allowed_root: Path = (project_root / "datasets" / ds_name).resolve()
    try:
        target.relative_to(allowed_root)
    except ValueError as e:
        raise ValueError(f"Refusing unsafe path: {target}") from e
    if target == allowed_root:
        raise ValueError(f"Refusing to delete dataset root: {target}")

    print(f"Target: {target}")
    print(f"Apply: {args.apply}")

    if not target.exists():
        print("Nothing to remove (path does not exist).")
        return 0

    files = [p for p in target.rglob("*") if p.is_file()]
    dirs = sorted({p.parent for p in files}, key=lambda p: len(str(p)), reverse=True)

    total_bytes = sum(p.stat().st_size for p in files)
    print(f"Files: {len(files)} | Approx size: {total_bytes / (1024 * 1024):.2f} MiB")

    for p in sorted(files)[:200]:
        print(f"  {p}")
    if len(files) > 200:
        print(f"  ... and {len(files) - 200} more files")

    if not args.apply:
        print("Dry-run only. Run with --apply to permanently delete.")
        return 0

    shutil.rmtree(target)
    print(f"[debug] removed: {target}")

    # Nếu chỉ xóa một split, giữ deleted/; nếu xóa cả deleted và parent trống thì OK
    if split and deleted_base.exists() and not any(deleted_base.iterdir()):
        deleted_base.rmdir()
        print(f"[debug] removed empty parent: {deleted_base}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
