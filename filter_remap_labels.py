from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path


# VisDrone original IDs to REMOVE entirely (drop those label lines)
REMOVE_IDS = {0, 1, 2, 6, 7}  # pedestrian, people, bicycle, tricycle, awning-tricycle

# VisDrone original IDs to NEW IDs
# New label set (requested):
# 0: bus  (from original 8)
# 1: car  (from original 3)
# 2: emergency (none currently)
# 3: motorcycle (from original 9 motor)
# 4: truck (from original 5)
# 5: van   (from original 4)
REMAP_IDS = {
    8: 0,  # bus
    3: 1,  # car
    9: 3,  # motor -> motorcycle
    5: 4,  # truck
    4: 5,  # van
}


@dataclass
class FileStats:
    kept: int = 0
    removed: int = 0
    remapped: int = 0
    malformed: int = 0
    unknown: int = 0


def process_label_text(text: str) -> tuple[str, FileStats]:
    out_lines: list[str] = []
    st = FileStats()

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) < 5:
            st.malformed += 1
            continue

        try:
            cls = int(float(parts[0]))  # tolerate "3.0"
        except ValueError:
            st.malformed += 1
            continue

        if cls in REMOVE_IDS:
            st.removed += 1
            continue

        if cls in REMAP_IDS:
            parts[0] = str(REMAP_IDS[cls])
            st.remapped += 1
            out_lines.append(" ".join(parts))
            st.kept += 1
            continue

        # If there are any other classes, keep them only if you want.
        # For safety, we KEEP them unchanged but count as unknown.
        st.unknown += 1
        out_lines.append(" ".join(parts))
        st.kept += 1

    return ("\n".join(out_lines) + ("\n" if out_lines else "")), st


def iter_label_files(labels_dir: Path) -> list[Path]:
    if not labels_dir.exists():
        return []
    return [p for p in labels_dir.rglob("*.txt") if p.is_file()]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Lọc & remap label YOLO (VisDrone).\n"
            "- Xóa các dòng có class id: 0,1,2,6,7\n"
            "- Remap: 8->0 (bus), 3->1 (car), 9->3 (motorcycle), 5->4 (truck), 4->5 (van)\n"
            "Mặc định dry-run. Thêm --apply để ghi đè file."
        )
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=Path("datasets/VisDrone_/labels"),
        help="Thư mục labels gốc (mặc định: datasets/VisDrone_/labels)",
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
        help="Ghi đè label sau khi xử lý (nếu không có flag này thì chỉ thống kê).",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Tạo file backup .bak cạnh file gốc trước khi ghi đè (chỉ dùng với --apply).",
    )
    parser.add_argument(
        "--unknown-keep",
        action="store_true",
        help="Giữ nguyên các class id không nằm trong REMOVE/REMAP (mặc định: giữ).",
    )
    parser.add_argument(
        "--unknown-drop",
        action="store_true",
        help="Xóa các dòng có class id không nằm trong REMOVE/REMAP (ưu tiên hơn --unknown-keep).",
    )

    args = parser.parse_args()
    base: Path = args.base
    splits: list[str] = args.splits
    apply_changes: bool = args.apply
    do_backup: bool = args.backup
    drop_unknown: bool = bool(args.unknown_drop)

    print(f"Base: {base.resolve()}")
    print(f"Splits: {splits}")
    print(f"Apply: {apply_changes}")
    print(f"Backup: {do_backup}")
    print(f"Drop unknown classes: {drop_unknown}")

    total_files = 0
    changed_files = 0
    agg = FileStats()

    for split in splits:
        split_dir = base / split
        files = iter_label_files(split_dir)
        print("\n" + "=" * 60)
        print(f"Split: {split} | files: {len(files)} | dir: {split_dir}")

        for p in files:
            total_files += 1
            original = p.read_text(encoding="utf-8", errors="ignore")
            new_text, st = process_label_text(original)

            # Optionally drop unknowns (only after parsing, so malformed is still tracked)
            if drop_unknown and st.unknown:
                filtered_lines = []
                for raw in new_text.splitlines():
                    parts = raw.split()
                    if not parts:
                        continue
                    try:
                        cls = int(float(parts[0]))
                    except ValueError:
                        continue
                    # After process_label_text, known remapped are {0,1,3,4,5}
                    if cls in {0, 1, 3, 4, 5}:
                        filtered_lines.append(raw)
                new_text = ("\n".join(filtered_lines) + ("\n" if filtered_lines else ""))

            # aggregate
            agg.kept += st.kept
            agg.removed += st.removed
            agg.remapped += st.remapped
            agg.malformed += st.malformed
            agg.unknown += st.unknown

            if new_text != original:
                changed_files += 1
                if apply_changes:
                    if do_backup:
                        bak = p.with_suffix(p.suffix + ".bak")
                        if not bak.exists():
                            shutil.copy2(p, bak)
                    p.write_text(new_text, encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"Files scanned: {total_files}")
    print(f"Files changed: {changed_files}")
    print(f"Lines kept: {agg.kept}")
    print(f"Lines removed (by REMOVE_IDS): {agg.removed}")
    print(f"Lines remapped: {agg.remapped}")
    print(f"Lines unknown (kept as-is before --unknown-drop): {agg.unknown}")
    print(f"Lines malformed (skipped): {agg.malformed}")
    if not apply_changes:
        print("Dry-run: chưa ghi đè file nào. Dùng --apply để áp dụng.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

