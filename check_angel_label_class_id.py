from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Check which class ids exist in Angel labels.")
    p.add_argument("--dataset-dir", type=Path, default=Path("datasets/Angel.yolov8"))
    p.add_argument("--target-class-id", type=int, default=4)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base = args.dataset_dir.resolve()
    target = int(args.target_class_id)

    labels_root = base
    any_found = False
    seen: set[int] = set()

    for split in ["train", "valid", "test"]:
        labels_dir = labels_root / split / "labels"
        if not labels_dir.is_dir():
            continue
        for txt in labels_dir.rglob("*.txt"):
            lines = txt.read_text(encoding="utf-8", errors="ignore").splitlines()
            for ln in lines:
                s = ln.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split()
                if len(parts) < 1:
                    continue
                try:
                    cid = int(float(parts[0]))
                except Exception:
                    continue
                seen.add(cid)
                if cid == target:
                    print(f"[info] Found target class id={target} in: {txt}")
                    any_found = True
                    break
            if any_found:
                break
        if any_found:
            break

    print(f"[info] seen class ids: {sorted(seen)}")
    if not any_found:
        print(f"[info] No label lines with class id={target} found.")


if __name__ == "__main__":
    main()

