from __future__ import annotations
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Evaluate YOLO weights (e.g. models/best.pt) using ultralytics val()."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("models/best (2).pt"),
        help="Path to .pt weights file.",
    )
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=Path("datasets/Work.yolov8/data.yaml"),
        help="Path to dataset data.yaml.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val", "test"],
        help="Which split to evaluate.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for ultralytics, e.g. cpu or 0.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size for validation.",
    )
    return parser.parse_args()


def _format_metrics(results_dict: dict[str, float]) -> str:
    preferred_keys: list[str] = [
        "metrics/mAP50-95(B)",
        "metrics/mAP50(B)",
        "metrics/precision(B)",
        "metrics/recall(B)",
    ]
    lines: list[str] = []
    for k in preferred_keys:
        if k in results_dict:
            lines.append(f"{k}: {results_dict[k]:.6f}")

    other_keys: list[str] = [k for k in results_dict.keys() if k not in preferred_keys]
    other_keys_sorted: list[str] = sorted(other_keys)[:10]
    for k in other_keys_sorted:
        lines.append(f"{k}: {results_dict[k]:.6f}")

    return "\n".join(lines)


def main() -> None:
    args: argparse.Namespace = parse_args()
    weights_path: Path = args.weights.resolve()
    data_yaml_path: Path = args.data_yaml.resolve()

    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing weights file: {weights_path}")
    if not data_yaml_path.is_file():
        raise FileNotFoundError(f"Missing data.yaml file: {data_yaml_path}")

    print(f"[debug] weights={weights_path}")
    print(f"[debug] data_yaml={data_yaml_path}")
    print(f"[debug] split={args.split} imgsz={args.imgsz} device={args.device} batch={args.batch}")

    model: YOLO = YOLO(str(weights_path))

    # ultralytics will run validation and internally compute detection metrics
    metrics_obj: object = model.val(
        data=str(data_yaml_path),
        split=args.split,
        imgsz=args.imgsz,
        device=args.device,
        batch=args.batch,
        verbose=True,
    )

    # Try to extract a dictionary of metrics (ultralytics usually returns DetMetrics).
    results_dict: dict[str, float] = {}
    if hasattr(metrics_obj, "results_dict"):
        rd_obj: object = getattr(metrics_obj, "results_dict")
        if isinstance(rd_obj, dict):
            for k, v in rd_obj.items():
                if isinstance(v, (int, float)):
                    results_dict[str(k)] = float(v)

    if results_dict:
        print("\n[info] Key validation metrics (from results_dict):")
        print(_format_metrics(results_dict))
        return

    # Fallback: just print the object repr if structure is unexpected.
    print("\n[info] Validation done, but could not extract results_dict automatically.")
    print(f"[info] metrics_obj_type={type(metrics_obj)}")
    print(f"[info] metrics_obj_repr={metrics_obj!r}")


if __name__ == "__main__":
    main()

