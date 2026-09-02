"""Draw YOLO architecture with torchview. Requires a full Ultralytics checkpoint (pickled model)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torchview import draw_graph
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render YOLO model graph (torchview).")
    p.add_argument(
        "--weights",
        type=Path,
        default=Path("best (7).pt"),
        help="Path to .pt with pickled 'model' or 'ema' (standard Ultralytics save).",
    )
    p.add_argument("--imgsz", type=int, default=640, help="Square input size for the graph trace.")
    p.add_argument("--out", type=str, default="model_architecture", help="Output base name (PNG).")
    return p.parse_args()


def assert_checkpoint_has_pickled_model(weights: Path) -> None:
    ckpt = torch.load(str(weights.resolve()), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        return
    inner = ckpt.get("ema")
    if inner is None:
        inner = ckpt.get("model")
    if inner is None:
        has_sd = bool(ckpt.get("state_dict"))
        msg = (
            f"Checkpoint has no pickled nn.Module: 'model' and 'ema' are None ({weights}). "
            "Ultralytics YOLO() cannot load this file."
        )
        if has_sd:
            msg += (
                " The file only contains 'state_dict' (common after pruning/export). "
                "If the file also has 'modelopt_state', run: "
                "python repair_modelopt_yolo_pt.py --src <file> --base yolo26n.pt --dst fixed.pt "
                "Otherwise use a full training best.pt or re-save from the trainer."
            )
        raise RuntimeError(msg)


def main() -> None:
    args = parse_args()
    weights = args.weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Missing weights: {weights}")

    print(f"[debug] weights={weights}")
    assert_checkpoint_has_pickled_model(weights)

    model = YOLO(str(weights)).model
    imgsz = int(args.imgsz)
    model_graph = draw_graph(model, input_size=(1, 3, imgsz, imgsz), expand_nested=True)
    model_graph.visual_graph.render(args.out, format="png")
    print(f"[debug] wrote {args.out}.png")


if __name__ == "__main__":
    main()
