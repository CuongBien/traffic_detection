"""
Rebuild a YOLO .pt that only has state_dict + modelopt_state (no pickled model).

Ultralytics YOLO() expects ckpt['model'] or ckpt['ema'] to be an nn.Module.
Checkpoints saved after NVIDIA ModelOpt often omit that and only keep modelopt_state.

Requires: pip install nvidia-modelopt
Base weights must match the architecture used before ModelOpt (e.g. yolo26n.pt).

If `from ultralytics import YOLO` fails with torchvision/torch errors, reinstall matching
torch and torchvision wheels. Example for torch 2.11 CPU:

  python -m pip install --upgrade torchvision --index-url https://download.pytorch.org/whl/cpu

If restore still fails after that, the checkpoint was likely saved with a different ModelOpt
or Ultralytics version than this machine: re-save on the training machine with a full pickled
`model` in the .pt, or install the same nvidia-modelopt version as on Colab.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import torch


def sanitize_modelopt_state_for_yolo(mos: dict[str, object]) -> dict[str, object]:
    """Drop HuggingFace-only rules from FastNAS config so ModelOpt does not require hf modules."""
    out: dict[str, object] = deepcopy(mos)
    lst: object = out.get("modelopt_state_dict")
    if not isinstance(lst, list):
        return out
    for item in lst:
        if not isinstance(item, tuple) or len(item) != 2:
            continue
        payload: object = item[1]
        if not isinstance(payload, dict):
            continue
        cfg: object = payload.get("config")
        if not isinstance(cfg, dict):
            continue
        remove_keys: list[str] = [
            k
            for k in cfg
            if isinstance(k, str) and (k.startswith("hf.") or k.startswith("transformers."))
        ]
        for k in remove_keys:
            del cfg[k]
            print(f"[debug] stripped modelopt config key: {k}")
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Repair ModelOpt YOLO checkpoint for Ultralytics YOLO().")
    p.add_argument("--src", type=Path, required=True, help="Input .pt (model/ema None, has modelopt_state).")
    p.add_argument(
        "--base",
        type=Path,
        required=True,
        help="Full Ultralytics .pt used as architecture base (same variant as training), e.g. yolo26n.pt.",
    )
    p.add_argument("--dst", type=Path, required=True, help="Output .pt with pickled model for YOLO().")
    p.add_argument(
        "--strict",
        action="store_true",
        help="Use strict=True for load_state_dict (default: strict=False).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    src: Path = args.src.resolve()
    base: Path = args.base.resolve()
    dst: Path = args.dst.resolve()

    if not src.is_file():
        raise FileNotFoundError(f"Missing src: {src}")
    if not base.is_file():
        raise FileNotFoundError(f"Missing base: {base}")

    try:
        import modelopt.torch.opt as mto
    except ImportError as exc:
        raise RuntimeError(
            "Missing nvidia-modelopt. Install with: pip install nvidia-modelopt"
        ) from exc

    try:
        from ultralytics import YOLO
    except RuntimeError as exc:
        msg = str(exc).lower()
        if "torchvision" in msg or "nms" in msg:
            raise RuntimeError(
                "Ultralytics import failed (torch/torchvision mismatch). "
                "Install torchvision built for your torch version, e.g. from "
                "https://pytorch.org/get-started/locally/ then rerun this script."
            ) from exc
        raise

    print(f"[debug] src={src}")
    print(f"[debug] base={base}")
    print(f"[debug] dst={dst}")

    ckpt: dict = torch.load(str(src), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise TypeError(f"Expected dict checkpoint, got {type(ckpt)}")

    inner = ckpt.get("ema")
    if inner is None:
        inner = ckpt.get("model")
    if inner is not None:
        raise RuntimeError("src already has pickled model/ema; use YOLO(src) directly, no repair needed.")

    mos = ckpt.get("modelopt_state")
    if mos is None or not isinstance(mos, dict):
        raise RuntimeError(
            "src has no modelopt_state. This script only fixes ModelOpt-style checkpoints. "
            "Use a full training best.pt or re-save from the trainer."
        )

    sd = ckpt.get("state_dict")
    if not isinstance(sd, dict) or len(sd) == 0:
        raise RuntimeError("src has no state_dict; cannot repair.")

    yolo = YOLO(str(base))
    mos_use: dict[str, object] = sanitize_modelopt_state_for_yolo(mos)
    restored = mto.restore_from_modelopt_state(yolo.model, mos_use)
    missing, unexpected = restored.load_state_dict(sd, strict=bool(args.strict))
    print(f"[debug] load_state_dict missing={len(missing)} unexpected={len(unexpected)} strict={args.strict}")

    yolo.model = restored
    dst.parent.mkdir(parents=True, exist_ok=True)
    yolo.save(str(dst))
    print(f"[debug] saved Ultralytics-compatible checkpoint: {dst}")


if __name__ == "__main__":
    main()
