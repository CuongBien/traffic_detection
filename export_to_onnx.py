import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from modelopt.torch.opt.conversion import restore_from_modelopt_state


def build_repaired_checkpoint(source_path: str, repaired_path: str) -> str:
    print(f"[debug] Loading checkpoint: {source_path}")
    checkpoint = torch.load(source_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError("[error] Checkpoint is not a dict and cannot be repaired.")

    has_model = checkpoint.get("model") is not None
    has_ema = checkpoint.get("ema") is not None
    if has_model or has_ema:
        print("[debug] Checkpoint already has model/ema. Skip repair.")
        return source_path

    state_dict = checkpoint.get("state_dict")
    yaml_config = checkpoint.get("yaml")
    names = checkpoint.get("names")
    if state_dict is None:
        raise KeyError("[error] Missing 'state_dict' in checkpoint.")
    if yaml_config is None:
        raise KeyError("[error] Missing 'yaml' in checkpoint.")
    if names is None:
        raise KeyError("[error] Missing 'names' in checkpoint.")

    print(f"[debug] Rebuilding DetectionModel with nc={len(names)}")
    rebuilt_model = DetectionModel(cfg=yaml_config, ch=3, nc=len(names), verbose=True)

    modelopt_state = checkpoint.get("modelopt_state")
    if modelopt_state is not None:
        print("[debug] Restoring pruned architecture from modelopt_state")
        rebuilt_model = restore_from_modelopt_state(rebuilt_model, modelopt_state)
    else:
        print("[debug] modelopt_state not found, loading original architecture")

    missing_keys, unexpected_keys = rebuilt_model.load_state_dict(state_dict, strict=False)
    print(f"[debug] Missing keys: {len(missing_keys)} | Unexpected keys: {len(unexpected_keys)}")
    if missing_keys:
        raise RuntimeError(f"[error] Missing keys while loading state_dict: {missing_keys[:10]}")
    if unexpected_keys:
        raise RuntimeError(f"[error] Unexpected keys while loading state_dict: {unexpected_keys[:10]}")

    checkpoint["model"] = rebuilt_model.float().eval()
    checkpoint["ema"] = None
    torch.save(checkpoint, repaired_path)
    print(f"[debug] Repaired checkpoint saved to: {repaired_path}")
    return repaired_path

def convert_to_onnx() -> None:
    source_checkpoint_path = "best (7).pt"
    repaired_checkpoint_path = "best (7)_repaired.pt"
    checkpoint_for_export = build_repaired_checkpoint(
        source_path=source_checkpoint_path,
        repaired_path=repaired_checkpoint_path,
    )

    print(f"[debug] Loading YOLO model for export: {checkpoint_for_export}")
    model = YOLO(checkpoint_for_export)

    if hasattr(model.model, "end2end"):
        print("[debug] Disable end2end mode before export")
        model.model.end2end = False

    model.export(
        format="onnx",
        imgsz=640,
        opset=11,
        simplify=True,
        dynamic=False,
        batch=1,
    )
    print("[debug] ONNX export completed")


if __name__ == "__main__":
    convert_to_onnx()