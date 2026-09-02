import torch
from ultralytics import YOLO
from copy import deepcopy

# ── 1. Load & zero out channel yếu ──────────────────────────────
model = YOLO('yolov8n.pt')
slim_model = deepcopy(model.model)
slim_model.cpu().eval()

# Thu thập threshold từ tất cả BN (trừ Detect head)
from ultralytics.nn.modules import Detect

all_gammas = []
for name, m in slim_model.named_modules():
    if isinstance(m, torch.nn.BatchNorm2d) and 'model.22' not in name:
        all_gammas.append(m.weight.data.abs())

all_gammas = torch.cat(all_gammas)
threshold = torch.quantile(all_gammas, 0.35)
print(f"Threshold: {threshold:.4f}")
print(f"Channels sẽ bị mask: {(all_gammas < threshold).sum().item()} / {len(all_gammas)}")

# Zero out BN gamma + beta của channel yếu
masked = 0
for name, m in slim_model.named_modules():
    if isinstance(m, torch.nn.BatchNorm2d) and 'model.22' not in name:
        mask = m.weight.data.abs() < threshold
        m.weight.data[mask] = 0.0
        m.bias.data[mask] = 0.0
        masked += mask.sum().item()

print(f"Đã zero {masked} channels")

# ── 2. Verify forward pass vẫn OK ───────────────────────────────
slim_model.eval()
with torch.no_grad():
    dummy = torch.randn(1, 3, 640, 640)
    out = slim_model(dummy)
    print(f"Forward OK: {type(out)}")

# ── 3. Lưu lại để fine-tune ─────────────────────────────────────
model.model = slim_model
model.save('models/pruning/yolov8n_slimmed.pt')
print("Saved: yolov8n_slimmed.pt")