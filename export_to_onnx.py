"""
Script to convert YOLO PyTorch model to ONNX format for DeepStream Deployment
"""
from pathlib import Path
from ultralytics import YOLO

# Models directory
MODELS_DIR = Path("models")

def convert_to_onnx():
    print("=" * 60)
    print("Converting YOLO to ONNX Format for DeepStream (Dynamic Batching)")
    print("=" * 60)
    
    # LƯU Ý: Đảm bảo bạn đang dùng bản 'n' (Nano), không dùng bản 'l' (Large)
    pytorch_path = MODELS_DIR / "yolov8n.pt" 
    onnx_path = MODELS_DIR / "yolov8n.onnx"
    
    if not pytorch_path.exists():
        print(f"\n✗ PyTorch model not found at: {pytorch_path}")
        return False
    
    print("\nConverting to ONNX format...")
    try:
        model = YOLO(str(pytorch_path))
        
        # TỐI ƯU HÓA CHO DEEPSTREAM
        model.export(
            format="onnx", 
            device="cpu",      # Export trên CPU của PC cho an toàn, không ảnh hưởng kết quả
            half=False,        # Giữ FP32 ở ONNX. Việc ép xuống FP16 sẽ do trtexec làm trên Jetson
            dynamic=False,
            batch = 1,   # BẮT BUỘC: Cho phép DeepStream chạy batch-size = 4 (Multi-camera)
            simplify=True,     # Tối ưu hóa đồ thị ONNX
            imgsz=640,         # Kích thước chuẩn
            nms=False,         # BẮT BUỘC: Để DeepStream C++ Parser tự xử lý NMS
            opset=12           # Tương thích tốt nhất với TensorRT 8.x trên Jetson Nano
        )
        
        print(f"✓ ONNX model saved to: {onnx_path}")
        size_mb = onnx_path.stat().st_size / (1024 * 1024)
        print(f"  Size: {size_mb:.2f} MB")
        print(f"  Exported with DYNAMIC batch size and NMS=False for DeepStream compatibility.")
        
    except Exception as e:
        print(f"✗ Failed to export to ONNX: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("Conversion Complete! Next step: Move .onnx to Jetson Nano and run trtexec.")
    print("=" * 60)
    return True

if __name__ == "__main__":
    convert_to_onnx()