import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ultralytics import YOLO
from tqdm import tqdm

# --- CẤU HÌNH ĐƯỜNG DẪN (gốc project = thư mục chứa file này) ---
_PROJECT_ROOT: Path = Path(__file__).resolve().parent
_DATASET_ROOT: Path = _PROJECT_ROOT / "datasets" / "VisDrone"
MODEL_PATH = str(_PROJECT_ROOT / "best.onnx")
TEST_IMG_DIR = str(_DATASET_ROOT / "images" / "val")
TEST_LBL_DIR = str(_DATASET_ROOT / "labels" / "val")
CLASS_NAMES = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']

def run_bias_analysis():
    # 1. Load Model
    model = YOLO(MODEL_PATH, task='detect')
    
    results_data = []
    missed_objects_coords = [] # Để vẽ heatmap các vật thể bị sót (False Negatives)

    img_files = [f for f in os.listdir(TEST_IMG_DIR) if f.endswith('.jpg')][:200] # Test 200 ảnh để nhanh
    print(f"Đang chạy inference trên {len(img_files)} ảnh...")

    for img_name in tqdm(img_files):
        img_path = os.path.join(TEST_IMG_DIR, img_name)
        lbl_path = os.path.join(TEST_LBL_DIR, img_name.replace('.jpg', '.txt'))
        
        if not os.path.exists(lbl_path): continue

        # Chạy model
        preds = model.predict(img_path, conf=0.25, verbose=False, device='cpu')[0]
        pred_boxes = preds.boxes.xywhn.cpu().numpy() # [x_c, y_c, w, h] chuẩn hóa
        pred_cls = preds.boxes.cls.cpu().numpy()

        # Đọc Ground Truth (GT)
        with open(lbl_path, 'r') as f:
            gt_lines = [line.split() for line in f.readlines()]
        
        # Phân tích sơ bộ: So sánh số lượng vật thể mỗi class
        for cls_id in range(len(CLASS_NAMES)):
            gt_count = sum(1 for x in gt_lines if int(x[0]) == cls_id)
            pd_count = sum(1 for x in pred_cls if int(x) == cls_id)
            results_data.append({
                'Image': img_name,
                'Class': CLASS_NAMES[cls_id],
                'GT_Count': gt_count,
                'Pred_Count': pd_count,
                'Error': pd_count - gt_count
            })

        # Thu thập vị trí các vật thể nhỏ bị sót (Sơ bộ bằng cách so sánh mật độ)
        # Nếu GT nhiều mà Pred ít ở vùng nào đó -> Lưu tọa độ vùng đó
        for gt in gt_lines:
            gt_cls, gx, gy, gw, gh = map(float, gt)
            # Kiểm tra xem có pred nào gần tọa độ này không (IoU tối giản)
            found = False
            for px, py, pw, ph in pred_boxes:
                if abs(gx - px) < 0.05 and abs(gy - py) < 0.05:
                    found = True
                    break
            if not found:
                missed_objects_coords.append([gx, gy, gw*gh]) # Tọa độ và diện tích vật thể bị sót

    df = pd.DataFrame(results_data)

    # --- VẼ BIỂU ĐỒ ---
    fig = plt.figure(figsize=(20, 12))

    # BIỂU ĐỒ 1: SAI SỐ LƯỢNG THEO CLASS (Class Bias)
    plt.subplot(2, 2, 1)
    sns.barplot(data=df, x='Class', y='Error', estimator=np.mean)
    plt.axhline(0, color='black', linestyle='--')
    plt.title('1. Sai số trung bình mỗi ảnh (Pred - GT)\n(Cột dưới 0: Bỏ sót / Trên 0: Nhận diện nhầm)')
    plt.xticks(rotation=45)

    # BIỂU ĐỒ 2: TƯƠNG QUAN GT VS PRED (Mật độ đếm)
    plt.subplot(2, 2, 2)
    sns.scatterplot(data=df, x='GT_Count', y='Pred_Count', hue='Class', alpha=0.5)
    plt.plot([0, 50], [0, 50], 'r--') # Đường lý tưởng
    plt.title('2. Tương quan giữa thực tế (GT) và Dự đoán (Pred)')
    plt.xlabel('Số lượng thực tế')
    plt.ylabel('Số lượng model đếm được')

    # BIỂU ĐỒ 3: HEATMAP CÁC VẬT THỂ BỊ BỎ SÓT (Spatial Bias)
    plt.subplot(2, 2, 3)
    missed = np.array(missed_objects_coords)
    if len(missed) > 0:
        plt.hexbin(missed[:, 0], missed[:, 1], gridsize=30, cmap='Reds')
        plt.colorbar(label='Số lượng vật thể bị sót')
    plt.title('3. Vị trí các vật thể hay bị model BỎ SÓT\n(Vùng đỏ đậm là vùng model yếu)')
    plt.gca().invert_yaxis()

    # BIỂU ĐỒ 4: PHÂN TÍCH THEO KÍCH THƯỚC (Size Bias)
    plt.subplot(2, 2, 4)
    if len(missed) > 0:
        sns.histplot(missed[:, 2] * 10000, bins=50, color='purple', kde=True)
        plt.title('4. Diện tích của các vật thể bị BỎ SÓT\n(Tập trung ở bên trái -> Model yếu với vật thể nhỏ)')
        plt.xlabel('Diện tích tương đối (Area * 10000)')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_bias_analysis()