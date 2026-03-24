# Thiết Kế Kiến Trúc Hệ Thống: Traffic AI Controller

Tài liệu này phân tích kiến trúc cho hệ thống điều khiển đèn giao thông thông minh kết hợp giữa **Computer Vision (YOLO)** để nhận diện và **Reinforcement Learning (RL)** để ra quyết định.

## 1. Tổng Quan Kiến Trúc (Pipeline)

Luồng dữ liệu xử lý thời gian thực (Real-time Pipeline) sẽ hoạt động như sau:

```mermaid
graph LR
    Cam[Camera] -->|Frames| YOLO[Object Detection Model]
    YOLO -->|Bboxes & Classes| State[State Builder]
    State -->|State Vector| RL[RL Agent]
    RL -->|Action| Controller[Traffic Light Controller]
    Controller -->|Signal| Lights[Traffic Lights]
```

### Các Thành Phần Chính:
1.  **Peception Layer (YOLOv8):**
    *   **Input:** Frame hình ảnh từ camera giao thông.
    *   **Task:** Phát hiện xe hơi, xe máy, xe buýt, xe tải.
    *   **Output:** Tọa độ (bounding boxes) và loại phương tiện.
    *   **Yêu cầu:** Độ trễ thấp (< 50ms) để đảm bảo tính real-time.

2.  **State Representation (State Builder):**
    *   **Task:** Chuyển đổi output của YOLO thành "State" (trạng thái) cho RL Agent.
    *   **Ví dụ State:** Mật độ xe trên từng làn (Queue Length), thời gian chờ trung bình, pha đèn hiện tại.
    *   **Xử lý:** Tính toán hình học đơn giản trên CPU.

3.  **Decision Layer (RL Agent):**
    *   **Model:** Thường là Deep Q-Network (DQN) hoặc PPO (Proximal Policy Optimization).
    *   **Input:** State Vector.
    *   **Output:** Action (Ví dụ: Giữ đèn xanh thêm 5s, hoặc chuyển sang làn khác).
    *   **Đặc điểm:** Các mô hình RL cho bài toán này thường là mạng Fully Connected (MLP) không quá sâu, rất nhẹ so với CNN của YOLO.

## 2. Phân Tích Độ Trễ (Real-time Analysis)

Yếu tố then chốt là tổng độ trễ (End-to-End Latency) phải thấp hơn chu kỳ cập nhật của hệ thống điều khiển (thường là 1 giây hoặc 0.5 giây).

| Giai đoạn | Thời gian ước tính (Pi 5 + Hailo) | Thời gian ước tính (Jetson Orin Nano) | Ghi chú |
| :--- | :--- | :--- | :--- |
| **1. Capture** | ~10-20ms | ~10-20ms | Phụ thuộc camera. |
| **2. Inference (YOLO)** | ~15ms (Hailo) | ~10ms (Orin GPU) | Hailo xử lý rất nhanh mô hình đã lượng tử hóa. |
| **3. Post-process & Counting** | ~5ms (CPU) | ~5ms (CPU/GPU) | Non-Maximum Suppression (NMS) và đếm xe. |
| **4. RL Decision** | **< 1ms** (CPU) | < 1ms (GPU/CPU) | Mạng RL thường rất nhẹ (vài lớp Dense). |
| **Tổng cộng** | **~30-40ms** | **~25-35ms** | **Đạt yêu cầu Real-time (25+ FPS).** |

**Kết luận:** Cả hai hệ thống đều dư sức đáp ứng yêu cầu real-time cho bài toán này. Nút thắt cổ chai (bottleneck) nằm ở YOLO, không phải ở RL.

## 3. Lựa Chọn Phần Cứng

### Phương án 1: Raspberry Pi 5 + Hailo-8L (Khuyên dùng)
*   **Kiến trúc:** Hybrid (lai).
    *   **NPU (Hailo):** Chuyên trị YOLOv8. Giải phóng hoàn toàn CPU.
    *   **CPU (Cortex-A76):** Rảnh rỗi để chạy Logic của hệ thống giao thông, Web Dashboard giám sát, và quan trọng nhất là mạng **RL Agent**.
*   **Ưu điểm:** Tối ưu chi phí. CPU của Pi 5 rất mạnh (ngang ngửa laptop phổ thông vài năm trước), dư sức chạy inference cho mạng RL dạng MLP.

### Phương án 2: NVIDIA Jetson Orin Nano
*   **Kiến trúc:** Unified (Hợp nhất).
    *   **GPU:** Chạy cả YOLO và RL (nếu dùng thư viện GPU như TensorRT cho cả hai).
*   **Ưu điểm:** Tiện lợi nếu bạn dùng Pytorch cho cả quy trình. Tuy nhiên, việc chạy model RL nhỏ trên GPU có thể không nhanh hơn CPU đáng kể do độ trễ truyền dữ liệu (memory copy overhead) nếu không tối ưu kỹ.

## 4. Thách Thức Kỹ Thuật (Lưu ý)
1.  **Đồng bộ hóa (Synchronization):** Đảm bảo hệ thống điều khiển đèn không thay đổi pha *quá nhanh* (flickering). RL Agent thường cần ra quyết định theo chu kỳ ròi rạc (ví dụ: mỗi 5 giây ra quyết định 1 lần), trong khi Vision chạy liên tục 30 FPS.
    *   *Giải pháp:* Vision chạy liên tục để tích lũy số liệu thống kê (State). RL Agent chỉ được gọi mỗi `N` giây dựa trên State tích lũy đó.
2.  **Training (Huấn luyện):**
    *   Bạn **không nên** train RL trực tiếp trên phần cứng thật (Pi/Jetson) ở ngã tư thật.
    *   *Quy trình:* Train mô hình RL trên PC/Server bằng giả lập (như SUMO - Simulation of Urban MObility). Sau đó chỉ **Deploy** (chạy Inference) model đã học lên Pi/Jetson.

## 5. Kết luận
Kiến trúc bạn đề xuất là hoàn toàn hợp lý và khả thi. Với bài toán này, **Raspberry Pi 5 + Hailo-8L** là sự lựa chọn tối ưu về hiệu năng/giá thành. RL Agent quá nhẹ nên không cần sức mạnh GPU của Orin Nano, trong khi NPU Hailo đã giải quyết bài toán nặng nhất là Vision.
