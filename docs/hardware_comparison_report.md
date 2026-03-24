# Computer Vision tại Edge: Raspberry Pi 5 vs Jetson Nano vs Jetson Orin Nano

Báo cáo này so sánh khả năng triển khai mô hình YOLOv8 trên Raspberry Pi 5 (8GB), NVIDIA Jetson Nano Developer Kit cũ, và dòng **Jetson Orin Nano** mới hơn.

## 1. Hiệu suất Inference (FPS)

Cuộc đua về hiệu năng AI đã thay đổi hoàn toàn với sự xuất hiện của dòng Orin và các NPU rời cho Pi.

| Thiết bị | Bộ xử lý / Accelerator | Framework | FPS YOLOv8n (640x640) |
| :--- | :--- | :--- | :--- |
| **Jetson Nano (Cũ)** | GPU Maxwell 128-core | TensorRT (FP16) | **~15 - 25 FPS** |
| **Raspberry Pi 5** | CPU Quad-core Cortex-A76 | OpenVINO / ONNX | **~12 - 18 FPS** |
| **Raspberry Pi 5 + AI Kit** | NPU Hailo-8L (13 TOPS) | Hailo RT | **~60 - 70 FPS** |
| **Jetson Orin Nano (8GB)** | **GPU Ampere 1024-core (40 TOPS)** | **TensorRT (FP16/INT8)** | **~90 - 100+ FPS** |

**Phân tích:**
- **NVIDIA Jetson Orin Nano:** Là "vua" về hiệu năng trong phân khúc này. Với kiến trúc Ampere và 40 TOPS, nó xử lý YOLOv8 mượt mà ở tốc độ khung hình cực cao, phù hợp cho các ứng dụng thời gian thực phức tạp (tracking nhiều vật thể cùng lúc).
- **Raspberry Pi 5 + AI Kit:** Đứng thứ hai nhưng rất ấn tượng. Nó đánh bại Jetson Nano cũ và cung cấp hiệu năng đủ tốt cho hầu hết các ứng dụng camera giám sát thông minh với mức giá rẻ hơn nhiều so với Orin.

## 2. Hỗ trợ Thư viện & Hệ sinh thái

| Tính năng | Jetson Nano (Cũ) | Raspberry Pi 5 | Jetson Orin Nano |
| :--- | :--- | :--- | :--- |
| **Hệ điều hành** | Ubuntu 18.04 (Cũ) | Debian Bookworm (Mới nhất) | Ubuntu 22.04 (Mới nhất - JetPack 6) |
| **Framework** | TensorRT cũ, CUDA 10 | OpenVINO, TFLite, Hailo RT | **TensorRT mới nhất**, CUDA 12, Pytorch Native |
| **Sự tiện lợi** | Khó cài đặt phần mềm mới. | Rất dễ, cộng đồng lớn. | Chuyên nghiệp. Hỗ trợ Docker container tuyệt vời của NVIDIA. |

**Điểm chính:**
- **Orin Nano** khắc phục điểm yếu lớn nhất của bản Nano cũ là hệ điều hành. JetPack 6 mang lại Ubuntu 22.04 và khả năng chạy các mô hình Transformer/LLM hiện đại mà Pi 5 + Hailo có thể gặp khó khăn để tối ưu.

## 3. Tiêu thụ Năng lượng & Giá thành (Ước tính)

| Thiết bị | Giá tham khảo (Board + Nguồn) | Tiêu thụ (Tải AI) | Tản nhiệt |
| :--- | :--- | :--- | :--- |
| **Jetson Nano** | Ngưng SX (Mua cũ ~$100) | 5W - 10W | Thụ động (Nóng) |
| **Raspberry Pi 5 + AI Kit** | ~$150 - $170 | 8W - 13W | Chủ động (Cần quạt) |
| **Jetson Orin Nano** | ~$450 - $500 | **7W - 15W** | Chủ động (Bắt buộc quạt lớn) |

**Lưu ý:** Jetson Orin Nano mạnh mẽ nhất nhưng cũng đắt nhất (gấp 3 lần bộ Combo Pi 5). Về hiệu suất năng lượng (FPS/Watt), Orin Nano và Pi 5 + AI Kit khá cạnh tranh nhau, nhưng Orin tiêu thụ tổng thể nhiều điện hơn.

## 4. Kết luận & Đề xuất mua hàng

Tùy thuộc vào ngân sách và mục tiêu dự án của bạn:

1.  **Chọn Raspberry Pi 5 + AI Kit (Hailo-8L) khi:**
    *   Ngân sách hạn chế (< $200).
    *   Ứng dụng chỉ tập trung vào Computer Vision (Object Detection, Pose Estimation).
    *   Yêu cầu hệ sinh thái Raspberry Pi quen thuộc.

2.  **Chọn Jetson Orin Nano khi:**
    *   Cần hiệu suất tối đa (làm Robotics phức tạp, xử lý nhiều stream video 4K).
    *   Bắt buộc dùng **CUDA** (ví dụ: huấn luyện model trực tiếp trên thiết bị, chạy LLM, hay các thuật toán chưa hỗ trợ NPU của Hailo).
    *   Ngân sách không thành vấn đề.

3.  **Không nên mua Jetson Nano cũ:** Trừ khi bạn tìm được giá cực rẻ hoặc để học tập cơ bản, vì phần mềm đã quá lỗi thời.
