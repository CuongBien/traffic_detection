from ultralytics import YOLO
import supervision as sv
import cv2
import os

VIDEO_PATH = r"2026-03-08 15-57-00.mp4"
WEIGHTS_PATH = r"models\YoloModel.pt"
OUT_PATH = r"runs\predict_video.mp4"

CONF = 0.25
IOU = 0.7

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

model = YOLO(WEIGHTS_PATH)
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError(f"Không mở được video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS) or 30
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUT_PATH, fourcc, fps, (w, h))
if not writer.isOpened():
    raise RuntimeError(f"Không tạo được file output: {OUT_PATH}")

frame_idx = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break

    result = model.predict(frame, conf=CONF, iou=IOU, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(result)

    labels = [
        f"{model.names[int(class_id)]} {confidence:.2f}"
        for class_id, confidence in zip(detections.class_id, detections.confidence)
    ]

    annotated = box_annotator.annotate(scene=frame, detections=detections)
    annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)

    writer.write(annotated)

    frame_idx += 1
    if frame_idx % 100 == 0:
        print(f"Processed {frame_idx} frames...")

cap.release()
writer.release()
print(f"Xong. Video kết quả: {OUT_PATH}")