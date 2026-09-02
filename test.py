from __future__ import annotations

import argparse
import os
from pathlib import Path

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run best.pt on an mp4 video and save output.")
    p.add_argument("--weights", type=Path, default=Path("models/best (4).pt"))
    p.add_argument("--video", type=Path, default=Path("VID_20260404_174602.mp4"))
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", type=str, default="0")  # "0" GPU, "cpu" CPU
    p.add_argument("--project", type=str, default="runs_video")
    p.add_argument("--name", type=str, default="best_on_video")
    p.add_argument("--max-seconds", type=float, default=60.0, help="Maximum processed video duration in seconds.")
    p.add_argument("--tracker", type=str, default="bytetrack.yaml", help="Ultralytics tracker config.")
    p.add_argument(
        "--show",
        action="store_true",
        help="Display live prediction window (stream frame-by-frame).",
    )
    p.add_argument(
        "--save-stream",
        action="store_true",
        help="Save annotated video while streaming (instead of Ultralytics save=True).",
    )
    return p.parse_args()


def main() -> None:
    # Windows/OpenMP workaround (safe on other OS too)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    # Avoid OpenCV selecting GStreamer backend on Windows if required plugins are missing.
    os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_GSTREAMER", "0")

    import cv2
    import torch
    from ultralytics import YOLO

    args = parse_args()
    weights = args.weights.resolve()
    video = args.video.resolve()

    if not weights.is_file():
        raise FileNotFoundError(f"Missing weights: {weights}")
    if not video.is_file():
        raise FileNotFoundError(f"Missing video: {video}")

    device_run: str = str(args.device)
    if device_run != "cpu" and not torch.cuda.is_available():
        print(
            f"[debug] torch.cuda.is_available()=False; ignoring device={device_run}, using cpu "
            "(install CUDA build of torch from pytorch.org to use GPU)."
        )
        device_run = "cpu"

    print(f"[debug] weights={weights}")
    print(f"[debug] video={video}")
    print(f"[debug] conf={args.conf} imgsz={args.imgsz} device={device_run}")
    print(f"[debug] project={args.project} name={args.name}")
    print(f"[debug] max_seconds={args.max_seconds}")
    print(f"[debug] tracker={args.tracker}")
    print(f"[debug] show={args.show} save_stream={args.save_stream}")

    model = YOLO(str(weights))

    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap = cv2.VideoCapture(str(video), cv2.CAP_ANY)
    fps = float(cap.get(cv2.CAP_PROP_FPS)) if cap.isOpened() else 0.0
    if fps <= 0:
        fps = 25.0

    out_dir = Path(args.project)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video_path: Path = out_dir / f"{args.name}.mp4"

    writer = None
    window_name: str = "YOLO Stream"

    if args.show:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    if args.save_stream:
        # Init writer after first frame so we know output size
        writer = None
        print(f"[debug] saving streamed output to: {out_video_path}")

    frame_idx: int = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        resized_frame = cv2.resize(frame, (int(args.imgsz), int(args.imgsz)))
        result = model.track(
            source=resized_frame,
            conf=float(args.conf),
            imgsz=int(args.imgsz),
            device=device_run,
            tracker=str(args.tracker),
            persist=True,
            verbose=False,
        )[0]
        plotted = result.plot(labels=False, conf=False)  # annotated BGR image (boxes only, no labels/conf)
        if frame_idx == 1:
            print("[debug] stream started (first frame received).")
        if frame_idx % 30 == 0:
            print(f"[debug] processed_frames={frame_idx}")
        elapsed_seconds: float = frame_idx / fps
        if elapsed_seconds >= float(args.max_seconds):
            print(f"[debug] reached max_seconds={args.max_seconds}, stopping stream at frame={frame_idx}.")
            break

        if writer is None and args.save_stream:
            h, w = plotted.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (w, h))

        if writer is not None:
            writer.write(plotted)

        if args.show:
            cv2.imshow(window_name, plotted)
            key: int = int(cv2.waitKey(1))
            if key == 27 or key == ord("q"):
                print("[debug] user stopped stream.")
                break

    cap.release()
    if frame_idx == 0:
        raise RuntimeError("No frames were decoded from video stream. Check codec/video file.")
    if writer is not None:
        writer.release()
        print(f"[info] Saved: {out_video_path}")

    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()