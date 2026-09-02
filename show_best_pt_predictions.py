from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


IMAGE_SUFFIXES: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def parse_args() -> argparse.Namespace:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Show model predictions on a YOLO split (quick visual test)."
    )
    parser.add_argument("--weights", type=Path, default=Path("models/best (2).pt"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/Work.yolov8"))
    parser.add_argument("--split", type=str, default="valid")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--wait-ms", type=int, default=0, help="0 = wait for key each image")
    return parser.parse_args()


def list_images(images_dir: Path) -> list[Path]:
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing images dir: {images_dir}")
    paths: list[Path] = []
    for p in images_dir.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() in IMAGE_SUFFIXES:
            paths.append(p)
    paths.sort(key=lambda x: x.name.lower())
    return paths


def main() -> None:
    args: argparse.Namespace = parse_args()
    weights_path: Path = args.weights.resolve()
    dataset_dir: Path = args.dataset_dir.resolve()
    images_dir: Path = dataset_dir / args.split / "images"

    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing weights file: {weights_path}")

    images: list[Path] = list_images(images_dir)
    limit: int = max(0, int(args.limit))
    images = images[:limit] if limit > 0 else images

    print(f"[debug] weights={weights_path}")
    print(f"[debug] dataset_dir={dataset_dir}")
    print(f"[debug] split={args.split} images_dir={images_dir}")
    print(f"[debug] limit={len(images)} conf={args.conf} imgsz={args.imgsz} device={args.device}")

    model: YOLO = YOLO(str(weights_path))

    window_name: str = "Predictions"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    for idx, img_path in enumerate(images, start=1):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise RuntimeError(f"cv2.imread failed: {img_path}")

        results = model.predict(
            source=str(img_path),
            conf=float(args.conf),
            imgsz=int(args.imgsz),
            device=args.device,
            verbose=False,
        )
        if not results:
            print(f"[debug] no results for: {img_path}")
            continue

        plotted = results[0].plot()
        title: str = f"{idx}/{len(images)} {img_path.name} conf>={args.conf}"
        cv2.putText(
            plotted,
            title,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow(window_name, plotted)
        key: int = cv2.waitKey(int(args.wait_ms))
        if key == 27 or key == ord("q"):
            print("[debug] stopped by user.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

