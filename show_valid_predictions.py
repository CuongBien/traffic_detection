from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


IMAGE_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def parse_args() -> argparse.Namespace:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Show best.pt predictions on Work.yolov8 valid set."
    )
    parser.add_argument("--weights", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/Work.yolov8"))
    parser.add_argument("--split", type=str, default="valid", choices=["train", "valid", "val", "test"])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--save-dir", type=Path, default=Path("runs_work/valid_pred_debug"))
    return parser.parse_args()


def list_images(images_dir: Path, limit: int) -> list[Path]:
    imgs: list[Path] = []
    for p in images_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            imgs.append(p)
    imgs.sort(key=lambda x: x.name.lower())
    if limit > 0:
        imgs = imgs[:limit]
    return imgs


def main() -> None:
    args: argparse.Namespace = parse_args()
    weights_path: Path = args.weights.resolve()
    dataset_dir: Path = args.dataset_dir.resolve()
    images_dir: Path = dataset_dir / args.split / "images"
    save_dir: Path = args.save_dir.resolve()

    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing weights: {weights_path}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing images dir: {images_dir}")

    image_paths: list[Path] = list_images(images_dir, int(args.limit))
    if len(image_paths) == 0:
        raise FileNotFoundError(f"No images found in: {images_dir}")

    print(f"[debug] weights={weights_path}")
    print(f"[debug] dataset_dir={dataset_dir}")
    print(f"[debug] split={args.split} images={len(image_paths)}")
    print(f"[debug] conf={args.conf} imgsz={args.imgsz} device={args.device}")
    print(f"[debug] save_dir={save_dir}")

    save_dir.mkdir(parents=True, exist_ok=True)
    model: YOLO = YOLO(str(weights_path))

    window_name: str = "Valid Predictions (n/Right=next, p/Left=prev, q=quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 800)

    idx: int = 0
    while 0 <= idx < len(image_paths):
        img_path: Path = image_paths[idx]
        print(f"[debug] predicting {idx + 1}/{len(image_paths)}: {img_path.name}")

        results = model.predict(
            source=str(img_path),
            conf=float(args.conf),
            imgsz=int(args.imgsz),
            device=args.device,
            verbose=False,
        )
        if not results:
            raise RuntimeError(f"No prediction result for image: {img_path}")

        plotted = results[0].plot()
        title = f"{idx + 1}/{len(image_paths)} | {img_path.name} | conf>={args.conf}"
        cv2.putText(plotted, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

        out_path: Path = save_dir / img_path.name
        ok: bool = cv2.imwrite(str(out_path), plotted)
        if not ok:
            raise RuntimeError(f"Failed to save rendered image: {out_path}")

        cv2.imshow(window_name, plotted)
        key: int = int(cv2.waitKey(0))
        ch: int = key & 0xFF

        if ch == ord("q") or key == 27:
            print("[debug] stopped by user")
            break
        if ch == ord("p") or key in (2424832, 65361):
            idx = max(0, idx - 1)
            continue

        idx += 1

    cv2.destroyAllWindows()
    print(f"[info] done. rendered images saved to: {save_dir}")


if __name__ == "__main__":
    main()

