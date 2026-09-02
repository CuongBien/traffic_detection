import glob
import os
import shutil
import argparse
import ast
from pathlib import Path
from typing import Any, Optional, TypedDict

import cv2

# Project root = folder containing this script (works on Linux and Windows)
_PROJECT_ROOT: Path = Path(__file__).resolve().parent
# Same dataset root as filter_remap_labels.py default: --base datasets/VisDrone_/labels
_DATASET_ROOT: Path = _PROJECT_ROOT / "datasets" / "Work3.yolov8"
_SPLIT: str = "train"
IMAGE_DIR: str = ""
LABEL_DIR: str = ""
DELETED_IMAGE_DIR: str = ""
DELETED_LABEL_DIR: str = ""
CLASSES: dict[int, str] = {}
NUM_CLASSES: int = 0

COLORS = [
    (255, 128, 0),
    (0, 255, 255),
    (0, 165, 255),
    (128, 128, 128),
    (255, 255, 0),
    (255, 0, 255),
]

WINDOW_NAME: str = "VisDrone Viewer"


class BBoxDict(TypedDict):
    cls: int
    x1: int
    y1: int
    x2: int
    y2: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generic YOLO label viewer/editor.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=_DATASET_ROOT,
        help="Dataset folder containing split/images, split/labels, and optional data.yaml.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "valid", "val", "test"],
        help="Dataset split to open.",
    )
    return parser.parse_args()


def _load_classes_from_yaml(dataset_dir: Path) -> dict[int, str]:
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Missing data.yaml in dataset: {yaml_path}")
    lines = yaml_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    names_line = ""
    for line in lines:
        if line.strip().startswith("names:"):
            names_line = line
            break
    if names_line == "":
        raise ValueError(f"'names:' not found in data.yaml: {yaml_path}")
    names_text = names_line.split(":", maxsplit=1)[1].strip()
    names_list = ast.literal_eval(names_text)
    if not isinstance(names_list, list) or len(names_list) == 0:
        raise ValueError(f"Invalid names list in data.yaml: {yaml_path}")
    classes = {idx: str(name) for idx, name in enumerate(names_list)}
    print(f"[debug] loaded classes from yaml: {classes}")
    return classes


def configure_runtime(dataset_dir: Path, split: str) -> None:
    global IMAGE_DIR, LABEL_DIR, DELETED_IMAGE_DIR, DELETED_LABEL_DIR, CLASSES, NUM_CLASSES
    IMAGE_DIR = str(dataset_dir / split / "images")
    LABEL_DIR = str(dataset_dir / split / "labels")
    DELETED_IMAGE_DIR = str(dataset_dir / "deleted" / split / "images")
    DELETED_LABEL_DIR = str(dataset_dir / "deleted" / split / "labels")
    CLASSES = _load_classes_from_yaml(dataset_dir)
    NUM_CLASSES = len(CLASSES)
    print(f"[debug] configured runtime for split={split}, num_classes={NUM_CLASSES}")


def _ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def _normalize_rect(x1: int, y1: int, x2: int, y2: int) -> tuple[int, int, int, int]:
    ax1 = min(x1, x2)
    ax2 = max(x1, x2)
    ay1 = min(y1, y2)
    ay2 = max(y1, y2)
    return ax1, ay1, ax2, ay2


def load_labels(label_path: str, img_width: int, img_height: int) -> list[BBoxDict]:
    out: list[BBoxDict] = []
    if not os.path.exists(label_path):
        return out
    with open(label_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            class_id = int(float(parts[0]))
            x_center = float(parts[1]) * img_width
            y_center = float(parts[2]) * img_height
            width = float(parts[3]) * img_width
            height = float(parts[4]) * img_height
            x1 = int(x_center - width / 2)
            y1 = int(y_center - height / 2)
            x2 = int(x_center + width / 2)
            y2 = int(y_center + height / 2)
            out.append({"cls": class_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return out


def bbox_to_yolo_line(b: BBoxDict, iw: int, ih: int) -> str:
    x1, y1, x2, y2 = _normalize_rect(b["x1"], b["y1"], b["x2"], b["y2"])
    x1 = _clamp(x1, 0, iw - 1)
    x2 = _clamp(x2, 0, iw - 1)
    y1 = _clamp(y1, 0, ih - 1)
    y2 = _clamp(y2, 0, ih - 1)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Degenerate box for YOLO export")
    cx = (x1 + x2) / 2.0 / iw
    cy = (y1 + y2) / 2.0 / ih
    bw = (x2 - x1) / iw
    bh = (y2 - y1) / ih
    cls = b["cls"]
    return f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def save_labels(label_path: str, boxes: list[BBoxDict], iw: int, ih: int) -> None:
    lines: list[str] = []
    for b in boxes:
        try:
            lines.append(bbox_to_yolo_line(b, iw, ih))
        except ValueError as e:
            print(f"[debug] skip invalid box on save: {e}")
    text = "\n".join(lines)
    if text:
        text += "\n"
    Path(label_path).parent.mkdir(parents=True, exist_ok=True)
    Path(label_path).write_text(text, encoding="utf-8")
    print(f"[debug] saved labels: {label_path} ({len(lines)} lines)")


def display_to_image(
    mx: int,
    my: int,
    iw: int,
    ih: int,
    disp_w: int,
    disp_h: int,
) -> tuple[int, int]:
    ix = int(mx * iw / max(disp_w, 1))
    iy = int(my * ih / max(disp_h, 1))
    return _clamp(ix, 0, iw - 1), _clamp(iy, 0, ih - 1)


def hit_test(ix: int, iy: int, boxes: list[BBoxDict]) -> Optional[int]:
    for i in range(len(boxes) - 1, -1, -1):
        b = boxes[i]
        x1, y1, x2, y2 = _normalize_rect(b["x1"], b["y1"], b["x2"], b["y2"])
        if x1 <= ix <= x2 and y1 <= iy <= y2:
            return i
    return None


def wait_key_ex(delay_ms: int) -> int:
    if hasattr(cv2, "waitKeyEx"):
        return int(cv2.waitKeyEx(delay_ms))
    return int(cv2.waitKey(delay_ms))


def fit_image_to_window(img: Any, max_w: int, max_h: int) -> tuple[Any, int, int]:
    h, w = img.shape[:2]
    scale_w = max_w / max(w, 1)
    scale_h = max_h / max(h, 1)
    scale = min(scale_w, scale_h)
    # Prevent creating a zero-size frame.
    if scale <= 0:
        return img, w, h

    disp_w = max(1, int(w * scale))
    disp_h = max(1, int(h * scale))
    if disp_w == w and disp_h == h:
        return img, w, h

    interp = cv2.INTER_LINEAR if scale >= 1.0 else cv2.INTER_AREA
    return cv2.resize(img, (disp_w, disp_h), interpolation=interp), disp_w, disp_h


def is_key_down_arrow(key: int) -> bool:
    # Linux GTK (waitKeyEx); add other backends if needed
    return key in (65364, 2621440 + 84)


def move_to_deleted(img_path: str, label_path: str) -> None:
    _ensure_dir(DELETED_IMAGE_DIR)
    _ensure_dir(DELETED_LABEL_DIR)
    base_img = os.path.basename(img_path)
    base_lbl = os.path.splitext(base_img)[0] + ".txt"
    dst_img = os.path.join(DELETED_IMAGE_DIR, base_img)
    dst_lbl = os.path.join(DELETED_LABEL_DIR, base_lbl)
    if os.path.isfile(img_path):
        shutil.move(img_path, dst_img)
        print(f"[debug] moved image to deleted: {dst_img}")
    if os.path.isfile(label_path):
        shutil.move(label_path, dst_lbl)
        print(f"[debug] moved label to deleted: {dst_lbl}")


def draw_scene(
    base_img: Any,
    boxes: list[BBoxDict],
    selected: Optional[int],
    show_bboxes: bool,
    preview: Optional[tuple[int, int, int, int]],
    draw_class: int,
) -> Any:
    img = base_img.copy()
    # Use a semi-transparent fill so boxes "pop" without losing image context.
    box_fill_alpha: float = 0.35
    # Draw a compact color legend column (no text on bounding boxes).
    legend_x = 10
    legend_y = 40
    legend_w = 18
    legend_h = 14
    legend_gap = 8
    for cls_id, cls_name in CLASSES.items():
        color = COLORS[cls_id % len(COLORS)]
        y1 = legend_y + cls_id * (legend_h + legend_gap)
        y2 = y1 + legend_h
        cv2.rectangle(img, (legend_x, y1), (legend_x + legend_w, y2), color, -1)
        cv2.rectangle(img, (legend_x, y1), (legend_x + legend_w, y2), (255, 255, 255), 1)
        cv2.putText(
            img,
            cls_name,
            (legend_x + legend_w + 8, y2 - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (230, 230, 230),
            1,
        )

    if show_bboxes:
        overlay = img.copy()
        for i, b in enumerate(boxes):
            cls_id = b["cls"]
            color = COLORS[cls_id % len(COLORS)]
            x1, y1, x2, y2 = _normalize_rect(b["x1"], b["y1"], b["x2"], b["y2"])
            # Fill rectangle on overlay.
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            # Draw a thin border for readability.
            border_th: int = 2 if selected == i else 1
            cv2.rectangle(img, (x1, y1), (x2, y2), color, border_th)
            # For selected box, add an extra white edge.
            if selected == i:
                cv2.rectangle(img, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1), (255, 255, 255), 1)

        # Blend overlay into image once (not per-box).
        img = cv2.addWeighted(overlay, box_fill_alpha, img, 1.0 - box_fill_alpha, 0.0)
    if preview is not None:
        px1, py1, px2, py2 = _normalize_rect(*preview)
        pc = COLORS[draw_class % len(COLORS)]
        cv2.rectangle(img, (px1, py1), (px2, py2), pc, 2)
        cv2.putText(
            img,
            f"new {CLASSES.get(draw_class, str(draw_class))}",
            (px1, max(py1 - 8, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            pc,
            2,
        )
    return img


def make_mouse_callback(state: dict[str, Any]) -> Any:
    def on_mouse(event: int, x: int, y: int, flags: int, _param: Any) -> None:
        iw: int = state["iw"]
        ih: int = state["ih"]
        disp_w: int = state["disp_w"]
        disp_h: int = state["disp_h"]
        boxes: list[BBoxDict] = state["boxes"]
        ix, iy = display_to_image(x, y, iw, ih, disp_w, disp_h)

        if event == cv2.EVENT_LBUTTONDOWN:
            hi = hit_test(ix, iy, boxes)
            if hi is not None:
                state["selected"] = hi
                state["drag_start"] = None
                state["preview"] = None
                state["replace_mode"] = False
                state["replace_idx"] = None
                print(f"[debug] selected box index {hi}")
                return
            state["drag_start"] = (ix, iy)
            state["preview"] = (ix, iy, ix, iy)
            rep = state.get("replace_idx")
            if rep is not None:
                state["replace_mode"] = True
            else:
                state["replace_mode"] = False
            state["selected"] = None

        elif event == cv2.EVENT_MOUSEMOVE and (flags & cv2.EVENT_FLAG_LBUTTON):
            ds = state.get("drag_start")
            if ds is not None:
                state["preview"] = (ds[0], ds[1], ix, iy)

        elif event == cv2.EVENT_LBUTTONUP:
            ds = state.get("drag_start")
            if ds is None:
                return
            ax1, ay1, ax2, ay2 = _normalize_rect(ds[0], ds[1], ix, iy)
            state["drag_start"] = None
            state["preview"] = None
            min_side = 4
            if abs(ax2 - ax1) < min_side or abs(ay2 - ay1) < min_side:
                print("[debug] drag too small, ignored")
                state["replace_idx"] = None
                return
            dc = int(state["draw_class"])
            new_box: BBoxDict = {"cls": dc, "x1": ax1, "y1": ay1, "x2": ax2, "y2": ay2}
            ridx = state.get("replace_idx")
            if ridx is not None and state.get("replace_mode"):
                new_box["cls"] = boxes[ridx]["cls"]
                boxes[ridx] = new_box
                state["selected"] = ridx
                state["dirty"] = True
                print(f"[debug] replaced box index {ridx}")
            else:
                boxes.append(new_box)
                state["selected"] = len(boxes) - 1
                state["dirty"] = True
                print(f"[debug] added box class {dc}")
            state["replace_idx"] = None
            state["replace_mode"] = False

    return on_mouse


def main() -> None:
    args = parse_args()
    configure_runtime(args.dataset_dir, args.split)

    print(f"Reading images from: {IMAGE_DIR}")
    print(f"Labels: {LABEL_DIR}")
    print(f"Deleted trash: images={DELETED_IMAGE_DIR} labels={DELETED_LABEL_DIR}")
    print(f"[debug] dataset dir exists: {os.path.isdir(IMAGE_DIR)}, label dir exists: {os.path.isdir(LABEL_DIR)}")

    image_paths = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpg")))
    if not image_paths:
        print("No images found in the directory!")
        return

    print(f"Found {len(image_paths)} images.")
    print("---")
    print("Nav: . n or > next | , p or < prev")
    print("Down arrow or j: move image+label to datasets/.../deleted/<split>/")
    print("Click box: select | drag on empty: new box (class = draw_class)")
    print(f"Keys 0-{max(NUM_CLASSES - 1, 0)}: set class for NEW boxes; with selection: change that box class")
    print("r: redraw selected box (next drag replaces its geometry, class kept)")
    print("Backspace: delete selected box | s: save label file | h: toggle draw overlay")
    print("q / ESC: quit (saves current file if dirty)")
    print("---")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 860)
    max_display_width = 1280
    max_display_height = 860


    state: dict[str, Any] = {
        "iw": 1,
        "ih": 1,
        "disp_w": 1,
        "disp_h": 1,
        "boxes": [],
        "selected": None,
        "dirty": False,
        "drag_start": None,
        "preview": None,
        "draw_class": 0,
        "replace_idx": None,
        "replace_mode": False,
    }
    cv2.setMouseCallback(WINDOW_NAME, make_mouse_callback(state))

    idx = 0
    show_bboxes = True
    while 0 <= idx < len(image_paths):
        img_path = image_paths[idx]
        img_name = os.path.basename(img_path)
        base_name = os.path.splitext(img_name)[0]
        label_path = os.path.join(LABEL_DIR, f"{base_name}.txt")

        original_img = cv2.imread(img_path)
        if original_img is None:
            print(f"Failed to load image: {img_path}")
            idx += 1
            continue

        h, w = original_img.shape[:2]
        boxes = load_labels(label_path, w, h)
        state["boxes"] = boxes
        state["selected"] = None
        state["dirty"] = False
        state["drag_start"] = None
        state["preview"] = None
        state["replace_idx"] = None
        state["iw"] = w
        state["ih"] = h

        inner_quit = False
        while not inner_quit:
            img = draw_scene(
                original_img,
                state["boxes"],
                state["selected"],
                show_bboxes,
                state["preview"],
                int(state["draw_class"]),
            )
            display_img, disp_w, disp_h = fit_image_to_window(
                img,
                max_display_width,
                max_display_height,
            )
            state["disp_w"] = disp_w
            state["disp_h"] = disp_h

            overlay = (
                f"{idx+1}/{len(image_paths)} {img_name} | class[new]={state['draw_class']} "
                f"{CLASSES.get(int(state['draw_class']), '')} | BBox:{show_bboxes} | dirty:{state['dirty']}"
            )
            cv2.putText(
                display_img,
                overlay,
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )
            help_lines = [
                f"Down/j: trash | 0-{max(NUM_CLASSES - 1, 0)} class | click:select drag:new | r:redraw | BS:del box | s:save",
            ]
            for li, hl in enumerate(help_lines):
                cv2.putText(
                    display_img,
                    hl,
                    (10, disp_h - 12 - li * 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (200, 200, 200),
                    1,
                )

            cv2.imshow(WINDOW_NAME, display_img)

            key = wait_key_ex(50)

            try:
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    inner_quit = True
                    idx = len(image_paths)
                    break
            except Exception:
                inner_quit = True
                idx = len(image_paths)
                break

            if key == -1:
                continue

            if is_key_down_arrow(key) or (key & 0xFF) == ord("j"):
                if state["dirty"]:
                    save_labels(label_path, state["boxes"], w, h)
                move_to_deleted(img_path, label_path)
                image_paths.pop(idx)
                if idx >= len(image_paths):
                    idx = max(0, len(image_paths) - 1)
                inner_quit = True
                print("[debug] moved current pair to deleted, advancing")
                continue

            ch = key & 0xFF

            if ch == ord("h"):
                show_bboxes = not show_bboxes
                continue

            if ch == ord("q") or ch == 27:
                if state["dirty"]:
                    save_labels(label_path, state["boxes"], w, h)
                inner_quit = True
                idx = len(image_paths)
                break

            if ch == ord("s"):
                save_labels(label_path, state["boxes"], w, h)
                state["dirty"] = False
                continue

            if ord("0") <= ch <= ord("9"):
                digit = ch - ord("0")
                if digit >= NUM_CLASSES:
                    continue
                state["draw_class"] = digit
                sel = state["selected"]
                if sel is not None:
                    state["boxes"][sel]["cls"] = digit
                    state["dirty"] = True
                    print(f"[debug] set box {sel} class to {digit} ({CLASSES[digit]})")
                continue

            if ch == ord("r"):
                sel = state["selected"]
                if sel is None:
                    print("[debug] r: select a box first")
                else:
                    state["replace_idx"] = sel
                    print("[debug] r: drag a new rectangle to replace selected box")
                continue

            if ch in (8, 127):
                sel = state["selected"]
                if sel is not None:
                    state["boxes"].pop(sel)
                    state["selected"] = None
                    state["dirty"] = True
                    print("[debug] removed selected box")
                continue

            if ch in [ord(">"), ord("."), ord("n")] or key in (65363, 2228224 + 83):
                if state["dirty"]:
                    save_labels(label_path, state["boxes"], w, h)
                    state["dirty"] = False
                idx += 1
                inner_quit = True
                continue

            if ch in [ord("<"), ord(","), ord("p")] or key in (65361, 2228224 + 81):
                if state["dirty"]:
                    save_labels(label_path, state["boxes"], w, h)
                    state["dirty"] = False
                idx = max(0, idx - 1)
                inner_quit = True
                continue

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
