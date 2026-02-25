"""Run people detection on image folders and save visualized outputs."""

import argparse
from pathlib import Path
from typing import List

import cv2
from ultralytics import YOLO

from src.utils.logging import setup_logging
from src.utils.paths import MODELS_DIR, OUTPUTS_DIR


LOGGER = setup_logging()
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    """Parse CLI options for folder inference.

    Why:
    Folder inference is used for quick debugging of model quality without
    setting up an RTSP stream.
    """
    parser = argparse.ArgumentParser(description="People counter on image folder.")
    parser.add_argument("--input", type=Path, required=True, help="Input image directory.")
    parser.add_argument("--output", type=Path, default=OUTPUTS_DIR, help="Directory to save visualized images.")
    parser.add_argument("--model", type=str, default=str(MODELS_DIR / "yolov8n.pt"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def resolve_model_path(model_arg: str) -> str:
    """Resolve model path or fallback to downloadable model name.

    Why:
    This keeps first-run experience simple when local weights are not present.
    """
    path = Path(model_arg)
    if path.exists():
        return str(path)
    if path.name.lower() == "yolov8n.pt":
        return "yolov8n.pt"
    return model_arg


def collect_images(input_dir: Path) -> List[Path]:
    """Return sorted image files from a directory.

    Why:
    Deterministic ordering helps compare outputs across repeated runs.
    """
    if not input_dir.exists():
        raise FileNotFoundError(f"Input folder not found: {input_dir}")

    return sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    )


def annotate_frame(frame, boxes, count: int):
    """Draw person boxes and total count on a frame.

    Why:
    Saved overlays are useful for visual QA and sharing model behavior.
    """
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0].item())
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            frame,
            f"person {conf:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 220, 0),
            2,
        )

    cv2.putText(frame, f"Count: {count}", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    return frame


def main() -> None:
    """CLI entrypoint for image folder inference."""
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    model = YOLO(resolve_model_path(args.model))
    images = collect_images(args.input)
    if not images:
        LOGGER.warning("No images found in %s", args.input)
        return

    for image_path in images:
        frame = cv2.imread(str(image_path))
        if frame is None:
            LOGGER.warning("Skipping unreadable image: %s", image_path)
            continue

        results = model.predict(
            source=frame,
            conf=args.conf,
            imgsz=args.imgsz,
            classes=[0],
            device=args.device,
            verbose=False,
        )

        boxes = results[0].boxes if results and results[0].boxes is not None else []
        annotated = annotate_frame(frame, boxes, len(boxes))
        out_path = args.output / image_path.name
        cv2.imwrite(str(out_path), annotated)
        LOGGER.info("Saved: %s", out_path)


if __name__ == "__main__":
    main()

