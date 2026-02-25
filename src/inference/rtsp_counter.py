"""Run YOLO people counting on an RTSP stream with reconnect support."""

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import yaml
from ultralytics import YOLO

from src.utils.logging import setup_logging
from src.utils.paths import CONFIGS_DIR, MODELS_DIR
from src.utils.throttle import TimeThrottle


LOGGER = setup_logging()


def parse_args() -> argparse.Namespace:
    """Parse CLI options for RTSP inference.

    Why:
    Runtime overrides are useful when switching cameras or tuning thresholds
    without editing YAML files.
    """
    parser = argparse.ArgumentParser(description="RTSP people counter with YOLOv8.")
    parser.add_argument("--camera", type=str, required=True, help="Camera key in cameras.yaml (e.g. cam1).")
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "cameras.yaml")
    parser.add_argument("--model", type=str, default=str(MODELS_DIR / "yolov8n.pt"))
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def load_camera_config(config_path: Path, camera_key: str) -> Dict[str, Any]:
    """Load one camera profile from YAML config.

    Why:
    Keeping camera-specific parameters in YAML lets you manage multiple streams
    without duplicating command scripts.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Camera config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    cameras = config.get("cameras", {})
    if camera_key not in cameras:
        raise KeyError(f"Camera '{camera_key}' not found in {config_path}")
    return cameras[camera_key]


def resolve_model_path(model_arg: str) -> str:
    """Resolve local model file or fallback to Ultralytics auto-download name.

    Why:
    Users can run inference immediately even when `models/yolov8n.pt` is not
    pre-downloaded in the repository.
    """
    path = Path(model_arg)
    if path.exists():
        return str(path)
    if path.name.lower() == "yolov8n.pt":
        return "yolov8n.pt"
    return model_arg


def open_rtsp_capture(rtsp_url: str) -> cv2.VideoCapture:
    """Open RTSP stream using FFmpeg backend.

    Why:
    Explicit FFmpeg backend is more reliable for RTSP than default backend in
    many Windows OpenCV installs.
    """
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    return cap


def run_detection(
    model: YOLO,
    frame,
    conf_threshold: float,
    iou_threshold: float,
    imgsz: int,
    device: str,
    use_tracking: bool,
    tracker_cfg: str,
) -> Tuple[int, List[Tuple[int, int, int, int, float]]]:
    """Run person-only detection and return count plus drawable boxes.

    Why:
    Separating inference from rendering keeps logic testable and allows future
    extensions (e.g., tracking) without touching stream control.
    """
    if use_tracking:
        # Tracking reduces duplicate boxes across frames and stabilizes person count.
        results = model.track(
            source=frame,
            conf=conf_threshold,
            iou=iou_threshold,
            imgsz=imgsz,
            classes=[0],
            device=device,
            tracker=tracker_cfg,
            persist=True,
            verbose=False,
        )
    else:
        results = model.predict(
            source=frame,
            conf=conf_threshold,
            iou=iou_threshold,
            imgsz=imgsz,
            classes=[0],
            device=device,
            verbose=False,
        )
    boxes_out: List[Tuple[int, int, int, int, float]] = []
    track_ids: List[int] = []

    if not results:
        return 0, boxes_out

    result = results[0]
    if result.boxes is None:
        return 0, boxes_out

    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0].item())
        boxes_out.append((x1, y1, x2, y2, conf))
        if use_tracking and box.id is not None:
            track_ids.append(int(box.id[0].item()))

    if use_tracking and track_ids:
        # Counting unique track IDs in a frame lowers duplicate-person inflation.
        return len(set(track_ids)), boxes_out
    return len(boxes_out), boxes_out


def draw_overlay(
    frame,
    boxes: List[Tuple[int, int, int, int, float]],
    count: int,
    camera_name: str,
) -> None:
    """Draw detection boxes and count overlay on frame in-place.

    Why:
    Visual overlays provide immediate confidence that counting logic matches
    real detections, which is critical during camera setup.
    """
    for x1, y1, x2, y2, conf in boxes:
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

    cv2.putText(
        frame,
        f"{camera_name} | Count: {count}",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 255),
        2,
    )


def main() -> None:
    """CLI entrypoint for real-time RTSP people counting."""
    args = parse_args()
    camera_cfg = load_camera_config(args.config, args.camera)
    model_ref = resolve_model_path(args.model)

    rtsp_url = str(camera_cfg.get("rtsp_url", "")).strip()
    if not rtsp_url:
        raise ValueError(f"Camera '{args.camera}' has empty rtsp_url.")

    conf = float(camera_cfg.get("conf", 0.25))
    iou = float(camera_cfg.get("iou", 0.50))
    imgsz = int(camera_cfg.get("imgsz", 640))
    infer_every_sec = float(camera_cfg.get("infer_every_sec", 0.5))
    show_window = bool(camera_cfg.get("show_window", True))
    reconnect_delay_sec = float(camera_cfg.get("reconnect_delay_sec", 3.0))
    use_tracking = bool(camera_cfg.get("use_tracking", True))
    tracker = str(camera_cfg.get("tracker", "bytetrack.yaml"))

    LOGGER.info(
        "Inference config | conf=%.2f iou=%.2f tracking=%s tracker=%s imgsz=%s",
        conf,
        iou,
        use_tracking,
        tracker,
        imgsz,
    )

    model = YOLO(model_ref)
    throttle = TimeThrottle(infer_every_sec)

    last_count = 0
    last_boxes: List[Tuple[int, int, int, int, float]] = []
    window_name = f"RTSP Counter - {args.camera}"

    while True:
        cap = open_rtsp_capture(rtsp_url)
        if not cap.isOpened():
            LOGGER.warning("Failed to open RTSP stream. Retrying in %.1fs...", reconnect_delay_sec)
            time.sleep(reconnect_delay_sec)
            continue

        LOGGER.info("RTSP connected: %s", args.camera)
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                LOGGER.warning("RTSP frame read failed; reconnecting...")
                break

            if throttle.ready():
                last_count, last_boxes = run_detection(
                    model=model,
                    frame=frame,
                    conf_threshold=conf,
                    iou_threshold=iou,
                    imgsz=imgsz,
                    device=args.device,
                    use_tracking=use_tracking,
                    tracker_cfg=tracker,
                )

            draw_overlay(frame, last_boxes, last_count, args.camera)

            if show_window:
                cv2.imshow(window_name, frame)
                # ESC exits cleanly; any other key continues.
                if (cv2.waitKey(1) & 0xFF) == 27:
                    cap.release()
                    cv2.destroyAllWindows()
                    return

        cap.release()
        time.sleep(reconnect_delay_sec)


if __name__ == "__main__":
    main()
