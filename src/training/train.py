"""Train a YOLOv8 model on the prepared dataset."""

import argparse
from pathlib import Path

from ultralytics import YOLO

from src.dataset.make_dataset_yaml import selected_parts
from src.utils.logging import setup_logging
from src.utils.paths import CONFIGS_DIR, MODELS_DIR, RUNS_DIR


LOGGER = setup_logging()


def parse_args() -> argparse.Namespace:
    """Parse CLI options for training.

    Why:
    Defaults are tuned for CPU-only laptops, but exposing overrides keeps the
    script usable on stronger hardware without code edits.
    """
    parser = argparse.ArgumentParser(description="Train YOLOv8 on people dataset.")
    parser.add_argument("--part", type=str, default="all", choices=["all", "PartA", "PartB"])
    parser.add_argument("--dataset-yaml", type=Path, default=CONFIGS_DIR / "dataset.yaml")
    parser.add_argument("--model", type=str, default=str(MODELS_DIR / "yolov8n.pt"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--workers", type=int, default=2)
    return parser.parse_args()


def ensure_dataset_yaml(dataset_yaml: Path, part: str) -> Path:
    """Generate `dataset.yaml` when missing or when part-specific training is requested.

    Why:
    This avoids stale configs and makes `train.py` reliable as a single command.
    """
    from src.dataset.make_dataset_yaml import build_dataset_dict, write_yaml
    from src.utils.paths import DATA_ROOT

    if part == "all" and dataset_yaml.exists():
        return dataset_yaml

    parts = selected_parts(part)
    dataset_yaml.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(build_dataset_dict(DATA_ROOT, parts), dataset_yaml)
    LOGGER.info("Prepared dataset YAML for parts: %s", ", ".join(parts))
    return dataset_yaml


def resolve_model_path(model_arg: str) -> str:
    """Return model path/name to pass into Ultralytics.

    Why:
    If local `models/yolov8n.pt` is absent, returning `yolov8n.pt` lets
    Ultralytics auto-download weights on first run.
    """
    path = Path(model_arg)
    if path.exists():
        return str(path)
    if path.name.lower() == "yolov8n.pt":
        return "yolov8n.pt"
    return model_arg


def main() -> None:
    """CLI entrypoint for model training."""
    args = parse_args()
    dataset_yaml = ensure_dataset_yaml(args.dataset_yaml, args.part)
    model_ref = resolve_model_path(args.model)

    LOGGER.info("Starting training with dataset: %s", dataset_yaml)
    LOGGER.info("Model source: %s", model_ref)

    model = YOLO(model_ref)
    results = model.train(
        data=str(dataset_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(RUNS_DIR),
        name="detect",
        exist_ok=True,
    )

    metrics = getattr(results, "results_dict", {})
    if metrics:
        LOGGER.info("Training metrics snapshot:")
        for key, value in metrics.items():
            LOGGER.info("- %s: %s", key, value)


if __name__ == "__main__":
    main()

