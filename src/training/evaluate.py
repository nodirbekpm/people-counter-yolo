"""Evaluate a trained YOLO model on the test split."""

import argparse
from pathlib import Path

from ultralytics import YOLO

from src.dataset.make_dataset_yaml import selected_parts
from src.utils.logging import setup_logging
from src.utils.paths import CONFIGS_DIR, DATA_ROOT, RUNS_DIR


LOGGER = setup_logging()


def parse_args() -> argparse.Namespace:
    """Parse CLI options for evaluation.

    Why:
    Evaluation should be executable independently from training so users can
    compare checkpoints or run quality checks in repeatable steps.
    """
    parser = argparse.ArgumentParser(description="Evaluate YOLO model on test split.")
    parser.add_argument("--part", type=str, default="all", choices=["all", "PartA", "PartB"])
    parser.add_argument("--dataset-yaml", type=Path, default=CONFIGS_DIR / "dataset.yaml")
    parser.add_argument(
        "--weights",
        type=Path,
        default=RUNS_DIR / "detect" / "weights" / "best.pt",
        help="Path to trained model checkpoint.",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def ensure_dataset_yaml(dataset_yaml: Path, part: str) -> Path:
    """Regenerate dataset.yaml when evaluating part-specific subsets.

    Why:
    Reusing stale YAML can silently evaluate the wrong data, so this function
    enforces explicit consistency with the `--part` argument.
    """
    from src.dataset.make_dataset_yaml import build_dataset_dict, write_yaml

    if part == "all" and dataset_yaml.exists():
        return dataset_yaml

    parts = selected_parts(part)
    write_yaml(build_dataset_dict(DATA_ROOT, parts), dataset_yaml)
    LOGGER.info("Prepared dataset YAML for parts: %s", ", ".join(parts))
    return dataset_yaml


def main() -> None:
    """CLI entrypoint for test-split evaluation."""
    args = parse_args()
    dataset_yaml = ensure_dataset_yaml(args.dataset_yaml, args.part)

    if not args.weights.exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    model = YOLO(str(args.weights))
    metrics = model.val(
        data=str(dataset_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )

    LOGGER.info("Evaluation complete.")
    LOGGER.info("mAP50: %.4f", float(metrics.box.map50))
    LOGGER.info("mAP50-95: %.4f", float(metrics.box.map))
    if hasattr(metrics, "confusion_matrix") and metrics.confusion_matrix is not None:
        LOGGER.info("Confusion matrix is available in Ultralytics output artifacts.")


if __name__ == "__main__":
    main()

