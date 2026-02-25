"""Generate Ultralytics dataset YAML for PartA/PartB combinations."""

import argparse
from pathlib import Path
from typing import Dict, List

import yaml

from src.utils.logging import setup_logging
from src.utils.paths import CONFIGS_DIR, DATA_ROOT


LOGGER = setup_logging()
SPLITS = {"train": "train/images", "val": "valid/images", "test": "test/images"}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset YAML generation.

    Why:
    Allowing `--part` control enables quick experiments on only PartA, only
    PartB, or the full combined dataset using one script.
    """
    parser = argparse.ArgumentParser(description="Create Ultralytics dataset.yaml.")
    parser.add_argument(
        "--part",
        type=str,
        default="all",
        choices=["all", "PartA", "PartB"],
        help="Dataset subset to include in the generated YAML.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATA_ROOT,
        help="Root path that contains PartA and PartB folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=CONFIGS_DIR / "dataset.yaml",
        help="Output YAML file path.",
    )
    return parser.parse_args()


def selected_parts(part_arg: str) -> List[str]:
    """Return selected part folder names based on CLI input.

    Why:
    This keeps part-selection behavior explicit and shared across generators.
    """
    if part_arg == "all":
        return ["PartA", "PartB"]
    return [part_arg]


def build_dataset_dict(data_root: Path, parts: List[str]) -> Dict[str, object]:
    """Create dataset.yaml content for Ultralytics.

    Why:
    Ultralytics accepts list paths for train/val/test, which is the cleanest
    way to combine multiple dataset parts without copying files.
    """
    train_paths = []
    val_paths = []
    test_paths = []

    for part in parts:
        part_root = (data_root / part).resolve()
        train_paths.append((part_root / SPLITS["train"]).as_posix())
        val_paths.append((part_root / SPLITS["val"]).as_posix())
        test_paths.append((part_root / SPLITS["test"]).as_posix())

    return {
        "path": "",
        "train": train_paths,
        "val": val_paths,
        "test": test_paths,
        "names": {0: "person"},
        "nc": 1,
    }


def write_yaml(data: Dict[str, object], output_path: Path) -> None:
    """Write YAML content to disk.

    Why:
    Isolating file writing simplifies testing and keeps main flow readable.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False)


def main() -> None:
    """CLI entrypoint for generating `configs/dataset.yaml`."""
    args = parse_args()
    parts = selected_parts(args.part)
    dataset_config = build_dataset_dict(args.data_root, parts)
    write_yaml(dataset_config, args.output)
    LOGGER.info("Generated dataset YAML at: %s", args.output)
    LOGGER.info("Included parts: %s", ", ".join(parts))


if __name__ == "__main__":
    main()

