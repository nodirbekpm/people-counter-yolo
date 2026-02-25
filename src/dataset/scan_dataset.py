"""Dataset scanner and validator for YOLO detection labels."""

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2

from src.utils.logging import setup_logging
from src.utils.paths import DATA_ROOT


LOGGER = setup_logging()
SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VALID_CLASS_IDS = {0}


@dataclass
class SplitStats:
    """Container for metrics and issues found in one dataset split."""

    images: int = 0
    labels: int = 0
    matched_pairs: int = 0
    missing_label_for_image: int = 0
    missing_image_for_label: int = 0
    empty_label_files: int = 0
    corrupted_images: int = 0
    invalid_label_lines: int = 0
    invalid_class_ids: int = 0
    out_of_bounds_values: int = 0
    suspected_duplicate_boxes: int = 0
    warnings: List[str] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset scanning.

    Why:
    Explicit CLI options let you validate only one subset (PartA/PartB) or
    the combined dataset without editing code.
    """
    parser = argparse.ArgumentParser(description="Validate YOLO dataset structure and labels.")
    parser.add_argument(
        "--part",
        type=str,
        default="all",
        choices=["all", "PartA", "PartB"],
        help="Which dataset part to scan.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATA_ROOT,
        help="Path to the root folder containing PartA and PartB.",
    )
    return parser.parse_args()


def list_stems(directory: Path, suffixes: Iterable[str]) -> Dict[str, Path]:
    """Map file stem to path for fast image/label pair matching.

    Why:
    Pair validation is easier and less error-prone when images and labels are
    compared by stem in dictionaries instead of repeated disk scans.
    """
    items: Dict[str, Path] = {}
    if not directory.exists():
        return items

    for file_path in directory.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in suffixes:
            items[file_path.stem] = file_path
    return items


def validate_image(image_path: Path) -> bool:
    """Return True if OpenCV can decode the image.

    Why:
    Corrupted image files cause training crashes later; checking them now
    catches issues before expensive training starts.
    """
    image = cv2.imread(str(image_path))
    return image is not None and image.size > 0


def validate_label_file(label_path: Path, stats: SplitStats) -> None:
    """Validate one YOLO label file and update counters in-place.

    Why:
    Label data quality is the highest risk for failed or unstable training, so
    this function centralizes strict checks and consistent warning messages.
    """
    lines = label_path.read_text(encoding="utf-8").strip().splitlines()

    if len(lines) == 0:
        # Empty files are legal in detection datasets for no-object images.
        stats.empty_label_files += 1
        return

    parsed_boxes: List[Tuple[int, float, float, float, float]] = []

    for line_no, line in enumerate(lines, start=1):
        parts = line.strip().split()
        if len(parts) != 5:
            stats.invalid_label_lines += 1
            stats.warnings.append(f"{label_path}: line {line_no} must have 5 values, got {len(parts)}")
            continue

        try:
            class_id = int(parts[0])
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            stats.invalid_label_lines += 1
            stats.warnings.append(f"{label_path}: line {line_no} contains non-numeric values")
            continue

        if class_id not in VALID_CLASS_IDS:
            stats.invalid_class_ids += 1
            stats.warnings.append(f"{label_path}: line {line_no} has invalid class_id={class_id}")

        if any(value < 0.0 or value > 1.0 for value in coords):
            stats.out_of_bounds_values += 1
            stats.warnings.append(f"{label_path}: line {line_no} has coordinate(s) outside [0,1]")
            continue

        parsed_boxes.append((class_id, coords[0], coords[1], coords[2], coords[3]))

    check_duplicate_boxes(label_path, parsed_boxes, stats)


def yolo_to_xyxy(x_center: float, y_center: float, width: float, height: float) -> Tuple[float, float, float, float]:
    """Convert YOLO normalized xywh into normalized xyxy.

    Why:
    IoU-based duplicate checks are easier and less error-prone in corner format.
    """
    x1 = x_center - width / 2.0
    y1 = y_center - height / 2.0
    x2 = x_center + width / 2.0
    y2 = y_center + height / 2.0
    return x1, y1, x2, y2


def iou_xyxy(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    """Compute IoU between two normalized xyxy boxes.

    Why:
    Very high IoU between same-class boxes in one label file is often duplicate
    annotation noise that can teach the model to emit repeated detections.
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def check_duplicate_boxes(
    label_path: Path,
    boxes: List[Tuple[int, float, float, float, float]],
    stats: SplitStats,
    iou_threshold: float = 0.9,
) -> None:
    """Flag suspicious same-class duplicates inside one label file.

    Why:
    Duplicate annotations for one person can cause repeated predictions during
    inference, so early detection helps improve final counting stability.
    """
    for i in range(len(boxes)):
        class_i, xci, yci, wi, hi = boxes[i]
        box_i = yolo_to_xyxy(xci, yci, wi, hi)
        for j in range(i + 1, len(boxes)):
            class_j, xcj, ycj, wj, hj = boxes[j]
            if class_i != class_j:
                continue
            box_j = yolo_to_xyxy(xcj, ycj, wj, hj)
            overlap = iou_xyxy(box_i, box_j)
            if overlap >= iou_threshold:
                stats.suspected_duplicate_boxes += 1
                stats.warnings.append(
                    f"{label_path}: suspicious duplicate boxes (line-pair approx {i + 1}/{j + 1}) IoU={overlap:.3f}"
                )


def scan_split(split_root: Path) -> SplitStats:
    """Validate one split folder that contains images/ and labels/.

    Why:
    Encapsulating split-level logic keeps summary reporting clean and re-usable
    for PartA, PartB, and combined totals.
    """
    stats = SplitStats()
    images_dir = split_root / "images"
    labels_dir = split_root / "labels"

    images = list_stems(images_dir, IMAGE_EXTENSIONS)
    labels = list_stems(labels_dir, {".txt"})
    stats.images = len(images)
    stats.labels = len(labels)

    for stem, image_path in images.items():
        if stem not in labels:
            stats.missing_label_for_image += 1
            stats.warnings.append(f"Missing label for image: {image_path}")
            continue
        stats.matched_pairs += 1

        if not validate_image(image_path):
            stats.corrupted_images += 1
            stats.warnings.append(f"Corrupted image file: {image_path}")

        validate_label_file(labels[stem], stats)

    for stem, label_path in labels.items():
        if stem not in images:
            stats.missing_image_for_label += 1
            stats.warnings.append(f"Missing image for label: {label_path}")

    return stats


def aggregate_stats(all_stats: Iterable[SplitStats]) -> SplitStats:
    """Combine multiple split stats into one total summary.

    Why:
    A combined view helps determine overall dataset readiness for training.
    """
    combined = SplitStats()
    for stats in all_stats:
        combined.images += stats.images
        combined.labels += stats.labels
        combined.matched_pairs += stats.matched_pairs
        combined.missing_label_for_image += stats.missing_label_for_image
        combined.missing_image_for_label += stats.missing_image_for_label
        combined.empty_label_files += stats.empty_label_files
        combined.corrupted_images += stats.corrupted_images
        combined.invalid_label_lines += stats.invalid_label_lines
        combined.invalid_class_ids += stats.invalid_class_ids
        combined.out_of_bounds_values += stats.out_of_bounds_values
        combined.suspected_duplicate_boxes += stats.suspected_duplicate_boxes
        combined.warnings.extend(stats.warnings)
    return combined


def print_stats(title: str, stats: SplitStats) -> None:
    """Log a formatted summary block for one scan result.

    Why:
    Human-readable output makes it fast to triage data issues before training.
    """
    LOGGER.info("=" * 72)
    LOGGER.info("Summary: %s", title)
    LOGGER.info("Images: %s | Labels: %s | Matched pairs: %s", stats.images, stats.labels, stats.matched_pairs)
    LOGGER.info("Missing label for image: %s", stats.missing_label_for_image)
    LOGGER.info("Missing image for label: %s", stats.missing_image_for_label)
    LOGGER.info("Empty label files: %s", stats.empty_label_files)
    LOGGER.info("Corrupted images: %s", stats.corrupted_images)
    LOGGER.info("Invalid label lines: %s", stats.invalid_label_lines)
    LOGGER.info("Invalid class IDs: %s", stats.invalid_class_ids)
    LOGGER.info("Out-of-bounds values: %s", stats.out_of_bounds_values)
    LOGGER.info("Suspected duplicate boxes: %s", stats.suspected_duplicate_boxes)
    if stats.warnings:
        LOGGER.warning("Warnings (%s):", len(stats.warnings))
        for warning in stats.warnings[:100]:
            LOGGER.warning("- %s", warning)
        if len(stats.warnings) > 100:
            LOGGER.warning("- ... %s more warnings", len(stats.warnings) - 100)


def resolve_parts(part_arg: str) -> List[str]:
    """Return which parts should be scanned based on CLI input.

    Why:
    Keeping this mapping centralized avoids duplicated condition logic across
    scan and future dataset tooling.
    """
    if part_arg == "all":
        return ["PartA", "PartB"]
    return [part_arg]


def scan_part(data_root: Path, part_name: str) -> Tuple[SplitStats, Dict[str, SplitStats]]:
    """Scan all standard splits for one part and return detailed results.

    Why:
    The caller needs both split-level and part-level totals for clear reports.
    """
    split_stats: Dict[str, SplitStats] = {}
    part_dir = data_root / part_name

    for split in SPLITS:
        split_root = part_dir / split
        split_stats[split] = scan_split(split_root)

    part_total = aggregate_stats(split_stats.values())
    return part_total, split_stats


def main() -> None:
    """CLI entrypoint for dataset validation."""
    args = parse_args()
    selected_parts = resolve_parts(args.part)

    part_totals: List[SplitStats] = []
    for part_name in selected_parts:
        LOGGER.info("Scanning %s", part_name)
        part_total, split_stats = scan_part(args.data_root, part_name)
        for split_name, split_result in split_stats.items():
            print_stats(f"{part_name} / {split_name}", split_result)
        print_stats(f"{part_name} / total", part_total)
        part_totals.append(part_total)

    if len(part_totals) > 1:
        print_stats("Combined / total", aggregate_stats(part_totals))


if __name__ == "__main__":
    main()
