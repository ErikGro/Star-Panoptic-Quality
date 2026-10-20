from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image
from scipy.ndimage import label

from StarPQ import SegmentLabels, SegmentMask

CHANNEL_THRESHOLD = 127

PREDICTION_COLOR = np.array([237, 188, 79], dtype=np.uint8)
GROUND_TRUTH_COLOR = np.array([77, 156, 200], dtype=np.uint8)
# Multiplying by 0.5 promotes to float64, so the sum cannot overflow uint8
OVERLAP_COLOR = (PREDICTION_COLOR * 0.5 + GROUND_TRUTH_COLOR * 0.5).astype(np.uint8)


@dataclass(frozen=True)
class Sample:
    prediction_instance_map: SegmentLabels
    prediction_num_instances: int
    ground_truth_instance_map: SegmentLabels
    ground_truth_num_instances: int
    rendered_image: Image.Image


def label_instances(mask: SegmentMask) -> tuple[SegmentLabels, int]:
    """Connected-component labelling: each distinct blob gets its own positive id."""

    labels, num_instances = label(mask)
    return labels.astype(np.int32, copy=False), int(num_instances)


def render_overlay(prediction_mask: SegmentMask, ground_truth_mask: SegmentMask) -> Image.Image:
    """White background, each map in its own color, overlap blended 50/50."""

    rendered = np.full((*prediction_mask.shape, 3), 255, dtype=np.uint8)
    rendered[ground_truth_mask] = GROUND_TRUTH_COLOR
    rendered[prediction_mask] = PREDICTION_COLOR
    rendered[prediction_mask & ground_truth_mask] = OVERLAP_COLOR
    return Image.fromarray(rendered, "RGB")


def load_sample(path: str | Path) -> Sample:
    """Red channel = predictions, blue channel = ground truth."""

    with Image.open(path) as image:
        pixels: npt.NDArray[np.uint8] = np.asarray(image.convert("RGB"))

    prediction_mask = pixels[:, :, 0] > CHANNEL_THRESHOLD
    ground_truth_mask = pixels[:, :, 2] > CHANNEL_THRESHOLD

    prediction_instance_map, prediction_num_instances = label_instances(prediction_mask)
    ground_truth_instance_map, ground_truth_num_instances = label_instances(ground_truth_mask)

    return Sample(
        prediction_instance_map=prediction_instance_map,
        prediction_num_instances=prediction_num_instances,
        ground_truth_instance_map=ground_truth_instance_map,
        ground_truth_num_instances=ground_truth_num_instances,
        rendered_image=render_overlay(prediction_mask, ground_truth_mask),
    )


def load_mask(path: str | Path) -> SegmentMask:
    """Opaque pixels of a single-class image with a transparent background."""

    with Image.open(path) as image:
        alpha: npt.NDArray[np.uint8] = np.asarray(image.convert("RGBA"))[:, :, 3]

    return alpha > CHANNEL_THRESHOLD


__all__ = ["Sample", "load_sample"]
