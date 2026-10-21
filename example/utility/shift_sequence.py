"""Slide the predictions of a scene down onto its references and score every step.

A scene comes from a scene URL query string of circles or from a reference and a prediction
image. Frames are rendered in memory, so the offset range and the step can be chosen freely.
create_shift_sequence writes the same frames as PNGs and a GIF.
"""

import math
import urllib.parse
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path

import numpy as np
from PIL import Image

from StarPQ import (
    GlobalIoUResult,
    GroundTruthMap,
    PQResult,
    PredictionMap,
    SegmentMask,
    StarPQResult,
    evaluate_global_iou,
    evaluate_pq,
    evaluate_StarPQ,
)

from .create_assets import OUTPUT_SCALE, PADDING, QUERY_SAMPLE_2, circle_mask, decode_circles
from .parse_asset import label_instances, load_mask, render_overlay

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
REFERENCE_IMAGE = ASSETS_DIR / "shift_reference.png"
PREDICTION_IMAGE = ASSETS_DIR / "shift_prediction.png"


def decode_scene(query: str) -> tuple[np.ndarray, np.ndarray]:
    """(refs, preds) of a shared scene URL query string, in scene pixels."""

    parsed = urllib.parse.parse_qs(query)
    return decode_circles(parsed["refs"][0]), decode_circles(parsed["preds"][0])


def shifted(circles: np.ndarray, offset: int) -> np.ndarray:
    """`circles` moved `offset` scene pixels up."""

    return circles - [0, offset, 0]


def start_offset(refs: np.ndarray, preds: np.ndarray) -> int:
    """Smallest upward shift in scene pixels that lifts every pred clear of every ref."""

    dx = preds[:, None, 0] - refs[None, :, 0]
    dy = preds[:, None, 1] - refs[None, :, 1]
    radius_sum = preds[:, None, 2] + refs[None, :, 2]
    # Only horizontally overlapping pairs can touch. They need a vertical gap of sqrt(s² - dx²).
    overlapping = np.abs(dx) < radius_sum
    needed = dy[overlapping] + np.sqrt(radius_sum[overlapping] ** 2 - dx[overlapping] ** 2)
    return math.ceil(needed.max(initial=0))


def canvas_coordinates(circles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scene coordinates of the pixel centers of a canvas that fits every circle plus PADDING."""

    min_corner = (circles[:, :2] - circles[:, 2:]).min(axis=0) - PADDING
    max_corner = (circles[:, :2] + circles[:, 2:]).max(axis=0) + PADDING
    width, height = np.ceil((max_corner - min_corner) * OUTPUT_SCALE).astype(int)

    # The same step on both axes keeps circles round.
    x_coordinates = min_corner[0] + (np.arange(width) + 0.5) / OUTPUT_SCALE
    y_coordinates = (min_corner[1] + (np.arange(height) + 0.5) / OUTPUT_SCALE)[:, None]
    return x_coordinates, y_coordinates


@dataclass(frozen=True, eq=False)
class ShiftScene:
    """Reference and prediction masks on one canvas, with the predictions `offset` px above
    their annotated position. The canvas fits the predictions at every offset up to
    `max_offset`.
    """

    ground_truth_mask: SegmentMask
    annotated_prediction_mask: SegmentMask  # the predictions at offset 0
    max_offset: int

    @classmethod
    def from_query(cls, query: str = QUERY_SAMPLE_2, max_offset: int | None = None) -> ShiftScene:
        """`max_offset` defaults to the smallest shift at which nothing overlaps.

        Offsets count canvas pixels. They equal scene pixels because OUTPUT_SCALE is 1.
        """

        refs, preds = decode_scene(query)
        if max_offset is None:
            max_offset = start_offset(refs, preds)
        if max_offset < 0:
            raise ValueError(f"max_offset must be non-negative, got {max_offset}")

        x_coordinates, y_coordinates = canvas_coordinates(
            np.vstack((refs, preds, shifted(preds, max_offset)))
        )
        return cls(
            circle_mask(refs, x_coordinates, y_coordinates),
            circle_mask(preds, x_coordinates, y_coordinates),
            max_offset,
        )

    @classmethod
    def from_images(
        cls,
        reference_path: Path = REFERENCE_IMAGE,
        prediction_path: Path = PREDICTION_IMAGE,
        max_offset: int | None = None,
    ) -> ShiftScene:
        """The opaque pixels of each image. The images coincide at offset 0, and `max_offset`
        defaults to the image height.
        """

        reference, prediction = load_mask(reference_path), load_mask(prediction_path)
        if reference.shape != prediction.shape:
            raise ValueError(f"images differ in size: {reference.shape} and {prediction.shape}")
        height, width = reference.shape
        if max_offset is None:
            max_offset = height
        if max_offset < 0:
            raise ValueError(f"max_offset must be non-negative, got {max_offset}")

        # Empty rows above both images, so the predictions can start max_offset px higher.
        headroom = np.zeros((max_offset, width), dtype=bool)
        return cls(np.vstack((headroom, reference)), np.vstack((headroom, prediction)), max_offset)

    @cached_property
    def ground_truth_map(self) -> GroundTruthMap:
        labels, _ = label_instances(self.ground_truth_mask)
        return GroundTruthMap(labels)

    def prediction_mask(self, offset: int) -> SegmentMask:
        if not 0 <= offset <= self.max_offset:
            raise ValueError(f"offset {offset} is outside 0 to {self.max_offset}")
        # The top max_offset rows of the annotated mask are empty, so no row is cut off.
        mask = np.zeros_like(self.annotated_prediction_mask)
        mask[: len(mask) - offset] = self.annotated_prediction_mask[offset:]
        return mask

    def label_maps(self, offset: int) -> tuple[GroundTruthMap, PredictionMap]:
        """Labelled like load_sample: circles of one side that touch form one segment."""

        labels, _ = label_instances(self.prediction_mask(offset))
        return self.ground_truth_map, PredictionMap(labels)

    def overlay(self, offset: int) -> Image.Image:
        """The frame in the colors of load_sample's rendered image."""

        return render_overlay(self.prediction_mask(offset), self.ground_truth_mask)


@dataclass(frozen=True)
class ShiftSequence:
    """StarPQ, PQ and global IoU per offset. Offsets ascend from 0, the annotated layout."""

    offsets: tuple[int, ...]
    StarPQ_results: tuple[StarPQResult, ...]
    pq_results: tuple[PQResult, ...]
    iou_results: tuple[GlobalIoUResult, ...]

    def __post_init__(self) -> None:
        if not self.offsets or self.offsets[0] != 0:
            raise ValueError("offsets must start at 0")
        if not (
            len(self.offsets)
            == len(self.StarPQ_results)
            == len(self.pq_results)
            == len(self.iou_results)
        ):
            raise ValueError("need one StarPQ, one PQ and one global IoU result per offset")

    @classmethod
    def score(
        cls,
        offsets: Iterable[int],
        label_maps: Iterable[tuple[GroundTruthMap, PredictionMap]],
    ) -> ShiftSequence:
        """Scores each frame once. StarPQ uses the default lambdas, `with_lambdas` rescores it."""

        StarPQ_results: list[StarPQResult] = []
        pq_results: list[PQResult] = []
        iou_results: list[GlobalIoUResult] = []
        for ground_truth, prediction in label_maps:
            StarPQ_results.append(evaluate_StarPQ(ground_truth, prediction))
            pq_results.append(evaluate_pq(ground_truth, prediction))
            iou_results.append(evaluate_global_iou(ground_truth, prediction))
        return cls(tuple(offsets), tuple(StarPQ_results), tuple(pq_results), tuple(iou_results))


def score_scene(scene: ShiftScene, step: int = 1) -> ShiftSequence:
    """Scores the frames at offsets 0, step, 2 x step, ... up to the scene's `max_offset`."""

    if step < 1:
        raise ValueError(f"step must be at least 1, got {step}")

    offsets = range(0, scene.max_offset + 1, step)
    return ShiftSequence.score(offsets, (scene.label_maps(offset) for offset in offsets))


@cache
def evaluate_shift_sequence(
    query: str = QUERY_SAMPLE_2, max_offset: int | None = None, step: int = 1
) -> ShiftSequence:
    """score_scene for the circle scene of `query`.

    Cached, so redrawing a plot with other settings does not score the frames again.
    """

    return score_scene(ShiftScene.from_query(query, max_offset), step)


@cache
def evaluate_image_shift_sequence(
    reference_path: Path = REFERENCE_IMAGE,
    prediction_path: Path = PREDICTION_IMAGE,
    max_offset: int | None = None,
    step: int = 1,
) -> ShiftSequence:
    """score_scene for the scene of a reference and a prediction image.

    Cached, so redrawing a plot with other settings does not score the frames again.
    """

    return score_scene(ShiftScene.from_images(reference_path, prediction_path, max_offset), step)
