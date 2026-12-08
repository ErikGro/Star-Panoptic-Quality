"""Slide the predictions of a scene from the left onto its references and score every step.

A scene comes from a reference and a prediction image.
Frames are rendered in memory, so the offset range and the step can be chosen freely.
With `subpixels` the step can be a fraction of a pixel.
render_frames writes the same frames as PNGs and a GIF.
"""

from __future__ import annotations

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
from utility.samples import label_instances, load_mask, render_overlay

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
REFERENCE_IMAGE = ASSETS_DIR / "shift_reference.png"
PREDICTION_IMAGE = ASSETS_DIR / "shift_prediction.png"


@dataclass(frozen=True, eq=False)
class ShiftScene:
    """Reference and prediction masks on one canvas, with the predictions `offset` px left of
    their annotated position. The canvas fits the predictions at every offset up to
    `max_offset`.
    """

    ground_truth_mask: SegmentMask
    annotated_prediction_mask: SegmentMask  # the predictions at offset 0
    max_offset: int

    @classmethod
    def from_images(
        cls,
        reference_path: Path = REFERENCE_IMAGE,
        prediction_path: Path = PREDICTION_IMAGE,
        max_offset: int | None = None,
    ) -> ShiftScene:
        """The opaque pixels of each image. The images coincide at offset 0, and `max_offset`
        defaults to the image width.
        """

        reference, prediction = load_mask(reference_path), load_mask(prediction_path)
        if reference.shape != prediction.shape:
            raise ValueError(f"images differ in size: {reference.shape} and {prediction.shape}")
        height, width = reference.shape
        if max_offset is None:
            max_offset = width
        if max_offset < 0:
            raise ValueError(f"max_offset must be non-negative, got {max_offset}")

        # Empty columns left of both images, so the predictions fit at every offset.
        left_margin = np.zeros((height, max_offset), dtype=bool)
        return cls(
            np.hstack((left_margin, reference)), np.hstack((left_margin, prediction)), max_offset
        )

    @cached_property
    def ground_truth_map(self) -> GroundTruthMap:
        labels, _ = label_instances(self.ground_truth_mask)
        return GroundTruthMap(labels)

    def subdivided(self, subpixels: int) -> ShiftScene:
        """Every pixel as `subpixels` columns, so an offset of 1 in the new scene is
        1 / subpixels px. A pixel counts as a square that a segment covers fully or not at all.
        All areas grow by the same factor, so the scores at whole-pixel offsets stay the same.
        """

        if subpixels < 1:
            raise ValueError(f"subpixels must be at least 1, got {subpixels}")
        return ShiftScene(
            np.repeat(self.ground_truth_mask, subpixels, axis=1),
            np.repeat(self.annotated_prediction_mask, subpixels, axis=1),
            self.max_offset * subpixels,
        )

    def prediction_mask(self, offset: int) -> SegmentMask:
        if not 0 <= offset <= self.max_offset:
            raise ValueError(f"offset {offset} is outside 0 to {self.max_offset}")
        # The left max_offset columns of the annotated mask are empty, so no column is cut off.
        mask = np.zeros_like(self.annotated_prediction_mask)
        width = mask.shape[1]
        mask[:, : width - offset] = self.annotated_prediction_mask[:, offset:]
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
    """StarPQ, PQ and global IoU per offset. Offsets are in px and ascend from 0, the annotated
    layout.
    """

    offsets: tuple[float, ...]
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
        offsets: Iterable[float],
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


def score_scene(scene: ShiftScene, step: int = 1, subpixels: int = 1) -> ShiftSequence:
    """Scores the frames at offsets 0, step, 2 x step, ... up to the scene's `max_offset`.

    `step` counts subpixels, so the offsets are `step / subpixels` px apart. The scoring time
    grows with the square of `subpixels`.
    """

    if step < 1:
        raise ValueError(f"step must be at least 1, got {step}")

    fine_scene = scene.subdivided(subpixels)
    fine_offsets = range(0, fine_scene.max_offset + 1, step)
    return ShiftSequence.score(
        (offset / subpixels for offset in fine_offsets),
        (fine_scene.label_maps(offset) for offset in fine_offsets),
    )


@cache
def evaluate_image_shift_sequence(
    reference_path: Path = REFERENCE_IMAGE,
    prediction_path: Path = PREDICTION_IMAGE,
    max_offset: int | None = None,
    step: int = 1,
    subpixels: int = 1,
) -> ShiftSequence:
    """score_scene for the scene of a reference and a prediction image.

    Cached, so redrawing a plot with other settings does not score the frames again.
    """

    scene = ShiftScene.from_images(reference_path, prediction_path, max_offset)
    return score_scene(scene, step, subpixels)
