"""Model expert disagreement about instance delineation with instance lambdas.

Each expert annotation is an image of opaque strokes on a transparent background, and every blob
of an image is one instance of that expert. The reference is the majority vote: the pixels marked
by more than half of the experts, split into instances the same way. Scoring each expert against
the reference shows which reference instances that expert split or merged. The share of experts
that did neither is the instance lambda of such an instance.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from matplotlib.figure import Figure

from StarPQ import (
    GroundTruthMap,
    MergeComponent,
    PredictionMap,
    SegmentId,
    SegmentLabels,
    SegmentMask,
    SplitComponent,
    StarPQResult,
)
from utility.bipartite import RGBAImage, centers_of_mass, load_pixels
from utility.plots import INK, SECONDARY_INK, SURFACE
from utility.samples import label_instances, load_mask
from utility.sequence import ASSETS_DIR

EXPERT_DISAGREEMENT_DIR = ASSETS_DIR / "expert_disagreement"
EXPERT_IMAGES = tuple(
    EXPERT_DISAGREEMENT_DIR / f"expert_{number}_overlay.png" for number in (1, 2, 3)
)
MAJORITY_VOTE_IMAGE = EXPERT_DISAGREEMENT_DIR / "majority_vote_instances.png"

# Fixed so each instance keeps its color from run to run.
COLOR_SEED = 0

PANEL_SIZE = 3.0  # inches
DPI = 150
FONT_SIZE = 14


def majority_vote(masks: Sequence[SegmentMask]) -> SegmentMask:
    """Pixels marked by more than half of the masks (2 of 3, 3 of 4, ...)."""

    shapes = {mask.shape for mask in masks}
    if len(shapes) != 1:
        raise ValueError(f"need annotations of one size, got {sorted(shapes)}")
    votes = np.sum(masks, axis=0)
    return votes * 2 > len(masks)


def instance_colors(instance_count: int) -> npt.NDArray[np.uint8]:
    """Pastel colors in the style of pycocotools' showAnns: each RGB channel drawn uniformly
    from [0.4, 1.0], which keeps every color light.
    """

    random_generator = np.random.default_rng(COLOR_SEED)
    rgb = random_generator.uniform(0.4, 1.0, size=(instance_count, 3))
    return np.round(rgb * 255).astype(np.uint8)


def render_instances(labels: SegmentLabels) -> RGBAImage:
    """Every instance opaque in its own color on a transparent background, so the image can be
    laid over the annotated slice the same way as the expert annotations.
    """

    instance_count = int(labels.max())
    # Row 0 is the background: transparent. Row i is the color of label i.
    palette = np.zeros((instance_count + 1, 4), dtype=np.uint8)
    palette[1:, :3] = instance_colors(instance_count)
    palette[1:, 3] = 255
    return palette[labels]


@dataclass(frozen=True, eq=False)
class ExpertScene:
    """The annotations of several experts for one image, and their majority vote as the
    reference. Labelled like load_sample: strokes of one image that touch form one instance.
    """

    expert_pixels: tuple[RGBAImage, ...]
    predictions: tuple[PredictionMap, ...]  # one per expert
    ground_truth: GroundTruthMap  # the majority vote

    @classmethod
    def from_images(cls, paths: Sequence[Path] = EXPERT_IMAGES) -> ExpertScene:
        """The opaque pixels of each image are the instances of one expert."""

        masks = [load_mask(path) for path in paths]
        ground_truth_labels, _ = label_instances(majority_vote(masks))
        return cls(
            tuple(load_pixels(path) for path in paths),
            tuple(PredictionMap(label_instances(mask)[0]) for mask in masks),
            GroundTruthMap(ground_truth_labels),
        )


def share_of_agreeing_experts(
    disputing_experts: Counter[SegmentId], number_of_experts: int
) -> dict[SegmentId, float]:
    """For every instance at least one expert disputes, the share of experts that do not."""

    # A single division: (3 - 1) / 3 is exactly 2 / 3, while 1 - 1 / 3 is not.
    return {
        instance: (number_of_experts - count) / number_of_experts
        for instance, count in sorted(disputing_experts.items())
    }


def instance_lambda_split(expert_results: Sequence[StarPQResult]) -> dict[SegmentId, float]:
    """The lambda_split of every reference instance at least one expert splits: the share of
    experts that do not split it.

    `expert_results` holds one result per expert, each the expert's map as the prediction scored
    against the same reference as the ground truth. An expert splits an instance when it is the
    ground truth of a split component of that expert's result. An instance no expert splits gets
    no entry, so it keeps the global lambda_split.
    """

    splitting_experts = Counter(
        split.ground_truth
        for result in expert_results
        for split in result.components_by_type(SplitComponent)
    )
    return share_of_agreeing_experts(splitting_experts, len(expert_results))


def instance_lambda_merge(expert_results: Sequence[StarPQResult]) -> dict[SegmentId, float]:
    """The lambda_merge of every reference instance at least one expert merges with another: the
    share of experts that do not merge it. An expert merges an instance when it is one of the
    ground truths of a merge component of that expert's result. See `instance_lambda_split`.
    """

    merging_experts = Counter(
        ground_truth
        for result in expert_results
        for merge in result.components_by_type(MergeComponent)
        for ground_truth in merge.ground_truths
    )
    return share_of_agreeing_experts(merging_experts, len(expert_results))


def split_instance(labels: SegmentLabels, instance: SegmentId) -> SegmentLabels:
    """`labels` with the part of `instance` below its center of mass as a new instance."""

    _, center_row = centers_of_mass(labels)[instance]
    rows = np.arange(labels.shape[0])[:, None]
    split = labels.copy()
    split[(labels == instance) & (rows > center_row)] = labels.max() + 1
    return split


def merge_instances(labels: SegmentLabels, instances: Collection[SegmentId]) -> SegmentLabels:
    """`labels` with all of `instances` as one instance, under the smallest of their ids."""

    merged = labels.copy()
    merged[np.isin(labels, list(instances))] = min(instances)
    return merged


def score_table(columns: Sequence[str], rows: Mapping[str, Sequence[float]]) -> str:
    """A markdown table of scores in percent with one decimal, one row per entry of `rows`."""

    lines = ["| | " + " | ".join(columns) + " |", "|:--|" + "--:|" * len(columns)]
    for name, scores in rows.items():
        if len(scores) != len(columns):
            raise ValueError(f"row {name!r} has {len(scores)} scores for {len(columns)} columns")
        lines.append(f"| {name} | " + " | ".join(f"{100 * score:.1f}" for score in scores) + " |")
    return "\n".join(lines)


def plot_annotations(scene: ExpertScene) -> Figure:
    """One panel per expert in the colors of its image, and the majority vote with every instance
    in its own color. Each instance carries its name at its center of mass: p for the segments
    of an expert, the predictions, and g for those of the majority vote, the ground truth.
    """

    experts = zip(scene.expert_pixels, scene.predictions, strict=True)
    panels = [
        (f"Expert {number}", pixels, prediction.labels, "p")
        for number, (pixels, prediction) in enumerate(experts, start=1)
    ]
    reference_labels = scene.ground_truth.labels
    panels.append(("Majority vote", render_instances(reference_labels), reference_labels, "g"))

    figure = Figure(
        figsize=(PANEL_SIZE * len(panels), PANEL_SIZE * 1.1),
        dpi=DPI,
        facecolor=SURFACE,
        layout="constrained",
    )
    all_axes = figure.subplots(1, len(panels), squeeze=False)[0]
    for axes, (title, pixels, labels, side) in zip(all_axes, panels, strict=True):
        axes.imshow(pixels)
        axes.set_title(title, fontsize=FONT_SIZE, color=SECONDARY_INK)
        axes.set_axis_off()
        for segment_id, (x, y) in centers_of_mass(labels).items():
            axes.text(
                x,
                y,
                f"${side}_{{{segment_id}}}$",
                ha="center",
                va="center",
                fontsize=FONT_SIZE,
                color=INK,
                math_fontfamily="stix",
            )
    return figure
