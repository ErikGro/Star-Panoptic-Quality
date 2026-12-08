"""Draw the graphs StarPQ builds between a reference and a prediction image as a bipartite
layout: references on the left, predictions on the right, every segment a node at its center
of mass. The overlap graph, the candidate graph and the star forest share the layout, so their
figures line up.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np
import numpy.typing as npt
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch
from PIL import Image
from scipy.ndimage import center_of_mass

from StarPQ import GroundTruthMap, OverlapTable, PredictionMap, SegmentId, SegmentLabels
from StarPQ.StarPQ import CandidateGraph, NodeId, make_component
from utility.plots import INK, MUTED_INK, SECONDARY_INK, SURFACE
from utility.samples import label_instances, load_mask
from utility.sequence import ASSETS_DIR

REFERENCE_IMAGE = ASSETS_DIR / "bipartite_references.png"
PREDICTION_IMAGE = ASSETS_DIR / "bipartite_predictions.png"

# In canvas pixels, the unit of the images.
NODE_RADIUS = 56
MARGIN = 420  # left and right of the canvas, room for the star forest notes
HEADER = 260  # above the canvas, room for the column headers

BEND = -0.2  # arc3 rad of a bidirectional pair: the reference's edge above, the prediction's below
# Along a directed edge from the leaf, as its label is the leaf's coverage. Undirected: halfway.
DIRECTED_LABEL_AT = 0.4
FIGURE_HEIGHT = 9.0  # inches
DPI = 60
FONT_SIZE = 14

type Point = tuple[float, float]  # (x, y) in canvas pixels, y pointing down
type RGBAImage = npt.NDArray[np.uint8]  # (height, width, 4)


def centers_of_mass(labels: SegmentLabels) -> dict[SegmentId, Point]:
    """The center of mass of every segment, as (x, y)."""

    ids = np.unique(labels[labels > 0])
    centers = center_of_mass(labels > 0, labels, ids)
    return {
        SegmentId(int(segment_id)): (float(column), float(row))
        for segment_id, (row, column) in zip(ids, centers, strict=True)
    }


def load_pixels(path: Path) -> RGBAImage:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGBA"))


@dataclass(frozen=True, eq=False)
class BipartiteScene:
    """A reference and a prediction image of the same size, side by side and `gap` px apart.
    Labelled like load_sample: circles of one image that touch form one segment.
    """

    reference_pixels: RGBAImage
    prediction_pixels: RGBAImage
    ground_truth: GroundTruthMap
    prediction: PredictionMap
    gap: int

    @classmethod
    def from_images(
        cls,
        reference_path: Path = REFERENCE_IMAGE,
        prediction_path: Path = PREDICTION_IMAGE,
        gap: int | None = None,
    ) -> BipartiteScene:
        """The opaque pixels of each image are its segments. `gap` defaults to the image width."""

        reference_mask, prediction_mask = load_mask(reference_path), load_mask(prediction_path)
        if reference_mask.shape != prediction_mask.shape:
            raise ValueError(
                f"images differ in size: {reference_mask.shape} and {prediction_mask.shape}"
            )
        if gap is None:
            gap = reference_mask.shape[1]
        if gap < 0:
            raise ValueError(f"gap must be non-negative, got {gap}")

        ground_truth_labels, _ = label_instances(reference_mask)
        prediction_labels, _ = label_instances(prediction_mask)
        return cls(
            load_pixels(reference_path),
            load_pixels(prediction_path),
            GroundTruthMap(ground_truth_labels),
            PredictionMap(prediction_labels),
            gap,
        )

    @cached_property
    def overlap_table(self) -> OverlapTable:
        return OverlapTable.from_labels(self.ground_truth.labels, self.prediction.labels)

    @cached_property
    def canvas(self) -> RGBAImage:
        """References | transparent gap | predictions."""

        height = self.reference_pixels.shape[0]
        gap = np.zeros((height, self.gap, 4), dtype=np.uint8)
        return np.hstack((self.reference_pixels, gap, self.prediction_pixels))

    @cached_property
    def positions(self) -> dict[NodeId, Point]:
        """Every node at the center of mass of its segment, in canvas coordinates."""

        table = self.overlap_table
        ground_truth_centers = centers_of_mass(self.ground_truth.labels)
        prediction_centers = centers_of_mass(self.prediction.labels)
        prediction_shift = self.reference_pixels.shape[1] + self.gap

        positions = {
            node: ground_truth_centers[table.label_of(node)] for node in table.ground_truth_nodes
        }
        for node in table.prediction_nodes:
            x, y = prediction_centers[table.label_of(node)]
            positions[node] = (x + prediction_shift, y)
        return positions

    def overlay(self) -> Image.Image:
        """Both images superimposed on white, overlaps blended 50/50: where the edges come from."""

        reference_mask = self.ground_truth.labels > 0
        prediction_mask = self.prediction.labels > 0
        overlap = reference_mask & prediction_mask

        rendered = np.full((*reference_mask.shape, 3), 255, dtype=np.uint8)
        rendered[reference_mask] = self.reference_pixels[reference_mask, :3]
        rendered[prediction_mask] = self.prediction_pixels[prediction_mask, :3]
        # Halving each side first keeps the uint8 sum from overflowing.
        rendered[overlap] = (
            self.reference_pixels[overlap, :3] // 2 + self.prediction_pixels[overlap, :3] // 2
        )
        return Image.fromarray(rendered)


@dataclass(frozen=True)
class DrawnEdge:
    """A line from `start` to `end`, with an arrowhead at `end` when `directed`."""

    start: NodeId
    end: NodeId
    label: str | None
    directed: bool
    bend: float = 0.0  # arc3 rad: the two edges of a bidirectional pair bend apart
    dropped: bool = False  # a candidate edge the star forest left out


def overlap_edges(table: OverlapTable) -> list[DrawnEdge]:
    """One undirected edge per overlapping pair, labelled with the pair's IoU."""

    edges: list[DrawnEdge] = []
    # `counts[1:, 1:]` drops row and column 0, so inner index + 1 is the dense index.
    for row, column in np.argwhere(table.counts[1:, 1:] > 0):
        ground_truth_node = table.ground_truth_node(int(row) + 1)
        prediction_node = table.prediction_node(int(column) + 1)
        iou = table.node_union_iou(ground_truth_node, [prediction_node])
        edges.append(DrawnEdge(ground_truth_node, prediction_node, f"{iou:.2f}", directed=False))
    return edges


def coverage(table: OverlapTable, leaf: NodeId, center: NodeId) -> float:
    """|leaf ∩ center| / |leaf|, the share of the leaf inside the center. A candidate edge
    needs more than 0.5.
    """

    if table.is_prediction(leaf):
        ground_truth, prediction = center, leaf
    else:
        ground_truth, prediction = leaf, center
    intersection = int(table.counts[table.index_of(ground_truth), table.index_of(prediction)])
    return intersection / table.area(leaf)


def candidate_edges(table: OverlapTable, graph: CandidateGraph) -> list[DrawnEdge]:
    """Every leaf -> center edge, labelled with the leaf's coverage."""

    return [
        DrawnEdge(
            leaf,
            center,
            f"{coverage(table, leaf, center):.2f}",
            directed=True,
            bend=BEND if graph.outgoing.get(center) == leaf else 0.0,
        )
        for leaf, center in sorted(graph.outgoing.items())
    ]


def star_forest_edges(
    table: OverlapTable, candidate_graph: CandidateGraph, star_forest: CandidateGraph
) -> list[DrawnEdge]:
    """The candidate edges without labels, marking those the star forest dropped. Each keeps its
    bend, so a dropped edge never covers the kept edge of its pair.
    """

    return [
        replace(edge, label=None, dropped=star_forest.outgoing.get(edge.start) != edge.end)
        for edge in candidate_edges(table, candidate_graph)
    ]


def star_forest_notes(table: OverlapTable, star_forest: CandidateGraph) -> dict[NodeId, str]:
    """Each center's component type and IoU, and FN or FP for every unmatched segment."""

    notes: dict[NodeId, str] = {}
    for center in star_forest.incoming:
        leaves = star_forest.leaves_of(center)
        component = make_component(table, center, leaves)
        notes[center] = f"{component.type}\nIoU {table.node_union_iou(center, leaves):.2f}"

    matched = star_forest.matched_nodes
    notes.update((node, "FN") for node in table.ground_truth_nodes - matched)
    notes.update((node, "FP") for node in table.prediction_nodes - matched)
    return notes


def node_name(table: OverlapTable, node: NodeId) -> str:
    """name_of as mathtext: g_1 becomes $g_{1}$."""

    side = "p" if table.is_prediction(node) else "g"
    return f"${side}_{{{table.label_of(node)}}}$"


def arc_point(start: Point, end: Point, bend: float, t: float) -> Point:
    """The point at Bézier parameter `t` of matplotlib's arc3 curve with rad `bend`, in canvas
    coordinates: `start` at 0, `end` at 1.
    """

    (x_start, y_start), (x_end, y_end) = start, end
    # arc3 turns the chord by 90 degrees in display space, where y points up. Canvas y points
    # down, so with the equal aspect of imshow the control point lies the other way here.
    x_control = (x_start + x_end) / 2 - bend * (y_end - y_start)
    y_control = (y_start + y_end) / 2 + bend * (x_end - x_start)
    weights = ((1 - t) ** 2, 2 * (1 - t) * t, t**2)
    return (
        weights[0] * x_start + weights[1] * x_control + weights[2] * x_end,
        weights[0] * y_start + weights[1] * y_control + weights[2] * y_end,
    )


def plot_bipartite_graph(
    scene: BipartiteScene,
    edges: Sequence[DrawnEdge],
    notes: Mapping[NodeId, str] | None = None,
) -> Figure:
    """The scene with `edges` between the centers of mass, and each of `notes` in the margin
    beside its node: left of a reference, right of a prediction.
    """

    table = scene.overlap_table
    height, width = scene.canvas.shape[:2]
    column_width = scene.reference_pixels.shape[1]

    figure_width = FIGURE_HEIGHT * (width + 2 * MARGIN) / (height + HEADER)
    figure = Figure(figsize=(figure_width, FIGURE_HEIGHT), dpi=DPI, facecolor=SURFACE)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set_axis_off()
    axes.imshow(scene.canvas)
    axes.set_xlim(-MARGIN, width + MARGIN)
    axes.set_ylim(height, -HEADER)  # y points down, as in the images

    for x, header in ((column_width / 2, "References"), (width - column_width / 2, "Predictions")):
        axes.text(
            x,
            -HEADER / 2,
            header,
            ha="center",
            va="center",
            fontsize=FONT_SIZE,
            color=SECONDARY_INK,
        )

    discs: dict[NodeId, Circle] = {}
    for node, (x, y) in scene.positions.items():
        disc = Circle((x, y), NODE_RADIUS, facecolor=SURFACE, edgecolor=INK, linewidth=1, zorder=3)
        axes.add_patch(disc)
        discs[node] = disc
        axes.text(
            x,
            y,
            node_name(table, node),
            ha="center",
            va="center",
            fontsize=FONT_SIZE,
            color=INK,
            math_fontfamily="stix",
            zorder=4,
        )

    for edge in edges:
        start, end = scene.positions[edge.start], scene.positions[edge.end]
        axes.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>" if edge.directed else "-",
                connectionstyle=f"arc3,rad={edge.bend}",
                patchA=discs[edge.start],
                patchB=discs[edge.end],
                shrinkA=0,
                shrinkB=0,
                mutation_scale=16,
                linewidth=1.5,
                linestyle="--" if edge.dropped else "-",
                color=MUTED_INK if edge.dropped else INK,
                zorder=2,
            )
        )
        if edge.label is not None:
            label_at = DIRECTED_LABEL_AT if edge.directed else 0.5
            axes.text(
                *arc_point(start, end, edge.bend, label_at),
                edge.label,
                ha="center",
                va="center",
                fontsize=FONT_SIZE,
                color=INK,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": SURFACE, "edgecolor": "none"},
                zorder=4,
            )

    for node, note in (notes or {}).items():
        _, y = scene.positions[node]
        x = width + MARGIN / 2 if table.is_prediction(node) else -MARGIN / 2
        axes.text(x, y, note, ha="center", va="center", fontsize=FONT_SIZE, color=SECONDARY_INK)

    return figure
