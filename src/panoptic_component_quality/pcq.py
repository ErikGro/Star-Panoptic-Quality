from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Literal, NewType, get_args

import numpy as np
import numpy.typing as npt

### Utility Functions


def component_iou(component: Component, overlap_table: OverlapTable) -> float:
    """Union-IoU: the IoU of the union of the component's ground-truth segments and the
    union of its prediction segments."""

    return overlap_table.union_iou(component.ground_truth_segments, component.prediction_segments)


### Types

SegmentId = NewType("SegmentId", int)  # a label as it appears in its own label map

NodeId = NewType(
    "NodeId", int
)  # internal graph id: ground-truth label, or prediction label + offset

SegmentMask = npt.NDArray[np.bool_]  # binary mask

SegmentLabels = npt.NDArray[np.int32]  # 0 = background, > 0 = segment id


@dataclass(frozen=True, slots=True)
class PredictionMap:
    """Predicted segments of a single class. Non-overlapping by construction."""

    labels: SegmentLabels


@dataclass(frozen=True, slots=True)
class GroundTruthMap:
    """Annotated segments of a single class, plus the regions that modify scoring.

    void:  unlabeled or out-of-class-taxonomy pixels — excluded from IoU,
           and suppress an unmatched prediction that lies mostly inside them.
    """

    labels: SegmentLabels
    void: SegmentMask | None = None


ComponentType = Literal["clean", "split", "merge"]


@dataclass(frozen=True)
class CleanComponent:
    """One ground-truth segment matched by exactly one prediction segment."""

    ground_truth: SegmentId
    prediction: SegmentId
    type: Literal["clean"] = "clean"

    @property
    def ground_truth_segments(self) -> frozenset[SegmentId]:
        return frozenset({self.ground_truth})

    @property
    def prediction_segments(self) -> frozenset[SegmentId]:
        return frozenset({self.prediction})


@dataclass(frozen=True)
class SplitComponent:
    """One ground-truth segment covered by several prediction segments."""

    ground_truth: SegmentId
    predictions: frozenset[SegmentId]
    type: Literal["split"] = "split"

    @property
    def ground_truth_segments(self) -> frozenset[SegmentId]:
        return frozenset({self.ground_truth})

    @property
    def prediction_segments(self) -> frozenset[SegmentId]:
        return self.predictions


@dataclass(frozen=True)
class MergeComponent:
    """One prediction segment covering several ground-truth segments."""

    prediction: SegmentId
    ground_truths: frozenset[SegmentId]
    type: Literal["merge"] = "merge"

    @property
    def ground_truth_segments(self) -> frozenset[SegmentId]:
        return self.ground_truths

    @property
    def prediction_segments(self) -> frozenset[SegmentId]:
        return frozenset({self.prediction})


Component = CleanComponent | SplitComponent | MergeComponent


def intersection_counts(
    ground_truth: SegmentLabels, prediction: SegmentLabels
) -> npt.NDArray[np.int64]:
    """counts[g, p] = number of pixels whose ground-truth label is g and whose predicted label is p,
    i.e. the area of the intersection of ground-truth segment g and predicted segment p.
    Row and column 0 are background.

    The contingencytable is sized by the largest label id, so ids are expected to be dense;
    sparse large ids allocate a correspondingly large dense table.

    counts[g, p] is the intersection area of segment g and segment p.
    counts.sum(axis=1) gives each ground-truth segment's total area.
    counts.sum(axis=0) gives each predicted segment's total area.
    IoU for any pair is counts[g, p] / (area_gt[g] + area_pred[p] - counts[g, p])
    """

    if ground_truth.shape != prediction.shape:
        raise ValueError(
            f"ground truth shape {ground_truth.shape} != prediction shape {prediction.shape}"
        )

    if ground_truth.min() < 0 or prediction.min() < 0:
        raise ValueError("labels must be non-negative (0 = background, > 0 = segment id)")

    num_ground_truth = int(ground_truth.max()) + 1
    num_prediction = int(prediction.max()) + 1

    flat = ground_truth.ravel().astype(np.int64) * num_prediction + prediction.ravel()
    counts = np.bincount(flat, minlength=num_ground_truth * num_prediction)

    return counts.reshape(num_ground_truth, num_prediction)


@dataclass(frozen=True, eq=False)
class OverlapTable:
    """Pixel-count contingency table between a ground-truth and a prediction label map.

    Prediction ids are offset by `offset` so ground-truth and prediction ids
    never share an integer; `offset` is larger than every ground-truth id.
    """

    counts: npt.NDArray[np.int64]  # (num_gt + 1, num_pred + 1)

    @classmethod
    def from_labels(cls, ground_truth: SegmentLabels, prediction: SegmentLabels) -> OverlapTable:
        counts = intersection_counts(ground_truth, prediction)
        counts.flags.writeable = False  # cached areas below must not go stale
        return cls(counts)

    @property
    def offset(self) -> int:
        return int(self.counts.shape[0])

    @cached_property
    def ground_truth_area(self) -> npt.NDArray[np.int64]:
        area: npt.NDArray[np.int64] = self.counts.sum(axis=1)
        return area

    @cached_property
    def prediction_area(self) -> npt.NDArray[np.int64]:
        area: npt.NDArray[np.int64] = self.counts.sum(axis=0)
        return area

    @cached_property
    def ground_truth_nodes(self) -> frozenset[NodeId]:
        """Every non-empty ground-truth segment, as graph nodes."""

        labels = np.flatnonzero(self.ground_truth_area[1:] > 0) + 1
        return frozenset(self.ground_truth_node(int(label)) for label in labels)

    @cached_property
    def prediction_nodes(self) -> frozenset[NodeId]:
        """Every non-empty prediction segment, as graph nodes."""

        labels = np.flatnonzero(self.prediction_area[1:] > 0) + 1
        return frozenset(self.prediction_node(int(label)) for label in labels)

    ### Node encoding: the only place that knows how labels map to graph nodes

    def ground_truth_node(self, label: int) -> NodeId:
        return NodeId(label)

    def prediction_node(self, label: int) -> NodeId:
        return NodeId(label + self.offset)

    def is_prediction(self, node: NodeId) -> bool:
        return node >= self.offset

    def label_of(self, node: NodeId) -> SegmentId:
        return SegmentId(node - self.offset if self.is_prediction(node) else node)

    ### Lookups

    def area(self, node: NodeId) -> int:
        label = self.label_of(node)
        if self.is_prediction(node):
            return int(self.prediction_area[label])
        return int(self.ground_truth_area[label])

    def union_iou(
        self, ground_truths: Iterable[SegmentId], predictions: Iterable[SegmentId]
    ) -> float:
        """IoU of the union of `ground_truths` and the union of `predictions`.

        Segments within one map do not overlap, so both union areas and their
        intersection are plain sums over the contingency table.
        """

        ground_truth_labels = list(ground_truths)
        prediction_labels = list(predictions)

        intersection = int(self.counts[np.ix_(ground_truth_labels, prediction_labels)].sum())
        union = (
            int(self.ground_truth_area[ground_truth_labels].sum())
            + int(self.prediction_area[prediction_labels].sum())
            - intersection
        )
        if union == 0:
            return 0.0
        return intersection / union

    def node_union_iou(self, center: NodeId, leaves: Iterable[NodeId]) -> float:
        """union_iou for a center and its leaves given as graph nodes."""

        nodes = [center, *leaves]

        if any(self.is_prediction(node) == self.is_prediction(center) for node in nodes[1:]):
            raise ValueError("leaves must all be on the opposite side from the center")

        return self.union_iou(
            (self.label_of(node) for node in nodes if not self.is_prediction(node)),
            (self.label_of(node) for node in nodes if self.is_prediction(node)),
        )


@dataclass
class CandidateGraph:
    """Directed edges leaf -> center, indexed from both ends.

    Invariant: each segment has at most one outgoing edge. Holds because
    segments within a set do not overlap and the threshold is strictly > 0.5,
    so no segment can give more than half its area to two disjoint segments.
    """

    incoming: dict[NodeId, set[NodeId]] = field(default_factory=dict)  # center -> leaves
    outgoing: dict[NodeId, NodeId] = field(default_factory=dict)  # leaf -> center


@dataclass(frozen=True)
class PCQResult:
    overlap_table: OverlapTable = field(
        compare=False
    )  # lookup table; excluded from result equality
    components: frozenset[Component]
    unmatched_prediction_segments: frozenset[SegmentId]
    unmatched_ground_truth_segments: frozenset[SegmentId]

    ### Metric

    @cached_property
    def pcq(self) -> float:
        return self.sq * self.rq

    @cached_property
    def sq(self) -> float:
        """Average IoU of components; 1 for empty-vs-empty, 0 when only FP/FN exist."""

        if not self.components:
            has_segments = bool(
                self.unmatched_prediction_segments or self.unmatched_ground_truth_segments
            )
            return 0.0 if has_segments else 1.0

        return (
            sum(component_iou(c, self.overlap_table) for c in self.components) / self.num_components
        )

    @cached_property
    def rq(self) -> float:
        """#components over #components + 0.5 #FP + 0.5 #FN; 1 for empty-vs-empty.

        Component-anchored: each clean/split/merge group counts as one component, so
        `num_components + unmatched` does not partition the ground-truth segments. This
        is deliberately distinct from vertex-anchored panoptic quality.
        """

        denominator = (
            self.num_components
            + 0.5 * self.num_unmatched_prediction_segments
            + 0.5 * self.num_unmatched_ground_truth_segments
        )
        if denominator == 0:
            return 1.0
        return self.num_components / denominator

    ### Components

    @cached_property
    def component_counts(self) -> dict[ComponentType, int]:
        return {
            type: sum(1 for component in self.components if component.type == type)
            for type in get_args(ComponentType)
        }

    @property
    def num_components(self) -> int:
        return len(self.components)

    @property
    def num_unmatched_prediction_segments(self) -> int:
        return len(self.unmatched_prediction_segments)

    @property
    def num_unmatched_ground_truth_segments(self) -> int:
        return len(self.unmatched_ground_truth_segments)


def add_edge(graph: CandidateGraph, leaf: NodeId, center: NodeId) -> None:
    """Point `leaf` at `center`.

    The ValueError is unreachable for label-map inputs: segments within a side cannot
    overlap, so none can give more than half its area to two of them. It guards a
    hand-built graph, not this pipeline.
    """

    existing = graph.outgoing.get(leaf)
    if existing is not None:
        raise ValueError(
            f"segment {leaf} already has center {existing}, cannot also point at {center}"
        )

    graph.outgoing[leaf] = center
    graph.incoming.setdefault(center, set()).add(leaf)


def remove_edge(graph: CandidateGraph, leaf: NodeId, center: NodeId) -> None:
    if graph.outgoing.get(leaf) != center:
        raise KeyError(f"edge {leaf} -> {center} is not in the graph")

    del graph.outgoing[leaf]

    leaves = graph.incoming[center]
    leaves.remove(leaf)
    if not leaves:
        del graph.incoming[center]


def remove_outgoing_edge(graph: CandidateGraph, leaf: NodeId) -> NodeId | None:
    """Remove the (at most one) edge out of `leaf`, so it stops having a center.
    Returns the former center, or None if there was none.
    """

    center = graph.outgoing.get(leaf)

    if center is None:
        return None

    remove_edge(graph, leaf, center)
    return center


def remove_incoming_edges(graph: CandidateGraph, center: NodeId) -> frozenset[NodeId]:
    """Remove every edge pointing at `center`, so it stops being a center."""

    removed = frozenset(graph.incoming.get(center, ()))

    for leaf in removed:
        remove_edge(graph, leaf, center)

    return removed


def degree_in(graph: CandidateGraph, segment: NodeId) -> int:
    return len(graph.incoming.get(segment, ()))


def degree_out(graph: CandidateGraph, segment: NodeId) -> int:
    return 1 if segment in graph.outgoing else 0


def center_of(graph: CandidateGraph, segment: NodeId) -> NodeId | None:
    return graph.outgoing.get(segment)


def leaves_of(graph: CandidateGraph, segment: NodeId) -> frozenset[NodeId]:
    return frozenset(graph.incoming.get(segment, ()))


def larger_segment(overlap_table: OverlapTable, first: NodeId, second: NodeId) -> NodeId:
    """The larger of the two segments by area. Ties go to `first`."""

    return first if overlap_table.area(first) >= overlap_table.area(second) else second


type EdgeSet = set[tuple[NodeId, NodeId]]


def construct_candidate_graph(overlap_table: OverlapTable) -> CandidateGraph:
    """Construct directed center candidates graph. over_ground_truth[g, p] = |g ∩ p| /
    |g| and over_prediction[g, p] = |g ∩ p| / |p|; an edge exists where a ratio > 0.5.
    The `where=` guard replaces a per-pair zero-area check (a zero-area segment can
    never exceed the threshold, so it produces no edges).
    """

    candidate_graph = CandidateGraph()

    inner = overlap_table.counts[1:, 1:]
    over_ground_truth = np.divide(
        inner,
        overlap_table.ground_truth_area[1:, None],
        out=np.zeros(inner.shape),
        where=overlap_table.ground_truth_area[1:, None] > 0,
    )
    over_prediction = np.divide(
        inner,
        overlap_table.prediction_area[None, 1:],
        out=np.zeros(inner.shape),
        where=overlap_table.prediction_area[None, 1:] > 0,
    )

    # `inner` drops row and column 0, so inner index + 1 is the label.
    def node_pair(row: np.intp, column: np.intp) -> tuple[NodeId, NodeId]:
        return (
            overlap_table.ground_truth_node(int(row) + 1),
            overlap_table.prediction_node(int(column) + 1),
        )

    for row, column in np.argwhere(over_ground_truth > 0.5):
        ground_truth_node, prediction_node = node_pair(row, column)
        add_edge(candidate_graph, ground_truth_node, prediction_node)

    for row, column in np.argwhere(over_prediction > 0.5):
        ground_truth_node, prediction_node = node_pair(row, column)
        add_edge(candidate_graph, prediction_node, ground_truth_node)

    return candidate_graph


def bidirectional_pairs(overlap_table: OverlapTable, graph: CandidateGraph) -> EdgeSet:
    """Pairs that point at each other, ground truth first."""

    return {
        (leaf, center)
        for leaf, center in graph.outgoing.items()
        if not overlap_table.is_prediction(leaf) and graph.outgoing.get(center) == leaf
    }


def disambiguate_bidirectional_edges(overlap_table: OverlapTable, graph: CandidateGraph) -> None:
    """2. Disambiguate bidirectional edges by definig center
    Each segment can be either a center or a leaf - never both
    (Double counting segments forbidden)
    """
    bidirectional_edges = bidirectional_pairs(overlap_table, graph)
    for ground_truth_segment, prediction_segment in bidirectional_edges:
        ground_truth_degree = degree_in(graph, ground_truth_segment)
        prediction_degree = degree_in(graph, prediction_segment)

        if ground_truth_degree > 1 and prediction_degree == 1:
            # The ground truth already centers several leaves, the prediction
            # only this one -> the ground truth wins the center role.
            center = ground_truth_segment
        elif prediction_degree > 1 and ground_truth_degree == 1:
            center = prediction_segment
        else:
            # Either a clean 1:1 match or both center several leaves. Break by area;
            # exact ties resolve to the ground truth (larger_segment favours `first`).
            center = larger_segment(overlap_table, ground_truth_segment, prediction_segment)

        # `center` keeps its incoming edges; dropping its outgoing edge is what
        # stops it from also being a leaf.
        remove_outgoing_edge(graph, center)


def remove_paths(overlap_table: OverlapTable, graph: CandidateGraph) -> None:
    """All segments which belong to a path are conflicting with the PCQ invariant.
    Here all paths are removed by greedy local approximation until the invariant
    is not violated anymore.
    """

    conflicted_segments = graph.incoming.keys() & graph.outgoing.keys()
    # Resolve the segments with the most leaves at stake first; order matters because
    # resolving one changes the leaves a later one sees (chains of three or more).
    ordered_conflicted_segments = sorted(
        conflicted_segments, key=lambda s: degree_in(graph, s), reverse=True
    )
    for conflicted_segment in ordered_conflicted_segments:
        if degree_in(graph, conflicted_segment) == 0 or degree_out(graph, conflicted_segment) == 0:
            continue  # solved by an earlier step
        segment_center = center_of(graph, conflicted_segment)
        if segment_center is None:
            continue
        segment_leaf_candidates = leaves_of(graph, conflicted_segment)
        other_leaves = leaves_of(graph, segment_center) - {conflicted_segment}

        # Both branches change PCQ = Σ IoU / (N + ½FP + ½FN); pick the larger local
        # ratio (cross-multiplied to avoid dividing). Greedy: comparing local ratios
        # equals maximising PCQ only when this component is the whole image, i.e. the
        # rest of the graph contributes nothing to the global ratio.
        orphaned = sum(1 for leaf in segment_leaf_candidates if degree_in(graph, leaf) == 0)

        # merge: fold seg into segment_center (one component); seg's own pure leaves become
        # unmatched.
        merge_numerator = overlap_table.node_union_iou(
            segment_center, other_leaves | {conflicted_segment}
        )
        merge_denominator = 1 + 0.5 * orphaned

        # split: seg keeps its leaves as its own component; segment_center keeps the rest.
        split_numerator = overlap_table.node_union_iou(
            segment_center, other_leaves
        ) + overlap_table.node_union_iou(conflicted_segment, segment_leaf_candidates)
        if other_leaves:
            split_denominator = 2.0
        elif degree_out(graph, segment_center) == 1:
            split_denominator = 1.0  # segment_center stays matched as a leaf elsewhere
        else:
            split_denominator = 1.5  # segment_center loses its last leaf -> unmatched

        if split_numerator * merge_denominator > merge_numerator * split_denominator:
            remove_outgoing_edge(graph, conflicted_segment)  # seg stays a center
        else:
            remove_incoming_edges(graph, conflicted_segment)  # seg stays a leaf


def make_component(
    overlap_table: OverlapTable,
    center: NodeId,
    leaves: frozenset[NodeId],
) -> Component:
    """The single place components are built, and the boundary where graph nodes are
    translated back to the labels of their own map, so `type` cannot disagree with the
    shape of the data it describes.
    """

    if not leaves:
        raise ValueError(f"segment {center} is a center with no leaves")

    center_label = overlap_table.label_of(center)
    leaf_labels = frozenset(overlap_table.label_of(leaf) for leaf in leaves)
    center_is_prediction = overlap_table.is_prediction(center)

    if len(leaf_labels) == 1:
        (leaf_label,) = leaf_labels
        if center_is_prediction:
            return CleanComponent(ground_truth=leaf_label, prediction=center_label)
        return CleanComponent(ground_truth=center_label, prediction=leaf_label)

    if center_is_prediction:
        return MergeComponent(prediction=center_label, ground_truths=leaf_labels)

    return SplitComponent(ground_truth=center_label, predictions=leaf_labels)


def build_result(
    overlap_table: OverlapTable,
    graph: CandidateGraph,
) -> PCQResult:
    """Read components and unmatched segments off a path-free graph."""

    # Regression guard, not a runtime risk: every step only removes edges, so degrees
    # are monotone and a non-conflicted segment can never become both a center and a leaf.
    path_segments = graph.incoming.keys() & graph.outgoing.keys()
    if path_segments:
        raise ValueError(f"graph still contains path segments (center and leaf): {path_segments}")

    components = frozenset(
        make_component(overlap_table, center, leaves_of(graph, center)) for center in graph.incoming
    )

    matched = graph.incoming.keys() | graph.outgoing.keys()

    return PCQResult(
        overlap_table=overlap_table,
        components=components,
        unmatched_ground_truth_segments=frozenset(
            overlap_table.label_of(node) for node in overlap_table.ground_truth_nodes - matched
        ),
        unmatched_prediction_segments=frozenset(
            overlap_table.label_of(node) for node in overlap_table.prediction_nodes - matched
        ),
    )


def evaluate_pcq(ground_truth: GroundTruthMap, prediction: PredictionMap) -> PCQResult:
    """Computes PCQ for a *single class* given two instance label maps where integers
    numbers correspond distinct segments."""

    if ground_truth.void is not None:
        raise NotImplementedError("void regions are not yet supported")

    overlap_table = OverlapTable.from_labels(ground_truth.labels, prediction.labels)
    candidate_graph = construct_candidate_graph(overlap_table)
    disambiguate_bidirectional_edges(overlap_table, candidate_graph)
    remove_paths(overlap_table, candidate_graph)

    return build_result(overlap_table, candidate_graph)


__all__ = [
    "CleanComponent",
    "Component",
    "ComponentType",
    "GroundTruthMap",
    "MergeComponent",
    "OverlapTable",
    "PCQResult",
    "PredictionMap",
    "SegmentId",
    "SegmentLabels",
    "SegmentMask",
    "SplitComponent",
    "evaluate_pcq",
]
