from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Literal, NewType

import numpy as np
import numpy.typing as npt

### Utility Functions


def component_iou(component: Component, overlaps: Overlaps) -> float:
    """Union-IoU: the IoU of the center and the union of all leaves."""

    return overlaps.union_iou(component.center, component.leaves)


### Types

SegmentId = NewType("SegmentId", int)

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


ComponentKind = Literal["clean", "split", "merge"]


@dataclass(frozen=True)
class CleanComponent:
    """One center matched by exactly one leaf."""

    center: SegmentId
    leaf: SegmentId
    kind: Literal["clean"] = "clean"

    @property
    def leaves(self) -> frozenset[SegmentId]:
        return frozenset({self.leaf})


@dataclass(frozen=True)
class SplitComponent:
    """One ground truth center covered by several prediction leaves."""

    center: SegmentId
    leaves: frozenset[SegmentId]
    kind: Literal["split"] = "split"


@dataclass(frozen=True)
class MergeComponent:
    """One prediction center covering several ground truth leaves."""

    center: SegmentId
    leaves: frozenset[SegmentId]
    kind: Literal["merge"] = "merge"


Component = CleanComponent | SplitComponent | MergeComponent


def intersection_counts(
    ground_truth: SegmentLabels, prediction: SegmentLabels
) -> npt.NDArray[np.int64]:
    """counts[g, p] = number of pixels labelled g in ground truth and p in prediction.
    Row and column 0 are background.

    The table is sized by the largest label id, so ids are expected to be dense;
    sparse large ids allocate a correspondingly large dense table.
    """

    num_ground_truth = int(ground_truth.max()) + 1
    num_prediction = int(prediction.max()) + 1

    flat = ground_truth.ravel().astype(np.int64) * num_prediction + prediction.ravel()
    counts = np.bincount(flat, minlength=num_ground_truth * num_prediction)

    return counts.reshape(num_ground_truth, num_prediction)


@dataclass(frozen=True, eq=False)
class Overlaps:
    """Pixel-count contingency table between the two label maps, plus areas.

    Prediction ids are offset by `offset` so ground-truth and prediction ids
    never share an integer; `offset` is larger than every ground-truth id.
    """

    counts: npt.NDArray[np.int64]  # (num_gt + 1, num_pred + 1)
    ground_truth_area: npt.NDArray[np.int64]  # counts.sum(axis=1)
    prediction_area: npt.NDArray[np.int64]  # counts.sum(axis=0)
    offset: int  # prediction id = raw label + offset

    def area(self, segment: SegmentId) -> int:
        if segment >= self.offset:
            return int(self.prediction_area[segment - self.offset])
        return int(self.ground_truth_area[segment])

    def _pair_count(self, a: SegmentId, b: SegmentId) -> int:
        """counts entry for a ground-truth / prediction pair, in either order."""

        if (a >= self.offset) == (b >= self.offset):
            raise ValueError(f"expected one ground-truth and one prediction id, got {a} and {b}")

        if a >= self.offset:
            return int(self.counts[b, a - self.offset])
        return int(self.counts[a, b - self.offset])

    def union_iou(self, center: SegmentId, leaves: Iterable[SegmentId]) -> float:
        """IoU of the center against the union of its leaves.

        Leaves are all from the opposite map to the center and are
        non-overlapping, so the union's area and its intersection with the
        center are plain sums over the contingency table.
        """

        leaves_area = 0
        intersection = 0
        for leaf in leaves:
            leaves_area += self.area(leaf)
            intersection += self._pair_count(center, leaf)

        denom = self.area(center) + leaves_area - intersection
        if denom == 0:
            return 0.0
        return intersection / denom


@dataclass
class CandidateGraph:
    """Directed edges leaf -> center, indexed from both ends.

    Invariant: each segment has at most one outgoing edge. Holds because
    segments within a set do not overlap and the threshold is strictly > 0.5,
    so no segment can give more than half its area to two disjoint segments.
    """

    incoming: dict[SegmentId, set[SegmentId]] = field(default_factory=dict)  # center -> leaves
    outgoing: dict[SegmentId, SegmentId] = field(default_factory=dict)  # leaf -> center


@dataclass(frozen=True)
class PCQResult:
    overlaps: Overlaps = field(compare=False)  # lookup table; excluded from result equality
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

        return sum(component_iou(c, self.overlaps) for c in self.components) / self.num_components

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
    def component_counts(self) -> Counter[ComponentKind]:
        return Counter(component.kind for component in self.components)

    @property
    def num_components(self) -> int:
        return len(self.components)

    @property
    def num_unmatched_prediction_segments(self) -> int:
        return len(self.unmatched_prediction_segments)

    @property
    def num_unmatched_ground_truth_segments(self) -> int:
        return len(self.unmatched_ground_truth_segments)


def add_edge(graph: CandidateGraph, leaf: SegmentId, center: SegmentId) -> None:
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


def remove_edge(graph: CandidateGraph, leaf: SegmentId, center: SegmentId) -> None:
    if graph.outgoing.get(leaf) != center:
        raise KeyError(f"edge {leaf} -> {center} is not in the graph")

    del graph.outgoing[leaf]

    leaves = graph.incoming[center]
    leaves.remove(leaf)
    if not leaves:
        del graph.incoming[center]


def remove_outgoing_edge(graph: CandidateGraph, leaf: SegmentId) -> SegmentId | None:
    """Remove the (at most one) edge out of `leaf`, so it stops having a center.
    Returns the former center, or None if there was none.
    """

    center = graph.outgoing.get(leaf)

    if center is None:
        return None

    remove_edge(graph, leaf, center)
    return center


def remove_incoming_edges(graph: CandidateGraph, center: SegmentId) -> frozenset[SegmentId]:
    """Remove every edge pointing at `center`, so it stops being a center."""

    removed = frozenset(graph.incoming.get(center, ()))

    for leaf in removed:
        remove_edge(graph, leaf, center)

    return removed


def degree_in(graph: CandidateGraph, segment: SegmentId) -> int:
    return len(graph.incoming.get(segment, ()))


def degree_out(graph: CandidateGraph, segment: SegmentId) -> int:
    return 1 if segment in graph.outgoing else 0


def center_of(graph: CandidateGraph, segment: SegmentId) -> SegmentId | None:
    return graph.outgoing.get(segment)


def leaves_of(graph: CandidateGraph, segment: SegmentId) -> frozenset[SegmentId]:
    return frozenset(graph.incoming.get(segment, ()))


def larger_segment(overlaps: Overlaps, first: SegmentId, second: SegmentId) -> SegmentId:
    """The larger of the two segments by area. Ties go to `first`."""

    return first if overlaps.area(first) >= overlaps.area(second) else second


def make_component(
    center: SegmentId,
    leaves: frozenset[SegmentId],
    offset: int,
) -> Component:
    """The single place components are built, so `kind` cannot disagree
    with the shape of the data it describes.
    """

    if not leaves:
        raise ValueError(f"segment {center} is a center with no leaves")

    if len(leaves) == 1:
        return CleanComponent(center=center, leaf=next(iter(leaves)))

    if center >= offset:
        return MergeComponent(center=center, leaves=leaves)

    return SplitComponent(center=center, leaves=leaves)


def build_result(
    overlaps: Overlaps,
    graph: CandidateGraph,
    ground_truth_ids: frozenset[SegmentId],
    prediction_ids: frozenset[SegmentId],
) -> PCQResult:
    """Read components and unmatched segments off a path-free graph."""

    # Regression guard, not a runtime risk: every step only removes edges, so degrees
    # are monotone and a non-conflicted segment can never become both a center and a leaf.
    path_segments = graph.incoming.keys() & graph.outgoing.keys()
    if path_segments:
        raise ValueError(f"graph still contains path segments (center and leaf): {path_segments}")

    components = frozenset(
        make_component(center, leaves_of(graph, center), overlaps.offset)
        for center in graph.incoming
    )

    matched = graph.incoming.keys() | graph.outgoing.keys()

    return PCQResult(
        overlaps=overlaps,
        components=components,
        unmatched_ground_truth_segments=ground_truth_ids - matched,
        unmatched_prediction_segments=prediction_ids - matched,
    )


def evaluate_pcq(ground_truth: GroundTruthMap, prediction: PredictionMap) -> PCQResult:
    """Computes PCQ for a *single class* given two instance label maps where integers
    numbers correspond distinct segments."""

    if ground_truth.void is not None:
        raise NotImplementedError("void regions are not yet supported")

    if ground_truth.labels.shape != prediction.labels.shape:
        raise ValueError(
            f"ground truth shape {ground_truth.labels.shape} != "
            f"prediction shape {prediction.labels.shape}"
        )

    if ground_truth.labels.min() < 0 or prediction.labels.min() < 0:
        raise ValueError("labels must be non-negative (0 = background, > 0 = segment id)")

    # Pixel-count contingency table; every overlap, area and union-IoU below is a
    # sum over it. Prediction ids are offset past every ground-truth id so the
    # two sets never share an integer in the graph.
    counts = intersection_counts(ground_truth.labels, prediction.labels)
    offset = counts.shape[0]
    overlaps = Overlaps(counts, counts.sum(axis=1), counts.sum(axis=0), offset)

    ground_truth_ids = frozenset(
        SegmentId(g) for g in range(1, counts.shape[0]) if overlaps.ground_truth_area[g] > 0
    )
    prediction_ids = frozenset(
        SegmentId(p + offset) for p in range(1, counts.shape[1]) if overlaps.prediction_area[p] > 0
    )

    # 1. Construct directed center candidates graph. over_ground_truth[g, p] = |g ∩ p| /
    # |g| and over_prediction[g, p] = |g ∩ p| / |p|; an edge exists where a ratio > 0.5.
    # The `where=` guard replaces a per-pair zero-area check (a zero-area segment can
    # never exceed the threshold, so it produces no edges).
    candidate_graph = CandidateGraph()

    inner = counts[1:, 1:]
    over_ground_truth = np.divide(
        inner,
        overlaps.ground_truth_area[1:, None],
        out=np.zeros(inner.shape),
        where=overlaps.ground_truth_area[1:, None] > 0,
    )
    over_prediction = np.divide(
        inner,
        overlaps.prediction_area[None, 1:],
        out=np.zeros(inner.shape),
        where=overlaps.prediction_area[None, 1:] > 0,
    )

    for row, column in np.argwhere(over_ground_truth > 0.5):
        add_edge(candidate_graph, SegmentId(int(row) + 1), SegmentId(int(column) + 1 + offset))

    for row, column in np.argwhere(over_prediction > 0.5):
        add_edge(candidate_graph, SegmentId(int(column) + 1 + offset), SegmentId(int(row) + 1))

    # bidirectional edges are disambiguated in step 2
    bidirectional_edges: set[tuple[SegmentId, SegmentId]] = {
        (SegmentId(int(row) + 1), SegmentId(int(column) + 1 + offset))
        for row, column in np.argwhere((over_ground_truth > 0.5) & (over_prediction > 0.5))
    }

    # 2. Disambiguate bidirectional edges by definig center
    # Each segment can be either a center or a leaf - never both
    # (Double counting segments forbidden)
    for ground_truth_segment, prediction_segment in bidirectional_edges:
        ground_truth_degree = degree_in(candidate_graph, ground_truth_segment)
        prediction_degree = degree_in(candidate_graph, prediction_segment)

        if ground_truth_degree > 1 and prediction_degree == 1:
            # The ground truth already centers several leaves, the prediction
            # only this one -> the ground truth wins the center role.
            center = ground_truth_segment
        elif prediction_degree > 1 and ground_truth_degree == 1:
            center = prediction_segment
        else:
            # Either a clean 1:1 match or both center several leaves. Break by area;
            # exact ties resolve to the ground truth (larger_segment favours `first`).
            center = larger_segment(overlaps, ground_truth_segment, prediction_segment)

        # `center` keeps its incoming edges; dropping its outgoing edge is what
        # stops it from also being a leaf.
        remove_outgoing_edge(candidate_graph, center)

    # 3. Remove paths
    # All segments which belong to a path are conflicting with the PCQ invariant
    conflicted_segments = [
        segment
        for segment in ground_truth_ids.union(prediction_ids)
        if degree_in(candidate_graph, segment) >= 1 and degree_out(candidate_graph, segment) == 1
    ]
    # Resolve the segments with the most leaves at stake first; order matters because
    # resolving one changes the leaves a later one sees (chains of three or more).
    order = sorted(conflicted_segments, key=lambda s: degree_in(candidate_graph, s), reverse=True)
    for seg in order:
        if degree_in(candidate_graph, seg) == 0 or degree_out(candidate_graph, seg) == 0:
            continue  # solved by an earlier step
        seg_center = center_of(candidate_graph, seg)
        if seg_center is None:
            continue
        seg_leaf_candidates = leaves_of(candidate_graph, seg)
        other_leaves = leaves_of(candidate_graph, seg_center) - {seg}

        # Both branches change PCQ = Σ IoU / (N + ½FP + ½FN); pick the larger local
        # ratio (cross-multiplied to avoid dividing). Greedy: comparing local ratios
        # equals maximising PCQ only when this component is the whole image, i.e. the
        # rest of the graph contributes nothing to the global ratio.
        orphaned = sum(1 for leaf in seg_leaf_candidates if degree_in(candidate_graph, leaf) == 0)

        # merge: fold seg into seg_center (one component); seg's own pure leaves become
        # unmatched.
        merge_numerator = overlaps.union_iou(seg_center, other_leaves | {seg})
        merge_denominator = 1 + 0.5 * orphaned

        # split: seg keeps its leaves as its own component; seg_center keeps the rest.
        split_numerator = overlaps.union_iou(seg_center, other_leaves) + overlaps.union_iou(
            seg, seg_leaf_candidates
        )
        if other_leaves:
            split_denominator = 2.0
        elif degree_out(candidate_graph, seg_center) == 1:
            split_denominator = 1.0  # seg_center stays matched as a leaf elsewhere
        else:
            split_denominator = 1.5  # seg_center loses its last leaf -> unmatched

        if split_numerator * merge_denominator > merge_numerator * split_denominator:
            remove_outgoing_edge(candidate_graph, seg)  # seg stays a center
        else:
            remove_incoming_edges(candidate_graph, seg)  # seg stays a leaf

    # 4. Construct Result
    return build_result(overlaps, candidate_graph, ground_truth_ids, prediction_ids)


__all__ = [
    "CleanComponent",
    "Component",
    "ComponentKind",
    "GroundTruthMap",
    "MergeComponent",
    "Overlaps",
    "PCQResult",
    "PredictionMap",
    "SegmentId",
    "SegmentLabels",
    "SegmentMask",
    "SplitComponent",
    "evaluate_pcq",
]
