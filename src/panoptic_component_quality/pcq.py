import operator
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property, reduce
from typing import Literal, NewType, cast

import numpy as np
import numpy.typing as npt

### Utility Functions

def IoU(a: SegmentMask, b: SegmentMask) -> float:
    """Intersection over Union. If union is empty, return 0."""

    union_count = np.count_nonzero(a | b)

    if union_count == 0:
        return 0.0

    return np.count_nonzero(a & b) / union_count


def intersection_over_first(a: SegmentMask, b: SegmentMask) -> float:
    """Intersection over first segment. If first segment is empty, return 0."""

    if np.count_nonzero(a) == 0:
        return 0

    return np.count_nonzero(a & b) / np.count_nonzero(a)


def union(segments: Iterable[SegmentMask]) -> SegmentMask:
    """Union of all segments. Raises ValueError if `segments` is empty."""

    iterator = iter(segments)
    first = next(iterator, None)

    if first is None:
        raise ValueError("union of no segments is undefined (unknown shape)")

    return reduce(operator.ior, iterator, first.copy())


def component_iou(component: Component, masks: SegmentMasks) -> float:
    """Union-IoU: the IoU of the center and the union of all leaves."""

    return IoU(masks[component.center], masks.union(component.leaves))


### Types

SegmentId = NewType("SegmentId", int)

SegmentMask = npt.NDArray[np.bool_]  # binary mask


@dataclass(frozen=True)
class Edge:
    """Directed and weighted edge pointing towards center."""

    leaf: SegmentId
    center: SegmentId
    weight: float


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


@dataclass(frozen=True)
class SegmentMasks:
    """Pixel data for segments, kept out of the graph so ids stay hashable."""

    shape: tuple[int, ...]
    masks: Mapping[SegmentId, SegmentMask]

    def __getitem__(self, segment: SegmentId) -> SegmentMask:
        return self.masks[segment]

    def union(self, segments: Iterable[SegmentId]) -> SegmentMask:
        masks = [self[segment] for segment in segments]

        if not masks:
            return np.zeros(self.shape, dtype=np.bool_)

        return union(masks)


@dataclass
class CandidateGraph:
    """Directed edges leaf -> center, indexed from both ends.

    Invariant: each segment has at most one outgoing edge. Holds because
    segments within a set do not overlap and the threshold is strictly > 0.5,
    so no segment can give more than half its area to two disjoint segments.
    """

    incoming: dict[SegmentId, set[Edge]] = field(default_factory=dict)  # by center
    outgoing: dict[SegmentId, Edge] = field(default_factory=dict)  # by leaf


@dataclass(frozen=True)
class PCQResult:
    masks: SegmentMasks
    components: frozenset[Component]
    unmatched_prediction_segments: frozenset[SegmentId]
    unmatched_ground_truth_segments: frozenset[SegmentId]

    ### Metric

    @cached_property
    def pcq(self) -> float:
        return self.sq * self.rq

    @cached_property
    def sq(self) -> float:
        """Average IoU of components."""

        return reduce(lambda acc, component: acc + component_iou(component, self.masks), self.components, 0) / self.num_components

    @cached_property
    def rq(self) -> float:
        """#components over #components + 0.5 #FP + 0.5 #FN"""

        return self.num_components / (self.num_components + 0.5 * self.num_unmatched_prediction_segments + self.num_unmatched_ground_truth_segments)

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

    ### Split/Merge Edges

    @property
    def num_extra_split_edges(self):
        return len(self.components)

    @property
    def num_extra_merge_edges(self):
        return len(self.components)


def add_edge(graph: CandidateGraph, edge: Edge) -> None:
    existing = graph.outgoing.get(edge.leaf)
    if existing is not None:
        raise ValueError(
            f"segment {edge.leaf} already has center {existing.center}, "
            f"cannot also point at {edge.center}"
        )

    graph.outgoing[edge.leaf] = edge
    graph.incoming.setdefault(edge.center, set()).add(edge)


def remove_edge(graph: CandidateGraph, edge: Edge) -> None:
    if graph.outgoing.get(edge.leaf) != edge:
        raise KeyError(f"edge {edge.leaf} -> {edge.center} is not in the graph")

    del graph.outgoing[edge.leaf]

    centers = graph.incoming[edge.center]
    centers.remove(edge)
    if not centers:
        del graph.incoming[edge.center]


def remove_outgoing_edge(graph: CandidateGraph, leaf: SegmentId) -> Edge | None:
    """Remove the (at most one) edge out of `leaf`, so it stops having a center.
    Returns the removed edge, or None if there was none.
    """

    edge = graph.outgoing.get(leaf)

    if edge is None:
        return None

    remove_edge(graph, edge)
    return edge


def remove_incoming_edges(graph: CandidateGraph, center: SegmentId) -> frozenset[Edge]:
    """Remove every edge pointing at `center`, so it stops being a center."""

    removed = frozenset(graph.incoming.get(center, ()))

    for edge in removed:
        remove_edge(graph, edge)

    return removed


def degree_in(graph: CandidateGraph, segment: SegmentId) -> int:
    return len(graph.incoming.get(segment, ()))


def degree_out(graph: CandidateGraph, segment: SegmentId) -> int:
    return 1 if segment in graph.outgoing else 0


def center_of(graph: CandidateGraph, segment: SegmentId) -> SegmentId | None:
    edge = graph.outgoing.get(segment)
    return None if edge is None else edge.center


def leaves_of(graph: CandidateGraph, segment: SegmentId) -> frozenset[SegmentId]:
    return frozenset(edge.leaf for edge in graph.incoming.get(segment, ()))


def larger_segment(masks: SegmentMasks, first: SegmentId, second: SegmentId) -> SegmentId:
    """The larger of the two segments by area. Ties go to `first`."""

    if np.count_nonzero(masks[first]) >= np.count_nonzero(masks[second]):
        return first
    else:
        return second


def make_component(
    center: SegmentId,
    leaves: frozenset[SegmentId],
    prediction_ids: frozenset[SegmentId],
) -> Component:
    """The single place components are built, so `kind` cannot disagree
    with the shape of the data it describes.
    """

    if not leaves:
        raise ValueError(f"segment {center} is a center with no leaves")

    if len(leaves) == 1:
        return CleanComponent(center=center, leaf=next(iter(leaves)))

    if center in prediction_ids:
        return MergeComponent(center=center, leaves=leaves)

    return SplitComponent(center=center, leaves=leaves)


def build_result(
    masks: SegmentMasks,
    graph: CandidateGraph,
    ground_truth_ids: frozenset[SegmentId],
    prediction_ids: frozenset[SegmentId],
) -> PCQResult:
    """Read components and unmatched segments off a path-free graph."""

    components = frozenset(
        make_component(center, leaves_of(graph, center), prediction_ids)
        for center in graph.incoming
    )

    matched = graph.incoming.keys() | graph.outgoing.keys()

    return PCQResult(
        masks=masks,
        components=components,
        unmatched_ground_truth_segments=ground_truth_ids - matched,
        unmatched_prediction_segments=prediction_ids - matched,
    )


def evaluate_pcq(
    masks: SegmentMasks,
    ground_truth_ids: frozenset[SegmentId],
    prediction_ids: frozenset[SegmentId],
) -> PCQResult:
    """Computes PCQ for a *single class* given two instance label maps where integers numbers correspond distinct segments."""

    # 1. Construct directed & weighted center candidates graph
    candidate_graph = CandidateGraph()
    # We store bidirectional edges already here to disambiguate in step 2
    bidirectional_edges: set[tuple[SegmentId, SegmentId]] = set()

    # non-overlap property -> there cannot be edges between segments within the same set
    for g in ground_truth_ids:
        for p in prediction_ids:  # O(n^2)
            IoG = intersection_over_first(masks[g], masks[p])
            if IoG > 0.5:
                add_edge(candidate_graph, Edge(g, p, IoG))

            IoP = intersection_over_first(masks[p], masks[g])
            if IoP > 0.5:
                add_edge(candidate_graph, Edge(p, g, IoP))

            if IoP > 0.5 and IoG > 0.5:
                bidirectional_edges.add((g, p))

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
            # Either a clean 1:1 match or both center several leaves.
            # Break by area: the larger segment becomes the center.
            # This can be globally suboptimal.
            center = larger_segment(masks, ground_truth_segment, prediction_segment)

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
    for seg in sorted(conflicted_segments, key=lambda x: np.count_nonzero(x)):  # reverse?
        if degree_in(candidate_graph, seg) == 0 or degree_out(candidate_graph, seg) == 0:
            continue  # solved by an earlier step
        seg_center = cast(SegmentId, center_of(candidate_graph, seg))  # can this throw?
        seg_leaf_candidates = leaves_of(candidate_graph, seg)
        seg_center_leaf_candidates = leaves_of(candidate_graph, seg_center)
        leaf_IoU = IoU(masks[seg_center], masks.union(seg_center_leaf_candidates) | masks[seg])
        center_IoU = IoU(masks[seg_center], masks.union(seg_center_leaf_candidates)) + IoU(
            masks[seg], masks.union(seg_leaf_candidates)
        )

        if center_IoU > leaf_IoU:
            remove_outgoing_edge(candidate_graph, seg)
        else:
            remove_incoming_edges(candidate_graph, seg)

    # 4. Construct Result
    return build_result(masks, candidate_graph, ground_truth_ids, prediction_ids)


__all__ = [
    "CleanComponent",
    "Component",
    "ComponentKind",
    "Edge",
    "MergeComponent",
    "PCQResult",
    "SegmentId",
    "SegmentMask",
    "SegmentMasks",
    "SplitComponent",
    "evaluate_pcq",
]
