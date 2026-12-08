from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import chain, combinations
from types import MappingProxyType
from typing import Literal, NewType, get_args

import numpy as np
import numpy.typing as npt

### Types

# a label as it appears in its own label map
SegmentId = NewType("SegmentId", int)

# internal graph id: ground-truth dense index, or prediction dense index + offset
NodeId = NewType("NodeId", int)

SegmentMask = npt.NDArray[np.bool_]  # binary mask

SegmentLabels = npt.NDArray[np.int32]  # 0 = background, > 0 = segment id

type EdgeSet = set[tuple[NodeId, NodeId]]

type JSON = dict[str, JSON] | list[JSON] | str | int | float | bool | None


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

    def __str__(self):
        return f"CleanComponent: ground_truth = {self.ground_truth} prediction = {self.prediction}"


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

    def __str__(self):
        predictions = ", ".join(str(prediction) for prediction in sorted(self.predictions))
        return f"SplitComponent: ground_truth = {self.ground_truth} predictions = [{predictions}]"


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

    def __str__(self):
        ground_truths = ", ".join(str(ground_truth) for ground_truth in sorted(self.ground_truths))
        return f"MergeComponent: ground_truths = [{ground_truths}] prediction = {self.prediction}"


Component = CleanComponent | SplitComponent | MergeComponent


def validate_label_maps(ground_truth: SegmentLabels, prediction: SegmentLabels) -> None:
    """Shared preconditions for a ground-truth / prediction label-map pair."""

    if ground_truth.shape != prediction.shape:
        raise ValueError(
            f"ground truth shape {ground_truth.shape} != prediction shape {prediction.shape}"
        )

    if ground_truth.size == 0:
        raise ValueError("label maps must be non-empty")

    if ground_truth.min() < 0 or prediction.min() < 0:
        raise ValueError("labels must be non-negative (0 = background, > 0 = segment id)")


def compact_labels(labels: SegmentLabels) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.int32]]:
    """Map arbitrary non-negative labels to dense indices, reserving index 0 for background.

    Returns the index map (same shape as `labels`) and the sorted original ids, where
    `ids[i]` is the original label of dense index `i` and `ids[0] == 0`. Indexing the
    contingency table by dense indices means sparse large labels never allocate a
    correspondingly large dense table.
    """

    ids = np.unique(labels)
    if ids[0] != 0:
        ids = np.concatenate((np.array([0], dtype=ids.dtype), ids))
    return np.searchsorted(ids, labels), ids


def intersection_counts(
    ground_truth_index: npt.NDArray[np.intp],
    prediction_index: npt.NDArray[np.intp],
    num_ground_truth: int,
    num_prediction: int,
) -> npt.NDArray[np.int64]:
    """counts[g, p] = the area of the intersection of ground-truth segment g and
    predicted segment p, with g and p the dense indices from `compact_labels`.
    Row and column 0 are background.

    counts.sum(axis=1) gives each ground-truth segment's total area.
    counts.sum(axis=0) gives each predicted segment's total area.
    IoU for any pair is counts[g, p] / (area_gt[g] + area_pred[p] - counts[g, p])
    """

    flat = ground_truth_index.ravel().astype(np.int64) * num_prediction + prediction_index.ravel()
    counts = np.bincount(flat, minlength=num_ground_truth * num_prediction)

    return counts.reshape(num_ground_truth, num_prediction)


def void_overlap_counts(
    void: SegmentMask, prediction_index: npt.NDArray[np.intp], num_prediction: int
) -> npt.NDArray[np.int64]:
    """overlap[p] = the area of predicted segment p (a dense index) that falls in the
    ground-truth void. Index 0 is background.

    Discounted from the IoU union so void pixels never penalise a prediction, and used
    to drop an unmatched prediction that lies mostly in the void.
    """

    if void.shape != prediction_index.shape:
        raise ValueError(f"void shape {void.shape} != prediction shape {prediction_index.shape}")
    if void.dtype != np.bool_:
        raise ValueError(f"void mask must be boolean, got dtype {void.dtype}")

    return np.bincount(prediction_index[void], minlength=num_prediction).astype(np.int64)


def dense_indices(
    ids: npt.NDArray[np.int32], segment_ids: Iterable[SegmentId]
) -> npt.NDArray[np.intp]:
    """Dense indices of `segment_ids` within the sorted `ids`; raises on an id not present,
    or on 0, since background is not a segment id.

    `searchsorted` alone would return an insertion point for a missing id and silently read
    the wrong segment, so each result is checked against the id it actually landed on. 0 is
    rejected up front because it is always present in `ids` as background. The range check
    runs first, because `ids[indices]` would otherwise go out of bounds for an id larger
    than everything in the map.
    """

    requested = np.asarray(list(segment_ids), dtype=np.int64)
    indices = np.searchsorted(ids, requested)
    found = (indices < len(ids)) & (requested != 0)
    found[found] = ids[indices[found]] == requested[found]
    if not found.all():
        raise KeyError(
            f"segment ids not in this map (0 is background, not a segment): "
            f"{requested[~found].tolist()}"
        )
    return indices


@dataclass(frozen=True, eq=False)
class OverlapTable:
    """Pixel-count contingency table between a ground-truth and a prediction label map.

    Labels are compacted to dense indices (via `compact_labels`), so `counts` is indexed
    by index, not by the original segment id. `ground_truth_ids` and `prediction_ids` map
    each index back to its original id (index 0 is background on both). Prediction indices
    are offset by `offset` as graph nodes so ground-truth and prediction never share an
    integer; `offset` is larger than every ground-truth index.
    """

    counts: npt.NDArray[np.int64]  # (num_gt + 1, num_pred + 1), indexed by dense index
    void_overlap: npt.NDArray[np.int64]  # (num_pred + 1,), void ∩ prediction per pred index
    ground_truth_ids: npt.NDArray[np.int32]  # (num_gt + 1,), index -> original id, [0] == 0
    prediction_ids: npt.NDArray[np.int32]  # (num_pred + 1,), index -> original id, [0] == 0

    @classmethod
    def from_labels(
        cls,
        ground_truth: SegmentLabels,
        prediction: SegmentLabels,
        void: SegmentMask | None = None,
    ) -> OverlapTable:
        validate_label_maps(ground_truth, prediction)

        ground_truth_index, ground_truth_ids = compact_labels(ground_truth)
        prediction_index, prediction_ids = compact_labels(prediction)

        counts = intersection_counts(
            ground_truth_index, prediction_index, len(ground_truth_ids), len(prediction_ids)
        )
        counts.flags.writeable = False  # cached areas below must not go stale

        if void is None:
            void_overlap = np.zeros(counts.shape[1], dtype=np.int64)
        else:
            void_overlap = void_overlap_counts(void, prediction_index, counts.shape[1])
            if np.any(void & (ground_truth > 0)):
                raise ValueError("void mask overlaps labelled ground-truth segments")
        void_overlap.flags.writeable = False

        return cls(counts, void_overlap, ground_truth_ids, prediction_ids)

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

        indices = np.flatnonzero(self.ground_truth_area[1:] > 0) + 1
        return frozenset(self.ground_truth_node(int(index)) for index in indices)

    @cached_property
    def prediction_nodes(self) -> frozenset[NodeId]:
        """Every non-empty prediction segment, as graph nodes."""

        indices = np.flatnonzero(self.prediction_area[1:] > 0) + 1
        return frozenset(self.prediction_node(int(index)) for index in indices)

    ### Node encoding: the only place that knows how indices map to graph nodes

    def ground_truth_node(self, index: int) -> NodeId:
        return NodeId(index)

    def prediction_node(self, index: int) -> NodeId:
        return NodeId(index + self.offset)

    def is_prediction(self, node: NodeId) -> bool:
        return node >= self.offset

    def index_of(self, node: NodeId) -> int:
        """The dense index a node refers to within its own map."""

        return node - self.offset if self.is_prediction(node) else node

    def label_of(self, node: NodeId) -> SegmentId:
        """The original segment id a node refers to, for user-facing results."""

        index = self.index_of(node)
        ids = self.prediction_ids if self.is_prediction(node) else self.ground_truth_ids
        return SegmentId(int(ids[index]))

    def name_of(self, node: NodeId) -> str:
        """A user-facing name for a node: its side and its original label."""

        side = "p" if self.is_prediction(node) else "g"
        return f"{side}_{self.label_of(node)}"

    ### Lookups

    def area(self, node: NodeId) -> int:
        index = self.index_of(node)
        if self.is_prediction(node):
            return int(self.prediction_area[index])
        return int(self.ground_truth_area[index])

    def prediction_mostly_void(self, node: NodeId) -> bool:
        """Whether over half of a prediction segment's area falls in the ground-truth void.
        Such an unmatched prediction is ignored rather than charged as a false positive.
        """

        index = self.index_of(node)
        area = int(self.prediction_area[index])
        return area > 0 and int(self.void_overlap[index]) > 0.5 * area

    def union_iou(
        self, ground_truths: Iterable[SegmentId], predictions: Iterable[SegmentId]
    ) -> float:
        """IoU of the union of `ground_truths` and the union of `predictions`, given as
        original segment ids. Raises KeyError if an id is not in this table.

        Segments within one map do not overlap, so both union areas and their
        intersection are plain sums over the contingency table. The part of the
        predictions that falls in the ground-truth void is removed from the union,
        so void pixels never penalise a prediction.
        """

        return self.index_union_iou(
            dense_indices(self.ground_truth_ids, ground_truths),
            dense_indices(self.prediction_ids, predictions),
        )

    def index_union_counts(
        self,
        ground_truth_index: npt.NDArray[np.intp],
        prediction_index: npt.NDArray[np.intp],
    ) -> tuple[int, int]:
        """(intersection, union) pixel counts for dense indices into this table; the shared
        numeric core of every IoU.

        Indices must come from this table (via `index_of` or `dense_indices`); it does no
        validation, and a negative index would wrap around to the wrong segment.
        """

        intersection = int(self.counts[np.ix_(ground_truth_index, prediction_index)].sum())
        void = int(self.void_overlap[prediction_index].sum())
        union = (
            int(self.ground_truth_area[ground_truth_index].sum())
            + int(self.prediction_area[prediction_index].sum())
            - intersection
            - void
        )
        return intersection, union

    def index_union_iou(
        self,
        ground_truth_index: npt.NDArray[np.intp],
        prediction_index: npt.NDArray[np.intp],
    ) -> float:
        """union_iou for dense indices into this table, with the same preconditions as
        `index_union_counts`.
        """

        intersection, union = self.index_union_counts(ground_truth_index, prediction_index)
        if union == 0:
            return 0.0
        return intersection / union

    def node_union_iou(self, center: NodeId, leaves: Iterable[NodeId]) -> float:
        """union_iou for a center and its leaves given as graph nodes."""

        nodes = [center, *leaves]

        if any(self.is_prediction(node) == self.is_prediction(center) for node in nodes[1:]):
            raise ValueError("leaves must all be on the opposite side from the center")

        return self.index_union_iou(
            np.array(
                [self.index_of(node) for node in nodes if not self.is_prediction(node)],
                dtype=np.intp,
            ),
            np.array(
                [self.index_of(node) for node in nodes if self.is_prediction(node)],
                dtype=np.intp,
            ),
        )

    def __str__(self) -> str:
        header = ["gt\\pred", *(str(int(label)) for label in self.prediction_ids)]
        rows = [
            [str(int(self.ground_truth_ids[index])), *(str(count) for count in row)]
            for index, row in enumerate(self.counts.tolist())
        ]
        table = [header, *rows]
        widths = [max(len(cell) for cell in column) for column in zip(*table, strict=True)]
        return "\n".join(
            "  ".join(cell.rjust(width) for cell, width in zip(row, widths, strict=True))
            for row in table
        )


@dataclass
class CandidateGraph:
    """Directed edges leaf -> center, indexed from both ends.

    Invariant: each node has at most one outgoing edge. Holds because segments
    within a map do not overlap and the threshold is strictly > 0.5, so no segment
    can give more than half its area to two disjoint segments.

    The same threshold makes area strictly increase along every chain u -> v -> w
    with u != w: v holds over half of u and gives over half of itself to w, and u and
    w are disjoint, so |v| > |u|. The only cycles are therefore bidirectional pairs,
    and each connected component is an in-tree whose root is either one node without
    an outgoing edge or one bidirectional pair. `select_star_forest` and
    `select_root_stars` rely on this.

    The two indices must agree, so `add_edge` is the only operation that writes to
    the fields.
    """

    incoming: dict[NodeId, set[NodeId]] = field(default_factory=dict)  # center -> leaves
    outgoing: dict[NodeId, NodeId] = field(default_factory=dict)  # leaf -> center

    @classmethod
    def from_edges(cls, edges: Iterable[tuple[NodeId, NodeId]]) -> CandidateGraph:
        """A graph holding exactly `edges`, each given as (leaf, center)."""

        graph = cls()
        for leaf, center in edges:
            graph.add_edge(leaf, center)
        return graph

    ### Queries

    def leaves_of(self, node: NodeId) -> frozenset[NodeId]:
        return frozenset(self.incoming.get(node, ()))

    @property
    def path_nodes(self) -> set[NodeId]:
        """Nodes that are both a center and a leaf: the StarPQ invariant violations.

        Neither `select_star_forest` nor `select_root_stars` produces one; `build_result`
        asserts there are none.
        """

        return self.incoming.keys() & self.outgoing.keys()

    @property
    def matched_nodes(self) -> set[NodeId]:
        """Nodes touching at least one edge, i.e. belonging to some component."""

        return self.incoming.keys() | self.outgoing.keys()

    ### Mutation

    def add_edge(self, leaf: NodeId, center: NodeId) -> None:
        """Point `leaf` at `center`.

        The ValueError is unreachable for label-map inputs: segments within a map
        cannot overlap, so none can give more than half its area to two of them. It
        guards a hand-built graph, not this pipeline.
        """

        existing = self.outgoing.get(leaf)
        if existing is not None:
            raise ValueError(
                f"node {leaf} already has center {existing}, cannot also point at {center}"
            )

        self.outgoing[leaf] = center
        self.incoming.setdefault(center, set()).add(leaf)


def freeze_instance_lambdas(
    ground_truth_ids: npt.NDArray[np.int32], lambdas: Mapping[SegmentId, float]
) -> Mapping[SegmentId, float]:
    """A read-only copy of per-instance lambdas, keyed by ground-truth segment id.

    Raises KeyError for an id that is not a ground-truth segment (see `dense_indices`),
    so a lambda meant for another map cannot be ignored silently.
    """

    frozen = {SegmentId(int(label)): float(value) for label, value in lambdas.items()}
    dense_indices(ground_truth_ids, frozen)
    return MappingProxyType(frozen)


@dataclass(frozen=True)
class StarPQResult:
    overlap_table: OverlapTable = field(
        compare=False
    )  # lookup table; excluded from result equality
    components: frozenset[Component]
    unmatched_prediction_segments: frozenset[SegmentId]
    unmatched_ground_truth_segments: frozenset[SegmentId]
    lambda_merge: float
    lambda_split: float
    star_threshold: float
    # Overrides of the two lambdas above for single ground-truth segments, by segment id.
    # Compared, but left out of the hash, because a mapping is unhashable.
    instance_lambda_merge: Mapping[SegmentId, float] = field(default_factory=dict, hash=False)
    instance_lambda_split: Mapping[SegmentId, float] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        # Read-only copies, so the cached FP and FN cannot go stale.
        ground_truth_ids = self.overlap_table.ground_truth_ids
        object.__setattr__(
            self,
            "instance_lambda_merge",
            freeze_instance_lambdas(ground_truth_ids, self.instance_lambda_merge),
        )
        object.__setattr__(
            self,
            "instance_lambda_split",
            freeze_instance_lambdas(ground_truth_ids, self.instance_lambda_split),
        )

    ### Metric

    @cached_property
    def StarPQ(self) -> float:
        return self.sq * self.rq

    @cached_property
    def sq(self) -> float:
        """iou_sum / #components; 1 for empty-vs-empty, 0 when only FP/FN exist."""

        if not self.components:
            has_segments = bool(
                self.unmatched_prediction_segments or self.unmatched_ground_truth_segments
            )
            return 0.0 if has_segments else 1.0

        return self.iou_sum / self.num_components

    @cached_property
    def component_ious(self) -> dict[Component, float]:
        return {
            component: self.overlap_table.union_iou(
                component.ground_truth_segments, component.prediction_segments
            )
            for component in self.components
        }

    @cached_property
    def iou_sum(self) -> float:
        return sum(self.component_ious.values())

    @cached_property
    def rq(self) -> float:
        """#components over #components + 0.5 x #FP + 0.5 x #FN; 1 for empty-vs-empty.

        Component-anchored: each clean/split/merge group counts as one component,
        regardless of how many segments it contains. Extra segments of splits and
        merges are charged to FP/FN via lambda_split/lambda_merge rather than to TP.
        An instance lambda replaces the global one for the ground-truth segment it names.

        Without instance lambdas, `TP + FN` partitions the ground-truth segments iff
        lambda_merge == 1, and `TP + FP` partitions the prediction segments iff
        lambda_split == 1. At lambda_split == lambda_merge == 1 the denominator reduces to
        0.5 x (#predictions + #ground truths) and is independent of the assignment,
        which is the setting directly comparable to panoptic quality.
        """

        denominator = self.TP + 0.5 * self.FP + 0.5 * self.FN

        if denominator == 0:
            return 1.0

        return self.num_components / denominator

    @cached_property
    def TP(self) -> float:
        """One per component, independent of its cardinality and of either lambda."""
        return self.num_components

    def lambda_split_of(self, ground_truth: SegmentId) -> float:
        """lambda_split of one ground-truth segment: its instance value, else the global one."""
        return self.instance_lambda_split.get(ground_truth, self.lambda_split)

    def lambda_merge_of(self, ground_truth: SegmentId) -> float:
        """lambda_merge of one ground-truth segment: its instance value, else the global one."""
        return self.instance_lambda_merge.get(ground_truth, self.lambda_merge)

    @cached_property
    def FP(self) -> float:
        """Unmatched predictions, plus the extra predictions of every split, weighted by the
        lambda_split of the split's ground truth.

        lambda_split = 1 -> extra split predictions counted as FP; TP + FP partitions P
        lambda_split = 0 -> extra split predictions forgiven; they appear in no term
        """
        return self.num_unmatched_prediction_segments + sum(
            self.lambda_split_of(split.ground_truth) * (len(split.predictions) - 1)
            for split in self.components_by_type(SplitComponent)
        )

    @cached_property
    def FN(self) -> float:
        """Unmatched ground truths, plus the extra ground truths of every merge, each
        weighted by its own lambda_merge. The ground truth with the smallest lambda_merge is
        the one the merge's TP accounts for, so it is not charged. A merge is therefore only
        forgiven among ground truths that all carry a low lambda_merge.

        lambda_merge = 1 -> extra merge references counted as FN; TP + FN partitions G
        lambda_merge = 0 -> extra merge references forgiven; they appear in no term
        """
        return self.num_unmatched_ground_truth_segments + sum(
            sum(sorted(self.lambda_merge_of(label) for label in merge.ground_truths)[1:])
            for merge in self.components_by_type(MergeComponent)
        )

    ### Components

    @cached_property
    def component_counts(self) -> dict[ComponentType, int]:
        return {
            component_type: sum(1 for c in self.components if c.type == component_type)
            for component_type in get_args(ComponentType)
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

    def components_by_type[ComponentT: Component](
        self, component_type: type[ComponentT]
    ) -> frozenset[ComponentT]:
        return frozenset(c for c in self.components if isinstance(c, component_type))

    @property
    def num_split_edges(self) -> int:
        return sum(len(split.predictions) for split in self.components_by_type(SplitComponent))

    @property
    def num_merge_edges(self) -> int:
        return sum(len(merge.ground_truths) for merge in self.components_by_type(MergeComponent))

    @property
    def extra_split_edges(self) -> int:
        return self.num_split_edges - self.component_counts["split"]

    @property
    def extra_merge_edges(self) -> int:
        return self.num_merge_edges - self.component_counts["merge"]

    # Utility

    def with_lambdas(
        self,
        *,
        lambda_split: float,
        lambda_merge: float,
        instance_lambda_split: Mapping[SegmentId, float] | None = None,
        instance_lambda_merge: Mapping[SegmentId, float] | None = None,
    ) -> StarPQResult:
        """The same components, rescored. An instance mapping left at None keeps the current
        instance lambdas, and an empty mapping clears them.
        """

        if instance_lambda_split is None:
            instance_lambda_split = self.instance_lambda_split
        if instance_lambda_merge is None:
            instance_lambda_merge = self.instance_lambda_merge

        return replace(
            self,
            lambda_split=lambda_split,
            lambda_merge=lambda_merge,
            instance_lambda_split=instance_lambda_split,
            instance_lambda_merge=instance_lambda_merge,
        )

    def __str__(self) -> str:
        counts = ", ".join(
            f"{component_type} = {count}" for component_type, count in self.component_counts.items()
        )
        instance_lambdas = [
            f"instance {name}: "
            + ", ".join(f"{label} = {value:g}" for label, value in sorted(lambdas.items()))
            for name, lambdas in (
                ("λ_split", self.instance_lambda_split),
                ("λ_merge", self.instance_lambda_merge),
            )
            if lambdas
        ]
        return "\n".join(
            [
                f"{self.__repr__()}, "
                f"λ_split = {self.lambda_split:g}, λ_merge = {self.lambda_merge:g}, "
                f"star_threshold = {self.star_threshold:g})",
                *instance_lambdas,
                f"components: {self.num_components} ({counts})",
                f"unmatched ground truth segments: {self.num_unmatched_ground_truth_segments}",
                f"unmatched prediction segments: {self.num_unmatched_prediction_segments}",
            ]
        )

    def __repr__(self) -> str:
        return f"StarPQ = {self.StarPQ:.3f}  (SQ = {self.sq:.3f}, RQ = {self.rq:.3f}"

    def to_json(self) -> dict[str, JSON]:
        return {
            "lambda_merge": self.lambda_merge,
            "lambda_split": self.lambda_split,
            "star_threshold": self.star_threshold,
            "instance_lambda_merge": {
                str(label): value for label, value in sorted(self.instance_lambda_merge.items())
            },
            "instance_lambda_split": {
                str(label): value for label, value in sorted(self.instance_lambda_split.items())
            },
            "StarPQ": self.StarPQ,
            "sq": self.sq,
            "rq": self.rq,
            "TP": self.TP,
            "FP": self.FP,
            "FN": self.FN,
            "iou_sum": self.iou_sum,
            "num_components": self.num_components,
            **{
                f"num_{component_type}_components": count
                for component_type, count in self.component_counts.items()
            },
            "num_unmatched_prediction_segments": self.num_unmatched_prediction_segments,
            "num_unmatched_ground_truth_segments": self.num_unmatched_ground_truth_segments,
            "num_split_edges": self.num_split_edges,
            "num_merge_edges": self.num_merge_edges,
            "extra_split_edges": self.extra_split_edges,
            "extra_merge_edges": self.extra_merge_edges,
        }


def format_report(result: StarPQResult) -> str:
    components = sorted(
        result.components, key=lambda component: min(component.ground_truth_segments)
    )
    return "\n\n".join(
        [
            f"# Metrics: StarPQ = SQ x RQ\n{result}",
            "# Components: ground-truth ↔ prediction groups, "
            "sorted by smallest ground-truth label\n"
            + "\n".join(f"{index}. {component}" for index, component in enumerate(components)),
            "# Overlap table: pixel counts, ground-truth rows x "
            "prediction columns, 0 = background\n"
            f"{result.overlap_table}",
        ]
    )


def format_candidate_graph(overlap_table: OverlapTable, graph: CandidateGraph) -> str:
    """One `leaf -> center` line per edge, in original labels. Ground-truth leaves first."""

    return "\n" + "\n".join(
        f"{overlap_table.name_of(leaf)} -> {overlap_table.name_of(center)}"
        for leaf, center in sorted(graph.outgoing.items())
    )


### Pipeline: steps that span both the overlap table and the graph


def construct_candidate_graph(overlap_table: OverlapTable) -> CandidateGraph:
    """1. Construct the directed center-candidate graph.

    over_ground_truth[g, p] = |g ∩ p| / |g| and over_prediction[g, p] = |g ∩ p| / |p|;
    an edge exists where a ratio > 0.5. The `where=` guard replaces a per-pair
    zero-area check (a zero-area segment can never exceed the threshold, so it
    produces no edges).
    """

    candidate_graph = CandidateGraph()

    inner = overlap_table.counts[1:, 1:]
    ground_truth_area = overlap_table.ground_truth_area[1:, None]
    prediction_area = overlap_table.prediction_area[None, 1:]

    over_ground_truth = np.divide(
        inner, ground_truth_area, out=np.zeros(inner.shape), where=ground_truth_area > 0
    )
    over_prediction = np.divide(
        inner, prediction_area, out=np.zeros(inner.shape), where=prediction_area > 0
    )

    # `inner` drops row and column 0, so inner index + 1 is the dense index.
    def node_pair(row: np.intp, column: np.intp) -> tuple[NodeId, NodeId]:
        return (
            overlap_table.ground_truth_node(int(row) + 1),
            overlap_table.prediction_node(int(column) + 1),
        )

    for row, column in np.argwhere(over_ground_truth > 0.5):
        ground_truth_node, prediction_node = node_pair(row, column)
        candidate_graph.add_edge(ground_truth_node, prediction_node)

    for row, column in np.argwhere(over_prediction > 0.5):
        ground_truth_node, prediction_node = node_pair(row, column)
        candidate_graph.add_edge(prediction_node, ground_truth_node)

    return candidate_graph


def bidirectional_pairs(overlap_table: OverlapTable, graph: CandidateGraph) -> EdgeSet:
    """Pairs that point at each other, ground truth first."""

    return {
        (leaf, center)
        for leaf, center in graph.outgoing.items()
        if not overlap_table.is_prediction(leaf) and graph.outgoing.get(center) == leaf
    }


def single_roots(graph: CandidateGraph) -> list[NodeId]:
    """Roots that are a single node: centers without an outgoing edge."""

    return [center for center in graph.incoming if center not in graph.outgoing]


### Star forest selection: exact maximisation of the summed component IoU

# Bounds the exhaustive search at one center to 2^16 IoU evaluations; see `solve_node`.
MAX_CONTESTED_LEAVES = 16


@dataclass(frozen=True)
class SubtreeSolution:
    """The best IoU sum of the components inside the subtree below a node, for each
    role the node can play towards its parent. A component the node joins as a leaf
    belongs to its parent and is counted there.

    value_as_leaf:  the node is a leaf of its parent, so it centers nothing.
    value_as_root:  the node is not a leaf of its parent; it centers `kept_leaves`,
                    or is unmatched if that set is empty.
    """

    value_as_leaf: float
    value_as_root: float
    kept_leaves: frozenset[NodeId]


def solve_node(
    overlap_table: OverlapTable,
    node: NodeId,
    children: frozenset[NodeId],
    solutions: Mapping[NodeId, SubtreeSolution],
) -> SubtreeSolution:
    """The solution for `node`, given the solutions of all its children.

    A child that would center nothing anyway joins `node` for free: it gives up no
    component of its own, and adding a leaf always raises a star's IoU, because the
    leaf brings more intersection (over half its area) than union. Only the remaining
    *contested* children need a decision, since joining gives up the star they would
    center; every subset of them is tried. Exact ties keep the first option tried:
    unmatched, then stars joining fewer contested children, in node order.
    """

    children_total = sum(solutions[child].value_as_root for child in children)
    contested = sorted(child for child in children if solutions[child].kept_leaves)
    free = children.difference(contested)

    if len(contested) > MAX_CONTESTED_LEAVES:
        raise ValueError(
            f"{overlap_table.name_of(node)} has {len(contested)} leaves that would also "
            f"center their own stars; exact selection would evaluate 2^{len(contested)} "
            f"stars (MAX_CONTESTED_LEAVES = {MAX_CONTESTED_LEAVES})"
        )

    def star(joined: tuple[NodeId, ...]) -> tuple[float, frozenset[NodeId]]:
        leaves = free.union(joined)
        given_up = sum(
            solutions[child].value_as_root - solutions[child].value_as_leaf for child in joined
        )
        return overlap_table.node_union_iou(node, leaves) + children_total - given_up, leaves

    joinings = chain.from_iterable(
        combinations(contested, size) for size in range(len(contested) + 1)
    )
    unmatched: tuple[float, frozenset[NodeId]] = (children_total, frozenset())
    stars = [star(joined) for joined in joinings if free or joined]
    value, kept_leaves = max([unmatched, *stars], key=lambda option: option[0])

    return SubtreeSolution(
        value_as_leaf=children_total, value_as_root=value, kept_leaves=kept_leaves
    )


def pre_order(root: NodeId, children: Callable[[NodeId], frozenset[NodeId]]) -> list[NodeId]:
    """Every node of the tree below `root`, each before its children. Iterative, so a
    long chain cannot hit the recursion limit."""

    order: list[NodeId] = []
    stack = [root]
    while stack:
        node = stack.pop()
        order.append(node)
        stack.extend(children(node))
    return order


def kept_edges(
    root: NodeId,
    children: Callable[[NodeId], frozenset[NodeId]],
    solutions: Mapping[NodeId, SubtreeSolution],
) -> list[tuple[NodeId, NodeId]]:
    """Read the chosen (leaf, center) edges off the solutions, from the root down.

    Every node on the stack is not a leaf of its parent, so it centers its kept leaves.
    Its other children are not its leaves either, so they go on the stack; its kept
    leaves center nothing, so their children go on the stack too.
    """

    edges: list[tuple[NodeId, NodeId]] = []
    stack = [root]
    while stack:
        center = stack.pop()
        kept = solutions[center].kept_leaves
        edges.extend((leaf, center) for leaf in kept)
        stack.extend(children(center) - kept)
        stack.extend(grandchild for leaf in kept for grandchild in children(leaf))
    return edges


def solve_tree(
    overlap_table: OverlapTable, graph: CandidateGraph, root: NodeId
) -> tuple[float, list[tuple[NodeId, NodeId]]]:
    """The best star forest within the in-tree hanging off `root`: its IoU sum and edges."""

    def children(node: NodeId) -> frozenset[NodeId]:
        # Excluding `root` drops the edge from `root` to the other end of a bidirectional
        # pair, so `root` is never a leaf. Without a pair, `root` is nobody's leaf anyway.
        return graph.leaves_of(node) - {root}

    solutions: dict[NodeId, SubtreeSolution] = {}
    for node in reversed(pre_order(root, children)):  # children before their parents
        solutions[node] = solve_node(overlap_table, node, children(node), solutions)

    return solutions[root].value_as_root, kept_edges(root, children, solutions)


def select_star_forest(
    overlap_table: OverlapTable, candidate_graph: CandidateGraph
) -> CandidateGraph:
    """2. Select, exactly, the star forest with the largest sum of component IoUs.

    A star forest is a subset of the candidate edges in which no node is both a center
    and a leaf. The objective does not depend on either lambda: it is the StarPQ
    numerator, and equals StarPQ up to a constant factor at lambda_merge == lambda_split
    == 1, where the RQ denominator does not depend on the assignment (except for
    mostly-void predictions, which are charged only when matched).

    The objective is a sum over components, so each connected component of the
    candidate graph is solved on its own, and a segment's role never depends on
    segments it is not connected to. Each is an in-tree (see `CandidateGraph`), solved
    bottom-up by `solve_node`. A tree rooted at a bidirectional pair is solved once
    from each end; the other end then becomes a child of the root that may or may not
    join it, so the two solutions cover every choice, including dropping both edges.

    Among forests with exactly equal IoU sums (up to floating-point rounding), which one
    is returned follows node order, so the components can then depend on the labels;
    StarPQ at lambda == 1 cannot.
    """

    trees = [
        solve_tree(overlap_table, candidate_graph, root) for root in single_roots(candidate_graph)
    ] + [
        max(  # an exact tie goes to the ground truth, which comes first
            solve_tree(overlap_table, candidate_graph, ground_truth_node),
            solve_tree(overlap_table, candidate_graph, prediction_node),
            key=lambda tree: tree[0],
        )
        for ground_truth_node, prediction_node in bidirectional_pairs(
            overlap_table, candidate_graph
        )
    ]

    return CandidateGraph.from_edges(edge for _, edges in trees for edge in edges)


### Star forest selection: heuristic root stars

PairCenterRule = Literal["area", "iou"]

# How `select_root_stars` centers a tree rooted at a bidirectional pair. "area" picks the
# end with the larger area, which is then the largest segment of its tree, as a single
# root is. "iou" picks the end whose root star has the higher IoU. Exact ties go to the
# ground truth under either rule.
PAIR_CENTER: PairCenterRule = "iou"  # "area"


def pair_center(
    overlap_table: OverlapTable,
    candidate_graph: CandidateGraph,
    ground_truth_node: NodeId,
    prediction_node: NodeId,
) -> NodeId:
    """The center of a tree rooted at a bidirectional pair, following `PAIR_CENTER`."""

    def star_iou(center: NodeId) -> float:
        return overlap_table.node_union_iou(center, candidate_graph.leaves_of(center))

    key: Callable[[NodeId], float] = overlap_table.area if PAIR_CENTER == "area" else star_iou
    # an exact tie goes to the ground truth, which comes first
    return max((ground_truth_node, prediction_node), key=key)


def select_root_stars(
    overlap_table: OverlapTable, candidate_graph: CandidateGraph
) -> CandidateGraph:
    """2. Heuristic alternative to `select_star_forest`: keep only the edges that point
    directly at the root of each in-tree (see `CandidateGraph`), and drop all others.

    Each tree becomes a single star, centered at its root with the root's direct children
    as leaves. Nodes further down the tree are left unmatched. A tree rooted at a
    bidirectional pair is centered at the end chosen by `PAIR_CENTER`. The other end of
    the pair becomes a leaf, and its own children are dropped.

    Unlike `select_star_forest`, this does not maximise the summed component IoU.
    """

    pair_centers = [
        pair_center(overlap_table, candidate_graph, ground_truth_node, prediction_node)
        for ground_truth_node, prediction_node in bidirectional_pairs(
            overlap_table, candidate_graph
        )
    ]

    return CandidateGraph.from_edges(
        (leaf, center)
        for center in single_roots(candidate_graph) + pair_centers
        for leaf in candidate_graph.leaves_of(center)
    )


def apply_star_threshold(
    overlap_table: OverlapTable, star_forest: CandidateGraph, star_threshold: float
) -> CandidateGraph:
    """3. Remove every star whose IoU is <= `star_threshold`. Its segments become unmatched.

    The selection is not repeated, so the segments of a removed star do not join another
    star. A star's IoU is always > 0, so a threshold of 0 removes nothing.
    """

    return CandidateGraph.from_edges(
        (leaf, center)
        for center, leaves in star_forest.incoming.items()
        if overlap_table.node_union_iou(center, leaves) > star_threshold
        for leaf in leaves
    )


def make_component(
    overlap_table: OverlapTable, center: NodeId, leaves: frozenset[NodeId]
) -> Component:
    """The single place components are built, and the boundary where graph nodes are
    translated back to the labels of their own map, so `type` cannot disagree with the
    shape of the data it describes.
    """

    if not leaves:
        raise ValueError(f"node {center} is a center with no leaves")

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
    lambda_merge: float,
    lambda_split: float,
    star_threshold: float,
    instance_lambda_merge: Mapping[SegmentId, float] | None = None,
    instance_lambda_split: Mapping[SegmentId, float] | None = None,
) -> StarPQResult:
    """4. Read components and unmatched segments off a path-free graph."""

    # Regression guard, not a runtime risk: in every tree `select_star_forest` solves, a
    # node either centers its kept leaves or is a leaf, never both. `select_root_stars`
    # keeps only edges into one center per tree.
    if graph.path_nodes:
        raise ValueError(f"graph still contains path nodes (center and leaf): {graph.path_nodes}")

    components = frozenset(
        make_component(overlap_table, center, graph.leaves_of(center)) for center in graph.incoming
    )

    matched = graph.matched_nodes

    return StarPQResult(
        overlap_table=overlap_table,
        components=components,
        unmatched_ground_truth_segments=frozenset(
            overlap_table.label_of(node) for node in overlap_table.ground_truth_nodes - matched
        ),
        unmatched_prediction_segments=frozenset(
            overlap_table.label_of(node)
            for node in overlap_table.prediction_nodes - matched
            if not overlap_table.prediction_mostly_void(node)
        ),
        lambda_merge=lambda_merge,
        lambda_split=lambda_split,
        star_threshold=star_threshold,
        instance_lambda_merge=instance_lambda_merge or {},
        instance_lambda_split=instance_lambda_split or {},
    )


def evaluate_StarPQ(
    ground_truth: GroundTruthMap,
    prediction: PredictionMap,
    lambda_merge: float = 1,
    lambda_split: float = 1,
    *,
    heuristic: bool = False,
    star_threshold: float = 0,
    instance_lambda_merge: Mapping[SegmentId, float] | None = None,
    instance_lambda_split: Mapping[SegmentId, float] | None = None,
) -> StarPQResult:
    """Computes StarPQ for a *single class* given two instance label maps, where distinct
    positive integers denote distinct segments.

    At the default lambda_merge == lambda_split == 1 every segment is charged exactly
    once: `TP + FN` partitions the ground truth, `TP + FP` partitions the predictions,
    and the RQ denominator reduces to 0.5 x (#predictions + #ground truths). Lowering a
    lambda towards 0 forgives the surplus segments of merges or splits respectively,
    which is appropriate when the reference annotations carry the corresponding bias.

    The components do not depend on either lambda. By default they maximise the summed
    IoU, and the lambdas only decide how their surplus segments are charged. So
    `StarPQResult.with_lambdas` rescores the same components without recomputing them.

    `instance_lambda_merge` and `instance_lambda_split` override the two lambdas for single
    ground-truth segments, given by their id. They express where the reference itself is
    uncertain, for example because some experts merged or split these segments. A split is
    charged with the lambda_split of its ground truth. A merge charges each of its ground
    truths its own lambda_merge, except the one with the smallest value. So a merge is only
    forgiven among ground truths that all carry a low lambda_merge. An id that is not a
    ground-truth segment raises KeyError.

    With `heuristic=True` the components are not optimal: each in-tree of the candidate
    graph keeps only the star around its root (see `select_root_stars`). This serves as
    a simple baseline against the exact selection. `PAIR_CENTER` decides which end of a
    bidirectional pair root becomes the center.

    `star_threshold` removes every selected star whose IoU is <= the threshold and leaves
    its segments unmatched (see `apply_star_threshold`). The default of 0 removes nothing.

    A ground-truth void mask is discounted from every IoU, so predictions are never
    penalised for covering unlabelled pixels, and an unmatched prediction lying mostly
    in the void is ignored rather than counted as a false positive.
    """

    overlap_table = OverlapTable.from_labels(
        ground_truth.labels, prediction.labels, ground_truth.void
    )
    candidate_graph = construct_candidate_graph(overlap_table)
    select = select_root_stars if heuristic else select_star_forest
    star_forest = select(overlap_table, candidate_graph)
    star_forest = apply_star_threshold(overlap_table, star_forest, star_threshold)

    return build_result(
        overlap_table,
        star_forest,
        lambda_merge,
        lambda_split,
        star_threshold,
        instance_lambda_merge,
        instance_lambda_split,
    )


### Panoptic Quality: the panopticapi baseline, on the same overlap table


@dataclass(frozen=True)
class PQResult:
    """Panoptic quality of a single class, scored as in panopticapi's `pq_compute_single_core`.

    Every match is a one-to-one pair with IoU > 0.5, so matches are `CleanComponent`s.
    """

    overlap_table: OverlapTable = field(compare=False)  # lookup table; excluded from equality
    matches: frozenset[CleanComponent]
    unmatched_prediction_segments: frozenset[SegmentId]
    unmatched_ground_truth_segments: frozenset[SegmentId]

    ### Metric

    @cached_property
    def pq(self) -> float:
        """iou_sum / (TP + 0.5 x FP + 0.5 x FN), which equals SQ x RQ; 1 for empty-vs-empty."""

        denominator = self.TP + 0.5 * self.FP + 0.5 * self.FN

        if denominator == 0:
            return 1.0

        return self.iou_sum / denominator

    @cached_property
    def sq(self) -> float:
        """iou_sum / TP; 1 for empty-vs-empty, 0 when only FP/FN exist."""

        if not self.matches:
            return 0.0 if self.FP or self.FN else 1.0

        return self.iou_sum / self.TP

    @cached_property
    def rq(self) -> float:
        """TP over TP + 0.5 x FP + 0.5 x FN; 1 for empty-vs-empty."""

        denominator = self.TP + 0.5 * self.FP + 0.5 * self.FN

        if denominator == 0:
            return 1.0

        return self.TP / denominator

    @cached_property
    def match_ious(self) -> dict[CleanComponent, float]:
        return {
            match: self.overlap_table.union_iou(
                match.ground_truth_segments, match.prediction_segments
            )
            for match in self.matches
        }

    @cached_property
    def iou_sum(self) -> float:
        return sum(self.match_ious.values())

    @property
    def TP(self) -> int:
        return len(self.matches)

    @property
    def FP(self) -> int:
        return len(self.unmatched_prediction_segments)

    @property
    def FN(self) -> int:
        return len(self.unmatched_ground_truth_segments)

    # Utility

    def __str__(self) -> str:
        return "\n".join(
            [
                repr(self),
                f"matches: {self.TP}",
                f"unmatched ground truth segments: {self.FN}",
                f"unmatched prediction segments: {self.FP}",
            ]
        )

    def __repr__(self) -> str:
        return f"PQ = {self.pq:.3f}  (SQ = {self.sq:.3f}, RQ = {self.rq:.3f})"

    def to_json(self) -> dict[str, JSON]:
        return {
            "pq": self.pq,
            "sq": self.sq,
            "rq": self.rq,
            "TP": self.TP,
            "FP": self.FP,
            "FN": self.FN,
            "iou_sum": self.iou_sum,
        }


def match_segments(overlap_table: OverlapTable) -> EdgeSet:
    """Pairs with IoU > 0.5, ground truth first.

    Only overlapping pairs can pass the threshold, so only non-zero cells are scored. The
    matches are unique. The void never overlaps labelled ground truth, so the discounted IoU
    is the plain IoU against the non-void part of the prediction, and no segment can have
    IoU > 0.5 with two disjoint segments.
    """

    matches: EdgeSet = set()

    # `counts[1:, 1:]` drops row and column 0, so inner index + 1 is the dense index.
    for row, column in np.argwhere(overlap_table.counts[1:, 1:] > 0):
        ground_truth_node = overlap_table.ground_truth_node(int(row) + 1)
        prediction_node = overlap_table.prediction_node(int(column) + 1)
        if overlap_table.node_union_iou(ground_truth_node, [prediction_node]) > 0.5:
            matches.add((ground_truth_node, prediction_node))

    return matches


def evaluate_pq(ground_truth: GroundTruthMap, prediction: PredictionMap) -> PQResult:
    """Computes PQ for a *single class* given two instance label maps, following
    panopticapi's `pq_compute_single_core`. Crowd regions are not supported.

    A ground-truth and a prediction segment match when their IoU is > 0.5. Unmatched
    ground-truth segments are false negatives. Unmatched predictions are false positives,
    unless they lie mostly in the void. The void is discounted from every IoU, exactly as
    for StarPQ.
    """

    overlap_table = OverlapTable.from_labels(
        ground_truth.labels, prediction.labels, ground_truth.void
    )
    matches = match_segments(overlap_table)
    matched = {node for pair in matches for node in pair}

    return PQResult(
        overlap_table=overlap_table,
        matches=frozenset(
            CleanComponent(
                ground_truth=overlap_table.label_of(ground_truth_node),
                prediction=overlap_table.label_of(prediction_node),
            )
            for ground_truth_node, prediction_node in matches
        ),
        unmatched_ground_truth_segments=frozenset(
            overlap_table.label_of(node) for node in overlap_table.ground_truth_nodes - matched
        ),
        unmatched_prediction_segments=frozenset(
            overlap_table.label_of(node)
            for node in overlap_table.prediction_nodes - matched
            if not overlap_table.prediction_mostly_void(node)
        ),
    )


### Global IoU: instance-agnostic foreground overlap, on the same overlap table


@dataclass(frozen=True)
class GlobalIoUResult:
    """Foreground IoU of a single class: the union of all ground-truth segments against the
    union of all predicted segments, regardless of which segment is which.

    Keeps the pixel counts rather than only the ratio, so the results of several images can
    be pooled into one dataset-level IoU as Σ intersection / Σ union.
    """

    intersection: int
    union: int  # void pixels already discounted

    ### Metric

    @cached_property
    def iou(self) -> float:
        """intersection / union; 1 for empty-vs-empty."""

        if self.union == 0:
            return 1.0

        return self.intersection / self.union

    # Utility

    def __str__(self) -> str:
        return repr(self)

    def __repr__(self) -> str:
        return f"IoU = {self.iou:.3f}  (intersection = {self.intersection}, union = {self.union})"

    def to_json(self) -> dict[str, JSON]:
        return {
            "iou": self.iou,
            "intersection": self.intersection,
            "union": self.union,
        }


def evaluate_global_iou(ground_truth: GroundTruthMap, prediction: PredictionMap) -> GlobalIoUResult:
    """Computes the global IoU for a *single class* given two instance label maps: every
    labelled pixel is foreground, and segment ids are ignored.

    The void is discounted from the union, exactly as for PQ and StarPQ, so predictions are
    never penalised for covering unlabelled pixels.
    """

    overlap_table = OverlapTable.from_labels(
        ground_truth.labels, prediction.labels, ground_truth.void
    )
    num_ground_truth, num_prediction = overlap_table.counts.shape

    # Every dense index except 0, the background, on both sides.
    intersection, union = overlap_table.index_union_counts(
        np.arange(1, num_ground_truth), np.arange(1, num_prediction)
    )

    return GlobalIoUResult(intersection=intersection, union=union)


__all__ = [
    "CandidateGraph",
    "CleanComponent",
    "Component",
    "ComponentType",
    "GlobalIoUResult",
    "GroundTruthMap",
    "MergeComponent",
    "OverlapTable",
    "PQResult",
    "PredictionMap",
    "SegmentId",
    "SegmentLabels",
    "SegmentMask",
    "SplitComponent",
    "StarPQResult",
    "evaluate_StarPQ",
    "evaluate_global_iou",
    "evaluate_pq",
    "format_candidate_graph",
    "format_report",
]
