import numpy as np
import pytest

from StarPQ import (
    CleanComponent,
    Component,
    GroundTruthMap,
    MergeComponent,
    OverlapTable,
    PredictionMap,
    SegmentId,
    SplitComponent,
    evaluate_StarPQ,
)


def by_segment_id(lambdas: dict[int, float] | None) -> dict[SegmentId, float] | None:
    if lambdas is None:
        return None
    return {SegmentId(label): value for label, value in lambdas.items()}


def evaluate(
    ground_truth: list[int],
    prediction: list[int],
    void: list[bool] | None = None,
    heuristic: bool = False,
    star_threshold: float = 0,
    instance_lambda_merge: dict[int, float] | None = None,
    instance_lambda_split: dict[int, float] | None = None,
):
    return evaluate_StarPQ(
        GroundTruthMap(
            np.array(ground_truth, dtype=np.int32),
            void=None if void is None else np.array(void, dtype=np.bool_),
        ),
        PredictionMap(np.array(prediction, dtype=np.int32)),
        heuristic=heuristic,
        star_threshold=star_threshold,
        instance_lambda_merge=by_segment_id(instance_lambda_merge),
        instance_lambda_split=by_segment_id(instance_lambda_split),
    )


def random_runs(rng: np.random.Generator, length: int, num_labels: int) -> list[int]:
    """A 1D label map of piecewise-constant runs, so segments overlap in large chunks."""

    boundaries = np.sort(rng.choice(np.arange(1, length), size=length // 4, replace=False))
    run_labels = rng.integers(0, num_labels + 1, size=len(boundaries) + 1)
    return [int(label) for label in run_labels[np.searchsorted(boundaries, np.arange(length))]]


def test_clean_one_to_one_is_perfect() -> None:
    result = evaluate([0, 1, 1, 0], [0, 1, 1, 0])

    assert result.component_counts == {"clean": 1, "merge": 0, "split": 0}
    assert result.StarPQ == 1.0


def test_clean_one_to_one_different_numbers() -> None:
    result = evaluate([1, 1, 2, 2], [7, 7, 9, 9])

    assert result.component_counts == {"clean": 2, "merge": 0, "split": 0}
    assert result.StarPQ == 1.0


def test_split_is_one_component_over_the_union_of_its_leaves() -> None:
    # one ground truth segment covered by two predictions
    result = evaluate([1, 1, 1, 1, 1, 1], [1, 1, 0, 2, 2, 2])

    assert result.component_counts == {"clean": 0, "merge": 0, "split": 1}
    (component,) = result.components
    assert isinstance(component, SplitComponent)
    assert component.ground_truth_segments == frozenset({1})
    assert component.prediction_segments == frozenset({1, 2})
    assert result.sq == pytest.approx(5 / 6)
    # the surplus split prediction is charged as a false positive at lambda_split = 1
    assert result.rq == pytest.approx(1 / (1 + 0.5))


def test_merge_is_one_component_covering_several_ground_truth_leaves() -> None:
    result = evaluate([1, 1, 0, 2, 2, 2], [1, 1, 1, 1, 1, 1])

    (component,) = result.components
    assert isinstance(component, MergeComponent)
    assert component.ground_truth_segments == frozenset({1, 2})
    assert result.sq == pytest.approx(5 / 6)


def test_3d_volume_is_scored_like_an_image() -> None:
    ground_truth = np.zeros((4, 2, 2), dtype=np.int32)
    ground_truth[0:2] = 1
    ground_truth[2] = 2
    ground_truth[3] = 3

    prediction = np.zeros((4, 2, 2), dtype=np.int32)
    prediction[0:2, :, 0] = 1  # ground truth 1 split along x
    prediction[0:2, :, 1] = 2
    prediction[2:4] = 3  # ground truths 2 and 3 merged along z

    result = evaluate_StarPQ(GroundTruthMap(ground_truth), PredictionMap(prediction))

    assert result.components == frozenset(
        {
            SplitComponent(SegmentId(1), frozenset({SegmentId(1), SegmentId(2)})),
            MergeComponent(SegmentId(3), frozenset({SegmentId(2), SegmentId(3)})),
        }
    )
    assert result.sq == 1.0
    assert result.rq == pytest.approx(2 / 3)  # TP = 2, FP = 1, FN = 1
    assert result == evaluate_StarPQ(
        GroundTruthMap(ground_truth.ravel()), PredictionMap(prediction.ravel())
    )


def test_non_contiguous_labels_do_not_create_phantom_segments() -> None:
    # label 2 is absent from both maps; it must not be counted as an unmatched segment
    result = evaluate([1, 1, 0, 3, 3, 3], [1, 1, 0, 3, 3, 3])

    assert result.component_counts == {"clean": 2, "merge": 0, "split": 0}
    assert not result.unmatched_ground_truth_segments
    assert not result.unmatched_prediction_segments
    assert result.StarPQ == 1.0


def test_empty_against_empty_is_perfect() -> None:
    result = evaluate([0, 0, 0, 0], [0, 0, 0, 0])

    assert result.sq == 1.0
    assert result.rq == 1.0
    assert result.StarPQ == 1.0


def test_only_false_positives_scores_zero() -> None:
    result = evaluate([0, 0, 0, 0], [0, 1, 1, 0])

    assert not result.components
    assert result.num_unmatched_prediction_segments == 1
    assert result.sq == 0.0
    assert result.rq == 0.0
    assert result.StarPQ == 0.0


def test_recognition_quality_halves_both_false_positives_and_negatives() -> None:
    # one clean match, one unmatched ground truth, one unmatched prediction
    result = evaluate([1, 1, 0, 2, 2, 0, 0], [1, 1, 0, 0, 0, 0, 3])

    assert result.num_unmatched_ground_truth_segments == 1
    assert result.num_unmatched_prediction_segments == 1
    assert result.rq == pytest.approx(1 / (1 + 0.5 + 0.5))


def test_three_node_chain_resolves_the_path() -> None:
    # ground truth 1 sits inside prediction 1, which sits mostly inside ground truth 2,
    # so prediction 1 is both a center (of gt 1) and a leaf (of gt 2) — a path that
    # step 2 must break. Splitting wins here: prediction 1 keeps ground truth 1.
    result = evaluate([1, 2, 2, 2, 2, 2, 2, 2, 2, 2], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0])

    assert result.components == frozenset({CleanComponent(SegmentId(1), SegmentId(1))})
    assert result.unmatched_ground_truth_segments == frozenset({2})
    assert not result.unmatched_prediction_segments
    assert result.sq == pytest.approx(1 / 3)
    assert result.rq == pytest.approx(2 / 3)


def test_heuristic_keeps_only_the_star_around_the_root() -> None:
    # same chain as above: ground truth 1 -> prediction 1 -> ground truth 2. The heuristic
    # keeps only the edge into the root, ground truth 2, and drops ground truth 1.
    result = evaluate(
        [1, 2, 2, 2, 2, 2, 2, 2, 2, 2], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0], heuristic=True
    )

    assert result.components == frozenset({CleanComponent(SegmentId(2), SegmentId(1))})
    assert result.unmatched_ground_truth_segments == frozenset({1})
    assert not result.unmatched_prediction_segments
    assert result.sq == pytest.approx(2 / 10)
    assert result.rq == pytest.approx(2 / 3)


def test_heuristic_centers_a_pair_root_at_the_larger_end() -> None:
    # ground truth 1 (6 px) and prediction 1 (9 px) point at each other. Prediction 2 lies
    # inside ground truth 1 and ground truth 2 inside prediction 1. The larger prediction 1
    # is the center, so the edge from prediction 2 into ground truth 1 is dropped.
    result = evaluate(
        [1, 1, 1, 1, 1, 1, 2, 2, 2, 2], [2, 1, 1, 1, 1, 1, 1, 1, 1, 1], heuristic=True
    )

    assert result.components == frozenset(
        {MergeComponent(SegmentId(1), frozenset({SegmentId(1), SegmentId(2)}))}
    )
    assert result.unmatched_prediction_segments == frozenset({2})
    assert not result.unmatched_ground_truth_segments
    assert result.sq == pytest.approx(9 / 10)


@pytest.mark.parametrize("pair_center", ["area", "iou"])
def test_heuristic_centers_a_tied_pair_root_at_the_ground_truth(
    monkeypatch: pytest.MonkeyPatch, pair_center: str
) -> None:
    # as above, but ground truth 1 and prediction 1 both have 6 px, and both root stars
    # have IoU 6 / 7. Either rule ties, so the ground truth is the center and the edge
    # from ground truth 2 into prediction 1 is dropped.
    monkeypatch.setattr("StarPQ.StarPQ.PAIR_CENTER", pair_center)
    result = evaluate([1, 1, 1, 1, 1, 1, 2], [2, 1, 1, 1, 1, 1, 1], heuristic=True)

    assert result.components == frozenset(
        {SplitComponent(SegmentId(1), frozenset({SegmentId(1), SegmentId(2)}))}
    )
    assert result.unmatched_ground_truth_segments == frozenset({2})
    assert not result.unmatched_prediction_segments


@pytest.mark.parametrize(
    ("ground_truth", "prediction"),
    [
        ([1, 1, 2, 2], [7, 7, 9, 9]),
        ([1, 1, 1, 1, 1, 1], [1, 1, 0, 2, 2, 2]),
        ([1, 1, 0, 2, 2, 2], [1, 1, 1, 1, 1, 1]),
    ],
)
def test_heuristic_matches_the_optimum_on_single_stars(
    ground_truth: list[int], prediction: list[int]
) -> None:
    assert evaluate(ground_truth, prediction, heuristic=True) == evaluate(ground_truth, prediction)


@pytest.mark.parametrize(
    ("pair_center", "component"),
    [
        ("area", CleanComponent(SegmentId(1), SegmentId(1))),
        ("iou", MergeComponent(SegmentId(1), frozenset({SegmentId(1), SegmentId(2)}))),
    ],
)
def test_pair_center_rule_decides_the_center_of_a_pair_root(
    monkeypatch: pytest.MonkeyPatch, pair_center: str, component: Component
) -> None:
    # ground truth 1 (7 px) and prediction 1 (6 px) point at each other, and ground truth 2
    # lies inside prediction 1. Ground truth 1 is larger, but its star {prediction 1} has
    # IoU 5 / 8, below the 6 / 8 of prediction 1's star {ground truth 1, ground truth 2}.
    monkeypatch.setattr("StarPQ.StarPQ.PAIR_CENTER", pair_center)
    result = evaluate([1, 1, 1, 1, 1, 1, 1, 2], [0, 0, 1, 1, 1, 1, 1, 1], heuristic=True)

    assert result.components == frozenset({component})


@pytest.mark.parametrize("pair_center", ["area", "iou"])
@pytest.mark.parametrize("seed", range(50))
def test_heuristic_never_beats_the_optimal_iou_sum(
    monkeypatch: pytest.MonkeyPatch, seed: int, pair_center: str
) -> None:
    # the heuristic picks some star forest, and the default selection is exact over all
    monkeypatch.setattr("StarPQ.StarPQ.PAIR_CENTER", pair_center)
    rng = np.random.default_rng(seed)
    ground_truth = random_runs(rng, 40, 6)
    prediction = random_runs(rng, 40, 6)

    heuristic = evaluate(ground_truth, prediction, heuristic=True)
    optimal = evaluate(ground_truth, prediction)

    assert heuristic.iou_sum <= optimal.iou_sum + 1e-9


def test_star_threshold_removes_stars_at_or_below_it() -> None:
    # two clean stars: ground truth 1 with prediction 1 has IoU 2 / 4, ground truth 2
    # with prediction 2 has IoU 3 / 4. A threshold of 0.5 removes the first star and
    # leaves its segments unmatched. A threshold of 0 keeps both.
    ground_truth = [1, 1, 0, 0, 2, 2, 2, 0]
    prediction = [1, 1, 1, 1, 2, 2, 2, 2]

    keep_all = evaluate(ground_truth, prediction, star_threshold=0.0)
    assert keep_all == evaluate(ground_truth, prediction)  # 0 is the default
    assert keep_all.component_counts == {"clean": 2, "merge": 0, "split": 0}
    assert not keep_all.unmatched_ground_truth_segments
    assert not keep_all.unmatched_prediction_segments
    assert keep_all.StarPQ == pytest.approx((2 / 4 + 3 / 4) / 2)

    thresholded = evaluate(ground_truth, prediction, star_threshold=0.5)
    assert thresholded.components == frozenset({CleanComponent(SegmentId(2), SegmentId(2))})
    assert thresholded.unmatched_ground_truth_segments == frozenset({1})
    assert thresholded.unmatched_prediction_segments == frozenset({1})
    assert thresholded.sq == pytest.approx(3 / 4)
    assert thresholded.rq == pytest.approx(1 / (1 + 0.5 + 0.5))


def test_instance_lambda_split_overrides_the_global_lambda_of_its_ground_truth() -> None:
    # ground truth 1 is split into predictions 1 and 2, so one prediction is surplus. The
    # instance lambda of ground truth 1 replaces the global lambda_split = 1 for it.
    ground_truth, prediction = [1, 1, 1, 1, 1, 1], [1, 1, 0, 2, 2, 2]

    assert evaluate(ground_truth, prediction).FP == 1
    assert evaluate(ground_truth, prediction, instance_lambda_split={1: 0}).FP == 0

    partly_forgiven = evaluate(ground_truth, prediction, instance_lambda_split={1: 1 / 3})
    assert partly_forgiven.FP == pytest.approx(1 / 3)
    assert partly_forgiven.rq == pytest.approx(1 / (1 + 0.5 / 3))


def test_instance_lambda_merge_charges_all_but_the_smallest_lambda_of_a_merge() -> None:
    # prediction 1 merges ground truths 1, 2 and 3, so two ground truths are surplus. The
    # ground truth with the smallest lambda_merge is free and the others are charged their
    # own. So a single flagged ground truth forgives nothing.
    ground_truth, prediction = [1, 1, 2, 2, 3, 3], [1, 1, 1, 1, 1, 1]

    def false_negatives(instance_lambda_merge: dict[int, float]) -> float:
        return evaluate(ground_truth, prediction, instance_lambda_merge=instance_lambda_merge).FN

    assert false_negatives({}) == 2
    assert false_negatives({1: 0}) == 2
    assert false_negatives({1: 0, 2: 0}) == 1
    assert false_negatives({1: 0, 2: 0, 3: 0}) == 0
    assert false_negatives({1: 1 / 3, 2: 1 / 3}) == pytest.approx(1 / 3 + 1)


def test_instance_lambda_of_an_unknown_ground_truth_is_rejected() -> None:
    with pytest.raises(KeyError):
        evaluate([1, 1], [1, 1], instance_lambda_merge={7: 0})


def test_with_lambdas_rescores_with_instance_lambdas() -> None:
    # prediction 1 merges ground truths 1 and 2
    ground_truth, prediction = [1, 1, 0, 2, 2, 2], [1, 1, 1, 1, 1, 1]

    plain = evaluate(ground_truth, prediction)
    forgiven = evaluate(ground_truth, prediction, instance_lambda_merge={1: 0, 2: 0})
    rescored = plain.with_lambdas(
        lambda_split=1, lambda_merge=1, instance_lambda_merge={SegmentId(1): 0, SegmentId(2): 0}
    )

    assert (plain.FN, forgiven.FN) == (1, 0)
    assert rescored == forgiven
    assert rescored != plain
    # instance lambdas left out are kept, and an empty mapping clears them
    assert forgiven.with_lambdas(lambda_split=1, lambda_merge=1) == forgiven
    assert forgiven.with_lambdas(lambda_split=1, lambda_merge=1, instance_lambda_merge={}) == plain


def test_result_is_deterministic_and_structurally_comparable() -> None:
    first = evaluate([1, 2, 2, 2, 2, 2, 2, 2, 2, 2], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    second = evaluate([1, 2, 2, 2, 2, 2, 2, 2, 2, 2], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0])

    assert first == second
    assert hash(first) == hash(second)


def test_negative_labels_are_rejected() -> None:
    with pytest.raises(ValueError):
        evaluate([-1, 0], [0, 0])


def test_mismatched_shapes_are_rejected() -> None:
    with pytest.raises(ValueError):
        evaluate_StarPQ(
            GroundTruthMap(np.zeros(2, dtype=np.int32)),
            PredictionMap(np.zeros(3, dtype=np.int32)),
        )


def test_void_is_discounted_from_the_iou() -> None:
    # prediction 1 covers ground truth 1 exactly plus one extra pixel; that extra pixel
    # is void, so it is removed from the union instead of lowering the IoU.
    # union = area_gt(3) + area_pred(5) - intersection(3) - void(1) = 4, IoU = 3 / 4.
    result = evaluate([0, 1, 1, 1, 0], [1, 1, 1, 1, 1], [True, False, False, False, False])

    assert result.component_counts == {"clean": 1, "merge": 0, "split": 0}
    assert result.sq == pytest.approx(3 / 4)
    assert result.rq == 1.0
    assert result.StarPQ == pytest.approx(3 / 4)


def test_unmatched_prediction_mostly_in_void_is_suppressed() -> None:
    # two of prediction 1's three pixels are void (2 / 3 > 0.5), so it is ignored:
    # neither matched nor a false positive, leaving nothing to score.
    result = evaluate([0, 0, 0, 0], [0, 1, 1, 1], [False, True, True, False])

    assert not result.components
    assert not result.unmatched_prediction_segments
    assert result.sq == 1.0
    assert result.rq == 1.0
    assert result.StarPQ == 1.0


def test_prediction_only_partly_in_void_still_counts_as_false_positive() -> None:
    # only one of prediction 1's three pixels is void (1 / 3 <= 0.5), so it is not
    # suppressed and remains a false positive.
    result = evaluate([0, 0, 0, 0], [1, 1, 1, 0], [True, False, False, False])

    assert not result.components
    assert result.unmatched_prediction_segments == frozenset({1})
    assert result.sq == 0.0
    assert result.rq == 0.0
    assert result.StarPQ == 0.0


def test_void_outside_the_prediction_has_no_effect() -> None:
    result = evaluate([0, 1, 1, 0], [0, 1, 1, 0], [True, False, False, True])

    assert result.component_counts == {"clean": 1, "merge": 0, "split": 0}
    assert result.StarPQ == 1.0


def test_void_shape_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError):
        evaluate_StarPQ(
            GroundTruthMap(np.zeros(2, dtype=np.int32), void=np.ones(3, dtype=np.bool_)),
            PredictionMap(np.zeros(2, dtype=np.int32)),
        )


def test_void_overlapping_labelled_ground_truth_is_rejected() -> None:
    with pytest.raises(ValueError):
        evaluate([1, 1], [1, 1], [True, False])


def test_sparse_labels_are_handled_without_a_dense_table() -> None:
    # ids in the millions would need a ~10^6 x 10^6 table if it were sized by the largest
    # id; compaction keeps the contingency table dense and tiny.
    result = evaluate([0, 1_000_000, 1_000_000], [0, 1_000_000, 1_000_000])

    assert result.components == frozenset(
        {CleanComponent(SegmentId(1_000_000), SegmentId(1_000_000))}
    )
    assert result.StarPQ == 1.0


def test_results_report_original_ids_per_side() -> None:
    result = evaluate([7, 7, 0], [42, 42, 0])

    assert result.components == frozenset({CleanComponent(SegmentId(7), SegmentId(42))})
    assert result.StarPQ == 1.0


def test_union_iou_rejects_an_unknown_segment_id() -> None:
    # ids 0, 5, 9 are present; 7 is not. searchsorted would silently read segment 9's row,
    # so union_iou must reject it instead of returning a wrong IoU.
    table = OverlapTable.from_labels(
        np.array([0, 5, 9], dtype=np.int32), np.array([0, 5, 9], dtype=np.int32)
    )

    with pytest.raises(KeyError):
        table.union_iou([SegmentId(7)], [SegmentId(5)])


def test_union_iou_rejects_a_segment_id_above_the_range() -> None:
    table = OverlapTable.from_labels(
        np.array([0, 5, 9], dtype=np.int32), np.array([0, 5, 9], dtype=np.int32)
    )

    with pytest.raises(KeyError):
        table.union_iou([SegmentId(5)], [SegmentId(99)])


def test_union_iou_rejects_background_as_a_segment_id() -> None:
    # 0 is always present in the table as background, so it passes a bare searchsorted;
    # it must still be rejected as not a real segment.
    table = OverlapTable.from_labels(
        np.array([0, 5, 9], dtype=np.int32), np.array([0, 5, 9], dtype=np.int32)
    )

    with pytest.raises(KeyError):
        table.union_iou([SegmentId(0)], [SegmentId(5)])
