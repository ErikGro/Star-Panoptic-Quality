import numpy as np
import pytest

from StarPQ import (
    CleanComponent,
    GroundTruthMap,
    MergeComponent,
    OverlapTable,
    PredictionMap,
    SegmentId,
    SplitComponent,
    evaluate_StarPQ,
)


def evaluate(ground_truth: list[int], prediction: list[int], void: list[bool] | None = None):
    return evaluate_StarPQ(
        GroundTruthMap(
            np.array(ground_truth, dtype=np.int32),
            void=None if void is None else np.array(void, dtype=np.bool_),
        ),
        PredictionMap(np.array(prediction, dtype=np.int32)),
    )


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
    # step 3 must break. Splitting wins here: prediction 1 keeps ground truth 1.
    result = evaluate([1, 2, 2, 2, 2, 2, 2, 2, 2, 2], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0])

    assert result.components == frozenset({CleanComponent(SegmentId(1), SegmentId(1))})
    assert result.unmatched_ground_truth_segments == frozenset({2})
    assert not result.unmatched_prediction_segments
    assert result.sq == pytest.approx(1 / 3)
    assert result.rq == pytest.approx(2 / 3)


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
