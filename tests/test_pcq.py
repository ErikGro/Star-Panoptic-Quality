import numpy as np
import pytest

from panoptic_component_quality import (
    CleanComponent,
    GroundTruthMap,
    MergeComponent,
    PredictionMap,
    SegmentId,
    SplitComponent,
    evaluate_pcq,
)


def evaluate(ground_truth: list[int], prediction: list[int]):
    return evaluate_pcq(
        GroundTruthMap(np.array(ground_truth, dtype=np.int32)),
        PredictionMap(np.array(prediction, dtype=np.int32)),
    )


def test_clean_one_to_one_is_perfect() -> None:
    result = evaluate([0, 1, 1, 0], [0, 1, 1, 0])

    assert result.component_counts == {"clean": 1, "merge": 0, "split": 0}
    assert result.pcq == 1.0


def test_clean_one_to_one_different_numbers() -> None:
    result = evaluate([1, 1, 2, 2], [7, 7, 9, 9])

    assert result.component_counts == {"clean": 2, "merge": 0, "split": 0}
    assert result.pcq == 1.0


def test_split_is_one_component_over_the_union_of_its_leaves() -> None:
    # one ground truth segment covered by two predictions
    result = evaluate([1, 1, 1, 1, 1, 1], [1, 1, 0, 2, 2, 2])

    assert result.component_counts == {"clean": 0, "merge": 0, "split": 1}
    (component,) = result.components
    assert isinstance(component, SplitComponent)
    assert component.ground_truth_segments == frozenset({1})
    assert component.prediction_segments == frozenset({1, 2})
    assert result.sq == pytest.approx(5 / 6)
    assert result.rq == 1.0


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
    assert result.pcq == 1.0


def test_empty_against_empty_is_perfect() -> None:
    result = evaluate([0, 0, 0, 0], [0, 0, 0, 0])

    assert result.sq == 1.0
    assert result.rq == 1.0
    assert result.pcq == 1.0


def test_only_false_positives_scores_zero() -> None:
    result = evaluate([0, 0, 0, 0], [0, 1, 1, 0])

    assert not result.components
    assert result.num_unmatched_prediction_segments == 1
    assert result.sq == 0.0
    assert result.rq == 0.0
    assert result.pcq == 0.0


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
        evaluate_pcq(
            GroundTruthMap(np.zeros(2, dtype=np.int32)),
            PredictionMap(np.zeros(3, dtype=np.int32)),
        )


def test_void_is_not_yet_supported() -> None:
    with pytest.raises(NotImplementedError):
        evaluate_pcq(
            GroundTruthMap(np.zeros(2, dtype=np.int32), void=np.ones(2, dtype=np.bool_)),
            PredictionMap(np.zeros(2, dtype=np.int32)),
        )
