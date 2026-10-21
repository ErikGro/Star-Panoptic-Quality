import numpy as np
import numpy.typing as npt
import pytest

from StarPQ import (
    GlobalIoUResult,
    GroundTruthMap,
    PredictionMap,
    evaluate_global_iou,
    evaluate_pq,
)


def evaluate(
    ground_truth: list[int], prediction: list[int], void: list[bool] | None = None
) -> GlobalIoUResult:
    return evaluate_global_iou(
        GroundTruthMap(
            np.array(ground_truth, dtype=np.int32),
            void=None if void is None else np.array(void, dtype=np.bool_),
        ),
        PredictionMap(np.array(prediction, dtype=np.int32)),
    )


def test_identical_maps_are_perfect() -> None:
    result = evaluate([0, 1, 1, 2], [0, 1, 1, 2])

    assert (result.intersection, result.union) == (3, 3)
    assert result.iou == 1.0


def test_segment_ids_are_ignored() -> None:
    # PQ finds no pair with IoU > 0.5 in this split; the foreground still covers exactly
    ground_truth, prediction = [1, 1, 1, 1], [1, 1, 2, 2]
    result = evaluate(ground_truth, prediction)

    assert result.iou == 1.0

    pq = evaluate_pq(
        GroundTruthMap(np.array(ground_truth, dtype=np.int32)),
        PredictionMap(np.array(prediction, dtype=np.int32)),
    )
    assert pq.pq == 0.0


def test_partial_overlap() -> None:
    result = evaluate([1, 1, 1, 0], [0, 1, 1, 1])

    assert (result.intersection, result.union) == (2, 4)
    assert result.iou == pytest.approx(1 / 2)


def test_void_is_discounted_from_the_union() -> None:
    # union = area_gt(3) + area_pred(5) - intersection(3) - void(1) = 4, IoU = 3 / 4.
    result = evaluate([0, 1, 1, 1, 0], [1, 1, 1, 1, 1], [True, False, False, False, False])

    assert (result.intersection, result.union) == (3, 4)
    assert result.iou == pytest.approx(3 / 4)


def test_empty_against_empty_is_perfect() -> None:
    result = evaluate([0, 0, 0, 0], [0, 0, 0, 0])

    assert (result.intersection, result.union) == (0, 0)
    assert result.iou == 1.0


def test_prediction_only_in_void_against_empty_is_perfect() -> None:
    result = evaluate([0, 0, 0, 0], [0, 1, 1, 0], [False, True, True, False])

    assert result.union == 0
    assert result.iou == 1.0


def test_only_false_positives_scores_zero() -> None:
    result = evaluate([0, 0, 0, 0], [0, 1, 1, 0])

    assert (result.intersection, result.union) == (0, 2)
    assert result.iou == 0.0


### Reference: plain foreground IoU on boolean masks


def random_maps(
    seed: int,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.bool_]]:
    """Random sparse labels on both sides, and a void inside the ground-truth background."""

    rng = np.random.default_rng(seed)

    ground_truth = np.where(rng.random((16, 16)) < 0.5, rng.integers(1, 1000, (16, 16)), 0)
    prediction = np.where(rng.random((16, 16)) < 0.5, rng.integers(1, 1000, (16, 16)), 0)
    void = (ground_truth == 0) & (rng.random((16, 16)) < 0.3)

    return ground_truth.astype(np.int32), prediction.astype(np.int32), void


@pytest.mark.parametrize("seed", range(20))
def test_matches_the_mask_reference(seed: int) -> None:
    ground_truth, prediction, void = random_maps(seed)

    result = evaluate_global_iou(GroundTruthMap(ground_truth, void=void), PredictionMap(prediction))

    intersection = int(((ground_truth > 0) & (prediction > 0)).sum())
    union = int(((ground_truth > 0) | ((prediction > 0) & ~void)).sum())
    assert (result.intersection, result.union) == (intersection, union)
    assert result.iou == pytest.approx(intersection / union)
