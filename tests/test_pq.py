import numpy as np
import numpy.typing as npt
import pytest

from panoptic_component_quality import (
    CleanComponent,
    GroundTruthMap,
    PQResult,
    PredictionMap,
    SegmentId,
    SplitComponent,
    evaluate_pcq,
    evaluate_pq,
)


def evaluate(
    ground_truth: list[int], prediction: list[int], void: list[bool] | None = None
) -> PQResult:
    return evaluate_pq(
        GroundTruthMap(
            np.array(ground_truth, dtype=np.int32),
            void=None if void is None else np.array(void, dtype=np.bool_),
        ),
        PredictionMap(np.array(prediction, dtype=np.int32)),
    )


def test_clean_one_to_one_is_perfect() -> None:
    result = evaluate([0, 1, 1, 0], [0, 1, 1, 0])

    assert result.TP == 1
    assert result.pq == 1.0


def test_results_report_original_ids_per_side() -> None:
    result = evaluate([7, 7, 0], [42, 42, 0])

    assert result.matches == frozenset({CleanComponent(SegmentId(7), SegmentId(42))})
    assert result.pq == 1.0


def test_iou_of_exactly_one_half_does_not_match() -> None:
    # intersection 2, union 4: the threshold is strict, so this is one FN and one FP
    result = evaluate([1, 1, 0, 0], [1, 1, 1, 1])

    assert not result.matches
    assert (result.TP, result.FP, result.FN) == (0, 1, 1)
    assert result.sq == 0.0
    assert result.rq == 0.0
    assert result.pq == 0.0


def test_iou_above_one_half_matches() -> None:
    result = evaluate([1, 1, 1, 0], [1, 1, 1, 1])

    assert result.TP == 1
    assert result.sq == pytest.approx(3 / 4)
    assert result.rq == 1.0
    assert result.pq == pytest.approx(3 / 4)


def test_split_is_not_matched_unlike_pcq() -> None:
    # PCQ groups both predictions into one split component; PQ sees two pairs with
    # IoU 2 / 6 and 3 / 6, neither of which is > 0.5
    ground_truth, prediction = [1, 1, 1, 1, 1, 1], [1, 1, 0, 2, 2, 2]
    result = evaluate(ground_truth, prediction)

    assert (result.TP, result.FP, result.FN) == (0, 2, 1)
    assert result.pq == 0.0

    pcq = evaluate_pcq(
        GroundTruthMap(np.array(ground_truth, dtype=np.int32)),
        PredictionMap(np.array(prediction, dtype=np.int32)),
    )
    assert pcq.components_by_type(SplitComponent)


def test_recognition_quality_halves_both_false_positives_and_negatives() -> None:
    # one clean match, one unmatched ground truth, one unmatched prediction
    result = evaluate([1, 1, 0, 2, 2, 0, 0], [1, 1, 0, 0, 0, 0, 3])

    assert (result.TP, result.FP, result.FN) == (1, 1, 1)
    assert result.sq == 1.0
    assert result.rq == pytest.approx(1 / 2)
    assert result.pq == pytest.approx(1 / 2)


def test_empty_against_empty_is_perfect() -> None:
    result = evaluate([0, 0, 0, 0], [0, 0, 0, 0])

    assert result.sq == 1.0
    assert result.rq == 1.0
    assert result.pq == 1.0


def test_only_false_positives_scores_zero() -> None:
    result = evaluate([0, 0, 0, 0], [0, 1, 1, 0])

    assert result.FP == 1
    assert result.sq == 0.0
    assert result.rq == 0.0
    assert result.pq == 0.0


def test_void_is_discounted_from_the_iou() -> None:
    # union = area_gt(3) + area_pred(5) - intersection(3) - void(1) = 4, IoU = 3 / 4.
    result = evaluate([0, 1, 1, 1, 0], [1, 1, 1, 1, 1], [True, False, False, False, False])

    assert result.TP == 1
    assert result.pq == pytest.approx(3 / 4)


def test_unmatched_prediction_mostly_in_void_is_suppressed() -> None:
    result = evaluate([0, 0, 0, 0], [0, 1, 1, 1], [False, True, True, False])

    assert not result.unmatched_prediction_segments
    assert result.pq == 1.0


### Reference: panopticapi's `pq_compute_single_core` for one image, minus crowd regions

OFFSET = 256 * 256 * 256
VOID = 0
THING = 1  # the evaluated category
OTHER = 2  # every other category, which is the background of a single-class map


def panopticapi_reference(
    ground_truth: npt.NDArray[np.int32],
    prediction: npt.NDArray[np.int32],
    void: npt.NDArray[np.bool_],
) -> tuple[int, int, int, float]:
    """(tp, fp, fn, iou) of the THING category, ported line by line from panopticapi.

    panopticapi reserves 0 for VOID in both maps, so ground-truth ids are shifted by one
    and the background becomes a segment of another category.
    """

    pan_gt = np.where(void, np.uint64(VOID), ground_truth.astype(np.uint64) + 1)
    pan_pred = prediction.astype(np.uint64)

    gt_area: dict[int, int] = {}
    gt_category: dict[int, int] = {}
    labels, labels_cnt = np.unique(pan_gt, return_counts=True)
    for label, label_cnt in zip(labels.tolist(), labels_cnt.tolist(), strict=True):
        if label == VOID:
            continue
        gt_area[label] = label_cnt
        gt_category[label] = OTHER if label == 1 else THING

    pred_area: dict[int, int] = {}
    labels, labels_cnt = np.unique(pan_pred, return_counts=True)
    for label, label_cnt in zip(labels.tolist(), labels_cnt.tolist(), strict=True):
        if label == VOID:
            continue
        pred_area[label] = label_cnt

    # confusion matrix calculation
    pan_gt_pred = pan_gt * OFFSET + pan_pred
    gt_pred_map: dict[tuple[int, int], int] = {}
    labels, labels_cnt = np.unique(pan_gt_pred, return_counts=True)
    for label, intersection in zip(labels.tolist(), labels_cnt.tolist(), strict=True):
        gt_pred_map[(label // OFFSET, label % OFFSET)] = intersection

    # count all matched pairs
    tp, iou_sum = 0, 0.0
    gt_matched: set[int] = set()
    pred_matched: set[int] = set()
    for (gt_label, pred_label), intersection in gt_pred_map.items():
        if gt_label not in gt_area or pred_label not in pred_area:
            continue
        if gt_category[gt_label] != THING:
            continue
        union = (
            pred_area[pred_label]
            + gt_area[gt_label]
            - intersection
            - gt_pred_map.get((VOID, pred_label), 0)
        )
        iou = intersection / union
        if iou > 0.5:
            tp += 1
            iou_sum += iou
            gt_matched.add(gt_label)
            pred_matched.add(pred_label)

    # count false negatives
    fn = sum(
        1
        for gt_label, category in gt_category.items()
        if gt_label not in gt_matched and category == THING
    )

    # count false positives
    fp = 0
    for pred_label, area in pred_area.items():
        if pred_label in pred_matched:
            continue
        # predicted segment is ignored if more than half of the segment correspond to VOID
        if gt_pred_map.get((VOID, pred_label), 0) / area > 0.5:
            continue
        fp += 1

    return tp, fp, fn, iou_sum


def random_maps(
    seed: int,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.bool_]]:
    """A blocky ground truth, and a prediction that is shifted, relabelled and noisy."""

    rng = np.random.default_rng(seed)

    blocks = rng.integers(0, 6, size=(4, 4))
    ground_truth = np.kron(blocks, np.ones((4, 4), dtype=np.int64)).astype(np.int32)

    shift = rng.integers(-1, 2, size=2)
    relabel = np.concatenate(([0], rng.permutation(5) + 10))
    prediction = relabel[np.roll(ground_truth, tuple(shift.tolist()), axis=(0, 1))]
    noise = rng.random(prediction.shape) < 0.02
    prediction[noise] = rng.integers(0, 16, size=int(noise.sum()))

    void = (ground_truth == 0) & (rng.random(ground_truth.shape) < 0.3)

    return ground_truth, prediction.astype(np.int32), void


@pytest.mark.parametrize("seed", range(100))
def test_matches_the_panopticapi_reference(seed: int) -> None:
    ground_truth, prediction, void = random_maps(seed)

    result = evaluate_pq(GroundTruthMap(ground_truth, void=void), PredictionMap(prediction))
    tp, fp, fn, iou_sum = panopticapi_reference(ground_truth, prediction, void)

    assert (result.TP, result.FP, result.FN) == (tp, fp, fn)
    assert result.iou_sum == pytest.approx(iou_sum)

    if tp + fp + fn == 0:
        # panopticapi leaves such a class out of the average; we score it as perfect
        assert (result.pq, result.sq, result.rq) == (1.0, 1.0, 1.0)
        return

    denominator = tp + 0.5 * fp + 0.5 * fn
    assert result.pq == pytest.approx(iou_sum / denominator)
    assert result.sq == pytest.approx(iou_sum / tp if tp != 0 else 0)
    assert result.rq == pytest.approx(tp / denominator)
