import numpy as np
import pytest

from panoptic_component_quality.pcq import IoU


def test_iou_identical_masks_is_one() -> None:
    mask = np.array([[True, False], [True, True]])
    assert IoU(mask, mask) == 1.0


def test_iou_disjoint_masks_is_zero() -> None:
    first = np.array([True, False, False])
    second = np.array([False, True, True])
    assert IoU(first, second) == 0.0


def test_iou_empty_union_is_zero() -> None:
    empty = np.zeros((2, 2), dtype=np.bool_)
    assert IoU(empty, empty) == 0.0


def test_iou_partial_overlap() -> None:
    first = np.array([True, True, False, False])
    second = np.array([False, True, True, False])
    # one pixel in both, three pixels in either
    assert IoU(first, second) == pytest.approx(1 / 3)
