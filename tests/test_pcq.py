import numpy as np
import numpy.typing as npt
import pytest

from panoptic_component_quality.pcq import IoU


def test_iou_identical_masks_is_one() -> None:
    mask: npt.NDArray[np.bool_] = np.array([[True, False], [True, True]], dtype=np.bool_)
    assert IoU(mask, mask) == 1.0


def test_iou_disjoint_masks_is_zero() -> None:
    first: npt.NDArray[np.bool_] = np.array([True, False, False], dtype=np.bool_)
    second: npt.NDArray[np.bool_] = np.array([False, True, True], dtype=np.bool_)
    assert IoU(first, second) == 0.0


def test_iou_empty_union_is_zero() -> None:
    empty: npt.NDArray[np.bool_] = np.zeros((2, 2), dtype=np.bool_)
    assert IoU(empty, empty) == 0.0


def test_iou_partial_overlap() -> None:
    first: npt.NDArray[np.bool_] = np.array([True, True, False, False], dtype=np.bool_)
    second: npt.NDArray[np.bool_] = np.array([False, True, True, False], dtype=np.bool_)
    # one pixel in both, three pixels in either
    assert IoU(first, second) == pytest.approx(1 / 3)
