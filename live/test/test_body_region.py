import numpy as np
import pytest

from live.live_pipeline.body_region import build_body_region

@pytest.mark.parametrize(
    "mask",
    [None, np.ones((2,3)), np.ones((4,6,3))],
    )

def test_fallback_mask(mask):
    result = build_body_region(
        (-2,1,3,5),
        (4,6),
        mask,
    )

    expected = np.zeros((4,6), dtype= np.uint8)
    expected[1:4, 0:3] = 1

    assert result .has_mask
    assert result.primary_box == (0,1,3,4)
    assert result.mask.dtype == np.uint8

    np.testing.assert_array_equal(result.mask, expected)

@pytest.mark.parametrize(
    "box",
    [
        None,
        (4,3,1,1),
        (2,1,2,3),
        (1,2,4,2),
        (7,1,9,3),
    ],
)

def test_invalid_box(box):
    mask = np.ones((4,6), dtype=np.uint8)

    result = build_body_region(box,(4,6),mask)

    assert not result.has_mask
    assert result.mask is None
    assert result.primary_box is None


@pytest.mark.parametrize(
    "shape",
    [
        (0,6),
        (4,-1),
        (4,6,3),
        (),
    ],
)

def test_invalid_frame(shape):
    result = build_body_region(
        (1,1,3,3),
        shape,
    )

    assert not result.has_mask
    assert result.mask is None
    assert result.primary_box is None


def test_empty_mask():
    box = (1,1,3,3)

    mask = np.zeros((4,6), dtype=np.uint8)

    result = build_body_region(box,(4,6),mask)

    assert not result.has_mask
    assert result.mask is None
    assert result.primary_box == box

def test_binary_mask_preserves_input():
    mask = np.array([
        [0,255,0],
        [-1,2,0],
    ])

    original = mask.copy()

    result = build_body_region(
        (0,0,3,2),
        (2,3),
        mask,
    )

    assert result.has_mask
    assert result.mask.dtype == np.uint8

    np.testing.assert_array_equal(
        result.mask,
        [
            [0,1,0],
            [0,1,0],
        ],
    )

    np.testing.assert_array_equal(mask, original)

def make_mask(inside):

    mask = np.zeros((2,100), dtype=np.uint8)

    mask[0, :inside] = 1
    mask[1, :100-inside] = 1

    return mask

@pytest.mark.parametrize(
    "inside, expected",
    [
        (79, False),
        (80, True),
        (81, True),
    ],
)

def test_default_threshold(inside, expected):
    
    box = (0,0,100,1)

    mask = make_mask(inside)

    result = build_body_region(
        box,
        mask.shape,
        mask,
    )

    assert result.has_mask == expected
    assert result.primary_box == box

    if expected:
        np.testing.assert_array_equal(result.mask, mask)

    else:
        assert result.mask is None

@pytest.mark.parametrize(
    "minimum",
    [1,25,50,80,100],
)

def test_overlap_percentage(minimum):

    box = (0,0,100,1)

    for inside in range(101):
        mask = make_mask(inside)

        result = build_body_region(
            box,
            mask.shape,
            mask,
            min_overlap_ratio=minimum / 100,
        )

        assert result.has_mask == (inside >= minimum),(
            f"{inside}% <-> {minimum}%"
        )

@pytest.mark.parametrize(
    "ratio",
    [-0.1, 1.1],
)

def test_invalid_ratio(ratio):

    with pytest.raises(ValueError):
        build_body_region(
            (1,1,3,3,),
            (4,6),
            min_overlap_ratio= ratio,
        )