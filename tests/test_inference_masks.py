import numpy as np
import pytest

from geosam.inference.masks import (
    absolute_mask_center,
    create_mask_prediction,
    filter_predictions,
    is_center_inside_ownership,
    local_mask_nms,
    mask_area,
    mask_bbox,
    mask_center,
    mask_containment,
    mask_iou,
)
from geosam.inference.types import InferenceConfig, PixelBBox


def _mask(bbox: tuple[int, int, int, int], shape: tuple[int, int] = (100, 100)):
    mask = np.zeros(shape, dtype=bool)
    row_min, col_min, row_max, col_max = bbox
    mask[row_min:row_max, col_min:col_max] = True
    return mask


def _prediction(
    bbox: tuple[int, int, int, int],
    *,
    score: float,
    shape: tuple[int, int] = (100, 100),
):
    return create_mask_prediction(_mask(bbox, shape), score=score, label="building")


def test_mask_area_counts_true_pixels():
    assert mask_area(_mask((1, 2, 3, 5))) == 6


def test_mask_bbox_returns_half_open_bounds():
    mask = _mask((10, 20, 30, 40))

    assert mask_bbox(mask) == PixelBBox(row_min=10, row_max=30, col_min=20, col_max=40)


def test_mask_bbox_rejects_empty_mask():
    with pytest.raises(ValueError, match="empty"):
        mask_bbox(np.zeros((10, 10), dtype=bool))


def test_mask_center_returns_row_col_centroid():
    mask = _mask((10, 20, 30, 40))

    assert mask_center(mask) == pytest.approx((19.5, 29.5))


def test_absolute_mask_center_adds_tile_origin():
    mask = _mask((10, 20, 30, 40))

    assert absolute_mask_center(mask, (1000, 2000)) == pytest.approx((1019.5, 2029.5))


def test_is_center_inside_ownership_uses_half_open_bounds():
    bounds = (100.0, 200.0, 300.0, 400.0)

    assert is_center_inside_ownership((100.0, 300.0), bounds) is True
    assert is_center_inside_ownership((199.9, 399.9), bounds) is True
    assert is_center_inside_ownership((200.0, 350.0), bounds) is False
    assert is_center_inside_ownership((150.0, 400.0), bounds) is False


def test_create_mask_prediction_computes_area_and_bbox():
    prediction = _prediction((10, 20, 30, 40), score=0.9)

    assert prediction.area_px == 400
    assert prediction.bbox == PixelBBox(row_min=10, row_max=30, col_min=20, col_max=40)


def test_mask_iou_returns_expected_overlap():
    a = _mask((0, 0, 20, 20))
    b = _mask((10, 10, 30, 30))

    assert mask_iou(a, b) == pytest.approx(100 / 700)


def test_mask_containment_uses_smaller_area():
    large = _mask((0, 0, 80, 80))
    small = _mask((10, 10, 30, 30))

    assert mask_containment(large, small) == pytest.approx(1.0)


def test_local_mask_nms_drops_high_iou_duplicate():
    high = _prediction((10, 10, 50, 50), score=0.9)
    low = _prediction((11, 11, 49, 49), score=0.8)

    kept = local_mask_nms([low, high], iou_threshold=0.6, containment_ratio=0.9)

    assert len(kept) == 1
    assert kept[0] is high


def test_local_mask_nms_drops_contained_fragment():
    large = _prediction((0, 0, 80, 80), score=0.9)
    fragment = _prediction((10, 10, 30, 30), score=0.8)

    kept = local_mask_nms([large, fragment], iou_threshold=0.6, containment_ratio=0.9)

    assert len(kept) == 1
    assert kept[0] is large


def test_local_mask_nms_keeps_spatially_separate_masks():
    a = _prediction((0, 0, 20, 20), score=0.9)
    b = _prediction((70, 70, 90, 90), score=0.8)

    kept = local_mask_nms([a, b], iou_threshold=0.6, containment_ratio=0.9)

    assert kept == (a, b)


def test_filter_predictions_uses_global_ownership_with_pixel_origin():
    inside = _prediction((10, 20, 30, 40), score=0.9)
    outside = _prediction((80, 80, 90, 90), score=0.95)

    kept = filter_predictions(
        [inside, outside],
        InferenceConfig(score_threshold=0.5),
        ownership_bounds_pixel=(1010.0, 1040.0, 2010.0, 2050.0),
        pixel_origin=(1000, 2000),
    )

    assert kept == (inside,)


def test_filter_predictions_requires_origin_for_ownership_filter():
    prediction = _prediction((10, 10, 20, 20), score=0.9)

    with pytest.raises(ValueError, match="pixel_origin"):
        filter_predictions(
            [prediction],
            InferenceConfig(),
            ownership_bounds_pixel=(0.0, 100.0, 0.0, 100.0),
        )


def test_filter_predictions_applies_score_area_nms_and_max_count():
    low_score = _prediction((0, 0, 20, 20), score=0.1)
    too_small = _prediction((30, 30, 31, 31), score=0.9)
    duplicate_low = _prediction((50, 50, 80, 80), score=0.7)
    duplicate_high = _prediction((51, 51, 79, 79), score=0.95)
    separate = _prediction((0, 70, 20, 90), score=0.8)

    kept = filter_predictions(
        [low_score, too_small, duplicate_low, duplicate_high, separate],
        InferenceConfig(
            score_threshold=0.5,
            min_mask_area_px=10,
            max_masks_per_tile=1,
        ),
    )

    assert len(kept) == 1
    assert kept[0] is duplicate_high
