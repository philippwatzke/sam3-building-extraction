import numpy as np
import pytest

from geosam.inference.types import InferenceConfig, MaskPrediction, PixelBBox


def test_pixel_bbox_reports_dimensions_and_tuple():
    bbox = PixelBBox(row_min=2, row_max=8, col_min=3, col_max=10)

    assert bbox.height == 6
    assert bbox.width == 7
    assert bbox.as_tuple() == (2, 8, 3, 10)


def test_pixel_bbox_from_xyxy_converts_to_row_col_order():
    bbox = PixelBBox.from_xyxy([20.2, 10.4, 39.8, 29.6], shape=(100, 100))

    assert bbox == PixelBBox(row_min=10, row_max=30, col_min=20, col_max=40)


def test_pixel_bbox_from_xyxy_clamps_to_mask_shape():
    bbox = PixelBBox.from_xyxy([-5.0, -2.0, 120.0, 80.0], shape=(100, 100))

    assert bbox == PixelBBox(row_min=0, row_max=80, col_min=0, col_max=100)


def test_pixel_bbox_rejects_invalid_bounds():
    with pytest.raises(ValueError):
        PixelBBox(row_min=5, row_max=5, col_min=0, col_max=1)

    with pytest.raises(ValueError):
        PixelBBox(row_min=0, row_max=1, col_min=4, col_max=4)


def test_mask_prediction_validates_mask_dtype_and_area():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:4, 3:6] = True

    prediction = MaskPrediction(
        mask=mask,
        score=0.8,
        label="building",
        bbox=PixelBBox(2, 4, 3, 6),
        area_px=6,
    )

    assert prediction.score == 0.8


def test_mask_prediction_rejects_non_boolean_mask():
    mask = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError, match="boolean"):
        MaskPrediction(
            mask=mask,
            score=0.8,
            label="building",
            bbox=PixelBBox(0, 1, 0, 1),
            area_px=1,
        )


def test_mask_prediction_rejects_wrong_area():
    mask = np.zeros((10, 10), dtype=bool)
    mask[0:2, 0:2] = True

    with pytest.raises(ValueError, match="area_px"):
        MaskPrediction(
            mask=mask,
            score=0.8,
            label="building",
            bbox=PixelBBox(0, 2, 0, 2),
            area_px=3,
        )


@pytest.mark.parametrize(
    "config",
    [
        {"score_threshold": -0.1},
        {"score_threshold": 1.1},
        {"min_mask_area_px": 0},
        {"local_nms_iou": -0.1},
        {"local_nms_containment": 1.1},
        {"max_masks_per_tile": 0},
    ],
)
def test_inference_config_rejects_invalid_values(config):
    with pytest.raises(ValueError):
        InferenceConfig(**config)


def test_pixel_bbox_from_xyxy_clamps_rows_to_height_and_cols_to_width():
    bbox = PixelBBox.from_xyxy(
        [-10.0, 190.2, 150.0, 250.0],
        shape=(200, 100),
    )

    assert bbox == PixelBBox(row_min=190, row_max=200, col_min=0, col_max=100)
