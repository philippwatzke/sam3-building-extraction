import numpy as np
import pytest
from affine import Affine
from shapely.geometry import Polygon

from geosam.inference.masks import create_mask_prediction
from geosam.inference.types import TileInferenceResult
from geosam.vector.polygonize import polygonize_mask, polygonize_tile_result


def test_polygonize_mask_converts_pixels_to_metric_polygon():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:5, 3:7] = True
    transform = Affine.translation(100.0, 200.0) * Affine.scale(0.2, -0.2)

    geometry = polygonize_mask(mask, transform)

    assert geometry is not None
    assert isinstance(geometry, Polygon)
    assert geometry.area == pytest.approx(12 * 0.04)


def test_polygonize_mask_returns_none_for_empty_mask():
    mask = np.zeros((10, 10), dtype=bool)
    transform = Affine.identity()

    assert polygonize_mask(mask, transform) is None


def test_polygonize_mask_rejects_non_boolean_mask():
    mask = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError, match="boolean"):
        polygonize_mask(mask, Affine.identity())


def test_polygonize_mask_filters_small_geometries():
    mask = np.zeros((10, 10), dtype=bool)
    mask[0:1, 0:1] = True
    transform = Affine.scale(0.2, -0.2)

    assert polygonize_mask(mask, transform, min_area_m2=1.0) is None


def test_polygonize_tile_result_preserves_prediction_metadata():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:5, 3:7] = True

    prediction = create_mask_prediction(
        mask,
        score=0.75,
        label="building",
    )
    result = TileInferenceResult(
        tile_row=1,
        tile_col=2,
        pixel_origin=(0, 0),
        ownership_bounds_pixel=(0.0, 10.0, 0.0, 10.0),
        predictions=(prediction,),
    )

    polygons = polygonize_tile_result(
        result,
        Affine.translation(100.0, 200.0) * Affine.scale(0.2, -0.2),
    )

    assert len(polygons) == 1
    assert polygons[0].score == pytest.approx(0.75)
    assert polygons[0].label == "building"
    assert polygons[0].tile_row == 1
    assert polygons[0].tile_col == 2
    assert polygons[0].area_m2 == pytest.approx(12 * 0.04)
