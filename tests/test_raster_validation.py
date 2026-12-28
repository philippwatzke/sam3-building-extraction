import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.crs import CRS

from geosam.raster.validation import bounds_intersect, validate_raster


def _write_raster(path, *, crs="EPSG:25832", width=10, height=10):
    transform = Affine.translation(100.0, 200.0) * Affine.scale(1.0, -1.0)

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype="float32",
        crs=CRS.from_string(crs),
        transform=transform,
    ) as dst:
        dst.write(np.ones((height, width), dtype=np.float32), 1)

    return path


def test_bounds_intersect_accepts_overlapping_bounds():
    assert bounds_intersect(
        (0.0, 0.0, 10.0, 10.0),
        (5.0, 5.0, 15.0, 15.0),
    )


def test_bounds_intersect_rejects_disjoint_bounds():
    assert not bounds_intersect(
        (0.0, 0.0, 10.0, 10.0),
        (20.0, 20.0, 30.0, 30.0),
    )


def test_validate_raster_returns_metadata(tmp_path):
    path = _write_raster(tmp_path / "ndsm.tif")

    result = validate_raster(path)

    assert result.path == path
    assert result.crs == "EPSG:25832"
    assert result.width == 10
    assert result.height == 10
    assert result.band_count == 1
    assert result.bounds == pytest.approx((100.0, 190.0, 110.0, 200.0))
    assert result.pixel_size_x == pytest.approx(1.0)
    assert result.pixel_size_y == pytest.approx(1.0)


def test_validate_raster_rejects_wrong_crs(tmp_path):
    path = _write_raster(tmp_path / "wrong_crs.tif", crs="EPSG:4326")

    with pytest.raises(ValueError, match="CRS"):
        validate_raster(path)


def test_validate_raster_rejects_missing_overlap(tmp_path):
    path = _write_raster(tmp_path / "ndsm.tif")

    with pytest.raises(ValueError, match="overlap"):
        validate_raster(
            path,
            required_bounds=(500.0, 500.0, 600.0, 600.0),
        )


def test_validate_raster_accepts_required_overlap(tmp_path):
    path = _write_raster(tmp_path / "ndsm.tif")

    result = validate_raster(
        path,
        required_bounds=(105.0, 195.0, 115.0, 205.0),
    )

    assert result.path == path
