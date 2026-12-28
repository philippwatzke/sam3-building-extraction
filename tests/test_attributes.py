import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.crs import CRS
from shapely.geometry import box

from geosam.domain import ModalityFilter
from geosam.vector.attributes import (
    RasterStats,
    attribute_and_filter_polygon,
    attribute_and_filter_polygons,
    rejection_reason,
    sample_raster_stats_for_geometry,
)
from geosam.vector.polygonize import PolygonPrediction


def _write_single_band_raster(path, data, *, nodata=None):
    transform = Affine.translation(0.0, 10.0) * Affine.scale(1.0, -1.0)

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=str(data.dtype),
        crs=CRS.from_epsg(25832),
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(data, 1)

    return path


def _polygon() -> PolygonPrediction:
    geometry = box(2.0, 5.0, 5.0, 8.0)
    return PolygonPrediction(
        geometry=geometry,
        score=0.8,
        label="building",
        tile_row=1,
        tile_col=2,
        area_m2=float(geometry.area),
    )


def test_sample_raster_stats_for_geometry_reads_pixels_inside_polygon(tmp_path):
    data = np.arange(100, dtype=np.float32).reshape(10, 10)
    raster_path = _write_single_band_raster(tmp_path / "ndvi.tif", data)
    geometry = box(2.0, 5.0, 5.0, 8.0)

    stats = sample_raster_stats_for_geometry(raster_path, geometry)

    expected = data[2:5, 2:5]

    assert stats.valid_pixel_count == 9
    assert stats.mean == pytest.approx(float(expected.mean()))
    assert stats.median == pytest.approx(float(np.median(expected)))
    assert stats.min == pytest.approx(float(expected.min()))
    assert stats.max == pytest.approx(float(expected.max()))


def test_sample_raster_stats_for_geometry_ignores_nodata(tmp_path):
    data = np.full((10, 10), -9999.0, dtype=np.float32)
    data[3, 3] = 4.0
    raster_path = _write_single_band_raster(tmp_path / "ndsm.tif", data, nodata=-9999.0)
    geometry = box(2.0, 5.0, 5.0, 8.0)

    stats = sample_raster_stats_for_geometry(raster_path, geometry)

    assert stats.valid_pixel_count == 1
    assert stats.mean == pytest.approx(4.0)
    assert stats.median == pytest.approx(4.0)


def test_sample_raster_stats_for_geometry_returns_empty_stats_for_empty_geometry(tmp_path):
    data = np.ones((10, 10), dtype=np.float32)
    raster_path = _write_single_band_raster(tmp_path / "ndvi.tif", data)

    stats = sample_raster_stats_for_geometry(raster_path, box(0, 0, 0, 0))

    assert stats == RasterStats(
        mean=None,
        median=None,
        min=None,
        max=None,
        valid_pixel_count=0,
    )


def test_sample_raster_stats_for_geometry_rejects_invalid_band(tmp_path):
    data = np.ones((10, 10), dtype=np.float32)
    raster_path = _write_single_band_raster(tmp_path / "ndvi.tif", data)

    with pytest.raises(ValueError, match="band"):
        sample_raster_stats_for_geometry(raster_path, box(0, 0, 1, 1), band=0)


def test_rejection_reason_rejects_high_ndvi():
    ndvi = RasterStats(mean=0.72, median=0.7, min=0.6, max=0.8, valid_pixel_count=10)

    reason = rejection_reason(
        ndvi=ndvi,
        ndsm=None,
        filters=ModalityFilter(ndvi_max=0.4),
    )

    assert reason == "HIGH_NDVI"


def test_rejection_reason_rejects_low_ndsm():
    ndsm = RasterStats(mean=0.5, median=0.5, min=0.4, max=0.6, valid_pixel_count=10)

    reason = rejection_reason(
        ndvi=None,
        ndsm=ndsm,
        filters=ModalityFilter(ndsm_min=2.0),
    )

    assert reason == "LOW_NDSM"


def test_rejection_reason_keeps_polygon_without_active_thresholds():
    ndvi = RasterStats(mean=0.72, median=0.7, min=0.6, max=0.8, valid_pixel_count=10)

    reason = rejection_reason(
        ndvi=ndvi,
        ndsm=None,
        filters=ModalityFilter(),
    )

    assert reason is None


def test_attribute_and_filter_polygon_keeps_matching_polygon(tmp_path):
    ndvi_data = np.full((10, 10), 0.2, dtype=np.float32)
    ndsm_data = np.full((10, 10), 5.0, dtype=np.float32)

    ndvi_path = _write_single_band_raster(tmp_path / "ndvi.tif", ndvi_data)
    ndsm_path = _write_single_band_raster(tmp_path / "ndsm.tif", ndsm_data)

    result = attribute_and_filter_polygon(
        _polygon(),
        filters=ModalityFilter(ndvi_max=0.4, ndsm_min=2.0),
        ndvi_raster_path=ndvi_path,
        ndsm_raster_path=ndsm_path,
    )

    assert result.keep is True
    assert result.reject_reason is None
    assert result.ndvi_mean == pytest.approx(0.2)
    assert result.ndvi_median == pytest.approx(0.2)
    assert result.ndsm_mean == pytest.approx(5.0)
    assert result.ndsm_median == pytest.approx(5.0)
    assert result.score == pytest.approx(0.8)
    assert result.label == "building"
    assert result.tile_row == 1
    assert result.tile_col == 2


def test_attribute_and_filter_polygon_rejects_low_ndsm(tmp_path):
    ndsm_data = np.full((10, 10), 0.5, dtype=np.float32)
    ndsm_path = _write_single_band_raster(tmp_path / "ndsm.tif", ndsm_data)

    result = attribute_and_filter_polygon(
        _polygon(),
        filters=ModalityFilter(ndsm_min=2.0),
        ndsm_raster_path=ndsm_path,
    )

    assert result.keep is False
    assert result.reject_reason == "LOW_NDSM"


def test_attribute_and_filter_polygons_processes_tuple(tmp_path):
    ndsm_data = np.full((10, 10), 5.0, dtype=np.float32)
    ndsm_path = _write_single_band_raster(tmp_path / "ndsm.tif", ndsm_data)

    results = attribute_and_filter_polygons(
        (_polygon(),),
        filters=ModalityFilter(ndsm_min=2.0),
        ndsm_raster_path=ndsm_path,
    )

    assert len(results) == 1
    assert results[0].keep is True
