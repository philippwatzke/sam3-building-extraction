from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from geosam.domain import TilePreset
from geosam.raster.tiling import (
    NodataTile,
    RasterTile,
    TileConfig,
    iter_grid,
    iter_tiles,
    safe_center_polygon,
)


def _write_test_raster(
    path: Path,
    *,
    width: int = 1024,
    height: int = 1024,
    count: int = 4,
    band_values: tuple[int, ...] = (10, 20, 30, 40),
    nodata: int | None = None,
    center_nodata: bool = False,
    crs: str = "EPSG:25832",
) -> None:
    transform = from_origin(0.1, 0.1 + height * 0.2, 0.2, 0.2)

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=count,
        dtype="uint8",
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        for band_idx in range(1, count + 1):
            data = np.full(
                (height, width),
                band_values[band_idx - 1],
                dtype=np.uint8,
            )

            if center_nodata:
                data[320:704, 320:704] = 0

            dst.write(data, band_idx)


def test_tile_config_from_preset_uses_expected_values():
    small = TileConfig.from_preset(TilePreset.SMALL)
    medium = TileConfig.from_preset("medium")
    large = TileConfig.from_preset(TilePreset.LARGE)

    assert small.size == 1024
    assert small.overlap == 320
    assert small.center_margin == 160
    assert small.tile_step == 704
    assert small.safe_center_size == 704

    assert medium.overlap == 640
    assert medium.center_margin == 320
    assert medium.tile_step == 384
    assert medium.safe_center_size == 384

    assert large.overlap == 960
    assert large.center_margin == 480
    assert large.tile_step == 64
    assert large.safe_center_size == 64


@pytest.mark.parametrize(
    ("size", "overlap", "center_margin"),
    [
        (0, 0, 0),
        (1024, 1024, 320),
        (1024, 640, 512),
        (1024, 640, -1),
        (1024, 320, 200),
    ],
)
def test_tile_config_rejects_invalid_geometry(size, overlap, center_margin):
    with pytest.raises(ValueError):
        TileConfig(size=size, overlap=overlap, center_margin=center_margin)


def test_iter_grid_returns_single_tile_for_exact_fit():
    config = TileConfig.from_preset(TilePreset.MEDIUM)

    tiles = list(iter_grid(width=1024, height=1024, config=config))

    assert tiles == [(0, 0, 0, 0)]


def test_iter_grid_shifts_last_tile_to_raster_edge():
    config = TileConfig.from_preset(TilePreset.MEDIUM)

    tiles = list(iter_grid(width=1400, height=1024, config=config))

    assert tiles == [
        (0, 0, 0, 0),
        (0, 1, 0, 376),
    ]


def test_iter_tiles_reads_rgb_as_hwc_array(tmp_path):
    path = tmp_path / "dop.tif"
    _write_test_raster(path)

    config = TileConfig.from_preset(TilePreset.MEDIUM)
    result = list(iter_tiles(path, config))

    assert len(result) == 1
    assert isinstance(result[0], RasterTile)

    tile = result[0]
    assert tile.rgb.shape == (1024, 1024, 3)
    assert tuple(tile.rgb[0, 0]) == (10, 20, 30)
    assert tile.nir is None
    assert tile.pixel_origin == (0, 0)
    assert tile.tile_row == 0
    assert tile.tile_col == 0


def test_iter_tiles_reads_nir_when_requested(tmp_path):
    path = tmp_path / "dop_nir.tif"
    _write_test_raster(path)

    config = TileConfig.from_preset(TilePreset.MEDIUM)
    result = list(iter_tiles(path, config, read_nir=True))

    assert isinstance(result[0], RasterTile)
    assert result[0].nir is not None
    assert result[0].nir.shape == (1024, 1024)
    assert int(result[0].nir[0, 0]) == 40


def test_iter_tiles_rejects_nir_request_for_three_band_raster(tmp_path):
    path = tmp_path / "rgb.tif"
    _write_test_raster(path, count=3)

    config = TileConfig.from_preset(TilePreset.MEDIUM)

    with pytest.raises(ValueError, match="read_nir=True"):
        list(iter_tiles(path, config, read_nir=True))


def test_iter_tiles_marks_nodata_in_safe_center(tmp_path):
    path = tmp_path / "nodata.tif"
    _write_test_raster(path, count=3, nodata=0, center_nodata=True)

    config = TileConfig.from_preset(TilePreset.MEDIUM)
    result = list(iter_tiles(path, config))

    assert len(result) == 1
    assert isinstance(result[0], NodataTile)
    assert result[0].reason == "NODATA_PIXELS"
    assert result[0].nodata_fraction == pytest.approx(1.0)


def test_black_rgb_pixels_are_not_nodata_without_raster_mask(tmp_path):
    path = tmp_path / "black_valid.tif"
    _write_test_raster(path, count=3, band_values=(0, 0, 0))

    config = TileConfig.from_preset(TilePreset.MEDIUM)
    result = list(iter_tiles(path, config))

    assert isinstance(result[0], RasterTile)
    assert np.all(result[0].rgb == 0)
    assert np.all(result[0].nodata_mask == 0)


def test_iter_tiles_rejects_wrong_crs(tmp_path):
    path = tmp_path / "wrong_crs.tif"
    _write_test_raster(path, count=3, crs="EPSG:4326")

    config = TileConfig.from_preset(TilePreset.MEDIUM)

    with pytest.raises(ValueError, match="Raster CRS must be EPSG:25832"):
        list(iter_tiles(path, config))


def test_iter_tiles_computes_tile_transform_for_shifted_edge_tile(tmp_path):
    path = tmp_path / "wide.tif"
    _write_test_raster(path, width=1400, height=1024, count=3)

    config = TileConfig.from_preset(TilePreset.MEDIUM)
    result = list(iter_tiles(path, config))

    assert len(result) == 2
    assert isinstance(result[1], RasterTile)

    second_tile = result[1]
    assert second_tile.pixel_origin == (0, 376)
    assert second_tile.transform.c == pytest.approx(75.3)
    assert second_tile.transform.f == pytest.approx(204.9)


def test_iter_tiles_ownership_bounds_do_not_overlap_at_shifted_edge(tmp_path):
    path = tmp_path / "wide.tif"
    _write_test_raster(path, width=1400, height=1024, count=3)

    config = TileConfig.from_preset(TilePreset.MEDIUM)
    result = list(iter_tiles(path, config))

    left = result[0]
    right = result[1]

    assert isinstance(left, RasterTile)
    assert isinstance(right, RasterTile)

    assert left.ownership_bounds_pixel == pytest.approx((320, 704, 320, 696))
    assert right.ownership_bounds_pixel == pytest.approx((320, 704, 696, 1080))


def test_safe_center_polygon_returns_expected_crs_bounds(tmp_path):
    path = tmp_path / "dop.tif"
    _write_test_raster(path)

    config = TileConfig.from_preset(TilePreset.MEDIUM)
    tile = next(iter_tiles(path, config))

    assert isinstance(tile, RasterTile)

    polygon = safe_center_polygon(tile)

    assert polygon.bounds == pytest.approx((64.1, 64.1, 140.9, 140.9))
    assert polygon.area == pytest.approx(76.8 * 76.8)
