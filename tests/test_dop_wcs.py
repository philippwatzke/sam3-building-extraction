from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest
import rasterio
import responses
from rasterio.enums import ColorInterp
from rasterio.transform import from_bounds

import geosam.raster.dop_wcs as dop_wcs
from geosam.domain import TilePreset
from geosam.raster.dop_wcs import (
    ChunkPlan,
    DOPDDownloadError,
    PreparedBBox,
    _build_session,
    _build_vrt,
    download_dop20,
    plan_chunk_grid,
    prepare_download_bbox,
    wcs_get_coverage_params,
)


def test_prepare_download_bbox_expands_medium_by_center_margin():
    result = prepare_download_bbox(
        minx=691000.1,
        miny=5335000.1,
        maxx=692000.1,
        maxy=5336000.1,
        preset=TilePreset.MEDIUM,
        origin_x=0.1,
        origin_y=0.1,
        step=0.2,
    )

    assert isinstance(result, PreparedBBox)
    assert result.aoi_bbox == pytest.approx((691000.1, 5335000.1, 692000.1, 5336000.1))
    assert result.download_bbox == pytest.approx((690936.1, 5334936.1, 692064.1, 5336064.1))


def test_prepare_download_bbox_snaps_unaligned_input_to_dop20_grid():
    result = prepare_download_bbox(
        minx=691000.15,
        miny=5335000.07,
        maxx=692000.05,
        maxy=5336000.11,
        preset=TilePreset.MEDIUM,
        origin_x=0.1,
        origin_y=0.1,
        step=0.2,
    )

    assert result.aoi_bbox == pytest.approx((691000.1, 5334999.9, 692000.1, 5336000.3))


def test_prepare_download_bbox_expands_small_aoi_to_at_least_one_tile_side():
    result = prepare_download_bbox(
        minx=691000.1,
        miny=5335000.1,
        maxx=691050.1,
        maxy=5335050.1,
        preset=TilePreset.MEDIUM,
        origin_x=0.1,
        origin_y=0.1,
        step=0.2,
    )

    minx, miny, maxx, maxy = result.download_bbox

    assert maxx - minx >= 204.8
    assert maxy - miny >= 204.8


def test_prepare_download_bbox_uses_preset_specific_margin():
    small = prepare_download_bbox(
        691000.1,
        5335000.1,
        692000.1,
        5336000.1,
        preset=TilePreset.SMALL,
        origin_x=0.1,
        origin_y=0.1,
        step=0.2,
    )
    large = prepare_download_bbox(
        691000.1,
        5335000.1,
        692000.1,
        5336000.1,
        preset=TilePreset.LARGE,
        origin_x=0.1,
        origin_y=0.1,
        step=0.2,
    )

    assert small.download_bbox == pytest.approx((690968.1, 5334968.1, 692032.1, 5336032.1))
    assert large.download_bbox == pytest.approx((690904.1, 5334904.1, 692096.1, 5336096.1))


def test_chunk_plan_reports_pixel_dimensions():
    chunk = ChunkPlan(
        row=0,
        col=0,
        minx=0.1,
        miny=0.1,
        maxx=204.9,
        maxy=204.9,
    )

    assert chunk.width_px() == 1024
    assert chunk.height_px() == 1024
    assert chunk.bbox() == (0.1, 0.1, 204.9, 204.9)


def test_plan_chunk_grid_keeps_small_extent_as_single_chunk():
    chunks = plan_chunk_grid(
        minx=0.1,
        miny=0.1,
        maxx=204.9,
        maxy=204.9,
        max_pixels=6000,
        step=0.2,
        origin_x=0.1,
        origin_y=0.1,
    )

    assert len(chunks) == 1
    assert chunks[0].row == 0
    assert chunks[0].col == 0
    assert chunks[0].width_px() == 1024
    assert chunks[0].height_px() == 1024


def test_plan_chunk_grid_splits_large_extent_with_seamless_edges():
    chunks = plan_chunk_grid(
        minx=0.1,
        miny=0.1,
        maxx=2400.1,
        maxy=2400.1,
        max_pixels=6000,
        step=0.2,
        origin_x=0.1,
        origin_y=0.1,
    )

    assert len(chunks) == 4
    assert chunks[0].bbox() == pytest.approx((0.1, 0.1, 1200.1, 1200.1))
    assert chunks[1].bbox() == pytest.approx((1200.1, 0.1, 2400.1, 1200.1))
    assert chunks[2].bbox() == pytest.approx((0.1, 1200.1, 1200.1, 2400.1))
    assert chunks[3].bbox() == pytest.approx((1200.1, 1200.1, 2400.1, 2400.1))

    assert chunks[0].maxx == pytest.approx(chunks[1].minx)
    assert chunks[0].maxy == pytest.approx(chunks[2].miny)


def test_wcs_get_coverage_params_uses_wcs_201_subset_form():
    chunk = ChunkPlan(row=0, col=0, minx=0.1, miny=0.1, maxx=204.9, maxy=204.9)

    params = wcs_get_coverage_params(
        chunk,
        coverage_id="OI.OrthoimageCoverage",
        wcs_version="2.0.1",
        fmt="image/tiff",
        crs="EPSG:25832",
    )

    keys = [key for key, _value in params]
    subsets = [value for key, value in params if key == "SUBSET"]
    values = dict((key, value) for key, value in params if key != "SUBSET")

    assert keys.count("SUBSET") == 2
    assert values["SERVICE"] == "WCS"
    assert values["VERSION"] == "2.0.1"
    assert values["REQUEST"] == "GetCoverage"
    assert values["COVERAGEID"] == "OI.OrthoimageCoverage"
    assert values["FORMAT"] == "image/tiff"
    assert values["SUBSETTINGCRS"].endswith("/25832")
    assert values["OUTPUTCRS"].endswith("/25832")
    assert subsets == ["X(0.1,204.9)", "Y(0.1,204.9)"]


def make_geotiff_bytes(
    bbox: tuple[float, float, float, float],
    *,
    width: int,
    height: int,
    band_count: int = 4,
    crs: str = "EPSG:25832",
) -> bytes:
    profile = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": band_count,
        "dtype": "uint8",
        "crs": crs,
        "transform": from_bounds(*bbox, width, height),
    }
    with rasterio.io.MemoryFile() as memfile:
        with memfile.open(**profile) as dst:
            for band_idx in range(1, band_count + 1):
                dst.write(
                    np.full((height, width), band_idx * 40, dtype=np.uint8),
                    band_idx,
                )
        return memfile.read()


def test_session_ignores_environment_proxies(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")

    session = _build_session()

    assert session.trust_env is False


def test_session_uses_basic_auth_when_credentials_provided():
    session = _build_session(username="user", password="secret")

    assert session.auth is not None


def test_download_dop20_http_success(tmp_path):
    def callback(request):
        query = parse_qs(urlparse(request.url).query)

        assert query["SERVICE"] == ["WCS"]
        assert query["VERSION"] == ["2.0.1"]
        assert query["REQUEST"] == ["GetCoverage"]
        assert query["COVERAGEID"] == ["OI.OrthoimageCoverage"]
        assert query["FORMAT"] == ["image/tiff"]
        assert query["SUBSET"] == ["X(0.1,204.9)", "Y(0.1,204.9)"]
        assert query["SUBSETTINGCRS"][0].endswith("/25832")
        assert query["OUTPUTCRS"][0].endswith("/25832")

        body = make_geotiff_bytes(
            (0.1, 0.1, 204.9, 204.9),
            width=1024,
            height=1024,
        )
        return (200, {"Content-Type": "image/tiff"}, body)

    with responses.RequestsMock() as rsps:
        rsps.add_callback(responses.GET, "http://example/wcs", callback=callback)

        vrt_path = download_dop20(
            bbox_utm=(0.1, 0.1, 204.9, 204.9),
            out_dir=tmp_path,
            wcs_url="http://example/wcs",
            coverage_id="OI.OrthoimageCoverage",
            wcs_version="2.0.1",
            fmt="image/tiff",
            crs="EPSG:25832",
            max_pixels=6000,
            origin_x=0.1,
            origin_y=0.1,
            username="user",
            password="pw",
        )

    assert vrt_path.exists()
    assert vrt_path.name == "out.vrt"

    with rasterio.open(vrt_path) as src:
        assert src.crs.to_string() == "EPSG:25832"
        assert src.count == 4
        assert src.width == 1024
        assert src.height == 1024
        assert src.bounds.left == pytest.approx(0.1)
        assert src.bounds.right == pytest.approx(204.9)


def test_download_dop20_rejects_xml_exception_report(tmp_path):
    with responses.RequestsMock() as rsps:
        rsps.add(
            responses.GET,
            "http://example/wcs",
            body=b"<?xml version='1.0'?><ExceptionReport />",
            status=200,
            content_type="text/xml",
        )

        with pytest.raises(DOPDDownloadError, match="non-tiff"):
            download_dop20(
                bbox_utm=(0.1, 0.1, 204.9, 204.9),
                out_dir=tmp_path,
                wcs_url="http://example/wcs",
                coverage_id="OI.OrthoimageCoverage",
                wcs_version="2.0.1",
                fmt="image/tiff",
                crs="EPSG:25832",
                max_pixels=6000,
                origin_x=0.1,
                origin_y=0.1,
            )


def write_test_tif(path: Path, bbox, value: int, *, band_count: int = 4) -> None:
    width = round((bbox[2] - bbox[0]) / 0.2)
    height = round((bbox[3] - bbox[1]) / 0.2)

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=band_count,
        dtype="uint8",
        crs="EPSG:25832",
        transform=from_bounds(*bbox, width, height),
    ) as dst:
        for band_idx in range(1, band_count + 1):
            dst.write(np.full((height, width), value, dtype=np.uint8), band_idx)


def test_build_vrt_mosaics_adjacent_chunks(tmp_path):
    left = tmp_path / "left.tif"
    right = tmp_path / "right.tif"

    write_test_tif(left, (0.1, 0.1, 204.9, 204.9), 10)
    write_test_tif(right, (204.9, 0.1, 409.7, 204.9), 20)

    vrt_path = tmp_path / "out.vrt"
    _build_vrt(vrt_path, [left, right], crs="EPSG:25832")

    with rasterio.open(vrt_path) as src:
        assert src.width == 2048
        assert src.height == 1024
        assert src.bounds.left == pytest.approx(0.1)
        assert src.bounds.right == pytest.approx(409.7)
        assert src.read(1, window=((0, 1), (1023, 1025))).tolist() == [[10, 20]]


def test_build_vrt_treats_fourth_band_as_data_not_alpha(tmp_path):
    path = tmp_path / "rgb_ir.tif"
    bbox = (0.1, 0.1, 204.9, 204.9)
    width = height = 1024

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=4,
        dtype="uint8",
        crs="EPSG:25832",
        transform=from_bounds(*bbox, width, height),
    ) as dst:
        dst.write(np.full((height, width), 10, dtype=np.uint8), 1)
        dst.write(np.full((height, width), 20, dtype=np.uint8), 2)
        dst.write(np.full((height, width), 30, dtype=np.uint8), 3)
        dst.write(np.zeros((height, width), dtype=np.uint8), 4)
        dst.colorinterp = (
            ColorInterp.red,
            ColorInterp.green,
            ColorInterp.blue,
            ColorInterp.alpha,
        )

    vrt_path = tmp_path / "out.vrt"
    _build_vrt(vrt_path, [path], crs="EPSG:25832")

    with rasterio.open(vrt_path) as src:
        assert src.count == 4
        assert src.colorinterp[3] == ColorInterp.undefined
        assert np.all(src.dataset_mask(window=((320, 704), (320, 704))) == 255)


def test_download_dop20_parallel_fetch_keeps_vrt_chunk_order(tmp_path, monkeypatch):
    calls = []
    built = {}

    def fake_fetch_chunk(session, wcs_url, coverage_id, chunk, out_path, **kwargs):
        out_path.write_bytes(b"chunk")
        calls.append((chunk.row, chunk.col))

    def fake_build_vrt(vrt_path, chunk_files, *, crs, step=0.2):
        built["files"] = [path.name for path in chunk_files]
        vrt_path.write_text("vrt", encoding="utf-8")

    monkeypatch.setattr(dop_wcs, "_fetch_chunk", fake_fetch_chunk)
    monkeypatch.setattr(dop_wcs, "_build_vrt", fake_build_vrt)

    vrt_path = download_dop20(
        bbox_utm=(0.1, 0.1, 409.7, 204.9),
        out_dir=tmp_path,
        wcs_url="http://example/wcs",
        coverage_id="OI.OrthoimageCoverage",
        wcs_version="2.0.1",
        fmt="image/tiff",
        crs="EPSG:25832",
        max_pixels=1024,
        origin_x=0.1,
        origin_y=0.1,
        download_workers=2,
    )

    assert vrt_path == tmp_path / "out.vrt"
    assert sorted(calls) == [(0, 0), (0, 1)]
    assert built["files"] == ["chunk_0_0.tif", "chunk_0_1.tif"]


def test_download_dop20_rejects_wrong_chunk_size(tmp_path):
    with responses.RequestsMock() as rsps:
        body = make_geotiff_bytes(
            (0.1, 0.1, 204.9, 204.9),
            width=512,
            height=512,
        )
        rsps.add(
            responses.GET,
            "http://example/wcs",
            body=body,
            status=200,
            content_type="image/tiff",
        )

        with pytest.raises(DOPDDownloadError, match="size mismatch"):
            download_dop20(
                bbox_utm=(0.1, 0.1, 204.9, 204.9),
                out_dir=tmp_path,
                wcs_url="http://example/wcs",
                coverage_id="OI.OrthoimageCoverage",
                wcs_version="2.0.1",
                fmt="image/tiff",
                crs="EPSG:25832",
                max_pixels=6000,
                origin_x=0.1,
                origin_y=0.1,
            )
