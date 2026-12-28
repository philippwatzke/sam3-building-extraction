import numpy as np
import pytest
import rasterio
import responses
from rasterio.transform import from_bounds

from geosam.raster.elevation import (
    ElevationDownloadError,
    derive_ndsm_from_dom_dgm,
    fetch_tiles_via_metalink,
)


def _make_single_band_geotiff_bytes(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
    *,
    fill: float = 5.0,
    dtype: str = "float32",
) -> bytes:
    transform = from_bounds(*bbox, width, height)
    profile = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": 1,
        "dtype": dtype,
        "crs": "EPSG:25832",
        "transform": transform,
    }
    arr = np.full((height, width), fill, dtype=dtype)

    with rasterio.io.MemoryFile() as memfile:
        with memfile.open(**profile) as dst:
            dst.write(arr, 1)
        return memfile.read()


def test_fetch_tiles_via_metalink_downloads_tiles_and_builds_vrt(tmp_path):
    metalink = """<?xml version="1.0" encoding="UTF-8"?>
<metalink xmlns="urn:ietf:params:xml:ns:metalink">
  <file name="dom_tile.tif">
    <url>http://example/dom_tile.tif</url>
  </file>
</metalink>
"""
    bbox = (690000.0, 5334000.0, 690010.0, 5334010.0)
    tile_bytes = _make_single_band_geotiff_bytes(bbox, 10, 10, fill=123.0)

    with responses.RequestsMock() as rsps:
        rsps.add(
            responses.POST,
            "http://example/metalink/dom",
            body=metalink,
            status=200,
            content_type="application/metalink4+xml",
        )
        rsps.add(
            responses.GET,
            "http://example/dom_tile.tif",
            body=tile_bytes,
            status=200,
            content_type="image/tiff",
        )

        result = fetch_tiles_via_metalink(
            bbox,
            tmp_path / "job",
            metalink_url="http://example/metalink/dom",
            cache_dir=tmp_path / "cache",
            vrt_name="dom.vrt",
        )

    assert result.path == tmp_path / "job" / "dom.vrt"
    assert result.tile_paths == (tmp_path / "cache" / "dom_tile.tif",)

    with rasterio.open(result.path) as src:
        assert src.count == 1
        np.testing.assert_allclose(src.read(1).mean(), 123.0, atol=1e-3)


def test_fetch_tiles_via_metalink_sets_text_plain_content_type(tmp_path):
    captured = {}
    bbox = (690000.0, 5334000.0, 690010.0, 5334010.0)
    tile_bytes = _make_single_band_geotiff_bytes(bbox, 10, 10)

    def metalink_callback(request):
        captured["content_type"] = request.headers.get("Content-Type", "")
        captured["body"] = request.body
        body = """<?xml version="1.0" encoding="UTF-8"?>
<metalink xmlns="urn:ietf:params:xml:ns:metalink">
  <file name="ok.tif"><url>http://example/ok.tif</url></file>
</metalink>"""
        return 200, {"Content-Type": "application/metalink4+xml"}, body

    with responses.RequestsMock() as rsps:
        rsps.add_callback(
            responses.POST,
            "http://example/metalink/dom",
            callback=metalink_callback,
        )
        rsps.add(
            responses.GET,
            "http://example/ok.tif",
            body=tile_bytes,
            status=200,
            content_type="image/tiff",
        )

        fetch_tiles_via_metalink(
            bbox,
            tmp_path / "job",
            metalink_url="http://example/metalink/dom",
            cache_dir=tmp_path / "cache",
        )

    body = captured["body"].decode("utf-8")
    assert captured["content_type"].startswith("text/plain")
    assert body.startswith("SRID=4326;POLYGON((")


def test_fetch_tiles_via_metalink_rejects_path_traversal_filename(tmp_path):
    metalink = """<?xml version="1.0" encoding="UTF-8"?>
<metalink xmlns="urn:ietf:params:xml:ns:metalink">
  <file name="../../../evil.tif">
    <url>http://example/evil.tif</url>
  </file>
</metalink>
"""

    with responses.RequestsMock() as rsps:
        rsps.add(
            responses.POST,
            "http://example/metalink/dom",
            body=metalink,
            status=200,
            content_type="application/metalink4+xml",
        )

        with pytest.raises(ElevationDownloadError, match="invalid tile filename"):
            fetch_tiles_via_metalink(
                (690000.0, 5334000.0, 690010.0, 5334010.0),
                tmp_path / "job",
                metalink_url="http://example/metalink/dom",
                cache_dir=tmp_path / "cache",
            )


def test_fetch_tiles_via_metalink_rejects_empty_response(tmp_path):
    with responses.RequestsMock() as rsps:
        rsps.add(
            responses.POST,
            "http://example/metalink/dom",
            body='<metalink xmlns="urn:ietf:params:xml:ns:metalink"/>',
            status=200,
            content_type="application/metalink4+xml",
        )

        with pytest.raises(ElevationDownloadError, match="did not contain files"):
            fetch_tiles_via_metalink(
                (690000.0, 5334000.0, 690010.0, 5334010.0),
                tmp_path / "job",
                metalink_url="http://example/metalink/dom",
            )


def test_fetch_tiles_via_metalink_atomic_write_recovers_from_partial_file(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "ok.tif.part").write_bytes(b"broken")

    bbox = (690000.0, 5334000.0, 690010.0, 5334010.0)
    tile_bytes = _make_single_band_geotiff_bytes(bbox, 10, 10, fill=42.0)

    metalink = """<?xml version="1.0" encoding="UTF-8"?>
<metalink xmlns="urn:ietf:params:xml:ns:metalink">
  <file name="ok.tif"><url>http://example/ok.tif</url></file>
</metalink>"""

    with responses.RequestsMock() as rsps:
        rsps.add(
            responses.POST,
            "http://example/metalink/dom",
            body=metalink,
            status=200,
            content_type="application/metalink4+xml",
        )
        rsps.add(
            responses.GET,
            "http://example/ok.tif",
            body=tile_bytes,
            status=200,
            content_type="image/tiff",
        )

        fetch_tiles_via_metalink(
            bbox,
            tmp_path / "job",
            metalink_url="http://example/metalink/dom",
            cache_dir=cache_dir,
        )

    assert (cache_dir / "ok.tif").exists()
    assert not (cache_dir / "ok.tif.part").exists()


def test_derive_ndsm_from_dom_minus_dgm(tmp_path):
    bbox = (690000.0, 5334000.0, 690010.0, 5334010.0)
    dom_path = tmp_path / "dom.tif"
    dgm_path = tmp_path / "dgm.tif"
    out_path = tmp_path / "ndsm.tif"

    dom_path.write_bytes(_make_single_band_geotiff_bytes(bbox, 10, 10, fill=125.0))
    dgm_path.write_bytes(_make_single_band_geotiff_bytes(bbox, 10, 10, fill=120.0))

    result = derive_ndsm_from_dom_dgm(
        dom_path=dom_path,
        dgm_path=dgm_path,
        out_path=out_path,
    )

    assert result.path == out_path

    with rasterio.open(out_path) as src:
        assert src.count == 1
        assert src.dtypes[0] == "float32"
        assert src.crs.to_epsg() == 25832
        np.testing.assert_allclose(src.read(1), 5.0, atol=1e-5)


def test_derive_ndsm_resamples_dgm_onto_finer_dom_grid(tmp_path):
    bbox = (690000.0, 5334000.0, 690010.0, 5334010.0)
    dom_path = tmp_path / "dom.tif"
    dgm_path = tmp_path / "dgm.tif"
    out_path = tmp_path / "ndsm.tif"

    dom_path.write_bytes(_make_single_band_geotiff_bytes(bbox, 50, 50, fill=105.0))
    dgm_path.write_bytes(_make_single_band_geotiff_bytes(bbox, 10, 10, fill=100.0))

    derive_ndsm_from_dom_dgm(
        dom_path=dom_path,
        dgm_path=dgm_path,
        out_path=out_path,
    )

    with rasterio.open(out_path) as src:
        assert src.width == 50
        assert src.height == 50
        np.testing.assert_allclose(src.read(1), 5.0, atol=1e-4)


def test_derive_ndsm_writes_geotiff_when_dom_source_is_vrt(tmp_path):
    bbox = (690000.0, 5334000.0, 690010.0, 5334010.0)
    dom_tile = tmp_path / "dom_tile.tif"
    dgm_path = tmp_path / "dgm.tif"
    vrt_path = tmp_path / "dom.vrt"
    out_path = tmp_path / "ndsm.tif"

    dom_tile.write_bytes(_make_single_band_geotiff_bytes(bbox, 10, 10, fill=125.0))
    dgm_path.write_bytes(_make_single_band_geotiff_bytes(bbox, 10, 10, fill=120.0))

    vrt_path.write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<VRTDataset rasterXSize="10" rasterYSize="10">
  <SRS>EPSG:25832</SRS>
  <GeoTransform>{bbox[0]}, 1.0, 0.0, {bbox[3]}, 0.0, -1.0</GeoTransform>
  <VRTRasterBand dataType="Float32" band="1">
    <SimpleSource>
      <SourceFilename relativeToVRT="1">{dom_tile.name}</SourceFilename>
      <SourceBand>1</SourceBand>
      <SrcRect xOff="0" yOff="0" xSize="10" ySize="10"/>
      <DstRect xOff="0" yOff="0" xSize="10" ySize="10"/>
    </SimpleSource>
  </VRTRasterBand>
</VRTDataset>
""",
        encoding="utf-8",
    )

    derive_ndsm_from_dom_dgm(
        dom_path=vrt_path,
        dgm_path=dgm_path,
        out_path=out_path,
    )

    with rasterio.open(out_path) as src:
        assert src.driver == "GTiff"
        np.testing.assert_allclose(src.read(1), 5.0, atol=1e-5)
