import geopandas as gpd
import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.crs import CRS

from geosam.domain import ModalityFilter
from geosam.inference.masks import create_mask_prediction
from geosam.inference.types import InferenceConfig
from geosam.pipeline.local import run_local_raster_pipeline
from geosam.raster.tiling import TileConfig


class FakeSegmenter:
    def __init__(self, mask, *, score=0.8):
        self.mask = mask
        self.score = score
        self.calls = 0

    def predict(self, tile, prompt):
        self.calls += 1
        return [
            create_mask_prediction(
                self.mask,
                score=self.score,
                label=prompt,
            )
        ]


def _write_rgb_raster(path, data, *, nodata=None):
    transform = Affine.translation(0.0, data.shape[1]) * Affine.scale(1.0, -1.0)

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=3,
        dtype=str(data.dtype),
        crs=CRS.from_epsg(25832),
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(data)

    return path


def _write_single_band_raster(path, data):
    transform = Affine.translation(0.0, data.shape[0]) * Affine.scale(1.0, -1.0)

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
    ) as dst:
        dst.write(data, 1)

    return path


def test_run_local_raster_pipeline_processes_dop_tiles_and_exports_result(tmp_path):
    dop_data = np.full((3, 4, 4), 100, dtype=np.uint8)
    dop_path = _write_rgb_raster(tmp_path / "dop.tif", dop_data)

    ndsm_data = np.full((4, 4), 5.0, dtype=np.float32)
    ndsm_path = _write_single_band_raster(tmp_path / "ndsm.tif", ndsm_data)

    mask = np.zeros((4, 4), dtype=bool)
    mask[1:3, 1:3] = True

    segmenter = FakeSegmenter(mask, score=0.9)
    output_path = tmp_path / "result.gpkg"

    result = run_local_raster_pipeline(
        dop_raster_path=dop_path,
        prompt="building",
        segmenter=segmenter,
        filters=ModalityFilter(ndsm_min=2.0),
        ndsm_raster_path=ndsm_path,
        output_path=output_path,
        tile_config=TileConfig(size=4, overlap=2, center_margin=1),
        inference_config=InferenceConfig(score_threshold=0.5),
        min_area_m2=1.0,
    )

    assert segmenter.calls == 1
    assert result.processed_tile_count == 1
    assert result.skipped_tiles == ()
    assert len(result.vector_result.polygons) == 1
    assert len(result.vector_result.retained_polygons) == 1
    assert result.vector_result.output_path == output_path

    exported = gpd.read_file(output_path, layer="polygons")

    assert len(exported) == 1
    assert exported.crs.to_epsg() == 25832
    assert exported.iloc[0]["label"] == "building"
    assert exported.iloc[0]["score"] == pytest.approx(0.9)
    assert exported.iloc[0]["ndsm_mean"] == pytest.approx(5.0)


def test_run_local_raster_pipeline_skips_nodata_tiles_without_calling_segmenter(tmp_path):
    dop_data = np.zeros((3, 4, 4), dtype=np.uint8)
    dop_path = _write_rgb_raster(tmp_path / "dop_nodata.tif", dop_data, nodata=0)

    mask = np.zeros((4, 4), dtype=bool)
    mask[1:3, 1:3] = True

    segmenter = FakeSegmenter(mask)

    result = run_local_raster_pipeline(
        dop_raster_path=dop_path,
        prompt="building",
        segmenter=segmenter,
        filters=ModalityFilter(),
        tile_config=TileConfig(size=4, overlap=2, center_margin=1),
    )

    assert segmenter.calls == 0
    assert result.processed_tile_count == 0
    assert len(result.skipped_tiles) == 1
    assert result.vector_result.polygons == ()
    assert result.vector_result.retained_polygons == ()


def test_run_local_raster_pipeline_rejects_empty_prompt(tmp_path):
    dop_data = np.full((3, 4, 4), 100, dtype=np.uint8)
    dop_path = _write_rgb_raster(tmp_path / "dop.tif", dop_data)

    with pytest.raises(ValueError, match="prompt"):
        run_local_raster_pipeline(
            dop_raster_path=dop_path,
            prompt=" ",
            segmenter=FakeSegmenter(np.ones((4, 4), dtype=bool)),
            filters=ModalityFilter(),
            tile_config=TileConfig(size=4, overlap=2, center_margin=1),
        )


def test_run_local_raster_pipeline_rejects_ndsm_without_overlap(tmp_path):
    dop_data = np.full((3, 4, 4), 100, dtype=np.uint8)
    dop_path = _write_rgb_raster(tmp_path / "dop.tif", dop_data)

    ndsm_data = np.full((4, 4), 5.0, dtype=np.float32)
    shifted_ndsm_path = tmp_path / "ndsm_shifted.tif"

    with rasterio.open(
        shifted_ndsm_path,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=1,
        dtype="float32",
        crs=CRS.from_epsg(25832),
        transform=Affine.translation(1000.0, 1000.0) * Affine.scale(1.0, -1.0),
    ) as dst:
        dst.write(ndsm_data, 1)

    mask = np.zeros((4, 4), dtype=bool)
    mask[1:3, 1:3] = True

    segmenter = FakeSegmenter(mask)

    with pytest.raises(ValueError, match="overlap"):
        run_local_raster_pipeline(
            dop_raster_path=dop_path,
            prompt="building",
            segmenter=segmenter,
            filters=ModalityFilter(ndsm_min=2.0),
            ndsm_raster_path=shifted_ndsm_path,
            tile_config=TileConfig(size=4, overlap=2, center_margin=1),
        )

    assert segmenter.calls == 0
