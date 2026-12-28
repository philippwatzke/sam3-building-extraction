import geopandas as gpd
import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.crs import CRS

from geosam.domain import ModalityFilter
from geosam.inference.masks import create_mask_prediction
from geosam.inference.types import TileInferenceResult
from geosam.pipeline.run import TileVectorInput, run_vector_postprocessing


def _tile_result(mask, *, score=0.8, tile_row=0, tile_col=0):
    prediction = create_mask_prediction(
        mask,
        score=score,
        label="building",
    )

    return TileInferenceResult(
        tile_row=tile_row,
        tile_col=tile_col,
        pixel_origin=(0, 0),
        ownership_bounds_pixel=(0.0, mask.shape[0], 0.0, mask.shape[1]),
        predictions=(prediction,),
    )


def _write_single_band_raster(path, data):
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
    ) as dst:
        dst.write(data, 1)

    return path


def test_run_vector_postprocessing_polygonizes_attributes_filters_nms_and_exports(tmp_path):
    mask_a = np.zeros((10, 10), dtype=bool)
    mask_a[2:5, 2:5] = True

    mask_b = np.zeros((10, 10), dtype=bool)
    mask_b[2:5, 2:5] = True

    ndsm_data = np.full((10, 10), 5.0, dtype=np.float32)
    ndsm_path = _write_single_band_raster(tmp_path / "ndsm.tif", ndsm_data)

    transform = Affine.translation(0.0, 10.0) * Affine.scale(1.0, -1.0)
    output_path = tmp_path / "result.gpkg"

    result = run_vector_postprocessing(
        (
            TileVectorInput(_tile_result(mask_a, score=0.9), transform),
            TileVectorInput(_tile_result(mask_b, score=0.7, tile_col=1), transform),
        ),
        filters=ModalityFilter(ndsm_min=2.0),
        ndsm_raster_path=ndsm_path,
        output_path=output_path,
    )

    assert len(result.polygons) == 2
    assert len(result.attributed_polygons) == 2
    assert len(result.retained_polygons) == 1
    assert result.retained_polygons[0].score == pytest.approx(0.9)
    assert result.retained_polygons[0].ndsm_mean == pytest.approx(5.0)
    assert result.output_path == output_path

    exported = gpd.read_file(output_path, layer="polygons")

    assert len(exported) == 1
    assert exported.crs.to_epsg() == 25832
    assert exported.iloc[0]["score"] == pytest.approx(0.9)
    assert exported.iloc[0]["label"] == "building"


def test_run_vector_postprocessing_keeps_empty_result_without_export():
    result = run_vector_postprocessing(
        (),
        filters=ModalityFilter(),
    )

    assert result.polygons == ()
    assert result.attributed_polygons == ()
    assert result.retained_polygons == ()
    assert result.output_path is None


def test_run_vector_postprocessing_rejects_negative_min_area():
    with pytest.raises(ValueError, match="min_area_m2"):
        run_vector_postprocessing(
            (),
            filters=ModalityFilter(),
            min_area_m2=-1.0,
        )


def test_run_vector_postprocessing_can_export_rejected_polygons(tmp_path):
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:5, 2:5] = True

    ndsm_data = np.full((10, 10), 0.5, dtype=np.float32)
    ndsm_path = _write_single_band_raster(tmp_path / "ndsm.tif", ndsm_data)

    transform = Affine.translation(0.0, 10.0) * Affine.scale(1.0, -1.0)
    output_path = tmp_path / "rejected.gpkg"

    result = run_vector_postprocessing(
        (TileVectorInput(_tile_result(mask), transform),),
        filters=ModalityFilter(ndsm_min=2.0),
        ndsm_raster_path=ndsm_path,
        output_path=output_path,
        include_rejected_export=True,
    )

    assert len(result.attributed_polygons) == 1
    assert len(result.retained_polygons) == 0
    assert result.attributed_polygons[0].keep is False
    assert result.attributed_polygons[0].reject_reason == "LOW_NDSM"

    exported = gpd.read_file(output_path, layer="polygons")

    assert len(exported) == 1
    assert bool(exported.iloc[0]["keep"]) is False
    assert exported.iloc[0]["reject_reason"] == "LOW_NDSM"
