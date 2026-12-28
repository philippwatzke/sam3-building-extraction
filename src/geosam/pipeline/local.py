from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import rasterio

from geosam.domain import ModalityFilter, TilePreset
from geosam.inference.segmenter import TileSegmenter, infer_tile
from geosam.inference.types import InferenceConfig
from geosam.pipeline.run import TileVectorInput, VectorPipelineResult, run_vector_postprocessing
from geosam.raster.tiling import EXPECTED_RASTER_CRS, NodataTile, TileConfig, iter_tiles
from geosam.raster.validation import validate_raster


@dataclass(frozen=True)
class LocalRasterPipelineResult:
    """Result bundle for a local raster pipeline run.

    Parameters
    ----------
    processed_tile_count : int
        Number of raster tiles passed to the segmenter.
    skipped_tiles : tuple[NodataTile, ...]
        Tiles skipped before inference because of NoData in the safe center.
    vector_result : VectorPipelineResult
        Polygonization, attribution, NMS and export result.
    """

    processed_tile_count: int
    skipped_tiles: tuple[NodataTile, ...]
    vector_result: VectorPipelineResult


def run_local_raster_pipeline(
    *,
    dop_raster_path: Path | str,
    prompt: str,
    segmenter: TileSegmenter,
    filters: ModalityFilter,
    output_path: Path | str | None = None,
    tile_config: TileConfig | None = None,
    inference_config: InferenceConfig | None = None,
    ndvi_raster_path: Path | str | None = None,
    ndsm_raster_path: Path | str | None = None,
    expected_crs: str | None = EXPECTED_RASTER_CRS,
    safe_center_nodata_threshold: float = 0.0,
    min_area_m2: float = 1.0,
    global_nms_iou: float = 0.5,
    global_nms_containment: float = 0.9,
    include_rejected_export: bool = False,
) -> LocalRasterPipelineResult:
    """Run the local raster pipeline from DOP tiles to vector output.

    Parameters
    ----------
    dop_raster_path : Path | str
        Local DOP20 GeoTIFF or VRT path.
    prompt : str
        Text prompt passed to the segmentation backend.
    segmenter : TileSegmenter
        Tile-local segmentation backend.
    filters : ModalityFilter
        NDVI/nDSM post-filter configuration.
    output_path : Path | str | None, optional
        Optional vector output path.
    tile_config : TileConfig | None, optional
        Tiling configuration. Defaults to the medium preset.
    inference_config : InferenceConfig | None, optional
        Tile-local mask filtering configuration.
    ndvi_raster_path : Path | str | None, optional
        Optional NDVI raster for attribution and filtering.
    ndsm_raster_path : Path | str | None, optional
        Optional nDSM raster for attribution and filtering.
    expected_crs : str | None, default="EPSG:25832"
        Expected CRS of the DOP raster. Set to None to disable validation.
    safe_center_nodata_threshold : float, default=0.0
        Maximum allowed NoData fraction inside the tile safe center.
    min_area_m2 : float, default=1.0
        Minimum polygon area retained after polygonization.
    global_nms_iou : float, default=0.5
        IoU threshold for global polygon duplicate suppression.
    global_nms_containment : float, default=0.9
        Containment threshold for global fragment suppression.
    include_rejected_export : bool, default=False
        Whether rejected polygons should be exported.

    Returns
    -------
    LocalRasterPipelineResult
        Tile processing counts and vector postprocessing result.
    """
    if not prompt.strip():
        raise ValueError("prompt must not be empty")

    tile_config = tile_config or TileConfig.from_preset(TilePreset.MEDIUM)
    inference_config = inference_config or InferenceConfig()

    with rasterio.open(dop_raster_path) as src:
        dop_bounds = (
            float(src.bounds.left),
            float(src.bounds.bottom),
            float(src.bounds.right),
            float(src.bounds.top),
        )

    validation_crs = expected_crs or EXPECTED_RASTER_CRS

    if ndvi_raster_path is not None:
        validate_raster(
            ndvi_raster_path,
            expected_crs=validation_crs,
            required_bounds=dop_bounds,
        )

    if ndsm_raster_path is not None:
        validate_raster(
            ndsm_raster_path,
            expected_crs=validation_crs,
            required_bounds=dop_bounds,
        )

    # Phase 1: Local DOP tiling and NoData rejection.
    tile_inputs: list[TileVectorInput] = []
    skipped_tiles: list[NodataTile] = []

    for tile in iter_tiles(
        dop_raster_path,
        tile_config,
        safe_center_nodata_threshold=safe_center_nodata_threshold,
        expected_crs=expected_crs,
    ):
        if isinstance(tile, NodataTile):
            skipped_tiles.append(tile)
            continue

        # Phase 2: Tile-local SAM inference and deterministic mask filtering.
        inference_result = infer_tile(
            tile,
            prompt=prompt,
            segmenter=segmenter,
            config=inference_config,
        )
        tile_inputs.append(
            TileVectorInput(
                result=inference_result,
                transform=tile.transform,
            )
        )

    # Phase 3: Polygonization, raster attribution, NMS and vector export.
    vector_result = run_vector_postprocessing(
        tile_inputs,
        filters=filters,
        ndvi_raster_path=ndvi_raster_path,
        ndsm_raster_path=ndsm_raster_path,
        output_path=output_path,
        min_area_m2=min_area_m2,
        global_nms_iou=global_nms_iou,
        global_nms_containment=global_nms_containment,
        include_rejected_export=include_rejected_export,
    )

    return LocalRasterPipelineResult(
        processed_tile_count=len(tile_inputs),
        skipped_tiles=tuple(skipped_tiles),
        vector_result=vector_result,
    )
