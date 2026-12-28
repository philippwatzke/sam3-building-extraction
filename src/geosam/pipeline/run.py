from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from affine import Affine

from geosam.domain import ModalityFilter
from geosam.inference.types import TileInferenceResult
from geosam.vector.attributes import AttributedPolygon, attribute_and_filter_polygons
from geosam.vector.export import export_polygons
from geosam.vector.nms import suppress_duplicate_polygons
from geosam.vector.polygonize import PolygonPrediction, polygonize_tile_result


@dataclass(frozen=True)
class TileVectorInput:
    """Tile inference result with its geospatial transform.

    Parameters
    ----------
    result : TileInferenceResult
        Filtered SAM mask predictions for one tile.
    transform : Affine
        Affine transform mapping tile-local pixels to raster CRS coordinates.
    """

    result: TileInferenceResult
    transform: Affine


@dataclass(frozen=True)
class VectorPipelineResult:
    """Result bundle of the vector postprocessing pipeline.

    Parameters
    ----------
    polygons : tuple[PolygonPrediction, ...]
        Polygonized mask predictions before raster filtering.
    attributed_polygons : tuple[AttributedPolygon, ...]
        Polygons after NDVI/nDSM attribution and threshold decisions.
    retained_polygons : tuple[AttributedPolygon, ...]
        Final polygons after filtering and global NMS.
    output_path : Path | None
        Written vector output path, or None if no export was requested.
    """

    polygons: tuple[PolygonPrediction, ...]
    attributed_polygons: tuple[AttributedPolygon, ...]
    retained_polygons: tuple[AttributedPolygon, ...]
    output_path: Path | None


def run_vector_postprocessing(
    tile_inputs: Sequence[TileVectorInput],
    *,
    filters: ModalityFilter,
    ndvi_raster_path: Path | str | None = None,
    ndsm_raster_path: Path | str | None = None,
    output_path: Path | str | None = None,
    crs: str = "EPSG:25832",
    min_area_m2: float = 0.0,
    global_nms_iou: float = 0.5,
    global_nms_containment: float = 0.9,
    include_rejected_export: bool = False,
) -> VectorPipelineResult:
    """Run vector postprocessing from tile masks to final polygons.

    Parameters
    ----------
    tile_inputs : Sequence[TileVectorInput]
        Tile inference results with matching affine transforms.
    filters : ModalityFilter
        NDVI/nDSM threshold configuration.
    ndvi_raster_path : Path | str | None, optional
        Optional NDVI raster used for polygon attribution.
    ndsm_raster_path : Path | str | None, optional
        Optional nDSM raster used for polygon attribution.
    output_path : Path | str | None, optional
        Optional vector output path. Supported suffixes are handled by
        ``export_polygons``.
    crs : str, default="EPSG:25832"
        CRS assigned to the exported vector output.
    min_area_m2 : float, default=0.0
        Minimum accepted polygon area during polygonization.
    global_nms_iou : float, default=0.5
        IoU threshold for global polygon duplicate suppression.
    global_nms_containment : float, default=0.9
        Containment threshold for global fragment suppression.
    include_rejected_export : bool, default=False
        Whether rejected polygons should be exported instead of only final
        retained polygons.

    Returns
    -------
    VectorPipelineResult
        Intermediate and final vector outputs.
    """

    if min_area_m2 < 0:
        raise ValueError("min_area_m2 must be non-negative")

    # Phase 1: Local tile polygonization and spatial referencing.
    polygons: list[PolygonPrediction] = []

    for tile_input in tile_inputs:
        polygons.extend(
            polygonize_tile_result(
                tile_input.result,
                tile_input.transform,
                min_area_m2=min_area_m2,
            )
        )

    # Phase 2: Multimodal raster attribution and threshold filtering
    attributed_polygons = attribute_and_filter_polygons(
        tuple(polygons),
        filters=filters,
        ndvi_raster_path=ndvi_raster_path,
        ndsm_raster_path=ndsm_raster_path,
    )

    # Phase 3: Global duplicate and fragment suppression.
    retained_polygons = suppress_duplicate_polygons(
        attributed_polygons,
        iou_threshold=global_nms_iou,
        containment_threshold=global_nms_containment,
    )

    # Phase 4: GIS vector export for validation and downstream evaluation.
    written_path: Path | None = None

    if output_path is not None:
        export_source = attributed_polygons if include_rejected_export else retained_polygons
        written_path = export_polygons(
            export_source,
            output_path,
            crs=crs,
            include_rejected=include_rejected_export,
        )

    return VectorPipelineResult(
        polygons=tuple(polygons),
        attributed_polygons=attributed_polygons,
        retained_polygons=retained_polygons,
        output_path=written_path,
    )
