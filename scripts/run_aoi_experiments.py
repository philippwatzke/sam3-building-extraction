from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import rasterio

from geosam.config import Settings
from geosam.domain import ModalityFilter, TilePreset
from geosam.inference.sam3 import Sam3Segmenter
from geosam.inference.types import InferenceConfig
from geosam.pipeline.local import run_local_raster_pipeline
from geosam.raster.dop_wcs import download_dop20, prepare_download_bbox
from geosam.raster.elevation import derive_ndsm_from_dom_dgm, fetch_tiles_via_metalink
from geosam.raster.tiling import TileConfig
from geosam.vector.export import export_polygons


@dataclass(frozen=True)
class AoiConfig:
    """Evaluation AOI loaded from the matrix configuration.

    Parameters
    ----------
    name : str
        Stable AOI identifier used in input and output paths.
    split : str
        Evaluation split, usually ``is`` or ``oos``.
    structure : str
        Settlement structure category used for IS/OOS pairing.
    bbox : tuple[float, float, float, float]
        AOI bounds in EPSG:25832 as ``(minx, miny, maxx, maxy)``.

    """

    name: str
    split: str
    structure: str
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class PredictionPaths:
    """Prediction output paths for one AOI.

    Parameters
    ----------
    sam_only : pathlib.Path
        Final SAM-only prediction GeoPackage.
    ndsm : pathlib.Path
        Final nDSM-filtered prediction GeoPackage.
    ndsm_debug : pathlib.Path
        Debug GeoPackage with pre-NMS attributed nDSM predictions.

    """

    sam_only: Path
    ndsm: Path
    ndsm_debug: Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments.

    """
    parser = argparse.ArgumentParser(
        description="Run configured DOP20/SAM/nDSM experiments for evaluation AOIs.",
    )
    parser.add_argument(
        "--config",
        default=Path("configs/evaluation/building_matrix.json"),
        type=Path,
    )
    parser.add_argument("--split", choices=["is", "oos", "all"], default="is")
    parser.add_argument("--aoi", default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--tile-preset", choices=["small", "medium", "large"], default="medium")
    parser.add_argument("--prompt", default="building")
    parser.add_argument("--score-threshold", type=float, default=0.3)
    parser.add_argument("--min-polygon-area-m2", type=float, default=4.0)
    parser.add_argument("--ndsm-min", type=float, default=1.5)
    parser.add_argument("--ndsm-scenario-name", default="sam_ndsm_min15")
    parser.add_argument("--output-root", default=Path("data/results"), type=Path)
    parser.add_argument("--download-workers", type=int, default=1)
    parser.add_argument("--force-dop", action="store_true")
    parser.add_argument("--force-ndsm", action="store_true")
    parser.add_argument("--force-predictions", action="store_true")
    return parser.parse_args()


def build_prediction_paths(
    aoi: AoiConfig,
    *,
    output_root: Path,
    ndsm_scenario_name: str,
) -> PredictionPaths:
    """Build final and debug prediction paths for one AOI.

    Parameters
    ----------
    aoi : AoiConfig
        AOI being processed.
    output_root : pathlib.Path
        Root directory receiving final prediction outputs.
    ndsm_scenario_name : str
        Scenario suffix used for the nDSM-filtered prediction output.

    Returns
    -------
    PredictionPaths
        Final SAM-only, final nDSM and nDSM debug output paths.

    """
    return PredictionPaths(
        sam_only=output_root / f"{aoi.name}_sam_only.gpkg",
        ndsm=output_root / f"{aoi.name}_{ndsm_scenario_name}.gpkg",
        ndsm_debug=output_root / "debug" / f"{aoi.name}_{ndsm_scenario_name}_all.gpkg",
    )


def load_aois(path: Path) -> list[AoiConfig]:
    """Load AOI definitions from an evaluation matrix.

    Parameters
    ----------
    path : pathlib.Path
        Path to the matrix JSON file.

    Returns
    -------
    list[AoiConfig]
        Configured AOIs in matrix order.

    """
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return [
        AoiConfig(
            name=item["name"],
            split=item["split"],
            structure=item["structure"],
            bbox=tuple(float(value) for value in item["bbox"]),
        )
        for item in data["aois"]
    ]


def selected_aois(
    aois: list[AoiConfig],
    *,
    split: str,
    aoi_name: str | None,
) -> list[AoiConfig]:
    """Filter AOIs by split and optional explicit AOI name.

    Parameters
    ----------
    aois : list[AoiConfig]
        AOIs loaded from the matrix configuration.
    split : str
        Requested split, either ``is``, ``oos`` or ``all``.
    aoi_name : str | None
        Optional exact AOI name.

    Returns
    -------
    list[AoiConfig]
        AOIs matching the requested filters.

    Raises
    ------
    SystemExit
        If no AOI matches the requested filters.

    """
    selected = aois

    if split != "all":
        selected = [aoi for aoi in selected if aoi.split == split]

    if aoi_name is not None:
        selected = [aoi for aoi in selected if aoi.name == aoi_name]

    if not selected:
        raise SystemExit("No AOIs selected")

    return selected


def raster_bounds(path: Path) -> tuple[float, float, float, float]:
    """Return raster bounds in the internal pipeline CRS.

    Parameters
    ----------
    path : pathlib.Path
        Raster path.

    Returns
    -------
    tuple[float, float, float, float]
        Bounds as ``(left, bottom, right, top)``.

    Raises
    ------
    ValueError
        If the raster is not in EPSG:25832.

    """
    with rasterio.open(path) as src:
        if str(src.crs) != "EPSG:25832":
            raise ValueError(f"{path} must use EPSG:25832, got {src.crs}")
        bounds = src.bounds
        return (float(bounds.left), float(bounds.bottom), float(bounds.right), float(bounds.top))


def ensure_dop20(
    aoi: AoiConfig,
    *,
    settings: Settings,
    preset: TilePreset,
    output_dir: Path,
    download_workers: int,
    force: bool,
) -> Path:
    """Download DOP20 for one AOI if the VRT is missing or forced.

    Parameters
    ----------
    aoi : AoiConfig
        AOI to download.
    settings : geosam.config.Settings
        Runtime settings with WCS credentials and defaults.
    preset : geosam.domain.TilePreset
        Tile preset used for download-bounds expansion.
    output_dir : pathlib.Path
        Directory receiving WCS chunks and ``out.vrt``.
    download_workers : int
        Number of parallel download workers.
    force : bool
        Re-download even when ``out.vrt`` already exists.

    Returns
    -------
    pathlib.Path
        Path to the DOP20 VRT.

    """
    vrt_path = output_dir / "out.vrt"
    if vrt_path.exists() and not force:
        print(f"[{aoi.name}] DOP20 exists: {vrt_path}")
        return vrt_path

    prepared = prepare_download_bbox(
        *aoi.bbox,
        preset=preset,
        origin_x=settings.wcs_grid_origin_x,
        origin_y=settings.wcs_grid_origin_y,
    )

    print(f"[{aoi.name}] aoi_bbox={prepared.aoi_bbox}")
    print(f"[{aoi.name}] download_bbox={prepared.download_bbox}")

    return download_dop20(
        bbox_utm=prepared.download_bbox,
        out_dir=output_dir,
        wcs_url=settings.wcs_url,
        coverage_id=settings.wcs_coverage_id,
        wcs_version=settings.wcs_version,
        fmt=settings.wcs_format,
        crs=settings.wcs_crs,
        max_pixels=settings.wcs_max_pixels,
        origin_x=settings.wcs_grid_origin_x,
        origin_y=settings.wcs_grid_origin_y,
        username=settings.wcs_username,
        password=settings.wcs_password,
        download_workers=download_workers,
    )


def ensure_ndsm(
    aoi: AoiConfig,
    *,
    settings: Settings,
    dop_vrt: Path,
    output_dir: Path,
    force: bool,
) -> Path:
    """Derive nDSM for one AOI from the actual DOP20 raster bounds.

    Parameters
    ----------
    aoi : AoiConfig
        AOI being processed.
    settings : geosam.config.Settings
        Runtime settings with Metalink endpoints and cache directories.
    dop_vrt : pathlib.Path
        Downloaded DOP20 VRT. Its actual bounds define the nDSM request area.
    output_dir : pathlib.Path
        Directory receiving DOM/DGM VRT files and ``ndsm.tif``.
    force : bool
        Recreate the nDSM even when ``ndsm.tif`` already exists.

    Returns
    -------
    pathlib.Path
        Path to the derived nDSM GeoTIFF.

    """
    ndsm_path = output_dir / "ndsm.tif"
    if ndsm_path.exists() and not force:
        print(f"[{aoi.name}] nDSM exists: {ndsm_path}")
        return ndsm_path

    # Use actual DOP20 bounds so the derived nDSM covers the downloaded raster.
    bbox = raster_bounds(dop_vrt)
    output_dir.mkdir(parents=True, exist_ok=True)

    dom = fetch_tiles_via_metalink(
        bbox,
        output_dir,
        metalink_url=settings.dom_metalink_url,
        cache_dir=settings.dom_tile_cache_dir,
        vrt_name="dom.vrt",
    )
    dgm = fetch_tiles_via_metalink(
        bbox,
        output_dir,
        metalink_url=settings.dgm_metalink_url,
        cache_dir=settings.dgm_tile_cache_dir,
        vrt_name="dgm.vrt",
    )

    print(f"[{aoi.name}] DOM tiles={len(dom.tile_paths)}")
    print(f"[{aoi.name}] DGM tiles={len(dgm.tile_paths)}")

    return derive_ndsm_from_dom_dgm(
        dom_path=dom.path,
        dgm_path=dgm.path,
        out_path=ndsm_path,
    ).path


def run_prediction(
    *,
    aoi: AoiConfig,
    dop_vrt: Path,
    ndsm_path: Path | None,
    output_path: Path,
    debug_output_path: Path | None,
    segmenter: Sam3Segmenter,
    prompt: str,
    preset: TilePreset,
    score_threshold: float,
    min_polygon_area_m2: float,
    ndsm_min: float | None,
    force: bool,
) -> None:
    """Run one SAM prediction scenario.

    Parameters
    ----------
    aoi : AoiConfig
        AOI being processed.
    dop_vrt : pathlib.Path
        DOP20 raster used for tiling and SAM inference.
    ndsm_path : pathlib.Path | None
        Optional nDSM raster for height-based post-filtering.
    output_path : pathlib.Path
        GeoPackage path matching the evaluation matrix scenario template. This
        path receives only final retained polygons.
    debug_output_path : pathlib.Path | None
        Optional GeoPackage path receiving attributed pre-NMS polygons including
        rejected features for QGIS inspection.
    segmenter : geosam.inference.sam3.Sam3Segmenter
        SAM runtime adapter.
    prompt : str
        Text prompt passed to SAM.
    preset : geosam.domain.TilePreset
        Tile preset used for inference.
    score_threshold : float
        Minimum raw SAM mask score.
    min_polygon_area_m2 : float
        Minimum polygon area retained after polygonization.
    ndsm_min : float | None
        Optional minimum nDSM value for retaining polygons.
    force : bool
        Re-run prediction even when the output already exists.

    """
    if output_path.exists() and not force:
        print(f"[{aoi.name}] prediction exists: {output_path}")
        return

    filters = ModalityFilter(ndsm_min=ndsm_min)

    result = run_local_raster_pipeline(
        dop_raster_path=dop_vrt,
        prompt=prompt,
        segmenter=segmenter,
        filters=filters,
        output_path=None,
        tile_config=TileConfig.from_preset(preset),
        inference_config=InferenceConfig(
            score_threshold=score_threshold,
            min_mask_area_px=1,
            local_nms_iou=0.6,
            local_nms_containment=0.9,
        ),
        ndsm_raster_path=ndsm_path,
        min_area_m2=min_polygon_area_m2,
        global_nms_iou=0.5,
        global_nms_containment=0.9,
        include_rejected_export=False,
    )

    written_path = export_polygons(
        result.vector_result.retained_polygons,
        output_path,
        crs="EPSG:25832",
        include_rejected=False,
    )

    if debug_output_path is not None:
        export_polygons(
            result.vector_result.attributed_polygons,
            debug_output_path,
            crs="EPSG:25832",
            include_rejected=True,
        )
        print(f"[{aoi.name}] debug_output={debug_output_path}")

    print(f"[{aoi.name}] output={written_path}")
    print(f"[{aoi.name}] retained={len(result.vector_result.retained_polygons)}")


def main() -> int:
    """Run configured AOI experiments.

    Returns
    -------
    int
        Process exit code.

    """
    args = parse_args()
    settings = Settings()
    preset = TilePreset(args.tile_preset)

    aois = selected_aois(
        load_aois(args.config),
        split=args.split,
        aoi_name=args.aoi,
    )

    segmenter = Sam3Segmenter(
        checkpoint_path=args.checkpoint or settings.sam3_checkpoint,
        device=args.device or settings.sam3_device,
        image_preprocess=settings.sam_image_preprocess,
        clahe_clip_limit=settings.sam_clahe_clip_limit,
        clahe_tile_grid_size=settings.sam_clahe_tile_grid_size,
        clahe_blend=settings.sam_clahe_blend,
        image_gamma=settings.sam_image_gamma,
        image_brightness=settings.sam_image_brightness,
    )

    for aoi in aois:
        print(f"=== {aoi.name} ({aoi.split}, {aoi.structure}) ===")
        prediction_paths = build_prediction_paths(
            aoi,
            output_root=args.output_root,
            ndsm_scenario_name=args.ndsm_scenario_name,
        )

        dop_vrt = ensure_dop20(
            aoi,
            settings=settings,
            preset=preset,
            output_dir=Path("data/input") / aoi.name / "dop20",
            download_workers=args.download_workers,
            force=args.force_dop,
        )

        ndsm_path = ensure_ndsm(
            aoi,
            settings=settings,
            dop_vrt=dop_vrt,
            output_dir=Path("data/input") / aoi.name / "elevation",
            force=args.force_ndsm,
        )

        run_prediction(
            aoi=aoi,
            dop_vrt=dop_vrt,
            ndsm_path=None,
            output_path=prediction_paths.sam_only,
            debug_output_path=None,
            segmenter=segmenter,
            prompt=args.prompt,
            preset=preset,
            score_threshold=args.score_threshold,
            min_polygon_area_m2=args.min_polygon_area_m2,
            ndsm_min=None,
            force=args.force_predictions,
        )

        run_prediction(
            aoi=aoi,
            dop_vrt=dop_vrt,
            ndsm_path=ndsm_path,
            output_path=prediction_paths.ndsm,
            debug_output_path=prediction_paths.ndsm_debug,
            segmenter=segmenter,
            prompt=args.prompt,
            preset=preset,
            score_threshold=args.score_threshold,
            min_polygon_area_m2=args.min_polygon_area_m2,
            ndsm_min=args.ndsm_min,
            force=args.force_predictions,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
