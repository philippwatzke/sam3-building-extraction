from __future__ import annotations

import argparse
from pathlib import Path

from geosam.config import Settings
from geosam.domain import ModalityFilter, TilePreset
from geosam.inference.sam3 import Sam3Segmenter
from geosam.inference.types import InferenceConfig
from geosam.pipeline.local import run_local_raster_pipeline
from geosam.raster.tiling import TileConfig


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for a local raster pipeline run."""
    parser = argparse.ArgumentParser(
        description="Run GeoSAM on a local DOP20 GeoTIFF/VRT and export polygons.",
    )

    parser.add_argument("--dop-raster", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prompt", default="building")

    parser.add_argument("--ndvi-raster", type=Path, default=None)
    parser.add_argument("--ndsm-raster", type=Path, default=None)

    parser.add_argument(
        "--tile-preset",
        choices=["small", "medium", "large"],
        default="medium",
    )
    parser.add_argument("--safe-center-nodata-threshold", type=float, default=0.0)

    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--image-preprocess",
        choices=["none", "gamma", "clahe", "ensemble"],
        default=None,
    )

    parser.add_argument("--score-threshold", type=float, default=0.0)
    parser.add_argument("--min-mask-area-px", type=int, default=1)
    parser.add_argument("--min-polygon-area-m2", type=float, default=1.0)

    parser.add_argument("--local-nms-iou", type=float, default=0.6)
    parser.add_argument("--local-nms-containment", type=float, default=0.9)
    parser.add_argument("--global-nms-iou", type=float, default=0.5)
    parser.add_argument("--global-nms-containment", type=float, default=0.9)

    parser.add_argument("--ndvi-min", type=float, default=None)
    parser.add_argument("--ndvi-max", type=float, default=None)
    parser.add_argument("--ndsm-min", type=float, default=None)
    parser.add_argument("--ndsm-max", type=float, default=None)

    parser.add_argument(
        "--include-rejected-export",
        action="store_true",
        help="Export rejected polygons as well as accepted polygons.",
    )

    return parser.parse_args()


def main() -> int:
    """Run the local pipeline from CLI arguments."""
    args = parse_args()
    settings = Settings()

    filters = ModalityFilter(
        ndvi_min=args.ndvi_min,
        ndvi_max=args.ndvi_max,
        ndsm_min=args.ndsm_min,
        ndsm_max=args.ndsm_max,
    )

    # NoData tiles are skipped before SAM inference to avoid wasting GPU time
    # and to prevent invalid border masks from entering vector postprocessing.
    if filters.needs_nir() and args.ndvi_raster is None:
        raise SystemExit("NDVI thresholds require --ndvi-raster")

    if filters.needs_ndsm() and args.ndsm_raster is None:
        raise SystemExit("nDSM thresholds require --ndsm-raster")

    # Keep SAM runtime construction in the CLI layer
    # so core pipeline code remains testable with fake segmenters.
    segmenter = Sam3Segmenter(
        checkpoint_path=args.checkpoint or settings.sam3_checkpoint,
        device=args.device or settings.sam3_device,
        image_preprocess=args.image_preprocess or settings.sam_image_preprocess,
        clahe_clip_limit=settings.sam_clahe_clip_limit,
        clahe_tile_grid_size=settings.sam_clahe_tile_grid_size,
        clahe_blend=settings.sam_clahe_blend,
        image_gamma=settings.sam_image_gamma,
        image_brightness=settings.sam_image_brightness,
    )

    # The local runner is the reproducible experiment entry
    # for fixed AOIs and parameter settings.
    result = run_local_raster_pipeline(
        dop_raster_path=args.dop_raster,
        prompt=args.prompt,
        segmenter=segmenter,
        filters=filters,
        output_path=args.output,
        tile_config=TileConfig.from_preset(TilePreset(args.tile_preset)),
        inference_config=InferenceConfig(
            score_threshold=args.score_threshold,
            min_mask_area_px=args.min_mask_area_px,
            local_nms_iou=args.local_nms_iou,
            local_nms_containment=args.local_nms_containment,
        ),
        ndvi_raster_path=args.ndvi_raster,
        ndsm_raster_path=args.ndsm_raster,
        safe_center_nodata_threshold=args.safe_center_nodata_threshold,
        min_area_m2=args.min_polygon_area_m2,
        global_nms_iou=args.global_nms_iou,
        global_nms_containment=args.global_nms_containment,
        include_rejected_export=args.include_rejected_export,
    )

    print(f"processed_tiles={result.processed_tile_count}")
    print(f"skipped_tiles={len(result.skipped_tiles)}")
    print(f"polygon_count={len(result.vector_result.polygons)}")
    print(f"attributed_polygon_count={len(result.vector_result.attributed_polygons)}")
    print(f"retained_polygon_count={len(result.vector_result.retained_polygons)}")
    print(f"output_path={result.vector_result.output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
