from __future__ import annotations

import argparse
from pathlib import Path

import rasterio

from geosam.config import Settings
from geosam.domain import TilePreset
from geosam.raster.dop_wcs import download_dop20, prepare_download_bbox


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for a DOP20 AOI download."""
    parser = argparse.ArgumentParser(
        description="Download a DOP20 AOI from the LDBV WCS and build a local VRT.",
    )

    parser.add_argument("--minx", required=True, type=float)
    parser.add_argument("--miny", required=True, type=float)
    parser.add_argument("--maxx", required=True, type=float)
    parser.add_argument("--maxy", required=True, type=float)

    parser.add_argument(
        "--tile-preset",
        choices=["small", "medium", "large"],
        default="medium",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory for downloaded chunks and generated VRT.",
    )
    parser.add_argument("--download-workers", type=int, default=1)

    return parser.parse_args()


def main() -> int:
    """Download one grid-aligned DOP20 AOI and print VRT metadata."""
    args = parse_args()
    settings = Settings()

    prepared = prepare_download_bbox(
        args.minx,
        args.miny,
        args.maxx,
        args.maxy,
        preset=TilePreset(args.tile_preset),
        origin_x=settings.wcs_grid_origin_x,
        origin_y=settings.wcs_grid_origin_y,
    )

    print(f"aoi_bbox={prepared.aoi_bbox}")
    print(f"download_bbox={prepared.download_bbox}")

    vrt_path = download_dop20(
        bbox_utm=prepared.download_bbox,
        out_dir=args.output_dir,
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
        download_workers=args.download_workers,
    )

    with rasterio.open(vrt_path) as src:
        print(f"vrt_path={vrt_path}")
        print(f"crs={src.crs}")
        print(f"width={src.width}")
        print(f"height={src.height}")
        print(f"bands={src.count}")
        print(f"bounds={src.bounds}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
