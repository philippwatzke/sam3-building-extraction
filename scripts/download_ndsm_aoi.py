from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio

from geosam.config import Settings
from geosam.raster.elevation import derive_ndsm_from_dom_dgm, fetch_tiles_via_metalink


def parse_args() -> argparse.Namespace:
    """Parse command line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed command line arguments.
    """
    parser = argparse.ArgumentParser(description="Download DOM/DGM OpenData tiles and derive nDSM.")
    parser.add_argument("--minx", type=float, required=True)
    parser.add_argument("--miny", type=float, required=True)
    parser.add_argument("--maxx", type=float, required=True)
    parser.add_argument("--maxy", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _print_raster_summary(path: Path) -> None:
    with rasterio.open(path) as src:
        data = src.read(1, masked=True).astype("float32")
        values = data.compressed()
        min_value = float(np.min(values)) if values.size else float("nan")
        max_value = float(np.max(values)) if values.size else float("nan")

        print(f"path={path}")
        print(f"crs={src.crs}")
        print(f"size={src.width}x{src.height}")
        print(f"count={src.count}")
        print(f"dtype={src.dtypes[0]}")
        print(f"bounds={src.bounds}")
        print(f"min={min_value:.3f}")
        print(f"max={max_value:.3f}")


def main() -> int:
    """Run the local nDSM download workflow.

    Returns
    -------
    int
        Process exit code.
    """
    args = parse_args()
    settings = Settings()

    bbox = (args.minx, args.miny, args.maxx, args.maxy)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    dom = fetch_tiles_via_metalink(
        bbox,
        output_dir,
        metalink_url=settings.dom_metalink_url,
        cache_dir=settings.dom_tile_cache_dir,
        vrt_name="dom.vrt",
    )
    print(f"DOM VRT: {dom.path}")
    print(f"DOM tiles: {len(dom.tile_paths)}")

    dgm = fetch_tiles_via_metalink(
        bbox,
        output_dir,
        metalink_url=settings.dgm_metalink_url,
        cache_dir=settings.dgm_tile_cache_dir,
        vrt_name="dgm.vrt",
    )
    print(f"DGM VRT: {dgm.path}")
    print(f"DGM tiles: {len(dgm.tile_paths)}")

    ndsm = derive_ndsm_from_dom_dgm(
        dom_path=dom.path,
        dgm_path=dgm.path,
        out_path=output_dir / "ndsm.tif",
    )

    print("nDSM:")
    _print_raster_summary(ndsm.path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
