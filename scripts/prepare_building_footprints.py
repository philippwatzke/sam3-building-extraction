from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd

from geosam.evaluation.references import (
    ReferencePreparationConfig,
    prepare_building_references,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for reference footprint preparation."""
    parser = argparse.ArgumentParser(
        description="Prepare official building footprints for one EPSG:25832 AOI."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--layer", default=None)

    parser.add_argument("--minx", required=True, type=float)
    parser.add_argument("--miny", required=True, type=float)
    parser.add_argument("--maxx", required=True, type=float)
    parser.add_argument("--maxy", required=True, type=float)

    parser.add_argument("--target-crs", default="EPSG:25832")
    parser.add_argument("--dissolve-touching", action="store_true")
    parser.add_argument("--gap-tolerance-m", type=float, default=0.0)
    parser.add_argument("--min-area-m2", type=float, default=0.0)

    return parser.parse_args()


def _read_vector(
    path: Path,
    layer: str | None,
    bbox: tuple[float, float, float, float],
) -> gpd.GeoDataFrame:
    if layer is None:
        return gpd.read_file(path, bbox=bbox)

    return gpd.read_file(path, layer=layer, bbox=bbox)


def main() -> int:
    """Prepare building footprints for object-level evaluation."""
    args = parse_args()
    bbox = (args.minx, args.miny, args.maxx, args.maxy)

    gdf = _read_vector(args.input, args.layer, bbox=bbox)
    config = ReferencePreparationConfig(
        target_crs=args.target_crs,
        dissolve_touching=args.dissolve_touching,
        gap_tolerance_m=args.gap_tolerance_m,
        min_area_m2=args.min_area_m2,
    )

    prepared = prepare_building_references(
        gdf,
        minx=args.minx,
        miny=args.miny,
        maxx=args.maxx,
        maxy=args.maxy,
        config=config,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_file(args.output, driver="GPKG", layer="building_footprints")

    print(f"output={args.output}")
    print(f"crs={prepared.crs}")
    print(f"feature_count={len(prepared)}")
    print(f"bounds={tuple(round(v, 3) for v in prepared.total_bounds)}")
    print(f"dissolve_touching={args.dissolve_touching}")
    print(f"gap_tolerance_m={args.gap_tolerance_m}")
    print(f"min_area_m2={args.min_area_m2}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
