from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
from shapely.geometry import box

from geosam.evaluation.buildings import clean_polygon_geodataframe


@dataclass(frozen=True)
class ReferencePreparationConfig:
    """Configuration for preparing building-footprint reference data.

    Parameters
    ----------
    target_crs : str
        CRS expected by the evaluation pipeline.
    dissolve_touching : bool
        Whether adjacent footprint polygons should be dissolved into connected
        reference objects.
    gap_tolerance_m : float
        Buffer tolerance in meters used to close very small gaps before dissolve.
    min_area_m2 : float
        Minimum area retained in the prepared reference layer.
    """

    target_crs: str = "EPSG:25832"
    dissolve_touching: bool = False
    gap_tolerance_m: float = 0.0
    min_area_m2: float = 0.0


def aoi_frame(
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    *,
    crs: str,
) -> gpd.GeoDataFrame:
    """Create an AOI GeoDataFrame from metric bounds.

    Parameters
    ----------
    minx, miny, maxx, maxy : float
        AOI bounds in the target CRS.
    crs : str
        Coordinate reference system of the bounds.

    Returns
    -------
    geopandas.GeoDataFrame
        Single-row AOI geometry.
    """
    if minx >= maxx or miny >= maxy:
        raise ValueError("AOI bounds must satisfy minx < maxx and miny < maxy")

    return gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[box(minx, miny, maxx, maxy)],
        crs=crs,
    )


def aggregate_connected_footprints(
    gdf: gpd.GeoDataFrame,
    *,
    gap_tolerance_m: float = 0.0,
    min_area_m2: float = 0.0,
) -> gpd.GeoDataFrame:
    """Aggregate connected building footprints into evaluation objects.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Cleaned footprint geometries in a metric CRS.
    gap_tolerance_m : float, default=0.0
        Positive buffer tolerance used to close small gaps before dissolving.
        A value of ``0.0`` only dissolves actually touching polygons.
    min_area_m2 : float, default=0.0
        Minimum area retained after aggregation.

    Returns
    -------
    geopandas.GeoDataFrame
        Aggregated reference footprints with a ``reference_id`` column.
    """
    if gap_tolerance_m < 0:
        raise ValueError("gap_tolerance_m must be non-negative")
    if min_area_m2 < 0:
        raise ValueError("min_area_m2 must be non-negative")

    cleaned = clean_polygon_geodataframe(gdf)
    if min_area_m2 > 0:
        cleaned = cleaned[cleaned.geometry.area >= min_area_m2].copy()

    if cleaned.empty:
        return gpd.GeoDataFrame({"reference_id": []}, geometry=[], crs=gdf.crs)

    geometry = cleaned.geometry
    if gap_tolerance_m > 0:
        geometry = geometry.buffer(gap_tolerance_m)

    merged = geometry.union_all()

    if gap_tolerance_m > 0:
        merged = merged.buffer(-gap_tolerance_m)

    aggregated = gpd.GeoDataFrame(
        {"reference_id": [0]},
        geometry=[merged],
        crs=cleaned.crs,
    )
    aggregated = clean_polygon_geodataframe(aggregated)

    if min_area_m2 > 0:
        aggregated = aggregated[aggregated.geometry.area >= min_area_m2].copy()

    aggregated = aggregated.reset_index(drop=True)
    aggregated["reference_id"] = range(len(aggregated))
    return aggregated


def prepare_building_references(
    gdf: gpd.GeoDataFrame,
    *,
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    config: ReferencePreparationConfig,
) -> gpd.GeoDataFrame:
    """Clip, clean and optionally aggregate building references.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Raw reference footprints.
    minx, miny, maxx, maxy : float
        Evaluation AOI bounds in ``config.target_crs``.
    config : ReferencePreparationConfig
        Reference preparation parameters.

    Returns
    -------
    geopandas.GeoDataFrame
        Prepared reference layer for object-level evaluation.
    """
    if gdf.crs is None:
        raise ValueError("Input reference data has no CRS")

    references = gdf
    if references.crs != config.target_crs:
        references = references.to_crs(config.target_crs)

    aoi = aoi_frame(minx, miny, maxx, maxy, crs=config.target_crs)
    clipped = gpd.clip(references, aoi)
    clipped = clean_polygon_geodataframe(clipped)

    if config.dissolve_touching:
        return aggregate_connected_footprints(
            clipped,
            gap_tolerance_m=config.gap_tolerance_m,
            min_area_m2=config.min_area_m2,
        )

    if config.min_area_m2 > 0:
        clipped = clipped[clipped.geometry.area >= config.min_area_m2].copy()

    clipped = clipped.reset_index(drop=True)
    clipped["reference_id"] = range(len(clipped))
    return clipped
