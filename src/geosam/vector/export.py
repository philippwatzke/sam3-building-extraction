from __future__ import annotations

from pathlib import Path

import geopandas as gpd

from geosam.vector.attributes import AttributedPolygon

EXPORT_COLUMNS = [
    "score",
    "label",
    "tile_row",
    "tile_col",
    "area_m2",
    "ndvi_mean",
    "ndvi_median",
    "ndsm_mean",
    "ndsm_median",
    "keep",
    "reject_reason",
    "geometry",
]


def polygons_to_geodataframe(
    polygons: tuple[AttributedPolygon, ...],
    *,
    crs: str = "EPSG:25832",
    include_rejected: bool = False,
) -> gpd.GeoDataFrame:
    """Convert attributed polygons to a GeoDataFrame.

    Parameters
    ----------
    polygons : tuple[AttributedPolygon, ...]
        Attributed polygon predictions after raster filtering and NMS.
    crs : str, default="EPSG:25832"
        Coordinate reference system of the polygon geometries.
    include_rejected : bool, default=False
        Whether rejected polygons should be included in the output.

    Returns
    -------
    geopandas.GeoDataFrame
        GeoDataFrame with prediction attributes and polygon geometry.
    """
    rows = []

    for polygon in polygons:
        if not include_rejected and not polygon.keep:
            continue

        rows.append(
            {
                "score": polygon.score,
                "label": polygon.label,
                "tile_row": polygon.tile_row,
                "tile_col": polygon.tile_col,
                "area_m2": polygon.area_m2,
                "ndvi_mean": polygon.ndvi_mean,
                "ndvi_median": polygon.ndvi_median,
                "ndsm_mean": polygon.ndsm_mean,
                "ndsm_median": polygon.ndsm_median,
                "keep": polygon.keep,
                "reject_reason": polygon.reject_reason,
                "geometry": polygon.geometry,
            }
        )

    return gpd.GeoDataFrame(rows, columns=EXPORT_COLUMNS, geometry="geometry", crs=crs)


def _driver_from_suffix(path: Path) -> str:
    """Return the GDAL driver for a vector output path."""

    suffix = path.suffix.lower()

    if suffix == ".gpkg":
        return "GPKG"
    if suffix in {".geojson", ".json"}:
        return "GeoJSON"

    raise ValueError("output_path must end with .gpkg, .geojson, or .json")


def export_polygons(
    polygons: tuple[AttributedPolygon, ...],
    output_path: Path | str,
    *,
    crs: str = "EPSG:25832",
    include_rejected: bool = False,
    layer: str = "polygons",
) -> Path:
    """Export attributed polygons to a GIS vector file.

    Parameters
    ----------
    polygons : tuple[AttributedPolygon, ...]
        Attributed polygon predictions after raster filtering and NMS.
    output_path : Path | str
        Output path ending in ``.gpkg``, ``.geojson`` or ``.json``.
    crs : str, default="EPSG:25832"
        Coordinate reference system of the polygon geometries.
    include_rejected : bool, default=False
        Whether rejected polygons should be written.
    layer : str, default="polygons"
        GeoPackage layer name. Ignored for GeoJSON.

    Returns
    -------
    Path
        Written output path.

    Raises
    ------
    ValueError
        If no polygons are available for export or the suffix is unsupported.
    """

    path = Path(output_path)
    driver = _driver_from_suffix(path)

    gdf = polygons_to_geodataframe(
        polygons,
        crs=crs,
        include_rejected=include_rejected,
    )

    if gdf.empty:
        raise ValueError("No polygons available for export")

    path.parent.mkdir(parents=True, exist_ok=True)

    if driver == "GPKG":
        gdf.to_file(path, driver=driver, layer=layer)
    else:
        gdf.to_file(path, driver=driver)

    return path
