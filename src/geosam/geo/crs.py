from functools import cache

import pyproj

WGS84_CRS = "EPSG:4326"
PIPELINE_CRS = "EPSG:25832"


# Cache transformer construction, not individual bbox transformations:
# AOI bounds are highly variable and cheap to transform.
@cache
def transformer_4326_to_25832() -> pyproj.Transformer:
    """Return a cached transformer from WGS84 to the internal pipeline CRS.

    Returns
    -------
    pyproj.Transformer
        Transformer from EPSG:4326 to EPSG:25832 using longitude/latitude input order.

    Notes
    -----
    `always_xy=True` is required so callers consistently pass coordinates as
    `(lon, lat)` instead of depending on CRS axis metadata.
    """
    return pyproj.Transformer.from_crs(WGS84_CRS, PIPELINE_CRS, always_xy=True)


@cache
def transformer_25832_to_4326() -> pyproj.Transformer:
    """Return a cached transformer from the internal pipeline CRS to WGS84.

    Returns
    -------
    pyproj.Transformer
        Transformer from EPSG:25832 to EPSG:4326 using x/y input order.
    """
    return pyproj.Transformer.from_crs(PIPELINE_CRS, WGS84_CRS, always_xy=True)


def transform_bbox_wgs84_to_utm(
    lon_min: float,
    lat_min: float,
    lon_max: float,
    lat_max: float,
    densify_pts: int = 21,
) -> tuple[float, float, float, float]:
    """Transform WGS84 bounds to the internal EPSG:25832 CRS.

    Parameters
    ----------
    lon_min : float
        Minimum longitude in EPSG:4326.
    lat_min : float
        Minimum latitude in EPSG:4326.
    lon_max : float
        Maximum longitude in EPSG:4326.
    lat_max : float
        Maximum latitude in EPSG:4326.
    densify_pts : int, default=21
        Number of points used by pyproj to densify bbox edges before
        transformation.

    Returns
    -------
    tuple[float, float, float, float]
        Bounds as `(minx, miny, maxx, maxy)` in EPSG:25832.
    """
    transformer = transformer_4326_to_25832()
    return transformer.transform_bounds(
        lon_min,
        lat_min,
        lon_max,
        lat_max,
        densify_pts=densify_pts,
    )


def transform_bbox_utm_to_wgs84(
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    densify_pts: int = 21,
) -> tuple[float, float, float, float]:
    """Transform EPSG:25832 bounds to WGS84.

    Parameters
    ----------
    minx : float
        Minimum x coordinate in EPSG:25832.
    miny : float
        Minimum y coordinate in EPSG:25832.
    maxx : float
        Maximum x coordinate in EPSG:25832.
    maxy : float
        Maximum y coordinate in EPSG:25832.
    densify_pts : int, default=21
        Number of points used by pyproj to densify bbox edges before
        transformation. The default follows pyproj's common transform_bounds setting and avoids
        underestimating bounds when projected bbox edges are not perfectly linear.

    Returns
    -------
    tuple[float, float, float, float]
        Bounds as `(lon_min, lat_min, lon_max, lat_max)` in EPSG:4326.
    """
    transformer = transformer_25832_to_4326()
    return transformer.transform_bounds(
        minx,
        miny,
        maxx,
        maxy,
        densify_pts=densify_pts,
    )
