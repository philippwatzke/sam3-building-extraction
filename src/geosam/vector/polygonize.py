from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from affine import Affine
from rasterio.features import shapes
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from geosam.inference.types import TileInferenceResult


@dataclass(frozen=True)
class PolygonPrediction:
    """Single georeferenced polygon prediction.

    Parameters
    ----------
    geometry : BaseGeometry
        Polygon or MultiPolygon in the raster CRS.
    score : float
        Model confidence score.
    label : str
        Text prompt or semantic class.
    tile_row : int
        Source tile row index.
    tile_col : int
        Source tile column index.
    area_m2 : float
        Geometry area in square meters.
    """

    geometry: BaseGeometry
    score: float
    label: str
    tile_row: int
    tile_col: int
    area_m2: float


def polygonize_mask(
    mask: np.ndarray,
    transform: Affine,
    *,
    min_area_m2: float = 0.0,
) -> BaseGeometry | None:
    """Convert a tile-local boolean mask to a georeferenced geometry.

    Parameters
    ----------
    mask : np.ndarray
        Tile-local boolean mask with shape ``(height, width)``.
    transform : Affine
        Affine transform mapping mask pixels to raster CRS coordinates.
    min_area_m2 : float, default=0.0
        Minimum accepted polygon area in square meters.

    Returns
    -------
    BaseGeometry | None
        Polygonized geometry in raster CRS, or None if the mask is empty or
        below the area threshold.

    Raises
    ------
    ValueError
        If the mask shape, dtype or area threshold is invalid.
    """

    if mask.ndim != 2:
        raise ValueError("mask must be a 2D Array")
    if mask.dtype != np.bool_:
        raise ValueError("mask musth have boolean dtype")
    if min_area_m2 < 0:
        raise ValueError("min_area_m2 must be non-negative")
    if not mask.any():
        return None

    # rasterio.features.shapes requires numeric arrays,
    # it does not support boolean masks directly.
    mask_u8 = mask.astype("uint8")
    geometries = [
        shape(geometry)
        for geometry, value in shapes(mask_u8, mask=mask, transform=transform)
        # The affine transform automatically maps local tile pixels (x, y)
        # to global geographic coordinates (e.g., UTM meters) during extraction.
        if value == 1
    ]

    if not geometries:
        return None

    geometry = unary_union(geometries)
    if not geometry.is_valid:
        # Classic GIS topological repair: A 0-distance buffer forces Shapely to
        # re-evaluate and rebuild the exterior ring, fixing self-intersections
        # (bow-ties) that frequently occur when polygonizing diagonal pixels.
        geometry = geometry.buffer(0)

    if geometry.is_empty:
        return None

    if geometry.area < min_area_m2:
        return None

    return geometry


def polygonize_tile_result(
    result: TileInferenceResult,
    transform: Affine,
    *,
    min_area_m2: float = 0.0,
) -> tuple[PolygonPrediction, ...]:
    """Convert all mask predictions of one tile to georeferenced polygons.

    Parameters
    ----------
    result : TileInferenceResult
        Filtered inference result for one tile.
    transform : Affine
        Affine transform of the source raster tile.
    min_area_m2 : float, default=0.0
        Minimum accepted geometry area in square meters.

    Returns
    -------
    tuple[PolygonPrediction, ...]
        Polygon predictions in raster CRS.
    """
    polygons: list[PolygonPrediction] = []

    for prediction in result.predictions:
        geometry = polygonize_mask(
            prediction.mask,
            transform,
            min_area_m2=min_area_m2,
        )
        if geometry is None:
            continue

        polygons.append(
            PolygonPrediction(
                geometry=geometry,
                score=prediction.score,
                label=prediction.label,
                tile_row=result.tile_row,
                tile_col=result.tile_col,
                area_m2=float(geometry.area),
            )
        )
    return tuple(polygons)
