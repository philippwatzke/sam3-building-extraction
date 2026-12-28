from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from shapely.geometry.base import BaseGeometry

from geosam.domain import ModalityFilter
from geosam.vector.polygonize import PolygonPrediction


@dataclass(frozen=True)
class RasterStats:
    """Summary statistics sampled from one raster inside a polygon.

    Parameters
    ----------
    mean : float | None
        Mean value of valid raster pixels.
    median : float | None
        Median value of valid raster pixels.
    min : float | None
        Minimum valid raster value.
    max : float | None
        Maximum valid raster value.
    valid_pixel_count : int
        Number of valid pixels used for statistics.
    """

    mean: float | None
    median: float | None
    min: float | None
    max: float | None
    valid_pixel_count: int


@dataclass(frozen=True)
class AttributedPolygon:
    """Polygon prediction enriched with raster-derived attributes.

    Parameters
    ----------
    geometry : BaseGeometry
        Polygon geometry in the internal CRS.
    score : float
        Model confidence score.
    label : str
        Text prompt or semantic class.
    tile_row : int
        Source tile row index.
    tile_col : int
        Source tile column index.
    area_m2 : float
        Polygon area in square meters.
    ndvi_mean : float | None
        Mean NDVI value inside the polygon.
    ndvi_median : float | None
        Median NDVI value inside the polygon.
    ndsm_mean : float | None
        Mean nDSM value inside the polygon.
    ndsm_median : float | None
        Median nDSM value inside the polygon.
    keep : bool
        Whether the polygon passes the configured modality filter.
    reject_reason : str | None
        Machine-readable rejection reason.
    """

    geometry: BaseGeometry
    score: float
    label: str
    tile_row: int
    tile_col: int
    area_m2: float
    ndvi_mean: float | None
    ndvi_median: float | None
    ndsm_mean: float | None
    ndsm_median: float | None
    keep: bool
    reject_reason: str | None


def _empty_stats() -> RasterStats:
    return RasterStats(
        mean=None,
        median=None,
        min=None,
        max=None,
        valid_pixel_count=0,
    )


def sample_raster_stats_for_geometry(
    raster_path: Path | str,
    geometry: BaseGeometry,
    *,
    band: int = 1,
) -> RasterStats:
    """Sample raster statistics inside a polygon geometry.

    Parameters
    ----------
    raster_path : Path | str
        Path to a raster in the same CRS as the polygon geometry.
    geometry : BaseGeometry
        Polygon geometry used as sampling area.
    band : int, default=1
        Raster band index to sample.

    Returns
    -------
    RasterStats
        Summary statistics over valid raster pixels inside the geometry.

    Raises
    ------
    ValueError
        If the band index is invalid.
    """
    if band < 1:
        raise ValueError("band must be at least 1")
    if geometry.is_empty:
        return _empty_stats()

    with rasterio.open(raster_path) as src:
        if band > src.count:
            raise ValueError(f"band {band} does not exist in raster with {src.count} bands")
        # Read only the bounding box of the polygon (Windowed Reading), to prevent RAM overflow.
        window = from_bounds(*geometry.bounds, transform=src.transform)
        window = window.round_offsets().round_lengths()

        if window.width <= 0 or window.height <= 0:
            return _empty_stats()

        data = src.read(band, window=window, masked=True)
        transform = src.window_transform(window)

        # invert True marks pixels inside the polygon as True.
        inside = geometry_mask(
            [geometry],
            out_shape=data.shape,
            transform=transform,
            # Rasterio's default is True for pixels OUTSIDE the polygon.
            # invert=True flips this, yielding True for pixels INSIDE the building.
            invert=True,
        )

        values = data[inside]

        if np.ma.is_masked(values):
            # Extracts only valid (unmasked) pixels as a flattened 1D array,
            # safely ignoring NoData artifacts from the raster edges.
            values = values.compressed()
        else:
            values = np.asarray(values)

        values = values[np.isfinite(values)]

        if values.size == 0:
            return _empty_stats()

        return RasterStats(
            mean=float(np.mean(values)),
            median=float(np.median(values)),
            min=float(np.min(values)),
            max=float(np.max(values)),
            valid_pixel_count=int(values.size),
        )


def rejection_reason(
    *,
    ndvi: RasterStats | None,
    ndsm: RasterStats | None,
    filters: ModalityFilter,
) -> str | None:
    """Return the first modality-filter rejection reason.

    Parameters
    ----------
    ndvi : RasterStats | None
        NDVI statistics or None if no NDVI raster is available.
    ndsm : RasterStats | None
        nDSM statistics or None if no nDSM raster is available.
    filters : ModalityFilter
        Configured modality thresholds.

    Returns
    -------
    str | None
        Machine-readable rejection reason, or None if the object passes.
    """

    ndvi_value = ndvi.mean if ndvi is not None else None
    ndsm_value = ndsm.mean if ndsm is not None else None

    if filters.ndvi_min is not None and ndvi_value is not None and ndvi_value < filters.ndvi_min:
        return "LOW_NDVI"
    if filters.ndvi_max is not None and ndvi_value is not None and ndvi_value > filters.ndvi_max:
        return "HIGH_NDVI"
    if filters.ndsm_min is not None and ndsm_value is not None and ndsm_value < filters.ndsm_min:
        return "LOW_NDSM"
    if filters.ndsm_max is not None and ndsm_value is not None and ndsm_value > filters.ndsm_max:
        return "HIGH_NDSM"

    return None


def attribute_and_filter_polygon(
    polygon: PolygonPrediction,
    *,
    filters: ModalityFilter,
    ndvi_raster_path: Path | str | None = None,
    ndsm_raster_path: Path | str | None = None,
) -> AttributedPolygon:
    """Attach NDVI/nDSM statistics and filter one polygon.

    Parameters
    ----------
    polygon : PolygonPrediction
        Polygon prediction to enrich.
    filters : ModalityFilter
        Threshold configuration.
    ndvi_raster_path : Path | str | None, optional
        Optional NDVI raster path.
    ndsm_raster_path : Path | str | None, optional
        Optional nDSM raster path.

    Returns
    -------
    AttributedPolygon
        Polygon with raster-derived attributes and keep/reject decision.
    """
    ndvi = (
        sample_raster_stats_for_geometry(ndvi_raster_path, polygon.geometry)
        if ndvi_raster_path is not None
        else None
    )

    ndsm = (
        sample_raster_stats_for_geometry(ndsm_raster_path, polygon.geometry)
        if ndsm_raster_path is not None
        else None
    )

    reason = rejection_reason(ndvi=ndvi, ndsm=ndsm, filters=filters)

    return AttributedPolygon(
        geometry=polygon.geometry,
        score=polygon.score,
        label=polygon.label,
        tile_row=polygon.tile_row,
        tile_col=polygon.tile_col,
        area_m2=polygon.area_m2,
        ndvi_mean=ndvi.mean if ndvi is not None else None,
        ndvi_median=ndvi.median if ndvi is not None else None,
        ndsm_mean=ndsm.mean if ndsm is not None else None,
        ndsm_median=ndsm.median if ndsm is not None else None,
        keep=reason is None,
        reject_reason=reason,
    )


def attribute_and_filter_polygons(
    polygons: tuple[PolygonPrediction, ...],
    *,
    filters: ModalityFilter,
    ndvi_raster_path: Path | str | None = None,
    ndsm_raster_path: Path | str | None = None,
) -> tuple[AttributedPolygon, ...]:
    """Attach NDVI/nDSM attributes and filter multiple polygons.

    Parameters
    ----------
    polygons : tuple[PolygonPrediction, ...]
        Polygon predictions to enrich.
    filters : ModalityFilter
        Threshold configuration.
    ndvi_raster_path : Path | str | None, optional
        Optional NDVI raster path.
    ndsm_raster_path : Path | str | None, optional
        Optional nDSM raster path.

    Returns
    -------
    tuple[AttributedPolygon, ...]
        Attributed polygons with keep/reject decisions.
    """
    return tuple(
        attribute_and_filter_polygon(
            polygon,
            filters=filters,
            ndvi_raster_path=ndvi_raster_path,
            ndsm_raster_path=ndsm_raster_path,
        )
        for polygon in polygons
    )
