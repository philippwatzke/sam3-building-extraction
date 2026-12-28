from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import rasterio
from rasterio.coords import BoundingBox
from rasterio.crs import CRS


@dataclass(frozen=True)
class RasterValidationResult:
    """Metadata summary of a validated raster.

    Parameters
    ----------
    path : Path
        Raster path.
    crs : str
        Raster CRS string.
    width : int
        Raster width in pixels.
    height : int
        Raster height in pixels.
    band_count : int
        Number of raster bands.
    bounds : tuple[float, float, float, float]
        Raster bounds as ``(left, bottom, right, top)``.
    pixel_size_x : float
        Absolute pixel size in x direction.
    pixel_size_y : float
        Absolute pixel size in y direction.
    """

    path: Path
    crs: str
    width: int
    height: int
    band_count: int
    bounds: tuple[float, float, float, float]
    pixel_size_x: float
    pixel_size_y: float


def _bounds_tuple(bounds: BoundingBox) -> tuple[float, float, float, float]:
    return (
        float(bounds.left),
        float(bounds.bottom),
        float(bounds.right),
        float(bounds.top),
    )


def bounds_intersect(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    """Return whether two bounding boxes intersect.

    Parameters
    ----------
    a : tuple[float, float, float, float]
        First bounds as ``(left, bottom, right, top)``.
    b : tuple[float, float, float, float]
        Second bounds as ``(left, bottom, right, top)``.

    Returns
    -------
    bool
        True if the two bounding boxes overlap.
    """
    a_left, a_bottom, a_right, a_top = a
    b_left, b_bottom, b_right, b_top = b

    return not (a_right <= b_left or b_right <= a_left or a_top <= b_bottom or b_top <= a_bottom)


def validate_raster(
    raster_path: Path | str,
    *,
    expected_crs: str = "EPSG:25832",
    required_bounds: tuple[float, float, float, float] | None = None,
) -> RasterValidationResult:
    """Validate a raster used by the pipeline.

    Parameters
    ----------
    raster_path : Path | str
        Path to the raster.
    expected_crs : str, default="EPSG:25832"
        Expected coordinate reference system.
    required_bounds : tuple[float, float, float, float] | None, optional
        Optional bounds that must overlap the raster.

    Returns
    -------
    RasterValidationResult
        Validated raster metadata.

    Raises
    ------
    ValueError
        If the raster CRS, dimensions, band count or spatial coverage are invalid.
    """
    path = Path(raster_path)

    with rasterio.open(path) as src:
        expected = CRS.from_string(expected_crs)

        if src.crs is None or src.crs != expected:
            raise ValueError(f"Raster CRS must be {expected}")

        if src.width <= 0 or src.height <= 0:
            raise ValueError("Raster width and height must be positive")

        if src.count < 1:
            raise ValueError("Raster must contain at least on band")

        bounds = _bounds_tuple(src.bounds)

        if required_bounds is not None and not bounds_intersect(bounds, required_bounds):
            raise ValueError("Raster does not overlap the required bounds")

        return RasterValidationResult(
            path=path,
            crs=src.crs.to_string(),
            width=int(src.width),
            height=int(src.height),
            band_count=int(src.count),
            bounds=bounds,
            pixel_size_x=abs(float(src.transform.a)),
            pixel_size_y=abs(float(src.transform.e)),
        )
