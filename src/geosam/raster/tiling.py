from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.windows import Window
from shapely.geometry import Polygon

from geosam.domain import TilePreset

TILE_SIZE_PX = 1024
EXPECTED_RASTER_CRS = "EPSG:25832"

# The invariant overlap == 2 * center_margin is enforced in TileConfig.
_PRESET_PARAMS: dict[TilePreset, tuple[int, int]] = {
    TilePreset.SMALL: (320, 160),
    TilePreset.MEDIUM: (640, 320),
    TilePreset.LARGE: (960, 480),
}


@dataclass(frozen=True)
class TileConfig:
    """Configuration for deterministic SAM raster tiling.

    Parameters
    ----------
    size : int
        Tile side length in pixels.
    overlap : int
        Number of pixels shared by adjacent tiles.
    center_margin : int
        Pixel margin excluded from the tile ownership area on each side.

    Notes
    -----
    The pipeline uses `overlap == 2 * center_margin`. This makes the safe
    center size equal to the tile step and gives every interior pixel exactly
    one deterministic owner tile.
    """

    size: int
    overlap: int
    center_margin: int

    def __post_init__(self) -> None:
        """Validate geometric tile invariants."""
        if self.size <= 0:
            raise ValueError("size must be positive")
        if self.overlap < 0:
            raise ValueError("overlap must be non-negative")
        if self.center_margin < 0:
            raise ValueError("center_margin must be non-negative")
        if self.overlap >= self.size:
            raise ValueError("overlap must be smaller than size")
        if 2 * self.center_margin >= self.size:
            raise ValueError("2 * center_margin must be smaller than size")
        if self.overlap != 2 * self.center_margin:
            raise ValueError("overlap must equal 2 * center_margin")

    @property
    def tile_step(self) -> int:
        """Return the pixel distance between adjacent tile origins."""
        return self.size - self.overlap

    @property
    def safe_center_size(self) -> int:
        """Return the side length of the tile ownership area in pixels."""
        return self.size - 2 * self.center_margin

    @classmethod
    def from_preset(cls, preset: TilePreset | str) -> "TileConfig":
        """Create a tile configuration from a named preset.

        Parameters
        ----------
        preset : TilePreset | str
            Preset name. Strings are matched case-insensitively against
            ``"small"``, ``"medium"`` and ``"large"``.

        Returns
        -------
        TileConfig
            Tile configuration with fixed 1024 px tile size.
        """
        preset_value = preset if isinstance(preset, TilePreset) else TilePreset(str(preset).lower())
        overlap, center_margin = _PRESET_PARAMS[preset_value]
        return cls(size=TILE_SIZE_PX, overlap=overlap, center_margin=center_margin)


@dataclass(frozen=True)
class RasterTile:
    """Single raster tile prepared for SAM inference.

    Parameters
    ----------
    rgb : np.ndarray
        RGB image array with shape ``(size, size, 3)``.
    transform : Affine
        Affine transform mapping tile pixel coordinates to CRS coordinates.
    pixel_origin : tuple[int, int]
        Tile origin in source raster pixel coordinates as ``(row_off, col_off)``.
    tile_row : int
        Tile row index in deterministic row-major order.
    tile_col : int
        Tile column index in deterministic row-major order.
    size : int
        Tile side length in pixels.
    center_margin : int
        Safe-center margin in pixels.
    nodata_mask : np.ndarray
        Boolean mask with shape ``(size, size)``. True marks NoData pixels.
    ownership_bounds_pixel : tuple[float, float, float, float]
        Pixel-space ownership bounds as ``(row_min, row_max, col_min, col_max)``.
    nir : np.ndarray | None, optional
        Optional NIR band with shape ``(size, size)``.
    """

    rgb: np.ndarray
    transform: Affine
    pixel_origin: tuple[int, int]
    tile_row: int
    tile_col: int
    size: int
    center_margin: int
    nodata_mask: np.ndarray
    ownership_bounds_pixel: tuple[float, float, float, float]
    nir: np.ndarray | None = None


@dataclass(frozen=True)
class NodataTile:
    """Tile skipped because its safe center contains NoData pixels.

    Parameters
    ----------
    tile_row : int
        Tile row index.
    tile_col : int
        Tile column index.
    pixel_origin : tuple[int, int]
        Tile origin in source raster pixel coordinates as ``(row_off, col_off)``.
    transform : Affine
        Affine transform of the skipped tile.
    size : int
        Tile side length in pixels.
    center_margin : int
        Safe-center margin in pixels.
    nodata_fraction : float
        Fraction of NoData pixels inside the safe center.
    reason : str, default="NODATA_PIXELS"
        Machine-readable skip reason.
    """

    tile_row: int
    tile_col: int
    pixel_origin: tuple[int, int]
    transform: Affine
    size: int
    center_margin: int
    nodata_fraction: float
    reason: str = "NODATA_PIXELS"


def _axis_offsets(extent: int, size: int, step: int) -> list[int]:
    """Ensure the final tile perfectly aligns with the image edge,
    covering the remainder when the extent isn't perfectly divisible by the step."""
    if extent <= 0:
        raise ValueError("extent must be positive")
    if size <= 0:
        raise ValueError("size must be positive")
    if step <= 0:
        raise ValueError("step must be positive")
    if extent <= size:
        return [0]

    last_offset = extent - size
    offsets = list(range(0, last_offset + 1, step))

    if offsets[-1] != last_offset:
        offsets.append(last_offset)

    return offsets


def _ownership_intervals(
    offsets: list[int],
    *,
    size: int,
    center_margin: int,
) -> list[tuple[float, float]]:
    """Dynamically truncate the ownership area if the next tile is closer than the standard step.
    This is vital at image boundaries where the final tile offset is artificially shifted
    to fit the extent, preventing pixel-ownership overlaps and double-counting."""
    intervals: list[tuple[float, float]] = []

    for index, offset in enumerate(offsets):
        start = float(offset + center_margin)
        end = float(offset + size - center_margin)

        if index + 1 < len(offsets):
            next_start = offsets[index + 1] + center_margin
            end = min(end, float(next_start))

        intervals.append((start, end))

    return intervals


def iter_grid(
    width: int,
    height: int,
    config: TileConfig,
) -> Iterator[tuple[int, int, int, int]]:
    """Yield deterministic tile grid positions for a raster extent.

    Parameters
    ----------
    width : int
        Source raster width in pixels.
    height : int
        Source raster height in pixels.
    config : TileConfig
        Tile size and overlap configuration.

    Yields
    ------
    tuple[int, int, int, int]
        Tile position as ``(tile_row, tile_col, row_off, col_off)``.
    """
    row_offsets = _axis_offsets(height, config.size, config.tile_step)
    col_offsets = _axis_offsets(width, config.size, config.tile_step)

    for tile_row, row_off in enumerate(row_offsets):
        for tile_col, col_off in enumerate(col_offsets):
            yield tile_row, tile_col, row_off, col_off


def _validate_source(src: rasterio.DatasetReader, expected_crs: str | None) -> None:
    """Validate minimum band count and optional CRS expectation."""
    if src.count < 3:
        raise ValueError(f"Raster must have at leat 3 bands, got {src.count}")

    if expected_crs is None:
        return

    expected = CRS.from_string(expected_crs)

    if src.crs is None or src.crs != expected:
        raise ValueError(f"Raster CRS must be {expected}, got {src.crs}")


def _safe_center_nodata_fraction(
    nodata_mask: np.ndarray,
    *,
    size: int,
    center_margin: int,
) -> float:
    safe_center = nodata_mask[
        center_margin : size - center_margin,
        center_margin : size - center_margin,
    ]

    if safe_center.size == 0:
        raise ValueError("safe center is empty")

    return float(safe_center.mean())


def iter_tiles(
    raster_path: Path | str,
    config: TileConfig,
    *,
    read_nir: bool = False,
    safe_center_nodata_threshold: float = 0.0,
    expected_crs: str | None = EXPECTED_RASTER_CRS,
) -> Iterator[RasterTile | NodataTile]:
    """Read overlapping raster tiles from a GeoTIFF or VRT.

    Parameters
    ----------
    raster_path : Path | str
        Path to a DOP20 GeoTIFF or VRT.
    config : TileConfig
        Tile size, overlap and safe-center configuration.
    read_nir : bool, default=False
        If True, read band 4 as NIR and attach it to each tile.
    safe_center_nodata_threshold : float, default=0.0
        Maximum allowed NoData fraction inside the safe center. A value of
        ``0.0`` rejects a tile as soon as one safe-center pixel is NoData.
    expected_crs : str | None, default="EPSG:25832"
        Expected raster CRS. Set to None to disable CRS validation.

    Yields
    ------
    RasterTile | NodataTile
        Valid raster tiles or skipped NoData tile records.

    Raises
    ------
    ValueError
        If the raster has too few bands, the CRS is wrong, NIR is requested
        without band 4, or the NoData threshold is outside ``[0, 1]``.
    """

    if not 0.0 <= safe_center_nodata_threshold <= 1.0:
        raise ValueError("safe_center_nodata_threshold must be between 0 and 1")

    with rasterio.open(raster_path) as src:
        _validate_source(src, expected_crs)

        if read_nir and src.count < 4:
            raise ValueError("read_nir=True requires a raster with at least 4 bands")

        row_offsets = _axis_offsets(src.height, config.size, config.tile_step)
        col_offsets = _axis_offsets(src.width, config.size, config.tile_step)
        row_ownership = _ownership_intervals(
            row_offsets,
            size=config.size,
            center_margin=config.center_margin,
        )
        col_ownership = _ownership_intervals(
            col_offsets,
            size=config.size,
            center_margin=config.center_margin,
        )

        indexes = (1, 2, 3, 4) if read_nir else (1, 2, 3)

        for tile_row, row_off in enumerate(row_offsets):
            for tile_col, col_off in enumerate(col_offsets):
                window = Window(
                    col_off=col_off,
                    row_off=row_off,
                    width=config.size,
                    height=config.size,
                )
                transform = src.window_transform(window)

                data = src.read(
                    indexes,
                    window=window,
                    boundless=True,
                    fill_value=0,
                )
                rgb = np.moveaxis(data[:3], 0, -1)
                nir = data[3] if read_nir else None
                # Use the dataset mask instead of checking RGB values directly, because valid
                # black pixels may also have value 0. Boundless areas are treated as NoData.
                dataset_mask = src.dataset_mask(
                    window=window,
                    boundless=True,
                    out_shape=(config.size, config.size),
                )
                nodata_mask = dataset_mask == 0
                nodata_fraction = _safe_center_nodata_fraction(
                    nodata_mask,
                    size=config.size,
                    center_margin=config.center_margin,
                )

                if nodata_fraction > safe_center_nodata_threshold:
                    yield NodataTile(
                        tile_row=tile_row,
                        tile_col=tile_col,
                        pixel_origin=(row_off, col_off),
                        transform=transform,
                        size=config.size,
                        center_margin=config.center_margin,
                        nodata_fraction=nodata_fraction,
                    )
                    continue

                row_min, row_max = row_ownership[tile_row]
                col_min, col_max = col_ownership[tile_col]

                yield RasterTile(
                    rgb=rgb,
                    transform=transform,
                    pixel_origin=(row_off, col_off),
                    tile_row=tile_row,
                    tile_col=tile_col,
                    size=config.size,
                    center_margin=config.center_margin,
                    nodata_mask=nodata_mask,
                    ownership_bounds_pixel=(row_min, row_max, col_min, col_max),
                    nir=nir,
                )


def safe_center_polygon(tile: RasterTile) -> Polygon:
    """Return the safe-center polygon of a tile in CRS coordinates.

    Parameters
    ----------
    tile : RasterTile
        Tile whose safe center should be converted to geometry.

    Returns
    -------
    Polygon
        Safe-center footprint in the raster CRS.
    """
    margin = tile.center_margin
    size = tile.size

    corners_pixel = [
        (margin, margin),
        (size - margin, margin),
        (size - margin, size - margin),
        (margin, size - margin),
    ]
    corners_xy = [tile.transform * (col, row) for col, row in corners_pixel]

    return Polygon(corners_xy)
