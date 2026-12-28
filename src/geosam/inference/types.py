from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, floor

import numpy as np


@dataclass(frozen=True)
class PixelBBox:
    """Half-open pixel bounding box in row/column coordinates.

    Parameters
    ----------
    row_min : int
        First included row index.
    row_max : int
        First excluded row index.
    col_min : int
        First included column index.
    col_max : int
        First excluded column index.

    Notes
    -----
    The bounds follow NumPy slicing semantics:
    ``mask[row_min:row_max, col_min:col_max]``.
    """

    row_min: int
    row_max: int
    col_min: int
    col_max: int

    def __post_init__(self) -> None:
        """Validate half-open pixel bounds."""
        if self.row_min < 0 or self.col_min < 0:
            raise ValueError("bbox minimum indices must be non-negative")
        if self.row_min >= self.row_max:
            raise ValueError("row_min must be smaller than row_max")
        if self.col_min >= self.col_max:
            raise ValueError("col_min must be smaller than col_max")

    @property
    def height(self) -> int:
        """Return the bounding box height in pixels."""
        return self.row_max - self.row_min

    @property
    def width(self) -> int:
        """Return the bounding box width in pixels."""
        return self.col_max - self.col_min

    def as_tuple(self) -> tuple[int, int, int, int]:
        """Return bounds as (row_min, row_max, col_min, col_max)."""
        return self.row_min, self.row_max, self.col_min, self.col_max

    @classmethod
    def from_xyxy(cls, box: Sequence[float], *, shape: tuple[int, int]) -> "PixelBBox":
        """Convert SAM-style ``xyxy`` bounds to row/column pixel bounds.

        Parameters
        ----------
        box : Sequence[float]
            Box in ``(x_min, y_min, x_max, y_max)`` order.
        shape : tuple[int, int]
            Mask shape as ``(height, width)``.

        Returns
        -------
        PixelBBox
            Clamped half-open bounds in ``(row_min, row_max, col_min, col_max)``
            order.
        """
        if len(box) < 4:
            raise ValueError("xyxy box must contain at least four values")

        height, width = shape
        x0, y0, x1, y1 = [float(value) for value in box[:4]]

        col_min = max(0, min(width, int(floor(x0))))
        row_min = max(0, min(height, int(floor(y0))))
        col_max = max(0, min(width, int(ceil(x1))))
        row_max = max(0, min(height, int(ceil(y1))))

        return cls(
            row_min=row_min,
            row_max=row_max,
            col_min=col_min,
            col_max=col_max,
        )


@dataclass(frozen=True)
class MaskPrediction:
    """Single tile-local segmentation mask prediction.

    Parameters
    ----------
    mask : np.ndarray
        Boolean mask with shape ``(height, width)`` in tile-local pixels.
    score : float
        Model confidence score in the range ``[0, 1]``.
    label : str
        Text prompt or semantic class that produced the mask.
    bbox : PixelBBox
        Tile-local mask bounding box.
    area_px : int
        Number of True pixels in ``mask``.
    """

    mask: np.ndarray
    score: float
    label: str
    bbox: PixelBBox
    area_px: int

    def __post_init__(self) -> None:
        """Validate prediction consistency."""
        if self.mask.ndim != 2:
            raise ValueError("mask must be a 2D array")
        if self.mask.dtype != np.bool_:
            raise ValueError("mask must have boolean dtype")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("score must be between 0 and 1")
        if not self.label.strip():
            raise ValueError("label must not be empty")
        if self.area_px <= 0:
            raise ValueError("area_px must be positive")
        if self.area_px != int(self.mask.sum()):
            raise ValueError("area_px must equal the number of True mask pixels")
        if self.bbox.row_max > self.mask.shape[0] or self.bbox.col_max > self.mask.shape[1]:
            raise ValueError("bbox must lie inside the mask shape")


@dataclass(frozen=True)
class TileInferenceResult:
    """Filtered inference result for one raster tile.

    Parameters
    ----------
    tile_row : int
        Tile row index.
    tile_col : int
        Tile column index.
    pixel_origin : tuple[int, int]
        Source raster origin as ``(row_off, col_off)``.
    ownership_bounds_pixel : tuple[float, float, float, float]
        Global raster-pixel ownership bounds as
        ``(row_min, row_max, col_min, col_max)``.
    predictions : tuple[MaskPrediction, ...]
        Filtered mask predictions retained for this tile.
    """

    tile_row: int
    tile_col: int
    pixel_origin: tuple[int, int]
    ownership_bounds_pixel: tuple[float, float, float, float]
    predictions: tuple[MaskPrediction, ...]


@dataclass(frozen=True)
class InferenceConfig:
    """Configuration for model-independent tile mask filtering.

    Parameters
    ----------
    score_threshold : float, default=0.0
        Minimum accepted model confidence.
    min_mask_area_px : int, default=1
        Minimum accepted mask area in pixels.
    local_nms_iou : float, default=0.6
        IoU threshold for local duplicate suppression inside one tile.
    local_nms_containment : float, default=0.9
        Containment threshold for dropping smaller duplicate fragments.
    max_masks_per_tile : int | None, default=None
        Optional maximum number of retained masks per tile.
    """

    score_threshold: float = 0.0
    min_mask_area_px: int = 1
    local_nms_iou: float = 0.6
    local_nms_containment: float = 0.9
    max_masks_per_tile: int | None = None

    def __post_init__(self) -> None:
        """Validate inference thresholds."""
        if not 0.0 <= self.score_threshold <= 1.0:
            raise ValueError("score_threshold must be between 0 and 1")
        if self.min_mask_area_px < 1:
            raise ValueError("min_mask_area_px must be at least 1")
        if not 0.0 <= self.local_nms_iou <= 1.0:
            raise ValueError("local_nms_iou must be between 0 and 1")
        if not 0.0 <= self.local_nms_containment <= 1.0:
            raise ValueError("local_nms_containment must be between 0 and 1")
        if self.max_masks_per_tile is not None and self.max_masks_per_tile < 1:
            raise ValueError("max_masks_per_tile must be None or at least 1")
