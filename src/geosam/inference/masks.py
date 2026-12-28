from collections.abc import Iterable

import numpy as np

from geosam.inference.types import InferenceConfig, MaskPrediction, PixelBBox


def _validate_bool_mask(mask: np.ndarray) -> None:
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")
    if mask.dtype != np.bool_:
        raise ValueError("mask must have boolean dtype")


def mask_area(mask: np.ndarray) -> int:
    """Return the number of True pixels in a boolean mask."""
    _validate_bool_mask(mask)
    return int(mask.sum())


def mask_bbox(mask: np.ndarray) -> PixelBBox:
    """Return the half-open bounding box of a non-empty mask.

    Parameters
    ----------
    mask : np.ndarray
        Boolean 2D mask.

    Returns
    -------
    PixelBBox
        Tile-local bounds as ``(row_min, row_max, col_min, col_max)``.
    """

    _validate_bool_mask(mask)

    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        raise ValueError("empty masks do not have a bounding box")

    return PixelBBox(
        row_min=int(rows.min()),
        row_max=int(rows.max()) + 1,
        col_min=int(cols.min()),
        col_max=int(cols.max()) + 1,
    )


def mask_center(mask: np.ndarray) -> tuple[float, float]:
    """Return the centroid of active mask pixels in tile-local coordinates.

    Returns
    -------
    tuple[float, float]
        Center as ``(row_center, col_center)``.
    """
    _validate_bool_mask(mask)

    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        raise ValueError("empty masks do not have a center")

    return float(rows.mean()), float(cols.mean())


def absolute_mask_center(
    mask: np.ndarray,
    pixel_origin: tuple[int, int],
) -> tuple[float, float]:
    """Return the mask center in global raster-pixel coordinates.

    Parameters
    ----------
    mask : np.ndarray
        Tile-local boolean mask.
    pixel_origin : tuple[int, int]
        Tile origin as ``(row_off, col_off)``.

    Returns
    -------
    tuple[float, float]
        Global center as ``(row_center, col_center)``.
    """

    row_center, col_center = mask_center(mask)
    row_off, col_off = pixel_origin
    return row_center + row_off, col_center + col_off


def create_mask_prediction(
    mask: np.ndarray,
    *,
    score: float,
    label: str,
    bbox: PixelBBox | None = None,
) -> MaskPrediction:
    """Create a validated mask prediction from raw mask data.

    Parameters
    ----------
    mask : np.ndarray
        Boolean 2D mask.
    score : float
        Model confidence score.
    label : str
        Text prompt or semantic class.
    bbox : PixelBBox | None, optional
        Optional externally provided box. If omitted, the box is computed from
        the mask.

    Returns
    -------
    MaskPrediction
        Validated prediction with area and bounding box.
    """

    return MaskPrediction(
        mask=mask,
        score=score,
        label=label,
        bbox=bbox if bbox is not None else mask_bbox(mask),
        area_px=mask_area(mask),
    )


def boxes_intersect(a: PixelBBox, b: PixelBBox) -> bool:
    """Return whether two half-open pixel boxes overlap."""
    return min(a.row_max, b.row_max) > max(a.row_min, b.row_min) and min(
        a.col_max, b.col_max
    ) > max(a.col_min, b.col_min)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Return intersection-over-union of two boolean masks."""
    _validate_bool_mask(a)
    _validate_bool_mask(b)

    intersection = int(np.logical_and(a, b).sum())
    if intersection == 0:
        return 0.0

    union = int(np.logical_or(a, b).sum())
    return intersection / union


def mask_containment(a: np.ndarray, b: np.ndarray) -> float:
    """Return overlap relative to the smaller mask area.

    This catches cases where a small duplicate fragment lies almost fully
    inside a larger prediction, even if IoU is not high.
    """
    _validate_bool_mask(a)
    _validate_bool_mask(b)

    intersection = int(np.logical_and(a, b).sum())

    min_area = min(int(a.sum()), int(b.sum()))

    if min_area == 0:
        return 0.0

    return intersection / min_area


def local_mask_nms(
    predictions: Iterable[MaskPrediction],
    *,
    iou_threshold: float,
    containment_ratio: float,
) -> tuple[MaskPrediction, ...]:
    """Suppress duplicate masks within a single tile.

    Parameters
    ----------
    predictions : Iterable[MaskPrediction]
        Candidate predictions from one tile.
    iou_threshold : float
        Drop a lower-scored mask if its IoU with an accepted mask is greater
        than or equal to this value.
    containment_ratio : float
        Drop a lower-scored mask if it is almost contained in an accepted mask.

    Returns
    -------
    tuple[MaskPrediction, ...]
        Predictions sorted by descending score with local duplicates removed.
    """
    sorted_predictions = sorted(predictions, key=lambda item: item.score, reverse=True)
    kept: list[MaskPrediction] = []

    for candidate in sorted_predictions:
        drop = False

        for existing in kept:
            # Dense mask comparisons are expensive. If boxes do not overlap,
            # IoU and containment must be zero and can be skipped.
            if not boxes_intersect(candidate.bbox, existing.bbox):
                continue

            if mask_iou(candidate.mask, existing.mask) >= iou_threshold:
                drop = True
                break

            if mask_containment(candidate.mask, existing.mask) >= containment_ratio:
                drop = True
                break

        if not drop:
            kept.append(candidate)

    return tuple(kept)


def is_center_inside_ownership(
    center: tuple[float, float],
    ownership_bounds_pixel: tuple[float, float, float, float],
) -> bool:
    """Return whether a global mask center belongs to a tile ownership area."""
    row, col = center
    row_min, row_max, col_min, col_max = ownership_bounds_pixel

    return row_min <= row < row_max and col_min <= col < col_max


def filter_predictions(
    predictions: Iterable[MaskPrediction],
    config: InferenceConfig,
    *,
    ownership_bounds_pixel: tuple[float, float, float, float] | None = None,
    pixel_origin: tuple[int, int] | None = None,
) -> tuple[MaskPrediction, ...]:
    """Filter tile-local predictions by score, area, ownership and local NMS.

    Parameters
    ----------
    predictions : Iterable[MaskPrediction]
        Raw tile-local predictions.
    config : InferenceConfig
        Filtering and local NMS thresholds.
    ownership_bounds_pixel : tuple[float, float, float, float] | None, optional
        Global raster-pixel ownership bounds.
    pixel_origin : tuple[int, int] | None, optional
        Tile origin as ``(row_off, col_off)``. Required when ownership bounds
        are provided.

    Returns
    -------
    tuple[MaskPrediction, ...]
        Retained predictions sorted by descending score.
    """
    if ownership_bounds_pixel is not None and pixel_origin is None:
        raise ValueError("pixel_origin is required when ownership_bounds_pixel is provided")

    kept: list[MaskPrediction] = []

    for prediction in predictions:
        if prediction.score < config.score_threshold:
            continue
        if prediction.area_px < config.min_mask_area_px:
            continue

        if ownership_bounds_pixel is not None:
            center = absolute_mask_center(prediction.mask, pixel_origin)
            if not is_center_inside_ownership(center, ownership_bounds_pixel):
                continue

        kept.append(prediction)

    kept_after_nms = local_mask_nms(
        kept,
        iou_threshold=config.local_nms_iou,
        containment_ratio=config.local_nms_containment,
    )

    if config.max_masks_per_tile is not None:
        kept_after_nms = kept_after_nms[: config.max_masks_per_tile]

    return kept_after_nms
