from __future__ import annotations

from shapely.geometry.base import BaseGeometry

from geosam.vector.attributes import AttributedPolygon


def _valid_geometry(geometry: BaseGeometry) -> BaseGeometry | None:
    """Return a valid non-empty geometry or None.

    Parameters
    ----------
    geometry : BaseGeometry
        Input geometry.

    Returns
    -------
    BaseGeometry | None
        Valid geometry, repaired geometry, or None if unusable.
    """

    if geometry.is_empty:
        return None

    if geometry.is_valid:
        return geometry

    repaired = geometry.buffer(0)
    if repaired.is_empty:
        return None

    return repaired


def geometry_iou(a: BaseGeometry, b: BaseGeometry) -> float:
    """Return intersection-over-union for two polygon geometries.

    Parameters
    ----------
    a : BaseGeometry
        First geometry.
    b : BaseGeometry
        Second geometry.

    Returns
    -------
    float
        Intersection area divided by union area. Returns 0.0 if either
        geometry is empty or the union area is zero.
    """
    a_valid = _valid_geometry(a)
    b_valid = _valid_geometry(b)

    if a_valid is None or b_valid is None:
        return 0.0

    if not a_valid.bounds or not b_valid.bounds:
        return 0.0

    intersection_area = a_valid.intersection(b_valid).area
    if intersection_area <= 0.0:
        return 0.0

    union_area = a_valid.union(b_valid).area
    if union_area <= 0.0:
        return 0.0

    return float(intersection_area / union_area)


def geometry_containment(a: BaseGeometry, b: BaseGeometry) -> float:
    """Return overlap relative to the smaller polygon area.

    Parameters
    ----------
    a : BaseGeometry
        First geometry.
    b : BaseGeometry
        Second geometry.

    Returns
    -------
    float
        Intersection area divided by the smaller geometry area. Returns 0.0 if
        either geometry is empty or has zero area.
    """
    a_valid = _valid_geometry(a)
    b_valid = _valid_geometry(b)

    if a_valid is None or b_valid is None:
        return 0.0

    min_area = min(a_valid.area, b_valid.area)
    if min_area <= 0.0:
        return 0.0

    intersection_area = a_valid.intersection(b_valid).area
    if intersection_area <= 0.0:
        return 0.0

    return float(intersection_area / min_area)


def suppress_duplicate_polygons(
    polygons: tuple[AttributedPolygon, ...],
    *,
    iou_threshold: float = 0.5,
    containment_threshold: float = 0.9,
    max_polygons: int | None = None,
) -> tuple[AttributedPolygon, ...]:
    """Suppress duplicate attributed polygons by global geometry overlap.

    Parameters
    ----------
    polygons : tuple[AttributedPolygon, ...]
        Candidate polygons after modality filtering.
    iou_threshold : float, default=0.5
        Drop a lower-scored polygon if its IoU with an accepted polygon is
        greater than or equal to this threshold.
    containment_threshold : float, default=0.9
        Drop a lower-scored polygon if it is almost fully contained in an
        accepted polygon.
    max_polygons : int | None, default=None
        Optional maximum number of retained polygons.

    Returns
    -------
    tuple[AttributedPolygon, ...]
        Retained polygons sorted by descending score.

    Raises
    ------
    ValueError
        If thresholds or maximum count are invalid.
    """
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0 and 1")
    if not 0.0 <= containment_threshold <= 1.0:
        raise ValueError("containment_threshold must be between 0 and 1")
    if max_polygons is not None and max_polygons < 1:
        raise ValueError("max_polygons must be None or at least 1")

    candidates = [
        polygon
        for polygon in polygons
        if polygon.keep and _valid_geometry(polygon.geometry) is not None
    ]
    # Sort by confidence score descending, ensuring the most certain
    # prediction is kept and suppresses overlapping weaker predictions.
    candidates.sort(key=lambda polygon: polygon.score, reverse=True)

    kept: list[AttributedPolygon] = []

    for candidate in candidates:
        should_drop = False

        for accepted in kept:
            if not candidate.geometry.bounds or not accepted.geometry.bounds:
                continue

            candidate_bounds = candidate.geometry.bounds
            accepted_bounds = accepted.geometry.bounds
            # Fast-Reject Optimization:
            # Cheap bounds check before expensive Shapely overlay operations.
            if (
                candidate_bounds[2] <= accepted_bounds[0]
                or accepted_bounds[2] <= candidate_bounds[0]
                or candidate_bounds[3] <= accepted_bounds[1]
                or accepted_bounds[3] <= candidate_bounds[1]
            ):
                continue
            if geometry_iou(candidate.geometry, accepted.geometry) >= iou_threshold:
                should_drop = True
                break

            if geometry_containment(candidate.geometry, accepted.geometry) >= containment_threshold:
                should_drop = True
                break

        if not should_drop:
            kept.append(candidate)

        if max_polygons is not None and len(kept) >= max_polygons:
            break

    return tuple(kept)
