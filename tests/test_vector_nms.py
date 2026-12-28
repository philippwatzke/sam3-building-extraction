import pytest
from shapely.geometry import Polygon, box

from geosam.vector.attributes import AttributedPolygon
from geosam.vector.nms import (
    geometry_containment,
    geometry_iou,
    suppress_duplicate_polygons,
)


def _polygon(
    geometry,
    *,
    score=0.8,
    keep=True,
    label="building",
    tile_row=0,
    tile_col=0,
):
    return AttributedPolygon(
        geometry=geometry,
        score=score,
        label=label,
        tile_row=tile_row,
        tile_col=tile_col,
        area_m2=float(geometry.area),
        ndvi_mean=None,
        ndvi_median=None,
        ndsm_mean=None,
        ndsm_median=None,
        keep=keep,
        reject_reason=None if keep else "LOW_NDSM",
    )


def test_geometry_iou_returns_intersection_over_union():
    a = box(0, 0, 2, 2)
    b = box(1, 0, 3, 2)

    assert geometry_iou(a, b) == pytest.approx(2 / 6)


def test_geometry_iou_returns_zero_for_disjoint_geometries():
    a = box(0, 0, 1, 1)
    b = box(2, 2, 3, 3)

    assert geometry_iou(a, b) == 0.0


def test_geometry_containment_uses_smaller_area():
    large = box(0, 0, 4, 4)
    small = box(1, 1, 2, 2)

    assert geometry_containment(large, small) == pytest.approx(1.0)


def test_suppress_duplicate_polygons_keeps_highest_scored_overlap():
    high = _polygon(box(0, 0, 2, 2), score=0.9)
    low = _polygon(box(0.1, 0.1, 2.1, 2.1), score=0.7)

    kept = suppress_duplicate_polygons(
        (low, high),
        iou_threshold=0.5,
        containment_threshold=0.9,
    )

    assert kept == (high,)


def test_suppress_duplicate_polygons_keeps_disjoint_polygons_sorted_by_score():
    first = _polygon(box(0, 0, 1, 1), score=0.7)
    second = _polygon(box(2, 2, 3, 3), score=0.9)

    kept = suppress_duplicate_polygons((first, second))

    assert kept == (second, first)


def test_suppress_duplicate_polygons_drops_contained_fragment():
    large = _polygon(box(0, 0, 4, 4), score=0.9)
    fragment = _polygon(box(1, 1, 2, 2), score=0.8)

    kept = suppress_duplicate_polygons(
        (fragment, large),
        iou_threshold=0.9,
        containment_threshold=0.9,
    )

    assert kept == (large,)


def test_suppress_duplicate_polygons_ignores_rejected_polygons():
    accepted = _polygon(box(0, 0, 1, 1), score=0.7, keep=True)
    rejected = _polygon(box(2, 2, 3, 3), score=0.9, keep=False)

    kept = suppress_duplicate_polygons((accepted, rejected))

    assert kept == (accepted,)


def test_suppress_duplicate_polygons_respects_max_polygons():
    highest = _polygon(box(0, 0, 1, 1), score=0.9)
    middle = _polygon(box(2, 2, 3, 3), score=0.8)
    lowest = _polygon(box(4, 4, 5, 5), score=0.7)

    kept = suppress_duplicate_polygons(
        (lowest, middle, highest),
        max_polygons=2,
    )

    assert kept == (highest, middle)


def test_suppress_duplicate_polygons_rejects_invalid_thresholds():
    with pytest.raises(ValueError, match="iou_threshold"):
        suppress_duplicate_polygons(tuple(), iou_threshold=-0.1)

    with pytest.raises(ValueError, match="containment_threshold"):
        suppress_duplicate_polygons(tuple(), containment_threshold=1.1)

    with pytest.raises(ValueError, match="max_polygons"):
        suppress_duplicate_polygons(tuple(), max_polygons=0)


def test_suppress_duplicate_polygons_repairs_invalid_geometry():
    invalid = Polygon([(0, 0), (2, 2), (0, 2), (2, 0), (0, 0)])
    valid = box(3, 3, 4, 4)

    kept = suppress_duplicate_polygons(
        (
            _polygon(invalid, score=0.9),
            _polygon(valid, score=0.8),
        )
    )

    assert len(kept) == 2
