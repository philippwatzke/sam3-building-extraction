import geopandas as gpd
import pytest
from shapely.geometry import MultiPolygon, box

from geosam.evaluation.rejects import (
    classify_rejects,
    reject_impact_to_dict,
    summarize_reject_impact,
)


def _gdf(geometries, **columns):
    return gpd.GeoDataFrame(columns, geometry=geometries, crs="EPSG:25832")


def test_classify_rejects_uses_keep_column_when_available():
    predictions = _gdf(
        [box(0, 0, 10, 10), box(20, 0, 30, 10)],
        keep=[True, False],
        reject_reason=[None, "LOW_NDSM"],
    )

    kept, rejected = classify_rejects(predictions)

    assert len(kept) == 1
    assert len(rejected) == 1
    assert rejected.iloc[0]["reject_reason"] == "LOW_NDSM"


def test_classify_rejects_uses_reject_reason_without_keep_column():
    predictions = _gdf(
        [box(0, 0, 10, 10), box(20, 0, 30, 10), box(40, 0, 50, 10)],
        reject_reason=[None, "LOW_NDSM", ""],
    )

    kept, rejected = classify_rejects(predictions)

    assert len(kept) == 2
    assert len(rejected) == 1


def test_classify_rejects_keeps_multipart_debug_features_as_single_rows():
    predictions = _gdf(
        [
            MultiPolygon(
                [
                    box(0, 0, 10, 10),
                    box(20, 0, 30, 10),
                ]
            )
        ],
        keep=[False],
        reject_reason=["LOW_NDSM"],
    )

    _kept, rejected = classify_rejects(predictions)

    assert len(rejected) == 1
    assert rejected.geometry.iloc[0].geom_type == "MultiPolygon"


def test_summarize_reject_impact_reports_area_share_and_median_size():
    predictions = _gdf(
        [
            box(0, 0, 10, 10),
            box(20, 0, 30, 10),
            box(40, 0, 45, 10),
        ],
        keep=[True, False, False],
        reject_reason=[None, "LOW_NDSM", "LOW_NDSM"],
    )

    summary = summarize_reject_impact(predictions)

    assert summary.total_polygon_count == 3
    assert summary.kept_polygon_count == 1
    assert summary.rejected_polygon_count == 2
    assert summary.total_polygon_area_m2 == pytest.approx(250.0)
    assert summary.rejected_polygon_area_m2 == pytest.approx(150.0)
    assert summary.rejected_polygon_area_share == pytest.approx(0.6)
    assert summary.mean_rejected_polygon_area_m2 == pytest.approx(75.0)
    assert summary.median_rejected_polygon_area_m2 == pytest.approx(75.0)


def test_summarize_reject_impact_reports_reference_overlap_for_rejects():
    predictions = _gdf(
        [
            box(0, 0, 10, 10),
            box(20, 0, 30, 10),
        ],
        keep=[False, False],
        reject_reason=["LOW_NDSM", "LOW_NDSM"],
    )
    references = _gdf([box(0, 0, 5, 10)])

    summary = summarize_reject_impact(predictions, references=references)

    assert summary.rejected_reference_overlap_area_m2 == pytest.approx(50.0)
    assert summary.rejected_reference_overlap_share == pytest.approx(0.25)


def test_summarize_reject_impact_handles_no_rejects():
    predictions = _gdf(
        [box(0, 0, 10, 10)],
        keep=[True],
        reject_reason=[None],
    )

    summary = summarize_reject_impact(predictions)

    assert summary.rejected_polygon_count == 0
    assert summary.rejected_polygon_area_m2 == pytest.approx(0.0)
    assert summary.rejected_polygon_area_share == pytest.approx(0.0)
    assert summary.mean_rejected_polygon_area_m2 == pytest.approx(0.0)
    assert summary.median_rejected_polygon_area_m2 == pytest.approx(0.0)


def test_reject_impact_to_dict_exports_json_friendly_values():
    predictions = _gdf(
        [box(0, 0, 10, 10), box(20, 0, 30, 10)],
        keep=[True, False],
        reject_reason=[None, "LOW_NDSM"],
    )

    data = reject_impact_to_dict(summarize_reject_impact(predictions))

    assert data["total_polygon_count"] == 2
    assert data["rejected_polygon_count"] == 1
    assert data["rejected_polygon_area_m2"] == pytest.approx(100.0)
