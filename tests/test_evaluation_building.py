import geopandas as gpd
import pytest
from shapely.geometry import box

from geosam.evaluation.buildings import (
    apply_reference_query,
    area_metrics_to_dict,
    build_component_diagnostic_layers,
    build_diagnostic_layers,
    component_metrics_to_dict,
    coverage_metrics_to_dict,
    evaluate_area_metrics,
    evaluate_component_matches,
    evaluate_coverage_metrics,
    evaluate_object_matches,
    filter_kept_predictions,
    intersection_over_union,
)


def _gdf(geometries, **columns):
    return gpd.GeoDataFrame(columns, geometry=geometries, crs="EPSG:25832")


def test_intersection_over_union_returns_expected_value():
    a = box(0, 0, 10, 10)
    b = box(5, 0, 15, 10)

    assert intersection_over_union(a, b) == pytest.approx(50 / 150)


def test_evaluate_object_matches_counts_tp_fp_fn():
    predictions = _gdf(
        [
            box(0, 0, 10, 10),
            box(100, 100, 110, 110),
        ]
    )
    references = _gdf(
        [
            box(0, 0, 10, 10),
            box(50, 50, 60, 60),
        ]
    )

    result = evaluate_object_matches(predictions, references, iou_threshold=0.3)

    assert result.metrics.true_positives == 1
    assert result.metrics.false_positives == 1
    assert result.metrics.false_negatives == 1
    assert result.metrics.precision == pytest.approx(0.5)
    assert result.metrics.recall == pytest.approx(0.5)
    assert result.metrics.f1 == pytest.approx(0.5)


def test_evaluate_object_matches_uses_one_to_one_matching():
    predictions = _gdf(
        [
            box(0, 0, 6, 10),
            box(4, 0, 10, 10),
        ]
    )
    references = _gdf([box(0, 0, 10, 10)])

    result = evaluate_object_matches(predictions, references, iou_threshold=0.3)

    assert result.metrics.true_positives == 1
    assert result.metrics.false_positives == 1
    assert result.metrics.false_negatives == 0
    assert len(result.duplicate_prediction_indices) == 1


def test_evaluate_object_matches_prefers_highest_iou_pair():
    predictions = _gdf(
        [
            box(0, 0, 10, 10),
            box(0, 0, 8, 10),
        ]
    )
    references = _gdf([box(0, 0, 10, 10)])

    result = evaluate_object_matches(predictions, references, iou_threshold=0.3)

    assert result.matches[0].prediction_index == 0
    assert result.matches[0].iou == pytest.approx(1.0)


def test_evaluate_object_matches_rejects_crs_mismatch():
    predictions = _gdf([box(0, 0, 10, 10)])
    references = _gdf([box(0, 0, 10, 10)]).to_crs("EPSG:4326")

    with pytest.raises(ValueError, match="same CRS"):
        evaluate_object_matches(predictions, references)


def test_filter_kept_predictions_uses_keep_column_when_available():
    predictions = _gdf(
        [box(0, 0, 10, 10), box(20, 20, 30, 30)],
        keep=[True, False],
    )

    filtered = filter_kept_predictions(predictions)

    assert len(filtered) == 1
    assert bool(filtered.iloc[0]["keep"]) is True


def test_filter_kept_predictions_without_keep_column_returns_input():
    predictions = _gdf([box(0, 0, 10, 10)])

    filtered = filter_kept_predictions(predictions)

    assert len(filtered) == 1


def test_apply_reference_query_filters_available_attributes():
    references = _gdf(
        [box(0, 0, 10, 10), box(20, 20, 30, 30)],
        gebaeudefunktion=["wohngebaeude", "unterirdisch"],
    )

    filtered = apply_reference_query(
        references,
        "gebaeudefunktion == 'wohngebaeude'",
    )

    assert len(filtered) == 1
    assert filtered.iloc[0]["gebaeudefunktion"] == "wohngebaeude"


def test_evaluate_object_matches_rejects_invalid_threshold():
    predictions = _gdf([box(0, 0, 10, 10)])
    references = _gdf([box(0, 0, 10, 10)])

    with pytest.raises(ValueError, match="iou_threshold"):
        evaluate_object_matches(predictions, references, iou_threshold=0)


def test_build_diagnostic_layers_exports_qgis_friendly_layers():
    predictions = _gdf(
        [
            box(0, 0, 10, 10),
            box(100, 100, 110, 110),
        ]
    )
    references = _gdf(
        [
            box(0, 0, 10, 10),
            box(50, 50, 60, 60),
        ]
    )

    result = evaluate_object_matches(predictions, references, iou_threshold=0.3)
    layers = build_diagnostic_layers(predictions, references, result)

    assert set(layers) == {
        "matches",
        "false_positives",
        "false_negatives",
        "duplicates",
    }
    assert len(layers["matches"]) == 1
    assert len(layers["false_positives"]) == 1
    assert len(layers["false_negatives"]) == 1
    assert len(layers["duplicates"]) == 0
    assert layers["matches"].crs == "EPSG:25832"


def test_build_diagnostic_layers_exports_duplicate_predictions():
    predictions = _gdf(
        [
            box(0, 0, 10, 10),
            box(0, 0, 8, 10),
        ]
    )
    references = _gdf([box(0, 0, 10, 10)])

    result = evaluate_object_matches(predictions, references, iou_threshold=0.3)
    layers = build_diagnostic_layers(predictions, references, result)

    assert len(layers["matches"]) == 1
    assert len(layers["duplicates"]) == 1
    assert len(layers["false_positives"]) == 1


def test_evaluate_coverage_metrics_handles_split_predictions_on_one_reference():
    predictions = _gdf(
        [
            box(0, 0, 5, 10),
            box(5, 0, 10, 10),
        ]
    )
    references = _gdf([box(0, 0, 10, 10)])

    metrics = evaluate_coverage_metrics(predictions, references)

    assert metrics.reference_coverage_area_weighted == pytest.approx(1.0)
    assert metrics.prediction_purity_area_weighted == pytest.approx(1.0)
    assert metrics.uncovered_reference_area == pytest.approx(0.0)
    assert metrics.off_reference_prediction_area == pytest.approx(0.0)


def test_evaluate_coverage_metrics_counts_off_reference_prediction_area():
    predictions = _gdf([box(0, 0, 20, 10)])
    references = _gdf([box(0, 0, 10, 10)])

    metrics = evaluate_coverage_metrics(predictions, references)

    assert metrics.reference_coverage_area_weighted == pytest.approx(1.0)
    assert metrics.prediction_purity_area_weighted == pytest.approx(0.5)
    assert metrics.off_reference_prediction_area == pytest.approx(100.0)


def test_coverage_metrics_to_dict_exports_values():
    predictions = _gdf([box(0, 0, 10, 10)])
    references = _gdf([box(0, 0, 10, 10)])

    metrics = evaluate_coverage_metrics(predictions, references)
    data = coverage_metrics_to_dict(metrics)

    assert data["reference_count"] == 1
    assert data["prediction_count"] == 1
    assert data["reference_coverage_area_weighted"] == pytest.approx(1.0)
    assert data["prediction_purity_area_weighted"] == pytest.approx(1.0)


def test_evaluate_area_metrics_returns_perfect_scores_on_identical_unions():
    predictions = _gdf([box(0, 0, 10, 10)])
    references = _gdf([box(0, 0, 10, 10)])

    metrics = evaluate_area_metrics(predictions, references)

    assert metrics.precision == pytest.approx(1.0)
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.f1 == pytest.approx(1.0)
    assert metrics.true_positive_area == pytest.approx(100.0)
    assert metrics.false_positive_area == pytest.approx(0.0)
    assert metrics.false_negative_area == pytest.approx(0.0)


def test_evaluate_area_metrics_is_invariant_to_prediction_split():
    references = _gdf([box(0, 0, 10, 10)])
    single_prediction = _gdf([box(0, 0, 10, 10)])
    split_predictions = _gdf(
        [
            box(0, 0, 5, 10),
            box(5, 0, 10, 10),
        ]
    )

    single_metrics = evaluate_area_metrics(single_prediction, references)
    split_metrics = evaluate_area_metrics(split_predictions, references)

    assert split_metrics.precision == pytest.approx(single_metrics.precision)
    assert split_metrics.recall == pytest.approx(single_metrics.recall)
    assert split_metrics.f1 == pytest.approx(single_metrics.f1)


def test_evaluate_area_metrics_reports_partial_overlap():
    predictions = _gdf([box(0, 0, 20, 10)])
    references = _gdf([box(0, 0, 10, 10)])

    metrics = evaluate_area_metrics(predictions, references)

    assert metrics.true_positive_area == pytest.approx(100.0)
    assert metrics.false_positive_area == pytest.approx(100.0)
    assert metrics.false_negative_area == pytest.approx(0.0)
    assert metrics.precision == pytest.approx(0.5)
    assert metrics.recall == pytest.approx(1.0)


def test_evaluate_area_metrics_rejects_crs_mismatch():
    predictions = _gdf([box(0, 0, 10, 10)])
    references = _gdf([box(0, 0, 10, 10)]).to_crs("EPSG:4326")

    with pytest.raises(ValueError, match="same CRS"):
        evaluate_area_metrics(predictions, references)


def test_evaluate_component_matches_handles_fragmented_prediction():
    references = _gdf([box(0, 0, 10, 10)])
    predictions = _gdf(
        [
            box(0, 0, 5, 10),
            box(5, 0, 10, 10),
        ]
    )

    result = evaluate_component_matches(
        predictions,
        references,
        component_iou_threshold=0.3,
    )

    assert result.metrics.matched_prediction_count == 2
    assert result.metrics.matched_reference_count == 1
    assert result.metrics.precision == pytest.approx(1.0)
    assert result.metrics.recall == pytest.approx(1.0)
    assert result.metrics.f1 == pytest.approx(1.0)
    assert result.metrics.matched_component_count == 1


def test_evaluate_component_matches_handles_fused_reference():
    predictions = _gdf([box(0, 0, 20, 10)])
    references = _gdf(
        [
            box(0, 0, 10, 10),
            box(10, 0, 20, 10),
        ]
    )

    result = evaluate_component_matches(
        predictions,
        references,
        component_iou_threshold=0.3,
    )

    assert result.metrics.matched_prediction_count == 1
    assert result.metrics.matched_reference_count == 2
    assert result.metrics.precision == pytest.approx(1.0)
    assert result.metrics.recall == pytest.approx(1.0)
    assert result.metrics.f1 == pytest.approx(1.0)
    assert result.metrics.matched_component_count == 1


def test_evaluate_component_matches_counts_isolated_objects_as_errors():
    predictions = _gdf(
        [
            box(0, 0, 10, 10),
            box(200, 200, 210, 210),
        ]
    )
    references = _gdf(
        [
            box(0, 0, 10, 10),
            box(500, 500, 510, 510),
        ]
    )

    result = evaluate_component_matches(
        predictions,
        references,
        component_iou_threshold=0.3,
    )

    assert result.metrics.matched_prediction_count == 1
    assert result.metrics.matched_reference_count == 1
    assert result.metrics.unmatched_prediction_count == 1
    assert result.metrics.unmatched_reference_count == 1
    assert result.metrics.precision == pytest.approx(0.5)
    assert result.metrics.recall == pytest.approx(0.5)
    assert result.metrics.f1 == pytest.approx(0.5)


def test_evaluate_component_matches_rejects_components_below_threshold():
    predictions = _gdf([box(0, 0, 100, 100)])
    references = _gdf([box(0, 0, 10, 10)])

    result = evaluate_component_matches(
        predictions,
        references,
        component_iou_threshold=0.3,
    )

    assert result.metrics.matched_prediction_count == 0
    assert result.metrics.matched_reference_count == 0
    assert result.metrics.unmatched_prediction_count == 1
    assert result.metrics.unmatched_reference_count == 1
    assert result.metrics.matched_component_count == 0
    assert result.metrics.unmatched_component_count == 1


def test_evaluate_component_matches_rejects_invalid_threshold():
    predictions = _gdf([box(0, 0, 10, 10)])
    references = _gdf([box(0, 0, 10, 10)])

    with pytest.raises(ValueError, match="component_iou_threshold"):
        evaluate_component_matches(predictions, references, component_iou_threshold=0)


def test_evaluate_component_matches_rejects_crs_mismatch():
    predictions = _gdf([box(0, 0, 10, 10)])
    references = _gdf([box(0, 0, 10, 10)]).to_crs("EPSG:4326")

    with pytest.raises(ValueError, match="same CRS"):
        evaluate_component_matches(predictions, references)


def test_build_component_diagnostic_layers_annotates_match_status():
    predictions = _gdf(
        [
            box(0, 0, 5, 10),
            box(5, 0, 10, 10),
            box(500, 500, 510, 510),
        ]
    )
    references = _gdf(
        [
            box(0, 0, 10, 10),
            box(1000, 1000, 1010, 1010),
        ]
    )

    result = evaluate_component_matches(
        predictions,
        references,
        component_iou_threshold=0.3,
    )
    layers = build_component_diagnostic_layers(predictions, references, result)

    assert set(layers) == {"component_predictions", "component_references"}
    assert len(layers["component_predictions"]) == 3
    assert len(layers["component_references"]) == 2
    assert layers["component_predictions"]["is_matched"].sum() == 2
    assert layers["component_references"]["is_matched"].sum() == 1
    assert layers["component_predictions"].crs == "EPSG:25832"


def test_area_metrics_to_dict_exports_values():
    predictions = _gdf([box(0, 0, 10, 10)])
    references = _gdf([box(0, 0, 10, 10)])

    metrics = evaluate_area_metrics(predictions, references)
    data = area_metrics_to_dict(metrics)

    assert data["precision"] == pytest.approx(1.0)
    assert data["recall"] == pytest.approx(1.0)
    assert data["f1"] == pytest.approx(1.0)
    assert data["true_positive_area"] == pytest.approx(100.0)


def test_component_metrics_to_dict_exports_values():
    predictions = _gdf([box(0, 0, 10, 10)])
    references = _gdf([box(0, 0, 10, 10)])

    result = evaluate_component_matches(
        predictions,
        references,
        component_iou_threshold=0.3,
    )
    data = component_metrics_to_dict(result.metrics)

    assert data["matched_prediction_count"] == 1
    assert data["matched_reference_count"] == 1
    assert data["precision"] == pytest.approx(1.0)
    assert data["component_iou_threshold"] == pytest.approx(0.3)
