import geopandas as gpd
import pytest
from shapely.geometry import MultiPolygon, box

from geosam.evaluation.manual import (
    ManualSamplingConfig,
    analyze_manual_labels,
    build_manual_sample,
    deduplicate_manual_sampling_frame,
    prepare_manual_sampling_frame,
)


def _predictions(scores):
    return gpd.GeoDataFrame(
        {
            "score": scores,
            "keep": [True for _score in scores],
        },
        geometry=[box(index, 0, index + 0.5, 0.5) for index, _score in enumerate(scores)],
        crs="EPSG:25832",
    )


def test_prepare_manual_sampling_frame_adds_qgis_label_columns():
    frame = prepare_manual_sampling_frame(
        _predictions([0.1, 0.6]),
        metadata={
            "aoi": "demo_oos",
            "split": "oos",
            "structure": "suburban",
            "scenario": "sam_only",
        },
    )

    assert frame["aoi"].tolist() == ["demo_oos", "demo_oos"]
    assert frame["scenario"].tolist() == ["sam_only", "sam_only"]
    assert frame["source_index"].tolist() == [0, 1]
    assert frame["manual_validity"].tolist() == ["", ""]
    assert frame["manual_subtype"].tolist() == ["", ""]
    assert frame["manual_notes"].tolist() == ["", ""]
    assert frame["area_m2"].tolist() == [0.25, 0.25]


def test_prepare_manual_sampling_frame_requires_score_column():
    gdf = _predictions([0.1]).drop(columns=["score"])

    with pytest.raises(ValueError, match="score column"):
        prepare_manual_sampling_frame(
            gdf,
            metadata={
                "aoi": "demo_oos",
                "split": "oos",
                "structure": "suburban",
                "scenario": "sam_only",
            },
        )


def test_prepare_manual_sampling_frame_preserves_source_index_after_keep_filter():
    predictions = _predictions([0.1, 0.6, 0.9])
    predictions.loc[0, "keep"] = False

    frame = prepare_manual_sampling_frame(
        predictions,
        metadata={
            "aoi": "demo_oos",
            "split": "oos",
            "structure": "suburban",
            "scenario": "sam_only",
        },
    )

    assert frame["source_index"].tolist() == [1, 2]


def test_prepare_manual_sampling_frame_preserves_multipolygon_features():
    multipolygon = MultiPolygon(
        [
            box(0, 0, 10, 10),
            box(20, 0, 20.2, 0.2),
        ]
    )
    predictions = gpd.GeoDataFrame(
        {
            "score": [0.9],
            "keep": [True],
        },
        geometry=[multipolygon],
        crs="EPSG:25832",
    )

    frame = prepare_manual_sampling_frame(
        predictions,
        metadata={
            "aoi": "demo_oos",
            "split": "oos",
            "structure": "industrial",
            "scenario": "sam_ndsm_min15",
        },
    )

    assert len(frame) == 1
    assert frame.iloc[0].geometry.geom_type == "MultiPolygon"
    assert frame.iloc[0]["area_m2"] == pytest.approx(multipolygon.area)


def test_build_manual_sample_is_deterministic_and_score_stratified():
    frame = prepare_manual_sampling_frame(
        _predictions([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]),
        metadata={
            "aoi": "demo_oos",
            "split": "oos",
            "structure": "suburban",
            "scenario": "sam_only",
        },
    )

    config = ManualSamplingConfig(sample_per_group=3, random_seed=7)
    first = build_manual_sample(frame, config=config)
    second = build_manual_sample(frame, config=config)

    assert first["sample_id"].tolist() == second["sample_id"].tolist()
    assert first["source_index"].tolist() == second["source_index"].tolist()
    assert first["score_bin"].value_counts().to_dict() == {
        "low": 1,
        "medium": 1,
        "high": 1,
    }
    assert first["sample_id"].tolist() == ["MAN000001", "MAN000002", "MAN000003"]


def test_deduplicate_manual_sampling_frame_merges_identical_cross_scenario_geometries():
    geometry = box(0, 0, 10, 10)
    frame = gpd.GeoDataFrame(
        {
            "aoi": ["demo_oos", "demo_oos"],
            "split": ["oos", "oos"],
            "structure": ["suburban", "suburban"],
            "scenario": ["sam_only", "sam_ndsm_min15"],
            "source_index": [48, 48],
            "score": [0.8, 0.8],
            "area_m2": [100.0, 100.0],
            "manual_validity": ["", ""],
            "manual_subtype": ["", ""],
            "manual_notes": ["", ""],
        },
        geometry=[geometry, geometry],
        crs="EPSG:25832",
    )

    deduplicated = deduplicate_manual_sampling_frame(frame)

    assert len(deduplicated) == 1
    assert deduplicated.iloc[0]["scenario"] == "sam_ndsm_min15;sam_only"
    assert deduplicated.iloc[0]["scenarios_present"] == "sam_ndsm_min15;sam_only"
    assert deduplicated.iloc[0]["source_indices_present"] == "48"
    assert deduplicated.iloc[0].geometry.equals_exact(geometry, 0)


def test_analyze_manual_labels_counts_validity_and_score_bins():
    sample = gpd.GeoDataFrame(
        {
            "score_bin": ["low", "low", "high", "high", "medium"],
            "manual_validity": [
                "valid_building",
                "non_building",
                "secondary_building",
                "uncertain",
                "",
            ],
        },
        geometry=[box(index, 0, index + 1, 1) for index in range(5)],
        crs="EPSG:25832",
    )

    summary, by_score_bin = analyze_manual_labels(sample)

    assert summary["total_features"] == 5
    assert summary["labeled_count"] == 4
    assert summary["valid_building_count"] == 1
    assert summary["secondary_building_count"] == 1
    assert summary["non_building_count"] == 1
    assert summary["uncertain_count"] == 1
    assert summary["plausible_including_secondary_rate"] == 0.5
    assert summary["strict_valid_building_rate"] == 0.25

    rows = by_score_bin.set_index("score_bin").to_dict(orient="index")
    assert rows["low"]["labeled_count"] == 2
    assert rows["low"]["non_building_rate"] == 0.5
    assert rows["high"]["plausible_including_secondary_rate"] == 0.5
    assert "medium" not in rows
