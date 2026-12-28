import json

import geopandas as gpd
import pandas as pd
from scripts.analyze_manual_evaluation import main as analyze_main
from scripts.sample_manual_evaluation import main as sample_main
from shapely.geometry import box


def _write_prediction(path):
    gdf = gpd.GeoDataFrame(
        {
            "score": [0.1, 0.2, 0.8, 0.9],
            "keep": [True, True, True, True],
        },
        geometry=[box(index, 0, index + 1, 1) for index in range(4)],
        crs="EPSG:25832",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, driver="GPKG", layer="polygons")
    return path


def _write_config(path, prediction_path):
    path.write_text(
        json.dumps(
            {
                "aois": [
                    {
                        "name": "demo_oos",
                        "split": "oos",
                        "structure": "suburban",
                        "description": "Demo AOI",
                        "bbox": [0, 0, 10, 10],
                        "reference_raw": "unused.gpkg",
                    }
                ],
                "reference_variants": [],
                "scenarios": [
                    {
                        "name": "sam_only",
                        "prediction_path": str(prediction_path),
                        "prediction_layer": "polygons",
                    }
                ],
                "iou_thresholds": [0.3],
            }
        ),
        encoding="utf-8",
    )
    return path


def _write_two_scenario_config(path, first_prediction_path, second_prediction_path):
    path.write_text(
        json.dumps(
            {
                "aois": [
                    {
                        "name": "demo_oos",
                        "split": "oos",
                        "structure": "suburban",
                        "description": "Demo AOI",
                        "bbox": [0, 0, 10, 10],
                        "reference_raw": "unused.gpkg",
                    }
                ],
                "reference_variants": [],
                "scenarios": [
                    {
                        "name": "sam_only",
                        "prediction_path": str(first_prediction_path),
                        "prediction_layer": "polygons",
                    },
                    {
                        "name": "sam_ndsm_min15",
                        "prediction_path": str(second_prediction_path),
                        "prediction_layer": "polygons",
                    },
                ],
                "iou_thresholds": [0.3],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_sample_manual_evaluation_writes_qgis_gpkg(tmp_path):
    prediction_path = _write_prediction(tmp_path / "predictions.gpkg")
    config_path = _write_config(tmp_path / "matrix.json", prediction_path)
    output_path = tmp_path / "manual_sample.gpkg"

    assert (
        sample_main(
            [
                "--config",
                str(config_path),
                "--output",
                str(output_path),
                "--split",
                "oos",
                "--scenarios",
                "sam_only",
                "--sample-per-group",
                "3",
            ]
        )
        == 0
    )

    sample = gpd.read_file(output_path, layer="manual_sample")
    assert len(sample) == 3
    assert sample["sample_id"].tolist() == ["MAN000001", "MAN000002", "MAN000003"]
    assert set(sample["score_bin"]) == {"low", "medium", "high"}
    assert sample["manual_validity"].fillna("").tolist() == ["", "", ""]


def test_sample_manual_evaluation_deduplicates_identical_cross_scenario_geometries(tmp_path):
    first_prediction_path = _write_prediction(tmp_path / "sam_only.gpkg")
    second_prediction_path = _write_prediction(tmp_path / "sam_ndsm.gpkg")
    config_path = _write_two_scenario_config(
        tmp_path / "matrix.json",
        first_prediction_path,
        second_prediction_path,
    )
    output_path = tmp_path / "manual_sample.gpkg"

    assert (
        sample_main(
            [
                "--config",
                str(config_path),
                "--output",
                str(output_path),
                "--split",
                "oos",
                "--scenarios",
                "sam_only",
                "sam_ndsm_min15",
                "--sample-per-group",
                "10",
            ]
        )
        == 0
    )

    sample = gpd.read_file(output_path, layer="manual_sample")
    assert len(sample) == 4
    assert set(sample["scenario"]) == {"sam_ndsm_min15;sam_only"}
    assert set(sample["scenarios_present"]) == {"sam_ndsm_min15;sam_only"}


def test_analyze_manual_evaluation_writes_json_and_score_bins(tmp_path):
    input_path = tmp_path / "manual_sample.gpkg"
    output_json = tmp_path / "summary.json"
    output_csv = tmp_path / "by_score_bin.csv"
    sample = gpd.GeoDataFrame(
        {
            "score_bin": ["low", "high"],
            "manual_validity": ["non_building", "valid_building"],
        },
        geometry=[box(0, 0, 1, 1), box(2, 0, 3, 1)],
        crs="EPSG:25832",
    )
    sample.to_file(input_path, driver="GPKG", layer="manual_sample")

    assert (
        analyze_main(
            [
                "--input",
                str(input_path),
                "--output-json",
                str(output_json),
                "--output-by-score-bin",
                str(output_csv),
            ]
        )
        == 0
    )

    summary = json.loads(output_json.read_text(encoding="utf-8"))
    by_score_bin = pd.read_csv(output_csv)
    assert summary["labeled_count"] == 2
    assert summary["strict_valid_building_rate"] == 0.5
    assert set(by_score_bin["score_bin"]) == {"low", "high"}
