import json

import geopandas as gpd
import pandas as pd
from scripts.run_building_evaluation_matrix import load_matrix_config, main
from shapely.geometry import box


def _write_gpkg(path, geometries, *, layer):
    gdf = gpd.GeoDataFrame(geometry=geometries, crs="EPSG:25832")
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, driver="GPKG", layer=layer)
    return path


def test_load_matrix_config_reads_json(tmp_path):
    config_path = tmp_path / "matrix.json"
    config_path.write_text(
        json.dumps(
            {
                "iou_thresholds": [0.3],
                "reference_variants": [
                    {
                        "name": "aggregated_min4",
                        "dissolve_touching": True,
                        "gap_tolerance_m": 0.2,
                        "min_area_m2": 4.0,
                    }
                ],
                "aois": [
                    {
                        "name": "demo",
                        "split": "is",
                        "description": "Demo AOI",
                        "bbox": [0, 0, 20, 20],
                        "reference_raw": "references.gpkg",
                        "reference_layer": "raw",
                    }
                ],
                "scenarios": [
                    {
                        "name": "sam_only",
                        "prediction_path": "predictions.gpkg",
                        "prediction_layer": "polygons",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    config = load_matrix_config(config_path)

    assert config.iou_thresholds == (0.3,)
    assert config.reference_variants[0].name == "aggregated_min4"
    assert config.aois[0].name == "demo"
    assert config.scenarios[0].name == "sam_only"


def test_load_matrix_config_accepts_prediction_path_template(tmp_path):
    config_path = tmp_path / "matrix.json"
    config_path.write_text(
        json.dumps(
            {
                "iou_thresholds": [0.3],
                "reference_variants": [
                    {
                        "name": "aggregated_min4",
                        "dissolve_touching": True,
                        "gap_tolerance_m": 0.2,
                        "min_area_m2": 4.0,
                    }
                ],
                "aois": [
                    {
                        "name": "demo",
                        "split": "is",
                        "description": "Demo AOI",
                        "bbox": [0, 0, 20, 20],
                        "reference_raw": "references.gpkg",
                        "reference_layer": "raw",
                    }
                ],
                "scenarios": [
                    {
                        "name": "sam_only",
                        "prediction_path_template": "data/results/{aoi}_sam_only.gpkg",
                        "prediction_layer": "polygons",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    config = load_matrix_config(config_path)

    assert config.scenarios[0].prediction_path is None
    assert config.scenarios[0].prediction_path_template == "data/results/{aoi}_sam_only.gpkg"


def test_matrix_runner_writes_summary(tmp_path, monkeypatch):
    reference_path = _write_gpkg(
        tmp_path / "raw_references.gpkg",
        [box(0, 0, 10, 10)],
        layer="raw",
    )
    prediction_path = _write_gpkg(
        tmp_path / "predictions.gpkg",
        [box(0, 0, 10, 10), box(30, 30, 40, 40)],
        layer="polygons",
    )

    config_path = tmp_path / "matrix.json"
    output_dir = tmp_path / "matrix_output"
    config_path.write_text(
        json.dumps(
            {
                "iou_thresholds": [0.3],
                "reference_variants": [
                    {
                        "name": "aggregated_min4",
                        "dissolve_touching": True,
                        "gap_tolerance_m": 0.0,
                        "min_area_m2": 4.0,
                    }
                ],
                "aois": [
                    {
                        "name": "demo",
                        "split": "is",
                        "description": "Demo AOI",
                        "bbox": [-1, -1, 20, 20],
                        "reference_raw": str(reference_path),
                        "reference_layer": "raw",
                    }
                ],
                "scenarios": [
                    {
                        "name": "sam_only",
                        "prediction_path": str(prediction_path),
                        "prediction_layer": "polygons",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "run_building_evaluation_matrix.py",
            "--config",
            str(config_path),
            "--output-dir",
            str(output_dir),
        ],
    )

    assert main() == 0

    summary = pd.read_csv(output_dir / "summary.csv")
    assert len(summary) == 1
    assert summary.iloc[0]["status"] == "ok"
    assert summary.iloc[0]["strict_true_positives"] == 1
    assert summary.iloc[0]["strict_false_positives"] == 1
    assert summary.iloc[0]["strict_false_negatives"] == 0
    assert summary.iloc[0]["area_precision"] == 0.5
    assert summary.iloc[0]["component_matched_prediction_count"] == 1
    assert summary.iloc[0]["reference_coverage_area_weighted"] == 1.0
