import json
import subprocess
import sys

import geopandas as gpd
import pandas as pd
from scripts.analyze_ndsm_rejects import main
from shapely.geometry import box


def _write_gpkg(path, geometries, *, layer, **columns):
    gdf = gpd.GeoDataFrame(columns, geometry=geometries, crs="EPSG:25832")
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, driver="GPKG", layer=layer)
    return path


def test_analyze_ndsm_rejects_writes_summary_csv(tmp_path):
    config_path, debug_path, output_path = _write_reject_analysis_inputs(tmp_path)

    assert (
        main(
            [
                "--config",
                str(config_path),
                "--debug-path-template",
                str(debug_path.parent / "{aoi}_sam_ndsm_min15_all.gpkg"),
                "--split",
                "oos",
                "--scenario",
                "sam_ndsm_min15",
                "--reference-variant",
                "aggregated_min4",
                "--output",
                str(output_path),
            ]
        )
        == 0
    )

    summary = pd.read_csv(output_path)
    assert len(summary) == 1
    assert summary.iloc[0]["aoi"] == "demo"
    assert summary.iloc[0]["rejected_polygon_count"] == 1
    assert summary.iloc[0]["rejected_polygon_area_m2"] == 100.0
    assert summary.iloc[0]["rejected_reference_overlap_area_m2"] == 50.0
    assert summary.iloc[0]["reject_reason_LOW_NDSM"] == 1


def test_analyze_ndsm_rejects_can_be_executed_as_script(tmp_path):
    config_path, debug_path, output_path = _write_reject_analysis_inputs(tmp_path)

    result = subprocess.run(
        [
            sys.executable,
            "scripts/analyze_ndsm_rejects.py",
            "--config",
            str(config_path),
            "--debug-path-template",
            str(debug_path.parent / "{aoi}_sam_ndsm_min15_all.gpkg"),
            "--split",
            "oos",
            "--scenario",
            "sam_ndsm_min15",
            "--reference-variant",
            "aggregated_min4",
            "--output",
            str(output_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "row_count=1" in result.stdout


def _write_reject_analysis_inputs(tmp_path):
    debug_path = _write_gpkg(
        tmp_path / "debug" / "demo_sam_ndsm_min15_all.gpkg",
        [box(0, 0, 10, 10), box(20, 0, 30, 10)],
        layer="polygons",
        keep=[True, False],
        reject_reason=[None, "LOW_NDSM"],
    )
    reference_path = _write_gpkg(
        tmp_path / "references.gpkg",
        [box(20, 0, 25, 10)],
        layer="raw",
    )

    config_path = tmp_path / "matrix.json"
    output_path = tmp_path / "rejects.csv"
    config_path.write_text(
        json.dumps(
            {
                "aois": [
                    {
                        "name": "demo",
                        "split": "oos",
                        "structure": "suburban",
                        "description": "Demo AOI",
                        "bbox": [0, 0, 40, 20],
                        "reference_raw": str(reference_path),
                        "reference_layer": "raw",
                    }
                ],
                "reference_variants": [
                    {
                        "name": "aggregated_min4",
                        "dissolve_touching": True,
                        "gap_tolerance_m": 0.0,
                        "min_area_m2": 4.0,
                    }
                ],
                "scenarios": [
                    {
                        "name": "sam_ndsm_min15",
                        "prediction_path_template": str(tmp_path / "{aoi}_sam_ndsm_min15.gpkg"),
                        "prediction_layer": "polygons",
                    }
                ],
                "iou_thresholds": [0.3],
            }
        ),
        encoding="utf-8",
    )

    return config_path, debug_path, output_path
