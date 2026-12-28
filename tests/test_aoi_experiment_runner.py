from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from scripts.run_aoi_experiments import (
    AoiConfig,
    build_prediction_paths,
    load_aois,
    parse_args,
    run_prediction,
    selected_aois,
)


def _write_config(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "aois": [
                    {
                        "name": "urban_is",
                        "split": "is",
                        "structure": "urban",
                        "bbox": [1, 2, 3, 4],
                    },
                    {
                        "name": "urban_oos",
                        "split": "oos",
                        "structure": "urban",
                        "bbox": [5, 6, 7, 8],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )


def test_load_aois_reads_matrix_config(tmp_path: Path):
    path = tmp_path / "matrix.json"
    _write_config(path)

    aois = load_aois(path)

    assert len(aois) == 2
    assert aois[0].name == "urban_is"
    assert aois[0].split == "is"
    assert aois[0].structure == "urban"
    assert aois[0].bbox == (1.0, 2.0, 3.0, 4.0)


def test_selected_aois_filters_by_split(tmp_path: Path):
    path = tmp_path / "matrix.json"
    _write_config(path)
    aois = load_aois(path)

    selected = selected_aois(aois, split="is", aoi_name=None)

    assert [aoi.name for aoi in selected] == ["urban_is"]


def test_selected_aois_filters_by_name(tmp_path: Path):
    path = tmp_path / "matrix.json"
    _write_config(path)
    aois = load_aois(path)

    selected = selected_aois(aois, split="all", aoi_name="urban_oos")

    assert [aoi.name for aoi in selected] == ["urban_oos"]


def test_selected_aois_fails_for_empty_selection(tmp_path: Path):
    path = tmp_path / "matrix.json"
    _write_config(path)
    aois = load_aois(path)

    with pytest.raises(SystemExit, match="No AOIs selected"):
        selected_aois(aois, split="is", aoi_name="missing")


def test_run_prediction_writes_final_and_debug_exports(monkeypatch, tmp_path: Path):
    calls = []

    fake_result = SimpleNamespace(
        vector_result=SimpleNamespace(
            output_path=None,
            retained_polygons=("retained",),
            attributed_polygons=("accepted", "rejected"),
        )
    )

    def fake_run_local_raster_pipeline(**kwargs):
        assert kwargs["output_path"] is None
        assert kwargs["include_rejected_export"] is False
        return fake_result

    def fake_export_polygons(polygons, output_path, **kwargs):
        calls.append((polygons, Path(output_path), kwargs))
        return Path(output_path)

    monkeypatch.setattr(
        "scripts.run_aoi_experiments.run_local_raster_pipeline",
        fake_run_local_raster_pipeline,
    )
    monkeypatch.setattr(
        "scripts.run_aoi_experiments.export_polygons",
        fake_export_polygons,
    )

    output_path = tmp_path / "final.gpkg"
    debug_output_path = tmp_path / "debug.gpkg"

    run_prediction(
        aoi=AoiConfig(
            name="urban_is",
            split="is",
            structure="urban",
            bbox=(1.0, 2.0, 3.0, 4.0),
        ),
        dop_vrt=tmp_path / "dop.vrt",
        ndsm_path=tmp_path / "ndsm.tif",
        output_path=output_path,
        debug_output_path=debug_output_path,
        segmenter=object(),
        prompt="building",
        preset="medium",
        score_threshold=0.3,
        min_polygon_area_m2=4.0,
        ndsm_min=2.0,
        force=False,
    )

    assert calls == [
        (
            ("retained",),
            output_path,
            {"crs": "EPSG:25832", "include_rejected": False},
        ),
        (
            ("accepted", "rejected"),
            debug_output_path,
            {"crs": "EPSG:25832", "include_rejected": True},
        ),
    ]


def test_build_prediction_paths_uses_output_root_and_scenario_name():
    aoi = AoiConfig(
        name="urban_is",
        split="is",
        structure="urban",
        bbox=(1.0, 2.0, 3.0, 4.0),
    )

    paths = build_prediction_paths(
        aoi,
        output_root=Path("data/results/gridsearch"),
        ndsm_scenario_name="sam_ndsm_min15",
    )

    assert paths.sam_only == Path("data/results/gridsearch/urban_is_sam_only.gpkg")
    assert paths.ndsm == Path("data/results/gridsearch/urban_is_sam_ndsm_min15.gpkg")
    assert paths.ndsm_debug == Path(
        "data/results/gridsearch/debug/urban_is_sam_ndsm_min15_all.gpkg"
    )


def test_parse_args_uses_final_ndsm_scenario_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_aoi_experiments.py"])

    args = parse_args()

    assert args.ndsm_min == 1.5
    assert args.ndsm_scenario_name == "sam_ndsm_min15"
