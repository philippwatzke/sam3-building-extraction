from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from geosam.evaluation.buildings import read_vector
from geosam.evaluation.manual import (
    ManualSamplingConfig,
    build_manual_sample,
    deduplicate_manual_sampling_frame,
    prepare_manual_sampling_frame,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for manual-evaluation sampling."""
    parser = argparse.ArgumentParser(
        description="Create a score-stratified GeoPackage sample for manual QGIS labeling."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=["all", "is", "oos"], default="oos")
    parser.add_argument("--scenarios", nargs="+", default=["sam_only", "sam_ndsm_min15"])
    parser.add_argument("--sample-per-group", type=int, default=25)
    parser.add_argument("--score-bins", type=int, default=3)
    parser.add_argument("--score-column", default="score")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def _matrix_helpers() -> tuple[Callable[[Path], Any], Callable[..., Path]]:
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))

    from run_building_evaluation_matrix import (  # noqa: PLC0415
        _prediction_path,
        load_matrix_config,
    )

    return load_matrix_config, _prediction_path


def _selected_scenarios(config: Any, scenario_names: list[str]) -> list[Any]:
    scenarios = []
    for name in scenario_names:
        scenario = next((item for item in config.scenarios if item.name == name), None)
        if scenario is None:
            raise SystemExit(f"Unknown scenario: {name}")
        scenarios.append(scenario)

    return scenarios


def _load_sampling_frames(
    *,
    config: Any,
    scenarios: list[Any],
    split: str,
    prediction_path_fn: Callable[..., Path],
    score_column: str,
) -> list[gpd.GeoDataFrame]:
    frames = []
    for aoi in config.aois:
        if split != "all" and aoi.split != split:
            continue

        for scenario in scenarios:
            prediction_path = prediction_path_fn(scenario, aoi)
            if not prediction_path.exists():
                raise FileNotFoundError(f"Missing prediction file: {prediction_path}")

            predictions = read_vector(prediction_path, layer=scenario.prediction_layer)
            frames.append(
                prepare_manual_sampling_frame(
                    predictions,
                    metadata={
                        "aoi": aoi.name,
                        "split": aoi.split,
                        "structure": aoi.structure,
                        "scenario": scenario.name,
                    },
                    score_column=score_column,
                )
            )

    return frames


def main(argv: list[str] | None = None) -> int:
    """Create a manual-evaluation sample GeoPackage."""
    args = parse_args(argv)
    load_matrix_config, prediction_path_fn = _matrix_helpers()
    config = load_matrix_config(args.config)
    scenarios = _selected_scenarios(config, args.scenarios)
    frames = _load_sampling_frames(
        config=config,
        scenarios=scenarios,
        split=args.split,
        prediction_path_fn=prediction_path_fn,
        score_column=args.score_column,
    )

    if not frames:
        raise SystemExit("No prediction frames selected")

    combined = gpd.GeoDataFrame(
        data=pd.concat(frames, ignore_index=True),
        geometry="geometry",
        crs=frames[0].crs,
    )
    combined = deduplicate_manual_sampling_frame(combined)
    sample = build_manual_sample(
        combined,
        config=ManualSamplingConfig(
            sample_per_group=args.sample_per_group,
            score_bin_count=args.score_bins,
            score_column=args.score_column,
            random_seed=args.seed,
        ),
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sample.to_file(args.output, driver="GPKG", layer="manual_sample")

    print(f"output={args.output}")
    print(f"sample_count={len(sample)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
