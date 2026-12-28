from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from geosam.evaluation.buildings import read_vector
from geosam.evaluation.rejects import (
    classify_rejects,
    reject_impact_to_dict,
    summarize_reject_impact,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the nDSM reject-impact analysis."""
    parser = argparse.ArgumentParser(
        description="Quantify the polygon and area impact of nDSM debug rejects."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--debug-path-template",
        default="data/results/debug/{aoi}_{scenario}_all.gpkg",
        help="Debug GeoPackage path template with {aoi} and {scenario} placeholders.",
    )
    parser.add_argument("--split", choices=["all", "is", "oos"], default="all")
    parser.add_argument("--scenario", default="sam_ndsm_min15")
    parser.add_argument("--reference-variant", default="aggregated_min50")
    parser.add_argument("--debug-layer", default="polygons")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--reference-output-dir",
        type=Path,
        default=None,
        help="Directory for prepared reference variants. Defaults to output parent.",
    )
    return parser.parse_args(argv)


def _matrix_helpers() -> tuple[Callable[[Path], Any], Callable[..., Path]]:
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))

    from run_building_evaluation_matrix import (  # noqa: PLC0415
        load_matrix_config,
        prepare_reference_variant,
    )

    return load_matrix_config, prepare_reference_variant


def _selected_reference_variant(config: Any, name: str) -> Any:
    for variant in config.reference_variants:
        if variant.name == name:
            return variant

    raise SystemExit(f"Unknown reference variant: {name}")


def _validate_scenario(config: Any, name: str) -> None:
    if not any(scenario.name == name for scenario in config.scenarios):
        raise SystemExit(f"Unknown scenario: {name}")


def _reason_counts(rejected) -> dict[str, int]:
    if "reject_reason" not in rejected.columns or len(rejected) == 0:
        return {}

    reasons = rejected["reject_reason"].dropna().astype(str).str.strip()
    reasons = reasons[reasons != ""]
    return {
        f"reject_reason_{reason}": int(count) for reason, count in reasons.value_counts().items()
    }


def _debug_path(template: str, *, aoi: str, scenario: str) -> Path:
    return Path(template.format(aoi=aoi, scenario=scenario))


def main(argv: list[str] | None = None) -> int:
    """Run the reject-impact analysis for configured AOIs."""
    args = parse_args(argv)
    load_matrix_config, prepare_reference_variant = _matrix_helpers()
    config = load_matrix_config(args.config)
    _validate_scenario(config, args.scenario)

    variant = _selected_reference_variant(config, args.reference_variant)
    reference_output_dir = args.reference_output_dir or args.output.parent / "prepared_references"

    rows = []
    for aoi in config.aois:
        if args.split != "all" and aoi.split != args.split:
            continue

        debug_path = _debug_path(
            args.debug_path_template,
            aoi=aoi.name,
            scenario=args.scenario,
        )
        if not debug_path.exists():
            rows.append(
                {
                    "status": "missing_debug_prediction",
                    "aoi": aoi.name,
                    "split": aoi.split,
                    "structure": aoi.structure,
                    "scenario": args.scenario,
                    "reference_variant": variant.name,
                    "debug_path": str(debug_path),
                }
            )
            continue

        reference_path = prepare_reference_variant(
            aoi,
            variant,
            reference_output_dir,
            force=False,
        )
        predictions = read_vector(debug_path, layer=args.debug_layer)
        references = read_vector(reference_path, layer="building_footprints")
        _kept, rejected = classify_rejects(predictions)

        summary = summarize_reject_impact(predictions, references=references)
        rows.append(
            {
                "status": "ok",
                "aoi": aoi.name,
                "split": aoi.split,
                "structure": aoi.structure,
                "scenario": args.scenario,
                "reference_variant": variant.name,
                "debug_path": str(debug_path),
                "reference_path": str(reference_path),
                **reject_impact_to_dict(summary),
                **_reason_counts(rejected),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)

    print(f"output={args.output}")
    print(f"row_count={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
