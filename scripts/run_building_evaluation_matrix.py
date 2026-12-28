from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from geosam.evaluation.buildings import (
    area_metrics_to_dict,
    build_component_diagnostic_layers,
    build_diagnostic_layers,
    clean_polygon_geodataframe,
    component_metrics_to_dict,
    coverage_metrics_to_dict,
    evaluate_area_metrics,
    evaluate_component_matches,
    evaluate_coverage_metrics,
    evaluate_object_matches,
    filter_kept_predictions,
    metrics_to_dict,
    read_vector,
)
from geosam.evaluation.references import ReferencePreparationConfig, prepare_building_references


@dataclass(frozen=True)
class ReferenceVariant:
    """Reference preparation variant for one evaluation run."""

    name: str
    dissolve_touching: bool
    gap_tolerance_m: float
    min_area_m2: float


@dataclass(frozen=True)
class AoiConfig:
    """AOI definition used by the evaluation matrix."""

    name: str
    split: str
    structure: str
    description: str
    bbox: tuple[float, float, float, float]
    reference_raw: Path
    reference_layer: str | None


@dataclass(frozen=True)
class ScenarioConfig:
    """Prediction scenario evaluated against all configured references."""

    name: str
    prediction_path: Path | None
    prediction_path_template: str | None
    prediction_layer: str | None


@dataclass(frozen=True)
class MatrixConfig:
    """Complete building evaluation matrix."""

    iou_thresholds: tuple[float, ...]
    reference_variants: tuple[ReferenceVariant, ...]
    aois: tuple[AoiConfig, ...]
    scenarios: tuple[ScenarioConfig, ...]
    component_iou_threshold: float


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run a reproducible building-footprint evaluation matrix."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--output-dir",
        default=Path("data/results/evaluation/matrix"),
        type=Path,
    )
    parser.add_argument(
        "--force-references",
        action="store_true",
        help="Recreate prepared reference layers even if they already exist.",
    )
    return parser.parse_args()


def load_matrix_config(path: Path) -> MatrixConfig:
    """Load and validate an evaluation matrix JSON file."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))

    variants = tuple(
        ReferenceVariant(
            name=item["name"],
            dissolve_touching=bool(item["dissolve_touching"]),
            gap_tolerance_m=float(item["gap_tolerance_m"]),
            min_area_m2=float(item["min_area_m2"]),
        )
        for item in data["reference_variants"]
    )

    aois = tuple(
        AoiConfig(
            name=item["name"],
            split=item["split"],
            structure=item.get("structure", ""),
            description=item.get("description", ""),
            bbox=tuple(float(value) for value in item["bbox"]),
            reference_raw=Path(item["reference_raw"]),
            reference_layer=item.get("reference_layer"),
        )
        for item in data["aois"]
    )

    scenarios = tuple(
        ScenarioConfig(
            name=item["name"],
            prediction_path=Path(item["prediction_path"]) if "prediction_path" in item else None,
            prediction_path_template=item.get("prediction_path_template"),
            prediction_layer=item.get("prediction_layer"),
        )
        for item in data["scenarios"]
    )

    return MatrixConfig(
        iou_thresholds=tuple(float(value) for value in data["iou_thresholds"]),
        reference_variants=variants,
        aois=aois,
        scenarios=scenarios,
        component_iou_threshold=float(data.get("component_iou_threshold", 0.3)),
    )


def _read_reference(path: Path, layer: str | None, bbox: tuple[float, float, float, float]):
    if layer is None:
        return gpd.read_file(path, bbox=bbox)
    return gpd.read_file(path, layer=layer, bbox=bbox)


def _prediction_path(scenario: ScenarioConfig, aoi: AoiConfig) -> Path:
    if scenario.prediction_path is not None:
        return scenario.prediction_path

    if scenario.prediction_path_template is not None:
        return Path(scenario.prediction_path_template.format(aoi=aoi.name))

    raise ValueError("Scenario must define prediction_path or prediction_path_template")


def prepare_reference_variant(
    aoi: AoiConfig,
    variant: ReferenceVariant,
    output_dir: Path,
    *,
    force: bool,
) -> Path:
    """Prepare one reference variant and return its GeoPackage path."""
    out_path = output_dir / aoi.name / "references" / f"{variant.name}.gpkg"
    if out_path.exists() and not force:
        return out_path

    raw = _read_reference(aoi.reference_raw, aoi.reference_layer, aoi.bbox)
    minx, miny, maxx, maxy = aoi.bbox

    prepared = prepare_building_references(
        raw,
        minx=minx,
        miny=miny,
        maxx=maxx,
        maxy=maxy,
        config=ReferencePreparationConfig(
            dissolve_touching=variant.dissolve_touching,
            gap_tolerance_m=variant.gap_tolerance_m,
            min_area_m2=variant.min_area_m2,
        ),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_file(out_path, driver="GPKG", layer="building_footprints")
    return out_path


def evaluate_one_run(
    *,
    aoi: AoiConfig,
    scenario: ScenarioConfig,
    variant: ReferenceVariant,
    reference_path: Path,
    iou_threshold: float,
    component_iou_threshold: float,
    output_dir: Path,
) -> dict[str, Any]:
    """Evaluate one AOI/scenario/reference/threshold combination."""
    run_dir = output_dir / aoi.name / scenario.name / variant.name / f"iou_{iou_threshold:g}"
    run_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = _prediction_path(scenario, aoi)

    if not prediction_path.exists():
        return {
            "status": "missing_prediction",
            "aoi": aoi.name,
            "split": aoi.split,
            "structure": aoi.structure,
            "scenario": scenario.name,
            "reference_variant": variant.name,
            "iou_threshold": iou_threshold,
            "prediction_path": str(prediction_path),
        }

    predictions = read_vector(prediction_path, layer=scenario.prediction_layer)
    references = read_vector(reference_path, layer="building_footprints")

    predictions = clean_polygon_geodataframe(filter_kept_predictions(predictions))
    references = clean_polygon_geodataframe(references)

    result = evaluate_object_matches(
        predictions,
        references,
        iou_threshold=iou_threshold,
    )
    area = evaluate_area_metrics(predictions, references)
    component_result = evaluate_component_matches(
        predictions,
        references,
        component_iou_threshold=component_iou_threshold,
    )
    coverage = evaluate_coverage_metrics(predictions, references)

    metrics = metrics_to_dict(result.metrics)
    area_metrics = area_metrics_to_dict(area)
    component_metrics = component_metrics_to_dict(component_result.metrics)
    coverage_metrics = coverage_metrics_to_dict(coverage)

    payload = {
        "aoi": aoi.name,
        "split": aoi.split,
        "structure": aoi.structure,
        "scenario": scenario.name,
        "reference_variant": variant.name,
        "reference_path": str(reference_path),
        "prediction_path": str(prediction_path),
        "metrics": metrics,
        "area_metrics": area_metrics,
        "component_metrics": component_metrics,
        "coverage_metrics": coverage_metrics,
        "match_count": len(result.matches),
        "unmatched_prediction_count": len(result.unmatched_prediction_indices),
        "unmatched_reference_count": len(result.unmatched_reference_indices),
        "duplicate_prediction_count": len(result.duplicate_prediction_indices),
        "component_count": len(component_result.components),
    }

    (run_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    pd.DataFrame(
        [
            {
                "prediction_index": match.prediction_index,
                "reference_index": match.reference_index,
                "iou": match.iou,
            }
            for match in result.matches
        ]
    ).to_csv(run_dir / "matches.csv", index=False)

    diagnostic_layers = build_diagnostic_layers(predictions, references, result)
    diagnostic_layers.update(
        build_component_diagnostic_layers(predictions, references, component_result)
    )
    for layer_name, layer in diagnostic_layers.items():
        layer.to_file(run_dir / "diagnostics.gpkg", driver="GPKG", layer=layer_name)

    return {
        "status": "ok",
        "aoi": aoi.name,
        "split": aoi.split,
        "structure": aoi.structure,
        "scenario": scenario.name,
        "reference_variant": variant.name,
        "iou_threshold": iou_threshold,
        **{f"strict_{key}": value for key, value in metrics.items()},
        **{f"area_{key}": value for key, value in area_metrics.items()},
        **{f"component_{key}": value for key, value in component_metrics.items()},
        **coverage_metrics,
        "match_count": len(result.matches),
        "unmatched_prediction_count": len(result.unmatched_prediction_indices),
        "unmatched_reference_count": len(result.unmatched_reference_indices),
        "duplicate_prediction_count": len(result.duplicate_prediction_indices),
        "component_count": len(component_result.components),
    }


def main() -> int:
    """Run the complete configured evaluation matrix."""
    args = parse_args()
    config = load_matrix_config(args.config)

    rows: list[dict[str, Any]] = []

    for aoi in config.aois:
        for variant in config.reference_variants:
            reference_path = prepare_reference_variant(
                aoi,
                variant,
                args.output_dir,
                force=args.force_references,
            )

            for scenario in config.scenarios:
                for threshold in config.iou_thresholds:
                    rows.append(
                        evaluate_one_run(
                            aoi=aoi,
                            scenario=scenario,
                            variant=variant,
                            reference_path=reference_path,
                            iou_threshold=threshold,
                            component_iou_threshold=config.component_iou_threshold,
                            output_dir=args.output_dir,
                        )
                    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)

    print(f"summary={summary_path}")
    print(f"run_count={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
