from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from geosam.evaluation.buildings import (
    apply_reference_query,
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


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for building-footprint evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate predicted building polygons against official footprint references."
    )

    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-matches", type=Path, default=None)

    parser.add_argument("--prediction-layer", default=None)
    parser.add_argument("--reference-layer", default=None)
    parser.add_argument("--reference-query", default=None)
    parser.add_argument("--iou-threshold", type=float, default=0.3)
    parser.add_argument("--component-iou-threshold", type=float, default=0.3)
    parser.add_argument("--output-diagnostics", type=Path, default=None)

    return parser.parse_args()


def main() -> int:
    """Run building-footprint evaluation from CLI arguments."""
    args = parse_args()

    predictions = read_vector(args.predictions, layer=args.prediction_layer)
    references = read_vector(args.references, layer=args.reference_layer)

    predictions = filter_kept_predictions(predictions)
    references = apply_reference_query(references, args.reference_query)

    predictions = clean_polygon_geodataframe(predictions)
    references = clean_polygon_geodataframe(references)

    result = evaluate_object_matches(
        predictions,
        references,
        iou_threshold=args.iou_threshold,
    )

    area_metrics = evaluate_area_metrics(predictions, references)
    component_result = evaluate_component_matches(
        predictions,
        references,
        component_iou_threshold=args.component_iou_threshold,
    )
    coverage_metrics = evaluate_coverage_metrics(predictions, references)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(
            {
                "metrics": metrics_to_dict(result.metrics),
                "area_metrics": area_metrics_to_dict(area_metrics),
                "component_metrics": component_metrics_to_dict(component_result.metrics),
                "coverage_metrics": coverage_metrics_to_dict(coverage_metrics),
                "match_count": len(result.matches),
                "unmatched_prediction_count": len(result.unmatched_prediction_indices),
                "unmatched_reference_count": len(result.unmatched_reference_indices),
                "duplicate_prediction_count": len(result.duplicate_prediction_indices),
                "component_count": len(component_result.components),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if args.output_matches is not None:
        args.output_matches.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {
                "prediction_index": match.prediction_index,
                "reference_index": match.reference_index,
                "iou": match.iou,
            }
            for match in result.matches
        ]
        pd.DataFrame(rows).to_csv(args.output_matches, index=False)

    if args.output_diagnostics is not None:
        args.output_diagnostics.parent.mkdir(parents=True, exist_ok=True)
        layers = build_diagnostic_layers(predictions, references, result)
        layers.update(build_component_diagnostic_layers(predictions, references, component_result))

        for layer_name, layer in layers.items():
            layer.to_file(
                args.output_diagnostics,
                driver="GPKG",
                layer=layer_name,
            )

    print(json.dumps(metrics_to_dict(result.metrics), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
