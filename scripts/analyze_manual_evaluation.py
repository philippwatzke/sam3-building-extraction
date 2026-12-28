from __future__ import annotations

import argparse
import json
from pathlib import Path

from geosam.evaluation.buildings import read_vector
from geosam.evaluation.manual import analyze_manual_labels


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for manual-evaluation analysis."""
    parser = argparse.ArgumentParser(
        description="Analyze a manually labeled polygon sample from QGIS."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--layer", default="manual_sample")
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-by-score-bin", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Analyze manual labels and write JSON/CSV summaries."""
    args = parse_args(argv)
    sample = read_vector(args.input, layer=args.layer)
    summary, by_score_bin = analyze_manual_labels(sample)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_by_score_bin.parent.mkdir(parents=True, exist_ok=True)

    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    by_score_bin.to_csv(args.output_by_score_bin, index=False)

    print(f"summary={args.output_json}")
    print(f"by_score_bin={args.output_by_score_bin}")
    print(f"labeled_count={summary['labeled_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
