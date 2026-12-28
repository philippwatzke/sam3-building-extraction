from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import pandas as pd

from geosam.evaluation.buildings import filter_kept_predictions

VALIDITY_LABELS = ("valid_building", "secondary_building", "non_building", "uncertain")
SUBTYPE_LABELS = (
    "main_building",
    "garage_or_shed",
    "industrial_hall",
    "construction_site",
    "parking_or_sealed_surface",
    "sports_area",
    "segmentation_artifact",
    "unclear",
)


@dataclass(frozen=True)
class ManualSamplingConfig:
    """Configuration for deterministic manual-evaluation sampling.

    Parameters
    ----------
    sample_per_group : int
        Maximum number of polygons sampled per AOI/scenario group.
    score_bin_count : int, default=3
        Number of rank-based score bins per AOI/scenario group.
    score_column : str, default="score"
        Column containing the SAM model or mask score.
    random_seed : int, default=42
        Seed used for deterministic sampling within each score bin.
    group_columns : tuple[str, ...], default=("aoi", "scenario")
        Columns defining independent sampling groups.
    """

    sample_per_group: int
    score_bin_count: int = 3
    score_column: str = "score"
    random_seed: int = 42
    group_columns: tuple[str, ...] = ("aoi", "scenario")


def prepare_manual_sampling_frame(
    predictions: gpd.GeoDataFrame,
    *,
    metadata: dict[str, Any],
    score_column: str = "score",
) -> gpd.GeoDataFrame:
    """Prepare prediction polygons for manual QGIS labeling.

    Parameters
    ----------
    predictions : geopandas.GeoDataFrame
        Prediction layer exported by the local pipeline.
    metadata : dict[str, Any]
        Static metadata added to every prediction row, for example AOI name,
        split, structure and scenario.
    score_column : str, default="score"
        Column containing the SAM model or mask score.

    Returns
    -------
    geopandas.GeoDataFrame
        Cleaned prediction polygons with metadata, area and empty manual label
        columns.

    Raises
    ------
    ValueError
        If the score column is missing.
    """
    if score_column not in predictions.columns:
        raise ValueError(f"Prediction layer must contain score column '{score_column}'")

    with_source = predictions.copy()
    with_source["source_index"] = predictions.index
    prepared = _clean_manual_sampling_geodataframe(filter_kept_predictions(with_source))

    for key, value in metadata.items():
        prepared[key] = value

    prepared["score"] = prepared[score_column].astype(float)
    prepared["area_m2"] = prepared.geometry.area.astype(float)
    prepared["manual_validity"] = ""
    prepared["manual_subtype"] = ""
    prepared["manual_notes"] = ""

    return prepared.reset_index(drop=True)


def deduplicate_manual_sampling_frame(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Merge identical manual-sampling geometries across scenarios.

    Parameters
    ----------
    frame : geopandas.GeoDataFrame
        Prepared manual sampling frame from one or more prediction scenarios.

    Returns
    -------
    geopandas.GeoDataFrame
        Feature-level frame with one row per AOI/geometry pair. Scenario and
        source-index membership are kept in ``scenarios_present`` and
        ``source_indices_present``.

    Notes
    -----
    ``sam_ndsm_min15`` is derived from SAM candidates. Polygons retained by the
    nDSM filter can therefore be exactly identical to ``sam_only`` polygons.
    Manual labeling should classify that geometry once, not once per scenario.
    """
    if frame.crs is None:
        raise ValueError("GeoDataFrame must have a CRS")

    required_columns = {"aoi", "scenario", "source_index"}
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns for manual deduplication: {missing}")

    working = frame.copy()
    working["_geometry_wkb"] = working.geometry.to_wkb()
    rows = []

    for (_aoi, _wkb), group in working.groupby(["aoi", "_geometry_wkb"], sort=True):
        row = group.iloc[0].copy()
        scenarios = sorted(str(value) for value in group["scenario"].dropna().unique())
        source_indices = sorted(
            {str(int(value)) for value in group["source_index"].dropna().astype(int)}
        )

        row["scenario"] = ";".join(scenarios)
        row["scenarios_present"] = ";".join(scenarios)
        row["source_indices_present"] = ";".join(source_indices)
        row["score"] = float(group["score"].max())
        row["area_m2"] = float(row.geometry.area)
        row["manual_validity"] = ""
        row["manual_subtype"] = ""
        row["manual_notes"] = ""
        rows.append(row.drop(labels=["_geometry_wkb"]))

    if not rows:
        return working.drop(columns=["_geometry_wkb"]).iloc[0:0].copy()

    return gpd.GeoDataFrame(rows, geometry="geometry", crs=frame.crs).reset_index(drop=True)


def _clean_manual_sampling_geodataframe(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Clean prediction geometries while preserving exported feature rows."""
    if gdf.crs is None:
        raise ValueError("GeoDataFrame must have a CRS")

    cleaned = gdf.copy()
    cleaned = cleaned[cleaned.geometry.notna()]
    cleaned = cleaned[~cleaned.geometry.is_empty]
    cleaned["geometry"] = cleaned.geometry.make_valid()
    cleaned = cleaned[cleaned.geometry.notna()]
    cleaned = cleaned[~cleaned.geometry.is_empty]

    polygon_mask = cleaned.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
    cleaned = cleaned[polygon_mask]

    return cleaned.reset_index(drop=True)


def _score_bin_names(count: int) -> tuple[str, ...]:
    if count == 3:
        return ("low", "medium", "high")

    return tuple(f"bin_{index + 1}" for index in range(count))


def _assign_score_bins(
    frame: gpd.GeoDataFrame,
    *,
    score_column: str,
    group_columns: tuple[str, ...],
    score_bin_count: int,
) -> gpd.GeoDataFrame:
    if score_bin_count <= 0:
        raise ValueError("score_bin_count must be positive")

    missing = [column for column in group_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing group columns: {missing}")

    result = frame.copy()
    result["score_bin"] = ""
    bin_names = _score_bin_names(score_bin_count)

    groupby_key = list(group_columns)
    for _group, group in result.groupby(groupby_key, sort=True, dropna=False):
        ordered = group.sort_values([score_column], kind="mergesort")
        n = len(ordered)
        for position, index in enumerate(ordered.index):
            bin_index = min(int(position * score_bin_count / n), score_bin_count - 1)
            result.loc[index, "score_bin"] = bin_names[bin_index]

    return result


def _sample_group(
    group: gpd.GeoDataFrame,
    *,
    sample_size: int,
    score_bin_count: int,
    random_seed: int,
) -> gpd.GeoDataFrame:
    bin_names = _score_bin_names(score_bin_count)
    base_quota = sample_size // score_bin_count
    remainder = sample_size % score_bin_count
    selected_indices: list[int] = []

    for bin_position, bin_name in enumerate(bin_names):
        bin_rows = group[group["score_bin"] == bin_name]
        quota = base_quota + (1 if bin_position < remainder else 0)
        if quota <= 0 or len(bin_rows) == 0:
            continue

        sampled = bin_rows.sample(
            n=min(quota, len(bin_rows)),
            random_state=random_seed + bin_position,
        )
        selected_indices.extend(int(index) for index in sampled.index)

    if len(selected_indices) < sample_size:
        remaining = group.drop(index=selected_indices, errors="ignore")
        missing = min(sample_size - len(selected_indices), len(remaining))
        if missing > 0:
            sampled = remaining.sample(n=missing, random_state=random_seed + 10_000)
            selected_indices.extend(int(index) for index in sampled.index)

    return group.loc[selected_indices]


def build_manual_sample(
    frame: gpd.GeoDataFrame,
    *,
    config: ManualSamplingConfig,
) -> gpd.GeoDataFrame:
    """Build a deterministic score-stratified manual evaluation sample.

    Parameters
    ----------
    frame : geopandas.GeoDataFrame
        Prepared prediction polygons from one or more AOI/scenario groups.
    config : ManualSamplingConfig
        Sampling configuration.

    Returns
    -------
    geopandas.GeoDataFrame
        Sampled polygons with stable ``sample_id`` values.
    """
    if config.sample_per_group <= 0:
        raise ValueError("sample_per_group must be positive")

    binned = _assign_score_bins(
        frame,
        score_column=config.score_column,
        group_columns=config.group_columns,
        score_bin_count=config.score_bin_count,
    )

    samples = []
    for group_number, (_group, group) in enumerate(
        binned.groupby(list(config.group_columns), sort=True, dropna=False)
    ):
        samples.append(
            _sample_group(
                group,
                sample_size=config.sample_per_group,
                score_bin_count=config.score_bin_count,
                random_seed=config.random_seed + group_number * 100,
            )
        )

    if samples:
        sample = pd.concat(samples)
        sample = gpd.GeoDataFrame(sample, geometry="geometry", crs=frame.crs)
    else:
        sample = binned.iloc[0:0].copy()

    sample = sample.sort_values([*config.group_columns, "score_bin", "source_index"]).reset_index(
        drop=True
    )
    sample["sample_id"] = [f"MAN{index + 1:06d}" for index in range(len(sample))]

    leading_columns = [
        "sample_id",
        "aoi",
        "split",
        "structure",
        "scenario",
        "scenarios_present",
        "source_index",
        "source_indices_present",
        "score",
        "score_bin",
        "area_m2",
        "manual_validity",
        "manual_subtype",
        "manual_notes",
    ]
    existing = [column for column in leading_columns if column in sample.columns]
    remaining = [
        column
        for column in sample.columns
        if column not in existing and column != sample.geometry.name
    ]
    return sample[[*existing, *remaining, sample.geometry.name]]


def _normalize_label_series(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.lower()


def _label_summary(labels: pd.Series) -> dict[str, int | float]:
    labeled = labels[labels != ""]
    counts = labeled.value_counts()
    labeled_count = int(len(labeled))
    valid_count = int(counts.get("valid_building", 0))
    secondary_count = int(counts.get("secondary_building", 0))
    non_building_count = int(counts.get("non_building", 0))
    uncertain_count = int(counts.get("uncertain", 0))

    return {
        "labeled_count": labeled_count,
        "valid_building_count": valid_count,
        "secondary_building_count": secondary_count,
        "non_building_count": non_building_count,
        "uncertain_count": uncertain_count,
        "plausible_including_secondary_rate": (
            (valid_count + secondary_count) / labeled_count if labeled_count > 0 else 0.0
        ),
        "strict_valid_building_rate": valid_count / labeled_count if labeled_count > 0 else 0.0,
        "non_building_rate": non_building_count / labeled_count if labeled_count > 0 else 0.0,
    }


def analyze_manual_labels(
    sample: gpd.GeoDataFrame,
    *,
    validity_column: str = "manual_validity",
    score_bin_column: str = "score_bin",
) -> tuple[dict[str, int | float], pd.DataFrame]:
    """Summarize manually labeled prediction polygons.

    Parameters
    ----------
    sample : geopandas.GeoDataFrame
        QGIS-labeled manual evaluation sample.
    validity_column : str, default="manual_validity"
        Column containing the manual validity labels.
    score_bin_column : str, default="score_bin"
        Column containing the score-bin names.

    Returns
    -------
    tuple[dict[str, int | float], pandas.DataFrame]
        Overall label summary and one row per score bin.
    """
    if validity_column not in sample.columns:
        raise ValueError(f"Sample must contain '{validity_column}'")
    if score_bin_column not in sample.columns:
        raise ValueError(f"Sample must contain '{score_bin_column}'")

    labels = _normalize_label_series(sample[validity_column])
    summary = {
        "total_features": int(len(sample)),
        **_label_summary(labels),
    }

    rows = []
    labeled_sample = sample.copy()
    labeled_sample["_normalized_validity"] = labels
    labeled_sample = labeled_sample[labeled_sample["_normalized_validity"] != ""]

    for score_bin, group in labeled_sample.groupby(score_bin_column, sort=True, dropna=False):
        group_summary = _label_summary(group["_normalized_validity"])
        rows.append(
            {
                "score_bin": score_bin,
                **group_summary,
            }
        )

    return summary, pd.DataFrame(rows)
