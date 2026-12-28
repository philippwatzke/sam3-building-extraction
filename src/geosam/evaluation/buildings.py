from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union


@dataclass(frozen=True)
class MatchRecord:
    """One accepted prediction-to-reference match.

    Parameters
    ----------
    prediction_index : int
        Index of the matched prediction geometry.
    reference_index : int
        Index of the matched reference building geometry.
    iou : float
        Intersection-over-Union of the matched pair.
    """

    prediction_index: int
    reference_index: int
    iou: float


@dataclass(frozen=True)
class EvaluationMetrics:
    """Object-level Precision/Recall/F1 metrics.

    Parameters
    ----------
    true_positives : int
        Number of matched prediction/reference pairs.
    false_positives : int
        Number of unmatched prediction polygons.
    false_negatives : int
        Number of unmatched reference buildings.
    precision : float
        ``TP / (TP + FP)``.
    recall : float
        ``TP / (TP + FN)``.
    f1 : float
        Harmonic mean of precision and recall.
    iou_threshold : float
        IoU threshold used for accepting matches.
    """

    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    iou_threshold: float


@dataclass(frozen=True)
class EvaluationResult:
    """Complete building-footprint evaluation result.

    Parameters
    ----------
    metrics : EvaluationMetrics
        Aggregated object-level metrics.
    matches : tuple[MatchRecord, ...]
        Accepted one-to-one matches.
    unmatched_prediction_indices : tuple[int, ...]
        Prediction indices counted as false positives.
    unmatched_reference_indices : tuple[int, ...]
        Reference indices counted as false negatives.
    duplicate_prediction_indices : tuple[int, ...]
        Unmatched predictions that overlap an already matched reference above
        the IoU threshold. These are false positives, but useful for
        fragmentation or duplicate-error analysis.
    """

    metrics: EvaluationMetrics
    matches: tuple[MatchRecord, ...]
    unmatched_prediction_indices: tuple[int, ...]
    unmatched_reference_indices: tuple[int, ...]
    duplicate_prediction_indices: tuple[int, ...]


@dataclass(frozen=True)
class CoverageMetrics:
    """Area-based reference coverage and prediction purity metrics.

    Parameters
    ----------
    reference_count : int
        Number of reference objects.
    prediction_count : int
        Number of prediction objects.
    reference_area : float
        Total union area of reference geometries.
    prediction_area : float
        Total union area of prediction geometries.
    intersection_area : float
        Area covered by both prediction and reference unions.
    reference_coverage_mean : float
        Mean per-reference coverage.
    reference_coverage_area_weighted : float
        Reference-area weighted coverage.
    prediction_purity_mean : float
        Mean per-prediction purity.
    prediction_purity_area_weighted : float
        Prediction-area weighted purity.
    uncovered_reference_area : float
        Reference area not covered by predictions.
    off_reference_prediction_area : float
        Prediction area outside reference buildings.
    """

    reference_count: int
    prediction_count: int
    reference_area: float
    prediction_area: float
    intersection_area: float
    reference_coverage_mean: float
    reference_coverage_area_weighted: float
    prediction_purity_mean: float
    prediction_purity_area_weighted: float
    uncovered_reference_area: float
    off_reference_prediction_area: float


def read_vector(path: Path | str, *, layer: str | None = None) -> gpd.GeoDataFrame:
    """Read a vector dataset.

    Parameters
    ----------
    path : Path | str
        Input vector path.
    layer : str | None, optional
        Optional layer name for multi-layer formats such as GeoPackage.

    Returns
    -------
    geopandas.GeoDataFrame
        Loaded vector data.
    """
    if layer is None:
        return gpd.read_file(path)
    return gpd.read_file(path, layer=layer)


def clean_polygon_geodataframe(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Return a copy with missing, empty and invalid geometries removed or repaired.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Input vector data.

    Returns
    -------
    geopandas.GeoDataFrame
        Cleaned GeoDataFrame with reset integer index.

    Raises
    ------
    ValueError
        If the GeoDataFrame has no CRS.
    """
    if gdf.crs is None:
        raise ValueError("GeoDataFrame must have a CRS")

    cleaned = gdf.copy()
    cleaned = cleaned[cleaned.geometry.notna()]
    cleaned = cleaned[~cleaned.geometry.is_empty]

    cleaned["geometry"] = cleaned.geometry.make_valid()
    cleaned = cleaned[cleaned.geometry.notna()]
    cleaned = cleaned[~cleaned.geometry.is_empty]
    cleaned = cleaned.explode(index_parts=False, ignore_index=True)

    polygon_mask = cleaned.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
    cleaned = cleaned[polygon_mask]

    return cleaned.reset_index(drop=True)


def filter_kept_predictions(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Keep accepted prediction polygons if a ``keep`` column exists.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Prediction polygons exported by the local pipeline.

    Returns
    -------
    geopandas.GeoDataFrame
        Prediction polygons with rejected rows removed when available.
    """
    if "keep" not in gdf.columns:
        return gdf

    return gdf[gdf["keep"].astype(bool)].copy()


def apply_reference_query(gdf: gpd.GeoDataFrame, query: str | None) -> gpd.GeoDataFrame:
    """Apply an optional pandas query to reference building objects.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Reference building geometries.
    query : str | None
        Optional pandas query expression.

    Returns
    -------
    geopandas.GeoDataFrame
        Filtered reference geometries.

    Notes
    -----
    The query is intentionally generic because HU-BY and LoD2-derived
    footprints can expose different attribute schemas.
    """
    if not query:
        return gdf

    return gdf.query(query).copy()


def intersection_over_union(a: BaseGeometry, b: BaseGeometry) -> float:
    """Compute polygon Intersection-over-Union.

    Parameters
    ----------
    a : shapely.geometry.base.BaseGeometry
        First geometry.
    b : shapely.geometry.base.BaseGeometry
        Second geometry.

    Returns
    -------
    float
        Intersection area divided by union area.
    """
    if a.is_empty or b.is_empty:
        return 0.0

    union_area = a.union(b).area
    if union_area <= 0:
        return 0.0

    return float(a.intersection(b).area / union_area)


def _candidate_pairs(
    predictions: gpd.GeoDataFrame,
    references: gpd.GeoDataFrame,
    *,
    iou_threshold: float,
) -> list[tuple[float, int, int]]:
    pairs: list[tuple[float, int, int]] = []
    spatial_index = references.sindex

    for pred_idx, prediction in predictions.geometry.items():
        candidate_positions = spatial_index.query(prediction, predicate="intersects")

        for ref_position in candidate_positions:
            reference = references.geometry.iloc[int(ref_position)]
            ref_idx = int(references.index[int(ref_position)])
            iou = intersection_over_union(prediction, reference)

            if iou >= iou_threshold:
                pairs.append((iou, int(pred_idx), ref_idx))

    pairs.sort(reverse=True, key=lambda item: item[0])
    return pairs


def evaluate_object_matches(
    predictions: gpd.GeoDataFrame,
    references: gpd.GeoDataFrame,
    *,
    iou_threshold: float = 0.3,
) -> EvaluationResult:
    """Evaluate predictions against reference buildings using one-to-one IoU matching.

    Parameters
    ----------
    predictions : geopandas.GeoDataFrame
        Predicted building polygons in the internal CRS.
    references : geopandas.GeoDataFrame
        Official reference building footprints in the same CRS.
    iou_threshold : float, default=0.3
        Minimum IoU required for a valid object match.

    Returns
    -------
    EvaluationResult
        Object-level matches and aggregate metrics.

    Raises
    ------
    ValueError
        If CRS are missing, CRS differ, or ``iou_threshold`` is outside ``(0, 1]``.

    Notes
    -----
    The primary metrics use one-to-one matching. If multiple prediction
    polygons overlap the same reference building above the IoU threshold, only
    the best pair counts as a true positive. The remaining predictions are
    counted as false positives and exposed as duplicate or fragmentation cases.
    """
    if not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be within (0, 1]")

    predictions = clean_polygon_geodataframe(predictions)
    references = clean_polygon_geodataframe(references)

    if predictions.crs != references.crs:
        raise ValueError("predictions and references must use the same CRS")

    pairs = _candidate_pairs(predictions, references, iou_threshold=iou_threshold)

    used_predictions: set[int] = set()
    used_references: set[int] = set()
    matches: list[MatchRecord] = []

    for iou, pred_idx, ref_idx in pairs:
        if pred_idx in used_predictions or ref_idx in used_references:
            continue

        used_predictions.add(pred_idx)
        used_references.add(ref_idx)
        matches.append(
            MatchRecord(
                prediction_index=pred_idx,
                reference_index=ref_idx,
                iou=iou,
            )
        )

    prediction_indices = set(int(idx) for idx in predictions.index)
    reference_indices = set(int(idx) for idx in references.index)

    unmatched_prediction_indices = tuple(sorted(prediction_indices - used_predictions))
    unmatched_reference_indices = tuple(sorted(reference_indices - used_references))

    duplicate_prediction_indices = tuple(
        sorted(
            {
                pred_idx
                for _iou, pred_idx, ref_idx in pairs
                if pred_idx not in used_predictions and ref_idx in used_references
            }
        )
    )

    tp = len(matches)
    fp = len(unmatched_prediction_indices)
    fn = len(unmatched_reference_indices)

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    return EvaluationResult(
        metrics=EvaluationMetrics(
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            precision=precision,
            recall=recall,
            f1=f1,
            iou_threshold=iou_threshold,
        ),
        matches=tuple(matches),
        unmatched_prediction_indices=unmatched_prediction_indices,
        unmatched_reference_indices=unmatched_reference_indices,
        duplicate_prediction_indices=duplicate_prediction_indices,
    )


def evaluate_coverage_metrics(
    predictions: gpd.GeoDataFrame,
    references: gpd.GeoDataFrame,
) -> CoverageMetrics:
    """Evaluate area coverage and prediction purity.

    Parameters
    ----------
    predictions : geopandas.GeoDataFrame
        Predicted building polygons.
    references : geopandas.GeoDataFrame
        Reference building footprints.

    Returns
    -------
    CoverageMetrics
        Area-based coverage and purity metrics.

    Raises
    ------
    ValueError
        If CRS are missing or differ.
    """
    predictions = clean_polygon_geodataframe(predictions)
    references = clean_polygon_geodataframe(references)

    if predictions.crs != references.crs:
        raise ValueError("predictions and references must use the same CRS")

    prediction_union = predictions.geometry.union_all()
    reference_union = references.geometry.union_all()

    reference_area = float(reference_union.area)
    prediction_area = float(prediction_union.area)
    intersection_area = float(reference_union.intersection(prediction_union).area)

    reference_coverages = [
        float(reference.intersection(prediction_union).area / reference.area)
        for reference in references.geometry
        if reference.area > 0
    ]
    prediction_purities = [
        float(prediction.intersection(reference_union).area / prediction.area)
        for prediction in predictions.geometry
        if prediction.area > 0
    ]

    reference_coverage_mean = (
        sum(reference_coverages) / len(reference_coverages) if reference_coverages else 0.0
    )
    prediction_purity_mean = (
        sum(prediction_purities) / len(prediction_purities) if prediction_purities else 0.0
    )

    reference_coverage_area_weighted = (
        intersection_area / reference_area if reference_area > 0 else 0.0
    )
    prediction_purity_area_weighted = (
        intersection_area / prediction_area if prediction_area > 0 else 0.0
    )

    return CoverageMetrics(
        reference_count=len(references),
        prediction_count=len(predictions),
        reference_area=reference_area,
        prediction_area=prediction_area,
        intersection_area=intersection_area,
        reference_coverage_mean=reference_coverage_mean,
        reference_coverage_area_weighted=reference_coverage_area_weighted,
        prediction_purity_mean=prediction_purity_mean,
        prediction_purity_area_weighted=prediction_purity_area_weighted,
        uncovered_reference_area=max(reference_area - intersection_area, 0.0),
        off_reference_prediction_area=max(prediction_area - intersection_area, 0.0),
    )


def coverage_metrics_to_dict(metrics: CoverageMetrics) -> dict[str, float | int]:
    """Convert coverage metrics to a JSON-friendly dictionary."""
    return {
        "reference_count": metrics.reference_count,
        "prediction_count": metrics.prediction_count,
        "reference_area": metrics.reference_area,
        "prediction_area": metrics.prediction_area,
        "intersection_area": metrics.intersection_area,
        "reference_coverage_mean": metrics.reference_coverage_mean,
        "reference_coverage_area_weighted": metrics.reference_coverage_area_weighted,
        "prediction_purity_mean": metrics.prediction_purity_mean,
        "prediction_purity_area_weighted": metrics.prediction_purity_area_weighted,
        "uncovered_reference_area": metrics.uncovered_reference_area,
        "off_reference_prediction_area": metrics.off_reference_prediction_area,
    }


def metrics_to_dict(metrics: EvaluationMetrics) -> dict[str, float | int]:
    """Convert metrics to a JSON/CSV friendly dictionary."""
    return {
        "true_positives": metrics.true_positives,
        "false_positives": metrics.false_positives,
        "false_negatives": metrics.false_negatives,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "iou_threshold": metrics.iou_threshold,
    }


def build_diagnostic_layers(
    predictions: gpd.GeoDataFrame,
    references: gpd.GeoDataFrame,
    result: EvaluationResult,
) -> dict[str, gpd.GeoDataFrame]:
    """Build QGIS-friendly diagnostic layers from an evaluation result.

    Parameters
    ----------
    predictions : geopandas.GeoDataFrame
        Cleaned prediction polygons used for evaluation.
    references : geopandas.GeoDataFrame
        Cleaned reference polygons used for evaluation.
    result : EvaluationResult
        Object-level evaluation result.

    Returns
    -------
    dict[str, geopandas.GeoDataFrame]
        Diagnostic layers keyed by layer name.
    """

    matches = gpd.GeoDataFrame(
        [
            {
                "prediction_index": match.prediction_index,
                "reference_index": match.reference_index,
                "iou": match.iou,
                "geometry": predictions.loc[match.prediction_index].geometry,
            }
            for match in result.matches
        ],
        geometry="geometry",
        crs=predictions.crs,
    )

    false_positives = predictions.loc[list(result.unmatched_prediction_indices)].copy()
    false_positives["prediction_index"] = false_positives.index

    false_negatives = references.loc[list(result.unmatched_reference_indices)].copy()
    false_negatives["reference_index"] = false_negatives.index

    duplicates = predictions.loc[list(result.duplicate_prediction_indices)].copy()
    duplicates["prediction_index"] = duplicates.index

    return {
        "matches": matches,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "duplicates": duplicates,
    }


@dataclass(frozen=True)
class AreaMetrics:
    """Area-based Precision/Recall/F1 over the union of prediction and reference geometries.

    Parameters
    ----------
    reference_area : float
        Total union area of reference geometries.
    prediction_area : float
        Total union area of prediction geometries.
    true_positive_area : float
        Area covered by both prediction and reference unions.
    false_positive_area : float
        Prediction area outside any reference building.
    false_negative_area : float
        Reference area not covered by predictions.
    precision : float
        ``true_positive_area / (true_positive_area + false_positive_area)``.
    recall : float
        ``true_positive_area / (true_positive_area + false_negative_area)``.
    f1 : float
        Harmonic mean of precision and recall.
    """

    reference_area: float
    prediction_area: float
    true_positive_area: float
    false_positive_area: float
    false_negative_area: float
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class MatchComponent:
    """One connected component of the bipartite prediction-reference overlap graph.

    Parameters
    ----------
    component_id : int
        Stable component identifier within the evaluation result.
    prediction_indices : tuple[int, ...]
        Prediction indices contained in the component.
    reference_indices : tuple[int, ...]
        Reference indices contained in the component.
    component_iou : float
        IoU between the union of prediction polygons and the union of reference
        polygons inside the component. Singleton components without an
        opposing-side member have ``component_iou`` of ``0.0``.
    is_matched : bool
        True if ``component_iou`` reaches the matching threshold.
    """

    component_id: int
    prediction_indices: tuple[int, ...]
    reference_indices: tuple[int, ...]
    component_iou: float
    is_matched: bool


@dataclass(frozen=True)
class ComponentEvaluationMetrics:
    """Many-to-many Precision/Recall/F1 derived from matched overlap components.

    Parameters
    ----------
    matched_prediction_count : int
        Number of prediction polygons inside matched components.
    matched_reference_count : int
        Number of reference polygons inside matched components.
    unmatched_prediction_count : int
        Number of prediction polygons outside matched components.
    unmatched_reference_count : int
        Number of reference polygons outside matched components.
    precision : float
        ``matched_prediction_count / total_predictions``.
    recall : float
        ``matched_reference_count / total_references``.
    f1 : float
        Harmonic mean of precision and recall.
    component_iou_threshold : float
        IoU threshold applied to component unions.
    matched_component_count : int
        Number of components that reach the matching threshold.
    unmatched_component_count : int
        Number of components below the matching threshold.
    """

    matched_prediction_count: int
    matched_reference_count: int
    unmatched_prediction_count: int
    unmatched_reference_count: int
    precision: float
    recall: float
    f1: float
    component_iou_threshold: float
    matched_component_count: int
    unmatched_component_count: int


@dataclass(frozen=True)
class ComponentEvaluationResult:
    """Complete component-based evaluation result.

    Parameters
    ----------
    metrics : ComponentEvaluationMetrics
        Aggregated many-to-many Precision/Recall/F1 metrics.
    components : tuple[MatchComponent, ...]
        All connected components of the overlap graph, ordered by component IoU
        descending.
    """

    metrics: ComponentEvaluationMetrics
    components: tuple[MatchComponent, ...]


def evaluate_area_metrics(
    predictions: gpd.GeoDataFrame,
    references: gpd.GeoDataFrame,
) -> AreaMetrics:
    """Evaluate area-based Precision/Recall/F1 over union geometries.

    Parameters
    ----------
    predictions : geopandas.GeoDataFrame
        Predicted building polygons in the internal CRS.
    references : geopandas.GeoDataFrame
        Reference building footprints in the same CRS.

    Returns
    -------
    AreaMetrics
        Area-based metrics that are invariant to object granularity.

    Raises
    ------
    ValueError
        If CRS are missing or differ.

    Notes
    -----
    Area-based metrics are computed on the unary union of all prediction and
    reference polygons. They do not depend on how predictions or references are
    split into individual objects, which makes them robust against the
    granularity mismatch between aggregated HU-BY footprints and SAM roof-level
    segmentations.
    """
    predictions = clean_polygon_geodataframe(predictions)
    references = clean_polygon_geodataframe(references)

    if predictions.crs != references.crs:
        raise ValueError("predictions and references must use the same CRS")

    prediction_union = predictions.geometry.union_all()
    reference_union = references.geometry.union_all()

    reference_area = float(reference_union.area)
    prediction_area = float(prediction_union.area)
    true_positive_area = float(reference_union.intersection(prediction_union).area)
    false_positive_area = max(prediction_area - true_positive_area, 0.0)
    false_negative_area = max(reference_area - true_positive_area, 0.0)

    precision_denominator = true_positive_area + false_positive_area
    recall_denominator = true_positive_area + false_negative_area

    precision = true_positive_area / precision_denominator if precision_denominator > 0 else 0.0
    recall = true_positive_area / recall_denominator if recall_denominator > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    return AreaMetrics(
        reference_area=reference_area,
        prediction_area=prediction_area,
        true_positive_area=true_positive_area,
        false_positive_area=false_positive_area,
        false_negative_area=false_negative_area,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def _overlapping_pairs(
    predictions: gpd.GeoDataFrame,
    references: gpd.GeoDataFrame,
) -> list[tuple[int, int]]:
    """Return all ``(prediction_index, reference_index)`` pairs with positive overlap."""
    pairs: list[tuple[int, int]] = []
    spatial_index = references.sindex

    for pred_idx, prediction in predictions.geometry.items():
        candidate_positions = spatial_index.query(prediction, predicate="intersects")

        for ref_position in candidate_positions:
            reference = references.geometry.iloc[int(ref_position)]
            ref_idx = int(references.index[int(ref_position)])

            if prediction.intersection(reference).area > 0:
                pairs.append((int(pred_idx), ref_idx))

    return pairs


def _connected_components_bipartite(
    prediction_indices: list[int],
    reference_indices: list[int],
    edges: list[tuple[int, int]],
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Compute connected components of a bipartite prediction-reference graph.

    Returns
    -------
    list[tuple[tuple[int, ...], tuple[int, ...]]]
        Each entry is ``(prediction_indices, reference_indices)`` for one
        connected component. Singleton predictions and references without any
        overlap form their own components.
    """
    pred_adjacency: dict[int, set[int]] = {idx: set() for idx in prediction_indices}
    ref_adjacency: dict[int, set[int]] = {idx: set() for idx in reference_indices}

    for pred_idx, ref_idx in edges:
        pred_adjacency.setdefault(pred_idx, set()).add(ref_idx)
        ref_adjacency.setdefault(ref_idx, set()).add(pred_idx)

    visited_predictions: set[int] = set()
    visited_references: set[int] = set()
    components: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    for seed in prediction_indices:
        if seed in visited_predictions:
            continue

        component_predictions: set[int] = set()
        component_references: set[int] = set()
        queue: deque[tuple[str, int]] = deque([("pred", seed)])

        while queue:
            kind, node = queue.popleft()
            if kind == "pred":
                if node in visited_predictions:
                    continue
                visited_predictions.add(node)
                component_predictions.add(node)
                for neighbor in pred_adjacency.get(node, ()):
                    if neighbor not in visited_references:
                        queue.append(("ref", neighbor))
            else:
                if node in visited_references:
                    continue
                visited_references.add(node)
                component_references.add(node)
                for neighbor in ref_adjacency.get(node, ()):
                    if neighbor not in visited_predictions:
                        queue.append(("pred", neighbor))

        components.append(
            (
                tuple(sorted(component_predictions)),
                tuple(sorted(component_references)),
            )
        )

    for ref_idx in reference_indices:
        if ref_idx in visited_references:
            continue
        visited_references.add(ref_idx)
        components.append(((), (ref_idx,)))

    return components


def _component_iou(
    predictions: gpd.GeoDataFrame,
    references: gpd.GeoDataFrame,
    prediction_indices: tuple[int, ...],
    reference_indices: tuple[int, ...],
) -> float:
    """Return the IoU of the unioned predictions vs. the unioned references."""
    if not prediction_indices or not reference_indices:
        return 0.0

    prediction_union = unary_union([predictions.geometry.loc[idx] for idx in prediction_indices])
    reference_union = unary_union([references.geometry.loc[idx] for idx in reference_indices])

    return intersection_over_union(prediction_union, reference_union)


def evaluate_component_matches(
    predictions: gpd.GeoDataFrame,
    references: gpd.GeoDataFrame,
    *,
    component_iou_threshold: float = 0.3,
) -> ComponentEvaluationResult:
    """Evaluate predictions and references via many-to-many component matching.

    Parameters
    ----------
    predictions : geopandas.GeoDataFrame
        Predicted building polygons in the internal CRS.
    references : geopandas.GeoDataFrame
        Reference building footprints in the same CRS.
    component_iou_threshold : float, default=0.3
        Minimum IoU between the prediction-union and reference-union of a
        component for the component to count as matched.

    Returns
    -------
    ComponentEvaluationResult
        Component-level matches and aggregate many-to-many metrics.

    Raises
    ------
    ValueError
        If CRS are missing, CRS differ, or ``component_iou_threshold`` is
        outside ``(0, 1]``.

    Notes
    -----
    The bipartite overlap graph connects every prediction polygon to every
    reference polygon it intersects. Connected components are evaluated
    collectively: a fragmentation case where one reference is covered by
    several prediction polygons stays a single component, and so does a fused
    reference covered by one larger prediction. A component is matched if the
    IoU between its prediction-union and reference-union reaches the
    ``component_iou_threshold``.

    Within a matched component every prediction counts as a true positive and
    every reference counts as a true positive. Precision and recall are derived
    on the prediction and reference side respectively, which keeps F1 well
    defined even when the matched prediction and reference counts differ.
    """
    if not 0 < component_iou_threshold <= 1:
        raise ValueError("component_iou_threshold must be within (0, 1]")

    predictions = clean_polygon_geodataframe(predictions)
    references = clean_polygon_geodataframe(references)

    if predictions.crs != references.crs:
        raise ValueError("predictions and references must use the same CRS")

    prediction_indices = [int(idx) for idx in predictions.index]
    reference_indices = [int(idx) for idx in references.index]
    edges = _overlapping_pairs(predictions, references)

    raw_components = _connected_components_bipartite(
        prediction_indices,
        reference_indices,
        edges,
    )

    annotated: list[MatchComponent] = []
    for component_id, (pred_tuple, ref_tuple) in enumerate(raw_components):
        component_iou = _component_iou(predictions, references, pred_tuple, ref_tuple)
        is_matched = component_iou >= component_iou_threshold
        annotated.append(
            MatchComponent(
                component_id=component_id,
                prediction_indices=pred_tuple,
                reference_indices=ref_tuple,
                component_iou=component_iou,
                is_matched=is_matched,
            )
        )

    annotated.sort(key=lambda component: component.component_iou, reverse=True)

    total_predictions = len(predictions)
    total_references = len(references)

    matched_predictions = sum(
        len(component.prediction_indices) for component in annotated if component.is_matched
    )
    matched_references = sum(
        len(component.reference_indices) for component in annotated if component.is_matched
    )
    matched_components = sum(1 for component in annotated if component.is_matched)

    precision = matched_predictions / total_predictions if total_predictions > 0 else 0.0
    recall = matched_references / total_references if total_references > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    metrics = ComponentEvaluationMetrics(
        matched_prediction_count=matched_predictions,
        matched_reference_count=matched_references,
        unmatched_prediction_count=total_predictions - matched_predictions,
        unmatched_reference_count=total_references - matched_references,
        precision=precision,
        recall=recall,
        f1=f1,
        component_iou_threshold=component_iou_threshold,
        matched_component_count=matched_components,
        unmatched_component_count=len(annotated) - matched_components,
    )

    return ComponentEvaluationResult(
        metrics=metrics,
        components=tuple(annotated),
    )


def area_metrics_to_dict(metrics: AreaMetrics) -> dict[str, float]:
    """Convert area metrics to a JSON/CSV friendly dictionary."""
    return {
        "reference_area": metrics.reference_area,
        "prediction_area": metrics.prediction_area,
        "true_positive_area": metrics.true_positive_area,
        "false_positive_area": metrics.false_positive_area,
        "false_negative_area": metrics.false_negative_area,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
    }


def component_metrics_to_dict(
    metrics: ComponentEvaluationMetrics,
) -> dict[str, float | int]:
    """Convert component metrics to a JSON/CSV friendly dictionary."""
    return {
        "matched_prediction_count": metrics.matched_prediction_count,
        "matched_reference_count": metrics.matched_reference_count,
        "unmatched_prediction_count": metrics.unmatched_prediction_count,
        "unmatched_reference_count": metrics.unmatched_reference_count,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "component_iou_threshold": metrics.component_iou_threshold,
        "matched_component_count": metrics.matched_component_count,
        "unmatched_component_count": metrics.unmatched_component_count,
    }


def build_component_diagnostic_layers(
    predictions: gpd.GeoDataFrame,
    references: gpd.GeoDataFrame,
    result: ComponentEvaluationResult,
) -> dict[str, gpd.GeoDataFrame]:
    """Build QGIS-friendly diagnostic layers from a component evaluation result.

    Parameters
    ----------
    predictions : geopandas.GeoDataFrame
        Cleaned prediction polygons used for evaluation.
    references : geopandas.GeoDataFrame
        Cleaned reference polygons used for evaluation.
    result : ComponentEvaluationResult
        Component-level evaluation result.

    Returns
    -------
    dict[str, geopandas.GeoDataFrame]
        Diagnostic layers keyed by layer name. ``component_predictions`` and
        ``component_references`` expose each input polygon annotated with its
        component identifier, match status and component IoU.
    """
    prediction_rows = []
    reference_rows = []

    for component in result.components:
        for prediction_index in component.prediction_indices:
            prediction_rows.append(
                {
                    "prediction_index": prediction_index,
                    "component_id": component.component_id,
                    "is_matched": component.is_matched,
                    "component_iou": component.component_iou,
                    "geometry": predictions.geometry.loc[prediction_index],
                }
            )
        for reference_index in component.reference_indices:
            reference_rows.append(
                {
                    "reference_index": reference_index,
                    "component_id": component.component_id,
                    "is_matched": component.is_matched,
                    "component_iou": component.component_iou,
                    "geometry": references.geometry.loc[reference_index],
                }
            )

    component_predictions = gpd.GeoDataFrame(
        prediction_rows,
        geometry="geometry",
        crs=predictions.crs,
    )
    component_references = gpd.GeoDataFrame(
        reference_rows,
        geometry="geometry",
        crs=references.crs,
    )

    return {
        "component_predictions": component_predictions,
        "component_references": component_references,
    }
