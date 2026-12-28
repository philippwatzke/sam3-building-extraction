from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import pandas as pd

from geosam.evaluation.buildings import clean_polygon_geodataframe


@dataclass(frozen=True)
class RejectImpactSummary:
    """Area and overlap summary for rejected prediction polygons.

    Parameters
    ----------
    total_polygon_count : int
        Number of polygons in the debug prediction layer.
    kept_polygon_count : int
        Number of polygons retained by the post-filter.
    rejected_polygon_count : int
        Number of polygons rejected by the post-filter.
    total_polygon_area_m2 : float
        Sum of all debug polygon areas in square meters.
    kept_polygon_area_m2 : float
        Sum of retained polygon areas in square meters.
    rejected_polygon_area_m2 : float
        Sum of rejected polygon areas in square meters.
    rejected_polygon_area_share : float
        Share of rejected area relative to all debug polygon area.
    mean_rejected_polygon_area_m2 : float
        Mean area of rejected polygons in square meters.
    median_rejected_polygon_area_m2 : float
        Median area of rejected polygons in square meters.
    rejected_reference_overlap_area_m2 : float
        Rejected polygon area that overlaps the reference union.
    rejected_reference_overlap_share : float
        Share of rejected area that overlaps the reference union.
    """

    total_polygon_count: int
    kept_polygon_count: int
    rejected_polygon_count: int
    total_polygon_area_m2: float
    kept_polygon_area_m2: float
    rejected_polygon_area_m2: float
    rejected_polygon_area_share: float
    mean_rejected_polygon_area_m2: float
    median_rejected_polygon_area_m2: float
    rejected_reference_overlap_area_m2: float
    rejected_reference_overlap_share: float


def _clean_debug_geodataframe(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Clean debug polygons without splitting exported feature rows."""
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


def classify_rejects(predictions: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Split a debug prediction layer into kept and rejected polygons.

    Parameters
    ----------
    predictions : geopandas.GeoDataFrame
        Debug prediction layer exported by the AOI experiment runner.

    Returns
    -------
    tuple[geopandas.GeoDataFrame, geopandas.GeoDataFrame]
        ``(kept, rejected)`` prediction polygons.

    Notes
    -----
    The debug exports normally contain a boolean ``keep`` column. If that
    column is missing, non-empty ``reject_reason`` values are used as fallback.
    This keeps the analysis usable for older debug exports.
    """
    predictions = _clean_debug_geodataframe(predictions)

    if "keep" in predictions.columns:
        keep_mask = predictions["keep"].astype(bool)
    elif "reject_reason" in predictions.columns:
        reasons = predictions["reject_reason"]
        keep_mask = reasons.isna() | (reasons.astype(str).str.strip() == "")
    else:
        keep_mask = pd.Series(True, index=predictions.index)

    return predictions[keep_mask].copy(), predictions[~keep_mask].copy()


def summarize_reject_impact(
    predictions: gpd.GeoDataFrame,
    *,
    references: gpd.GeoDataFrame | None = None,
) -> RejectImpactSummary:
    """Summarize how strongly rejected polygons affect the prediction layer.

    Parameters
    ----------
    predictions : geopandas.GeoDataFrame
        Debug prediction layer containing kept and rejected polygons.
    references : geopandas.GeoDataFrame | None, optional
        Optional reference buildings in the same CRS. If provided, rejected
        polygon overlap with the reference union is reported.

    Returns
    -------
    RejectImpactSummary
        Polygon counts, rejected area statistics and optional reference overlap.

    Raises
    ------
    ValueError
        If prediction and reference CRS differ.

    Notes
    -----
    Areas are summed per debug polygon instead of unioned. This is deliberate:
    debug exports can contain pre-NMS polygons, and the goal is to quantify the
    filter's direct impact on exported candidate polygons.
    """
    predictions = _clean_debug_geodataframe(predictions)
    kept, rejected = classify_rejects(predictions)

    total_area = float(predictions.geometry.area.sum())
    kept_area = float(kept.geometry.area.sum())
    rejected_areas = rejected.geometry.area
    rejected_area = float(rejected_areas.sum())

    if len(rejected_areas) > 0:
        mean_rejected_area = float(rejected_areas.mean())
        median_rejected_area = float(rejected_areas.median())
    else:
        mean_rejected_area = 0.0
        median_rejected_area = 0.0

    reference_overlap_area = 0.0
    if references is not None and len(rejected) > 0:
        references = clean_polygon_geodataframe(references)
        if predictions.crs != references.crs:
            raise ValueError("predictions and references must use the same CRS")

        reference_union = references.geometry.union_all()
        reference_overlap_area = float(
            rejected.geometry.apply(
                lambda geometry: geometry.intersection(reference_union).area
            ).sum()
        )

    return RejectImpactSummary(
        total_polygon_count=len(predictions),
        kept_polygon_count=len(kept),
        rejected_polygon_count=len(rejected),
        total_polygon_area_m2=total_area,
        kept_polygon_area_m2=kept_area,
        rejected_polygon_area_m2=rejected_area,
        rejected_polygon_area_share=rejected_area / total_area if total_area > 0 else 0.0,
        mean_rejected_polygon_area_m2=mean_rejected_area,
        median_rejected_polygon_area_m2=median_rejected_area,
        rejected_reference_overlap_area_m2=reference_overlap_area,
        rejected_reference_overlap_share=(
            reference_overlap_area / rejected_area if rejected_area > 0 else 0.0
        ),
    )


def reject_impact_to_dict(summary: RejectImpactSummary) -> dict[str, float | int]:
    """Convert reject-impact metrics to a JSON/CSV-friendly dictionary."""
    return {
        "total_polygon_count": summary.total_polygon_count,
        "kept_polygon_count": summary.kept_polygon_count,
        "rejected_polygon_count": summary.rejected_polygon_count,
        "total_polygon_area_m2": summary.total_polygon_area_m2,
        "kept_polygon_area_m2": summary.kept_polygon_area_m2,
        "rejected_polygon_area_m2": summary.rejected_polygon_area_m2,
        "rejected_polygon_area_share": summary.rejected_polygon_area_share,
        "mean_rejected_polygon_area_m2": summary.mean_rejected_polygon_area_m2,
        "median_rejected_polygon_area_m2": summary.median_rejected_polygon_area_m2,
        "rejected_reference_overlap_area_m2": summary.rejected_reference_overlap_area_m2,
        "rejected_reference_overlap_share": summary.rejected_reference_overlap_share,
    }
