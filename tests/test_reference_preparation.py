import geopandas as gpd
import pytest
from shapely.geometry import box

from geosam.evaluation.references import (
    ReferencePreparationConfig,
    aggregate_connected_footprints,
    aoi_frame,
    prepare_building_references,
)


def _gdf(geometries):
    return gpd.GeoDataFrame(geometry=geometries, crs="EPSG:25832")


def test_aoi_frame_rejects_invalid_bounds():
    with pytest.raises(ValueError, match="AOI bounds"):
        aoi_frame(10, 0, 0, 10, crs="EPSG:25832")


def test_prepare_building_references_clips_to_aoi():
    references = _gdf(
        [
            box(0, 0, 10, 10),
            box(100, 100, 110, 110),
        ]
    )

    prepared = prepare_building_references(
        references,
        minx=-1,
        miny=-1,
        maxx=20,
        maxy=20,
        config=ReferencePreparationConfig(),
    )

    assert len(prepared) == 1
    assert prepared.crs == "EPSG:25832"
    assert "reference_id" in prepared.columns


def test_aggregate_connected_footprints_merges_touching_polygons():
    references = _gdf(
        [
            box(0, 0, 10, 10),
            box(10, 0, 20, 10),
        ]
    )

    aggregated = aggregate_connected_footprints(references)

    assert len(aggregated) == 1
    assert aggregated.geometry.iloc[0].area == pytest.approx(200)


def test_aggregate_connected_footprints_keeps_separated_polygons_without_tolerance():
    references = _gdf(
        [
            box(0, 0, 10, 10),
            box(10.2, 0, 20.2, 10),
        ]
    )

    aggregated = aggregate_connected_footprints(references)

    assert len(aggregated) == 2


def test_aggregate_connected_footprints_closes_small_gaps_with_tolerance():
    references = _gdf(
        [
            box(0, 0, 10, 10),
            box(10.2, 0, 20.2, 10),
        ]
    )

    aggregated = aggregate_connected_footprints(references, gap_tolerance_m=0.2)

    assert len(aggregated) == 1


def test_aggregate_connected_footprints_filters_small_polygons():
    references = _gdf(
        [
            box(0, 0, 10, 10),
            box(20, 20, 21, 21),
        ]
    )

    aggregated = aggregate_connected_footprints(references, min_area_m2=4.0)

    assert len(aggregated) == 1
    assert aggregated.geometry.iloc[0].area == pytest.approx(100)


def test_prepare_building_references_can_aggregate_clipped_footprints():
    references = _gdf(
        [
            box(0, 0, 10, 10),
            box(10, 0, 20, 10),
            box(100, 100, 110, 110),
        ]
    )

    prepared = prepare_building_references(
        references,
        minx=-1,
        miny=-1,
        maxx=25,
        maxy=15,
        config=ReferencePreparationConfig(dissolve_touching=True),
    )

    assert len(prepared) == 1
    assert prepared.geometry.iloc[0].area == pytest.approx(200)
