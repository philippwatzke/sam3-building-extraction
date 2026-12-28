import geopandas as gpd
import pytest
from shapely.geometry import box

from geosam.vector.attributes import AttributedPolygon
from geosam.vector.export import export_polygons, polygons_to_geodataframe


def _polygon(
    *,
    score=0.8,
    keep=True,
    reject_reason=None,
):
    geometry = box(0.0, 0.0, 2.0, 2.0)

    return AttributedPolygon(
        geometry=geometry,
        score=score,
        label="building",
        tile_row=1,
        tile_col=2,
        area_m2=float(geometry.area),
        ndvi_mean=0.2,
        ndvi_median=0.2,
        ndsm_mean=5.0,
        ndsm_median=5.0,
        keep=keep,
        reject_reason=reject_reason,
    )


def test_polygons_to_geodataframe_keeps_only_accepted_polygons_by_default():
    accepted = _polygon(score=0.9, keep=True)
    rejected = _polygon(score=0.7, keep=False, reject_reason="LOW_NDSM")

    gdf = polygons_to_geodataframe((accepted, rejected))

    assert len(gdf) == 1
    assert gdf.crs.to_epsg() == 25832
    assert gdf.iloc[0]["score"] == pytest.approx(0.9)
    assert gdf.iloc[0]["label"] == "building"
    assert gdf.iloc[0]["tile_row"] == 1
    assert gdf.iloc[0]["tile_col"] == 2
    assert gdf.iloc[0]["area_m2"] == pytest.approx(4.0)
    assert bool(gdf.iloc[0]["keep"]) is True


def test_polygons_to_geodataframe_can_include_rejected_polygons():
    accepted = _polygon(score=0.9, keep=True)
    rejected = _polygon(score=0.7, keep=False, reject_reason="LOW_NDSM")

    gdf = polygons_to_geodataframe(
        (accepted, rejected),
        include_rejected=True,
    )

    assert len(gdf) == 2
    assert set(gdf["reject_reason"].dropna()) == {"LOW_NDSM"}


def test_export_polygons_writes_geopackage(tmp_path):
    output_path = tmp_path / "predictions.gpkg"

    written_path = export_polygons((_polygon(),), output_path)

    assert written_path == output_path
    assert output_path.exists()

    read = gpd.read_file(output_path, layer="polygons")

    assert len(read) == 1
    assert read.crs.to_epsg() == 25832
    assert read.iloc[0]["label"] == "building"
    assert read.iloc[0]["area_m2"] == pytest.approx(4.0)
    assert read.geometry.iloc[0].area == pytest.approx(4.0)


def test_export_polygons_writes_geojson(tmp_path):
    output_path = tmp_path / "predictions.geojson"

    export_polygons((_polygon(),), output_path)

    read = gpd.read_file(output_path)

    assert len(read) == 1
    assert read.crs.to_epsg() == 25832
    assert read.iloc[0]["label"] == "building"


def test_export_polygons_rejects_unsupported_suffix(tmp_path):
    with pytest.raises(ValueError, match="output_path"):
        export_polygons((_polygon(),), tmp_path / "predictions.shp")


def test_export_polygons_rejects_empty_output(tmp_path):
    rejected = _polygon(keep=False, reject_reason="LOW_NDSM")

    with pytest.raises(ValueError, match="No polygons"):
        export_polygons((rejected,), tmp_path / "predictions.gpkg")
