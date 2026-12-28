import pytest

from geosam.geo.crs import (
    transform_bbox_utm_to_wgs84,
    transform_bbox_wgs84_to_utm,
    transformer_4326_to_25832,
    transformer_25832_to_4326,
)


def test_transformer_4326_to_25832_uses_xy_axis_order():
    transformer = transformer_4326_to_25832()

    x, y = transformer.transform(11.55, 48.13)

    assert 680_000 < x < 700_000
    assert 5_320_000 < y < 5_350_000


def test_transformer_roundtrip_preserves_point_coordinates():
    forward = transformer_4326_to_25832()
    backward = transformer_25832_to_4326()

    lon, lat = 11.55, 48.13
    x, y = forward.transform(lon, lat)
    lon_roundtrip, lat_roundtrip = backward.transform(x, y)

    assert lon_roundtrip == pytest.approx(lon, abs=1e-6)
    assert lat_roundtrip == pytest.approx(lat, abs=1e-6)


def test_transform_bbox_roundtrip_preserves_wgs84_bounds():
    original = (11.55, 48.13, 11.56, 48.14)

    utm = transform_bbox_wgs84_to_utm(*original)
    roundtrip = transform_bbox_utm_to_wgs84(*utm)

    assert roundtrip[0] == pytest.approx(original[0], abs=1e-3)
    assert roundtrip[1] == pytest.approx(original[1], abs=1e-3)
    assert roundtrip[2] == pytest.approx(original[2], abs=1e-3)
    assert roundtrip[3] == pytest.approx(original[3], abs=1e-3)
