import pytest

from geosam.geo.grid import is_aligned_to_grid, pixel_count, snap_ceil, snap_floor


def test_snap_floor_uses_dop20_grid_origin():
    assert snap_floor(691000.15, origin=0.1, step=0.2) == pytest.approx(691000.1)


def test_snap_ceil_uses_dop20_grid_origin():
    assert snap_ceil(691000.15, origin=0.1, step=0.2) == pytest.approx(691000.3)


def test_snap_preserves_already_aligned_value():
    assert snap_floor(691000.1, origin=0.1, step=0.2) == pytest.approx(691000.1)
    assert snap_ceil(691000.1, origin=0.1, step=0.2) == pytest.approx(691000.1)


def test_pixel_count_uses_rounded_grid_distance():
    assert pixel_count(0.1, 204.9, step=0.2) == 1024


def test_is_aligned_to_grid_accepts_dop20_grid_value():
    assert is_aligned_to_grid(691000.1, origin=0.1, step=0.2) is True


def test_is_aligned_to_grid_rejects_integer_meter_value_for_dop20_grid():
    assert is_aligned_to_grid(691000.0, origin=0.1, step=0.2) is False


def test_snap_rejects_non_positive_step():
    with pytest.raises(ValueError):
        snap_floor(1.0, origin=0.1, step=0.0)
