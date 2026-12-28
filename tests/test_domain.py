import pytest
from pydantic import ValidationError

from geosam.domain import BBox, ModalityFilter, TilePreset


def test_bbox_accepts_bounds():
    bbox = BBox(minx=1.0, miny=2.0, maxx=3.0, maxy=4.0)
    assert bbox.as_tuple() == (1.0, 2.0, 3.0, 4.0)


def test_bbox_rejects_inverted_x_bounds():
    with pytest.raises(ValidationError):
        BBox(minx=3.0, miny=2.0, maxx=1.0, maxy=4.0)


def test_tile_preset_defaults_are_stable():
    assert TilePreset.SMALL == "small"
    assert TilePreset.MEDIUM == "medium"
    assert TilePreset.LARGE == "large"


def test_modality_filter_is_inactive_by_default():
    filter_ = ModalityFilter()
    assert filter_.is_active() is False
    assert filter_.needs_nir() is False
    assert filter_.needs_ndsm() is False


def test_modality_filter_detects_required_modalities():
    filter_ = ModalityFilter(ndvi_min=0.3, ndsm_min=2.0)
    assert filter_.is_active() is True
    assert filter_.needs_nir() is True
    assert filter_.needs_ndsm() is True


def test_modality_filter_ndvi_only():
    with pytest.raises(ValidationError):
        ModalityFilter(ndvi_min=0.5, ndvi_max=0.2)
