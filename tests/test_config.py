from pathlib import Path

from geosam.config import Settings


def test_settings_defaults():
    settings = Settings(_env_file=None)  # Don't load from .env for this test

    assert settings.dop_source == "wcs"
    assert settings.wcs_coverage_id == "OI.OrthoimageCoverage"
    assert settings.wcs_crs == "EPSG:25832"
    assert settings.wcs_grid_origin_x == 0.1
    assert settings.wcs_grid_origin_y == 0.1
    assert settings.wcs_max_pixels == 6000
    assert settings.sam3_variant == "sam3.1"
    assert settings.sam3_checkpoint is None
    assert settings.sam3_device == "cuda"
    assert settings.sam_image_preprocess == "none"
    assert settings.sam_clahe_clip_limit == 2.0
    assert settings.sam_clahe_tile_grid_size == 8
    assert settings.sam_clahe_blend == 0.65
    assert settings.sam_image_gamma == 1.0
    assert settings.sam_image_brightness == 1.0
    assert settings.dgm_metalink_url == (
        "https://geoservices.bayern.de/services/poly2metalink/metalink/dgm1"
    )
    assert settings.dgm_tile_cache_dir == Path("data/opendata/dgm1")
    assert settings.dom_metalink_url == (
        "https://geoservices.bayern.de/services/poly2metalink/metalink/dom20dom"
    )
    assert settings.dom_tile_cache_dir == Path("data/opendata/dom20")


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("WCS_MAX_PIXELS", "4096")

    settings = Settings(_env_file=None)

    assert settings.wcs_max_pixels == 4096


def test_settings_paths_are_path_objects():
    settings = Settings(_env_file=None)

    assert settings.data_dir == Path("data")
    assert settings.results_dir == Path("data/results")
    assert settings.db_path == Path("data/jobs.db")


def test_settings_accepts_sam31_runtime_overrides(monkeypatch):
    monkeypatch.setenv("SAM3_VARIANT", "sam3.1")
    monkeypatch.setenv("SAM3_CHECKPOINT", "models/sam3.1.pt")
    monkeypatch.setenv("SAM3_DEVICE", "cpu")
    monkeypatch.setenv("SAM_IMAGE_PREPROCESS", "clahe")

    settings = Settings(_env_file=None)

    assert settings.sam3_variant == "sam3.1"
    assert settings.sam3_checkpoint == Path("models/sam3.1.pt")
    assert settings.sam3_device == "cpu"
    assert settings.sam_image_preprocess == "clahe"


def test_settings_accepts_elevation_source_overrides(monkeypatch):
    monkeypatch.setenv("DOM_METALINK_URL", "http://example/dom")
    monkeypatch.setenv("DGM_METALINK_URL", "http://example/dgm")
    monkeypatch.setenv("DOM_TILE_CACHE_DIR", "cache/dom")
    monkeypatch.setenv("DGM_TILE_CACHE_DIR", "cache/dgm")

    settings = Settings(_env_file=None)

    assert settings.dom_metalink_url == "http://example/dom"
    assert settings.dgm_metalink_url == "http://example/dgm"
    assert settings.dom_tile_cache_dir == Path("cache/dom")
    assert settings.dgm_tile_cache_dir == Path("cache/dgm")
