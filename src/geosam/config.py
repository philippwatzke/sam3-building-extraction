from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for local pipeline execution.

    Values are loaded from environment variables and optionally from a local
    `.env` file. The defaults describe the reproducible development setup, but
    credentials and machine-specific paths must be supplied outside version
    control.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    """DOP20 WCS input."""
    dop_source: str = "wcs"
    wcs_url: str = "https://geoservices.bayern.de/pro/wcs/dop/v1/wcs_inspire_dop20"
    wcs_version: str = "2.0.1"
    wcs_coverage_id: str = "OI.OrthoimageCoverage"
    wcs_format: str = "image/tiff"
    wcs_crs: str = "EPSG:25832"
    """DOP20 native grid - the LDBV uses 0.2m pixels with pixel corners offset
      by 0.1m from the integer metre grid."""
    wcs_grid_origin_x: float = 0.1
    wcs_grid_origin_y: float = 0.1
    wcs_max_pixels: int = 6000
    wcs_username: str = ""
    wcs_password: str = ""

    """SAM3/3.1 runtime configuration.

    The actual SAM runtime is optional and loaded only by the model adapter.
    `sam3_checkpoint` points to a local checkpoint file or remains empty when
    the official model builder should use its default resolution mechanism.
    """
    sam3_variant: str = "sam3.1"
    sam3_checkpoint: Path | None = None
    sam3_device: str = "cuda"

    """SAM RGB preprocessing before model inference.

    The neutral baseline uses `none`. Other modes are experimental and must be
    reported in evaluations.
    """
    sam_image_preprocess: str = "none"
    sam_clahe_clip_limit: float = 2.0
    sam_clahe_tile_grid_size: int = 8
    sam_clahe_blend: float = 0.65
    sam_image_gamma: float = 1.0
    sam_image_brightness: float = 1.0

    """Local runtime paths. Rasters, SQLite state and exports stay out of version control."""
    data_dir: Path = Path("data")
    results_dir: Path = Path("data/results")
    db_path: Path = Path("data/jobs.db")

    """Initial post-processing thresholds. These are defaults and can be overridden per job."""
    min_polygon_area_m2: float = 1.0
    local_mask_nms_iou: float = 0.6
    global_polygon_nms_iou: float = 0.5

    """Optional modality gates."""
    modality_use_ndvi: bool = True
    modality_use_ndsm: bool = True

    """nDSM sources derived locally from OpenData DOM and DGM Metalink tiles."""
    dgm_metalink_url: str = "https://geoservices.bayern.de/services/poly2metalink/metalink/dgm1"
    dgm_tile_cache_dir: Path = Path("data/opendata/dgm1")
    dom_metalink_url: str = "https://geoservices.bayern.de/services/poly2metalink/metalink/dom20dom"
    dom_tile_cache_dir: Path = Path("data/opendata/dom20")
