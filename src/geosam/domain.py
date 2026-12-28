from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class TilePreset(StrEnum):
    """Predefined tile overlap for DOP20 inference."""

    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


class JobStatus(StrEnum):
    """Lifecycle states of a pipeline job."""

    PENDING = "PENDING"
    DOWNLOADING = "DOWNLOADING"
    INFERRING = "INFERRING"
    READY_FOR_REVIEW = "READY_FOR_REVIEW"
    EXPORTED = "EXPORTED"
    FAILED = "FAILED"


class BBox(BaseModel):
    """Axis-aligned bounding box.

    Parameters
    ----------
    minx : float
        Minimum x coordinate.
    miny : float
        Minimum y coordinate.
    maxx : float
        Maximum x coordinate.
    maxy : float
        Maximum y coordinate.
    """

    minx: float
    miny: float
    maxx: float
    maxy: float

    """mode="after": Enforces geometric logic AFTER primitve type coercion."""

    @model_validator(mode="after")
    def check_bound(self) -> "BBox":
        if self.minx >= self.maxx:
            raise ValueError("minx should be less than maxx")
        if self.miny >= self.maxy:
            raise ValueError("miny must be smaller than maxy")
        return self

    def as_tuple(self) -> tuple[float, float, float, float]:
        """Return bounds as ``(minx, miny, maxx, maxy)``."""
        return (self.minx, self.miny, self.maxx, self.maxy)


class ModalityFilter(BaseModel):
    """Optional post-segmentation thresholds for NDVI and nDSM filtering.

    The filter is applied after SAM inference. A mask is kept only if all
    active threshold bounds pass. NDVI requires the DOP20 red and NIR bands;
    nDSM requires height data derived from DOM and DGM rasters.

    Parameters
    ----------
    ndvi_min : float | None, optional
        Minimum allowed mean NDVI over a SAM mask.
    ndvi_max : float | None, optional
        Maximum allowed mean NDVI over a SAM mask.
    ndsm_min : float | None, optional
        Minimum allowed mean normalized DSM height in metres.
    ndsm_max : float | None, optional
        Maximum allowed mean normalized DSM height in metres.
    """

    ndvi_min: float | None = Field(default=None, ge=-1.0, le=1.0)
    ndvi_max: float | None = Field(default=None, ge=-1.0, le=1.0)
    ndsm_min: float | None = None
    ndsm_max: float | None = None

    @model_validator(mode="after")
    def check_ranges(self) -> "ModalityFilter":
        if self.ndvi_min is not None and self.ndvi_max is not None:
            if self.ndvi_min > self.ndvi_max:
                raise ValueError("ndvi_min should be less than or equal to ndvi_max")
        if self.ndsm_min is not None and self.ndsm_max is not None:
            if self.ndsm_min > self.ndsm_max:
                raise ValueError("ndsm_min should be less than or equal to ndsm_max")
        return self

    def is_active(self) -> bool:
        """Return whether at least one threshold is configured."""
        return any(
            value is not None
            for value in (self.ndvi_min, self.ndvi_max, self.ndsm_min, self.ndsm_max)
        )

    def needs_nir(self) -> bool:
        """Return whether NDVI filtering requires reading the NIR band."""
        return self.ndvi_min is not None or self.ndvi_max is not None

    def needs_ndsm(self) -> bool:
        """Return whether nDSM filtering requires elevation data."""
        return self.ndsm_min is not None or self.ndsm_max is not None
