from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

DOP20_PIXEL_SIZE = 0.2
DOP20_GRID_ORIGIN = 0.1


def _validate_step(step: float) -> None:
    if step <= 0:
        raise ValueError("Step must be positive")


def snap_floor(
    x: float, origin: float = DOP20_GRID_ORIGIN, step: float = DOP20_PIXEL_SIZE
) -> float:
    """Snap a coordinate down to a regular raster grid.

    Parameters
    ----------
    x : float
        Coordinate to snap.
    origin : float, default=0.1
        Grid origin offset in the same unit as `x`.
    step : float, default=0.2
        Grid spacing in metres.

    Returns
    -------
    float
        Largest grid-aligned coordinate less than or equal to `x`.

    Raises
    ------
    ValueError
        If `step` is not positive.
    """
    _validate_step(step)
    d_origin = Decimal(str(origin))
    d_step = Decimal(str(step))
    d_x = Decimal(str(x))
    units = ((d_x - d_origin) / d_step).to_integral_value(rounding=ROUND_FLOOR)
    return float(units * d_step + d_origin)


def snap_ceil(x: float, origin: float = DOP20_GRID_ORIGIN, step: float = DOP20_PIXEL_SIZE) -> float:
    """Snap a coordinate up to a regular raster grid.

    Parameters
    ----------
    x : float
        Coordinate to snap.
    origin : float, default=0.1
        Grid origin offset in the same unit as `x`.
    step : float, default=0.2
        Grid spacing in metres.

    Returns
    -------
    float
        Smallest grid-aligned coordinate greater than or equal to `x`.

    Raises
    ------
    ValueError
        If `step` is not positive.
    """
    _validate_step(step)
    d_origin = Decimal(str(origin))
    d_step = Decimal(str(step))
    d_x = Decimal(str(x))
    units = ((d_x - d_origin) / d_step).to_integral_value(rounding=ROUND_CEILING)
    return float(units * d_step + d_origin)


def pixel_count(minx: float, maxx: float, step: float = DOP20_PIXEL_SIZE) -> int:
    """Return the number of raster pixels between two aligned coordinates.

    Parameters
    ----------
    minx : float
        Lower coordinate bound.
    maxx : float
        Upper coordinate bound.
    step : float, default=0.2
        Pixel size in metres.

    Returns
    -------
    int
        Number of pixels between `minx` and `maxx`.

    Raises
    ------
    ValueError
        If `step` is not positive or if `maxx` is smaller than `minx`.
    """
    _validate_step(step)
    if maxx < minx:
        raise ValueError("maxx must be greater than or equal to minx")
    return round((maxx - minx) / step)


def is_aligned_to_grid(
    x: float,
    origin: float = DOP20_GRID_ORIGIN,
    step: float = DOP20_PIXEL_SIZE,
    tolerance: float = 1e-9,
) -> bool:
    """Return whether a coordinate lies on a regular raster grid.

    Parameters
    ----------
    x : float
        Coordinate to check.
    origin : float, default=0.1
        Grid origin offset in the same unit as `x`.
    step : float, default=0.2
        Grid spacing in metres.
    tolerance : float, default=1e-9
        Allowed floating-point deviation from an integer grid index.

    Returns
    -------
    bool
        True if `x` is aligned to the grid, otherwise False.
    """
    _validate_step(step)
    units = (x - origin) / step
    return abs(units - round(units)) <= tolerance
