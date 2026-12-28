import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import rasterio
import requests
from rasterio.crs import CRS
from requests.adapters import HTTPAdapter
from requests.auth import HTTPBasicAuth
from urllib3.util.retry import Retry

from geosam.domain import TilePreset
from geosam.geo.grid import DOP20_PIXEL_SIZE, pixel_count, snap_ceil, snap_floor

# A 1024 px DOP20 tile covers 204.8 m at 0.2 m resolution.
# This is the fixed inference tile size; presets only change overlap and safe-center ownership.
TILE_SIZE_PX = 1024
MIN_DOWNLOAD_SIZE_M = TILE_SIZE_PX * DOP20_PIXEL_SIZE

"""Center margins define the part of each tile that owns detections.
Larger margins increase context and reduce edge artifacts, but create more overlap."""
CENTER_MARGIN_PX: dict[TilePreset, int] = {
    TilePreset.SMALL: 160,
    TilePreset.MEDIUM: 320,
    TilePreset.LARGE: 480,
}


class DOPDDownloadError(Exception):
    """Transport, service, or raster-content error from the DOP-WCS client."""


@dataclass(frozen=True)
class PreparedBBox:
    """Snapped AOI bounds and expanded download bounds.

    Parameters
    ----------
    aoi_bbox : tuple[float, float, float, float]
        Requested AOI snapped outward to the DOP20 grid in EPSG:25832.
    download_bbox : tuple[float, float, float, float]
        Expanded WCS request bounds in EPSG:25832. The expansion includes
        the tile-center margin required by later overlap handling.
    """

    aoi_bbox: tuple[float, float, float, float]
    download_bbox: tuple[float, float, float, float]


# frozen=True prevents accidental mutation while chunk plans are shared with
# concurrent WCS download workers.
@dataclass(frozen=True)
class ChunkPlan:
    """Single WCS request window in EPSG:25832.

    Parameters
    ----------
    row : int
        Chunk row index in deterministic mosaic order.
    col : int
        Chunk column index in deterministic mosaic order.
    minx, miny, maxx, maxy : float
        Chunk bounds in EPSG:25832.
    """

    row: int
    col: int
    minx: float
    miny: float
    maxx: float
    maxy: float

    def width_px(self, step: float = DOP20_PIXEL_SIZE) -> int:
        """Return chunk width in pixels."""
        return pixel_count(self.minx, self.maxx, step=step)

    def height_px(self, step: float = DOP20_PIXEL_SIZE) -> int:
        """Return chunk height in pixels."""
        return pixel_count(self.miny, self.maxy, step=step)

    def bbox(self) -> tuple[float, float, float, float]:
        """Return chunk bounds as (minx, miny, maxx, maxy)."""
        return self.minx, self.miny, self.maxx, self.maxy


def _snap_bbox(
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    origin_x: float,
    origin_y: float,
    step: float,
) -> tuple[float, float, float, float]:
    return (
        snap_floor(minx, origin_x, step),
        snap_floor(miny, origin_y, step),
        snap_ceil(maxx, origin_x, step),
        snap_ceil(maxy, origin_y, step),
    )


def _expand_symmetric(
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    target_side: float,
    origin_x: float,
    origin_y: float,
    step: float,
) -> tuple[float, float, float, float]:
    width = maxx - minx
    height = maxy - miny

    if width < target_side:
        extra = (target_side - width) / 2
        minx = snap_floor(minx - extra, origin_x, step)
        maxx = snap_ceil(maxx + extra, origin_x, step)

    if height < target_side:
        extra = (target_side - height) / 2
        miny = snap_floor(miny - extra, origin_y, step)
        maxy = snap_ceil(maxy + extra, origin_y, step)

    return (minx, miny, maxx, maxy)


def prepare_download_bbox(
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    *,
    # The '*' enforces keyword-only arguments for safety, preventing float mix-ups.
    preset: TilePreset,
    origin_x: float = 0.1,
    origin_y: float = 0.1,
    step: float = 0.2,
) -> PreparedBBox:
    """Prepare snapped AOI bounds and expanded WCS download bounds.

    Parameters
    ----------
    minx : float
        Minimum AOI x coordinate in EPSG:25832.
    miny : float
        Minimum AOI y coordinate in EPSG:25832.
    maxx : float
        Maximum AOI x coordinate in EPSG:25832.
    maxy : float
        Maximum AOI y coordinate in EPSG:25832.
    preset : TilePreset
        Tile overlap preset used later during inference.
    origin_x : float
        DOP20 grid origin offset on the x axis.
    origin_y : float
        DOP20 grid origin offset on the y axis.
    step : float, default=0.2
        DOP20 pixel size in metres.

    Returns
    -------
    PreparedBBox
        AOI bounds snapped to the DOP20 grid and download bounds expanded by
        the preset-specific tile center margin.
    """

    aoi = _snap_bbox(minx, miny, maxx, maxy, origin_x, origin_y, step)
    margin_m = CENTER_MARGIN_PX[preset] * step

    download_minx = snap_floor(aoi[0] - margin_m, origin_x, step)
    download_miny = snap_floor(aoi[1] - margin_m, origin_y, step)
    download_maxx = snap_ceil(aoi[2] + margin_m, origin_x, step)
    download_maxy = snap_ceil(aoi[3] + margin_m, origin_y, step)

    download = _expand_symmetric(
        download_minx,
        download_miny,
        download_maxx,
        download_maxy,
        MIN_DOWNLOAD_SIZE_M,
        origin_x,
        origin_y,
        step,
    )

    return PreparedBBox(aoi_bbox=aoi, download_bbox=download)


def plan_chunk_grid(
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    *,
    max_pixels: int,
    step: float,
    origin_x: float,
    origin_y: float,
) -> list[ChunkPlan]:
    """Split WCS request bounds into deterministic grid-aligned chunks.

    Parameters
    ----------
    minx : float
        Minimum x coordinate of the full request bounds.
    miny : float
        Minimum y coordinate of the full request bounds.
    maxx : float
        Maximum x coordinate of the full request bounds.
    maxy : float
        Maximum y coordinate of the full request bounds.
    max_pixels : int
        Maximum number of pixels per WCS request axis.
    step : float
        Pixel size in metres.
    origin_x : float
        Grid origin offset on the x axis.
    origin_y : float
        Grid origin offset on the y axis.

    Returns
    -------
    list[ChunkPlan]
        Chunks ordered row-major by `(row, col)`.
    """
    if max_pixels <= 0:
        raise ValueError("max_pixels must be positive")

    chunk_side_m = max_pixels * step
    chunks: list[ChunkPlan] = []

    row = 0
    y0 = miny

    while y0 < maxy:
        y1 = min(snap_ceil(y0 + chunk_side_m, origin_y, step), maxy)

        col = 0
        x0 = minx

        while x0 < maxx:
            x1 = min(snap_ceil(x0 + chunk_side_m, origin_x, step), maxx)

            chunks.append(ChunkPlan(row=row, col=col, minx=x0, miny=y0, maxx=x1, maxy=y1))

            x0 = x1
            col += 1
        y0 = y1
        row += 1

    return chunks


def _epsg_code(crs: str) -> str:
    if ":" in crs:
        return crs.split(":", 1)[1]
    return crs


def wcs_get_coverage_params(
    chunk: ChunkPlan,
    *,
    coverage_id: str,
    wcs_version: str,
    fmt: str,
    crs: str,
) -> list[tuple[str, str]]:
    """Build ordered WCS 2.0.1 GetCoverage query parameters.

    Parameters
    ----------
    chunk : ChunkPlan
        WCS request window.
    coverage_id : str
        WCS coverage identifier.
    wcs_version : str
        WCS protocol version.
    fmt : str
        Requested response format.
    crs : str
        CRS identifier, for example ``"EPSG:25832"``.

    Returns
    -------
    list[tuple[str, str]]
        Ordered query parameters. `SUBSET` appears twice and therefore must
        remain a list of key-value tuples instead of a dictionary.
    """
    epsg = _epsg_code(crs)
    crs_uri = f"http://www.opengis.net/def/crs/EPSG/0/{epsg}"

    return [
        ("SERVICE", "WCS"),
        ("VERSION", wcs_version),
        ("REQUEST", "GetCoverage"),
        ("COVERAGEID", coverage_id),
        ("FORMAT", fmt),
        ("SUBSET", f"X({chunk.minx},{chunk.maxx})"),
        ("SUBSET", f"Y({chunk.miny},{chunk.maxy})"),
        ("SUBSETTINGCRS", crs_uri),
        ("OUTPUTCRS", crs_uri),
    ]


def _build_session(username: str = "", password: str = "") -> requests.Session:
    """Create an HTTP session for LDBV WCS requests.

    Parameters
    ----------
    username : str, default=""
        Optional HTTP Basic Auth username.
    password : str, default=""
        Optional HTTP Basic Auth password.

    Returns
    -------
    requests.Session
        Configured session with retries and disabled environment proxy lookup.
    """
    session = requests.Session()
    session.trust_env = False

    if username:
        session.auth = HTTPBasicAuth(username, password)

    retry = Retry(
        total=3,
        backoff_factor=2.0,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)

    return session


def _fetch_chunk(
    session: requests.Session,
    wcs_url: str,
    coverage_id: str,
    chunk: ChunkPlan,
    out_path: Path,
    *,
    wcs_version: str,
    fmt: str,
    crs: str,
) -> None:
    """Fetch one DOP20 WCS chunk and validate the returned GeoTIFF.

    Parameters
    ----------
    session : requests.Session
        Configured HTTP session.
    wcs_url : str
        WCS endpoint URL.
    coverage_id : str
        WCS coverage identifier.
    chunk : ChunkPlan
        Grid-aligned request window.
    out_path : Path
        Target GeoTIFF path.
    wcs_version : str
        WCS protocol version.
    fmt : str
        Requested WCS output format.
    crs : str
        Requested output CRS.

    Raises
    ------
    DopDownloadError
        If the request fails, the response is not a TIFF, or the GeoTIFF does
        not match the requested chunk geometry.
    """

    params = wcs_get_coverage_params(
        chunk,
        coverage_id=coverage_id,
        wcs_version=wcs_version,
        fmt=fmt,
        crs=crs,
    )

    try:
        response = session.get(wcs_url, params=params, timeout=(10, 60))
        response.raise_for_status()
    except requests.exceptions.Timeout as exc:
        raise DOPDDownloadError("DOP_HTTP_ERROR") from exc
    # Use 'from exc' to preserve the original stack trace for debugging.
    except requests.exceptions.RequestException as exc:
        raise DOPDDownloadError("DOP_TIMEOUT") from exc

    content_type = response.headers.get("Content-Type", "")
    # WCS servers often return HTTP 200 (OK) with an XML ServiceExceptionReport
    # instead of a proper HTTP error when requested bounds are invalid.
    if "image/tiff" not in content_type and "image/geotiff" not in content_type:
        raise DOPDDownloadError(
            f"DOP_HTTP_ERROR: non-tiff response"
            f"(Content-Type ={content_type!r}): {response.text[:200]}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(response.content)
    _verify_chunk(out_path, chunk)


def _verify_chunk(path: Path, chunk: ChunkPlan) -> None:
    """Validate raster geometry of a downloaded WCS chunk.

    Parameters
    ----------
    path : Path
        Downloaded GeoTIFF path.
    chunk : ChunkPlan
        Expected WCS request window.

    Raises
    ------
    DopDownloadError
        If the file is unreadable or does not match the expected chunk bounds.
    """
    try:
        src = rasterio.open(path)
    except rasterio.errors.RasterioIOError as exc:
        raise DOPDDownloadError(
            f"DOP_HTTP_ERROR: returned bytes are not a valid GeoTIFF: {exc}"
        ) from exc

    try:
        if src.count not in (3, 4):
            raise DOPDDownloadError(
                f"WCS chunk has unexpected band count = {src.count}; expected 3 or 4"
            )
        if src.width != chunk.width_px() or src.height != chunk.height_px():
            raise DOPDDownloadError(
                f"WCS chunk size mismatch: got {src.width}x{src.height}, "
                f"expected {chunk.width_px()}x{chunk.height_px()}"
            )
        expected_bounds = {
            "left": chunk.minx,
            "bottom": chunk.miny,
            "right": chunk.maxx,
            "top": chunk.maxy,
        }

        actual_bounds = {
            "left": float(src.bounds.left),
            "bottom": float(src.bounds.bottom),
            "right": float(src.bounds.right),
            "top": float(src.bounds.top),
        }

        for name, expected in expected_bounds.items():
            actual = actual_bounds[name]
            if abs(actual - expected) > 1e-3:
                raise DOPDDownloadError(
                    f"WCS chunk bounds.{name}={actual} mismatch expected {expected}"
                )
    finally:
        src.close()


def _chunk_footprint(path: Path) -> tuple[float, float, float, float, int, int, int]:
    """Read spatial metadata quickly without loading pixel data into RAM."""
    with rasterio.open(path) as src:
        if src.count not in (3, 4):
            raise DOPDDownloadError(f"Unexpected band count for VRT: {src.count}")
        return (
            float(src.bounds.left),
            float(src.bounds.bottom),
            float(src.bounds.right),
            float(src.bounds.top),
            int(src.width),
            int(src.height),
            int(src.count),
        )


def _relative_vrt_filename(vrt_path: Path, source_path: Path) -> str:
    """Ensure the VRT file remains portable across different machines/servers."""
    try:
        return source_path.resolve().relative_to(vrt_path.parent.resolve()).as_posix()
    except ValueError:
        return source_path.resolve().as_posix()


def _add_text(parent: ET.Element, tag: str, text: str, **attrs) -> ET.Element:
    """DRY helper for verbose XML element creation."""
    child = ET.SubElement(parent, tag, attrs)
    child.text = text
    return child


def _build_vrt(
    vrt_path: Path,
    chunk_files: list[Path],
    *,
    crs: str,
    step: float = DOP20_PIXEL_SIZE,
) -> None:
    """Build a VRT mosaic from downloaded DOP20 GeoTIFF chunks.

    Parameters
    ----------
    vrt_path : Path
        Target VRT path.
    chunk_files : list[Path]
        GeoTIFF chunk paths in deterministic row-major order.
    crs : str
        Canonical output CRS written into the VRT.
    step : float, default=0.2
        DOP20 pixel size in metres.

    Raises
    ------
    DopDownloadError
        If no chunks are provided, band counts differ, or the VRT is invalid.

    Notes
    -----
    Four-band DOP20 data is treated as RGB + NIR. The fourth band is written as
    ``Undefined`` in the VRT to avoid Rasterio interpreting it as alpha.
    """
    if not chunk_files:
        raise DOPDDownloadError("VRT_BUILD_FAILED: no chunks")

    footprints = [_chunk_footprint(path) for path in chunk_files]
    band_counts = {fp[6] for fp in footprints}
    if len(band_counts) != 1:
        raise DOPDDownloadError(
            f"VRT_BUILD_FAILED: heterogeneous band counts across chunks: {band_counts}"
        )
    # Extract the single value from the unordered set
    band_count = band_counts.pop()

    minx = min([fp[0] for fp in footprints])
    miny = min([fp[1] for fp in footprints])
    maxx = max([fp[2] for fp in footprints])
    maxy = max([fp[3] for fp in footprints])

    width = pixel_count(minx, maxx, step)
    height = pixel_count(miny, maxy, step)

    root = ET.Element("VRTDataset", rasterXSize=str(width), rasterYSize=str(height))
    _add_text(root, "SRS", CRS.from_string(crs).to_wkt())
    _add_text(root, "GeoTransform", f"{minx}, {step}, 0.0, {maxy}, 0.0, {-step}")

    color_names = (
        ("Red", "Green", "Blue") if band_count == 3 else ("Red", "Green", "Blue", "Undefined")
    )

    # VRT and GDAL specifications require band indices to start at 1, not 0.
    for band_idx, color_name in enumerate(color_names, start=1):
        band = ET.SubElement(
            root,
            "VRTRasterBand",
            dataType="Byte",
            band=str(band_idx),
        )
        _add_text(band, "ColorInterp", color_name)

        for path, footprint in zip(chunk_files, footprints, strict=True):
            chunk_minx, _chunk_miny, _chunk_maxx, chunk_maxy, chunk_w, chunk_h, _bands = footprint
            dst_x = pixel_count(minx, chunk_minx, step)
            # Geographic Y grows North (up), but image pixel rows grow South (down).
            # Therefore, we calculate the Y offset from the global maximum (top edge).
            dst_y = pixel_count(chunk_maxy, maxy, step)

            source = ET.SubElement(band, "SimpleSource")
            _add_text(
                source,
                "SourceFilename",
                _relative_vrt_filename(vrt_path, path),
                relativeToVRT="1",
            )
            _add_text(source, "SourceBand", str(band_idx))
            # Copy the full original chunk (SrcRect starting at 0,0)
            # and paste it to its calculated global position (DstRect).
            ET.SubElement(
                source,
                "SrcRect",
                xOff="0",
                yOff="0",
                xSize=str(chunk_w),
                ySize=str(chunk_h),
            )
            ET.SubElement(
                source,
                "DstRect",
                xOff=str(dst_x),
                yOff=str(dst_y),
                xSize=str(chunk_w),
                ySize=str(chunk_h),
            )
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(vrt_path, encoding="UTF-8", xml_declaration=True)

    try:
        with rasterio.open(vrt_path):
            pass
    except Exception as exc:
        raise DOPDDownloadError("VRT_BUILD_FAILED") from exc


def download_dop20(
    bbox_utm: tuple[float, float, float, float],
    out_dir: Path,
    *,
    wcs_url: str,
    coverage_id: str,
    wcs_version: str,
    fmt: str,
    crs: str,
    max_pixels: int,
    origin_x: float,
    origin_y: float,
    username: str = "",
    password: str = "",
    download_workers: int = 4,
) -> Path:
    """Download DOP20 WCS chunks and build a VRT mosaic.

    Parameters
    ----------
    bbox_utm : tuple[float, float, float, float]
        Grid-aligned request bounds in EPSG:25832.
    out_dir : Path
        Output directory for chunk GeoTIFFs and the VRT.
    wcs_url : str
        WCS endpoint URL.
    coverage_id : str
        WCS coverage identifier.
    wcs_version : str
        WCS protocol version.
    fmt : str
        Requested WCS output format.
    crs : str
        Requested output CRS.
    max_pixels : int
        Maximum chunk size per axis in pixels.
    origin_x : float
        DOP20 grid origin on the x axis.
    origin_y : float
        DOP20 grid origin on the y axis.
    username : str, default=""
        Optional WCS Basic Auth username.
    password : str, default=""
        Optional WCS Basic Auth password.
    download_workers : int, default=4
        Maximum number of parallel chunk downloads.

    Returns
    -------
    Path
        Path to the generated VRT mosaic.

    Raises
    ------
    DopDownloadError
        If download, validation, or VRT construction fails.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks = plan_chunk_grid(
        *bbox_utm,
        max_pixels=max_pixels,
        step=DOP20_PIXEL_SIZE,
        origin_x=origin_x,
        origin_y=origin_y,
    )

    def fetch_one(index: int, chunk: ChunkPlan) -> tuple[int, Path]:
        path = out_dir / f"chunk_{chunk.row}_{chunk.col}.tif"

        # Instantiate a new Session per chunk to ensure absolute thread-safety,
        # avoiding requests connection-pool collisions under high concurrency.
        with _build_session(username=username, password=password) as session:
            _fetch_chunk(
                session,
                wcs_url,
                coverage_id,
                chunk,
                path,
                wcs_version=wcs_version,
                fmt=fmt,
                crs=crs,
            )
        return index, path

    worker_count = max(1, min(int(download_workers), len(chunks)))
    # Pre-allocate the result list to guarantee original spatial ordering
    # regardless of which thread finishes downloading first.
    chunk_files: list[Path] = [Path()] * len(chunks)

    if worker_count == 1:
        for index, chunk in enumerate(chunks):
            returned_index, path = fetch_one(index, chunk)
            chunk_files[returned_index] = path
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(fetch_one, index, chunk): index
                for index, chunk in enumerate(chunks)
            }
            # as_completed yields futures immediately as they finish.
            # Slots the result directly into its pre-allocated index.
            for future in as_completed(futures):
                index, path = future.result()
                chunk_files[index] = path

    vrt_path = out_dir / "out.vrt"
    _build_vrt(vrt_path, chunk_files, crs=crs)
    return vrt_path
