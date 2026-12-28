"""Elevation raster download and nDSM derivation utilities."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import rasterio
import requests
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.warp import reproject
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from geosam.geo.crs import transformer_25832_to_4326


class ElevationDownloadError(Exception):
    """Transport or content error while fetching elevation source data."""


@dataclass(frozen=True)
class TileFetchResult:
    """Result of fetching elevation source tiles.

    Parameters
    ----------
    path : Path
        Path to the generated VRT mosaic.
    tile_paths : tuple[Path, ...]
        Downloaded or reused source tile paths.
    bbox_utm : tuple[float, float, float, float]
        Requested bounds in EPSG:25832.
    """

    path: Path
    tile_paths: tuple[Path, ...]
    bbox_utm: tuple[float, float, float, float]


@dataclass(frozen=True)
class NdsmDeriveResult:
    """Result of deriving an nDSM raster from DOM and DGM rasters.

    Parameters
    ----------
    path : Path
        Path to the generated nDSM GeoTIFF.
    dom_path : Path
        DOM source raster path.
    dgm_path : Path
        DGM source raster path.
    """

    path: Path
    dom_path: Path
    dgm_path: Path


def _build_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False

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


def _bbox_utm_to_ewkt_4326(bbox_utm: tuple[float, float, float, float]) -> str:
    minx, miny, maxx, maxy = bbox_utm
    transformer = transformer_25832_to_4326()

    corners = [
        (minx, miny),
        (maxx, miny),
        (maxx, maxy),
        (minx, maxy),
        (minx, miny),
    ]
    coords = [transformer.transform(x, y) for x, y in corners]
    coord_text = ",".join(f"{lon:.12f} {lat:.12f}" for lon, lat in coords)

    return f"SRID=4326;POLYGON(({coord_text}))"


def _safe_tile_basename(name: str) -> str:
    raw = name.strip()

    if not raw:
        raise ElevationDownloadError("empty tile filename in metalink response")
    if any(sep in raw for sep in ("/", "\\")):
        raise ElevationDownloadError(f"invalid tile filename in metalink response: {name!r}")
    if raw in {".", ".."}:
        raise ElevationDownloadError(f"invalid tile filename in metalink response: {name!r}")
    if Path(raw).name != raw:
        raise ElevationDownloadError(f"invalid tile filename in metalink response: {name!r}")

    return raw


def _parse_metalink_urls(payload: str) -> list[tuple[str, str]]:
    ns = {"m": "urn:ietf:params:xml:ns:metalink"}

    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise ElevationDownloadError("invalid metalink XML response") from exc

    out: list[tuple[str, str]] = []

    for file_el in root.findall("m:file", ns):
        raw_name = file_el.attrib.get("name", "").strip()
        urls = [url_el.text.strip() for url_el in file_el.findall("m:url", ns) if url_el.text]

        if not raw_name and urls:
            raw_name = Path(urlparse(urls[0]).path).name

        if raw_name and urls:
            out.append((_safe_tile_basename(raw_name), urls[0]))

    return out


def _verify_raster_readable(path: Path) -> None:
    try:
        with rasterio.open(path) as src:
            if src.count < 1:
                raise ElevationDownloadError(f"raster has unexpected band count={src.count}")
    except rasterio.errors.RasterioIOError as exc:
        raise ElevationDownloadError(f"returned bytes are not a readable raster: {exc}") from exc


def _atomic_write_bytes(out_path: Path, payload: bytes) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")

    try:
        tmp_path.write_bytes(payload)
        _verify_raster_readable(tmp_path)
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _download_file(session: requests.Session, url: str, out_path: Path) -> None:
    try:
        response = session.get(url, timeout=(10, 120))
        response.raise_for_status()
    except requests.exceptions.Timeout as exc:
        raise ElevationDownloadError("ELEVATION_TIMEOUT") from exc
    except requests.exceptions.RequestException as exc:
        raise ElevationDownloadError("ELEVATION_HTTP_ERROR") from exc

    _atomic_write_bytes(out_path, response.content)


def fetch_tiles_via_metalink(
    bbox_utm: tuple[float, float, float, float],
    out_dir: Path,
    *,
    metalink_url: str,
    cache_dir: Path | None = None,
    vrt_name: str = "tiles.vrt",
) -> TileFetchResult:
    """Fetch OpenData elevation tiles through an LDBV Metalink endpoint.

    Parameters
    ----------
    bbox_utm : tuple[float, float, float, float]
        Requested bounds as ``(minx, miny, maxx, maxy)`` in EPSG:25832.
    out_dir : Path
        Directory where the VRT mosaic is written.
    metalink_url : str
        LDBV poly2metalink endpoint URL.
    cache_dir : Path | None, optional
        Optional shared tile cache. If omitted, tiles are stored in ``out_dir``.
    vrt_name : str, default="tiles.vrt"
        Filename of the generated VRT mosaic.

    Returns
    -------
    TileFetchResult
        Paths to the generated VRT and the source tiles.

    Notes
    -----
    The AOI is transformed to WGS84 EWKT only for the external Metalink
    request. Downloaded rasters and downstream processing remain in EPSG:25832.
    """
    if not metalink_url:
        raise ElevationDownloadError("metalink_url must be set")

    session = _build_session()
    ewkt = _bbox_utm_to_ewkt_4326(bbox_utm)

    try:
        response = session.post(
            metalink_url,
            data=ewkt.encode("utf-8"),
            headers={"Content-Type": "text/plain; charset=utf-8"},
            timeout=(10, 60),
        )
        response.raise_for_status()
    except requests.exceptions.Timeout as exc:
        raise ElevationDownloadError("ELEVATION_TIMEOUT") from exc
    except requests.exceptions.RequestException as exc:
        raise ElevationDownloadError("ELEVATION_HTTP_ERROR") from exc

    tile_specs = _parse_metalink_urls(response.text)
    if not tile_specs:
        raise ElevationDownloadError("metalink response did not contain files")

    target_dir = cache_dir or out_dir
    tile_paths: list[Path] = []

    for name, url in tile_specs:
        tile_path = target_dir / name
        if tile_path.exists():
            _verify_raster_readable(tile_path)
        else:
            _download_file(session, url, tile_path)
        tile_paths.append(tile_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    vrt_path = out_dir / vrt_name
    _build_single_band_vrt(vrt_path, tile_paths)

    return TileFetchResult(path=vrt_path, tile_paths=tuple(tile_paths), bbox_utm=bbox_utm)


def _vrt_filename(vrt_path: Path, source_path: Path) -> tuple[str, bool]:
    try:
        relative = source_path.resolve().relative_to(vrt_path.parent.resolve())
        return relative.as_posix(), True
    except ValueError:
        return source_path.resolve().as_posix(), False


def _add_text(parent: ET.Element, tag: str, text: str, **attrs: str) -> ET.Element:
    child = ET.SubElement(parent, tag, attrs)
    child.text = text
    return child


def _build_single_band_vrt(vrt_path: Path, tile_paths: list[Path]) -> None:
    if not tile_paths:
        raise ElevationDownloadError("cannot build VRT without source tiles")

    footprints = []
    for path in tile_paths:
        with rasterio.open(path) as src:
            footprints.append(
                (
                    float(src.bounds.left),
                    float(src.bounds.bottom),
                    float(src.bounds.right),
                    float(src.bounds.top),
                    int(src.width),
                    int(src.height),
                    src.dtypes[0],
                    src.crs,
                )
            )

    dtypes = {item[6] for item in footprints}
    crs_values = {item[7].to_string() if item[7] else "" for item in footprints}

    if len(dtypes) != 1:
        raise ElevationDownloadError(f"heterogeneous tile dtypes: {dtypes}")
    if len(crs_values) != 1:
        raise ElevationDownloadError(f"heterogeneous tile CRS: {crs_values}")

    minx = min(item[0] for item in footprints)
    miny = min(item[1] for item in footprints)
    maxx = max(item[2] for item in footprints)
    maxy = max(item[3] for item in footprints)

    sample = footprints[0]
    step_x = (sample[2] - sample[0]) / sample[4]
    step_y = (sample[3] - sample[1]) / sample[5]
    width = round((maxx - minx) / step_x)
    height = round((maxy - miny) / step_y)

    dtype = dtypes.pop()
    crs_string = crs_values.pop()

    root = ET.Element("VRTDataset", rasterXSize=str(width), rasterYSize=str(height))
    if crs_string:
        _add_text(root, "SRS", CRS.from_string(crs_string).to_wkt())
    _add_text(root, "GeoTransform", f"{minx}, {step_x}, 0.0, {maxy}, 0.0, {-step_y}")

    band = ET.SubElement(root, "VRTRasterBand", dataType=_vrt_dtype(dtype), band="1")
    _add_text(band, "ColorInterp", "Gray")

    for path, footprint in zip(tile_paths, footprints, strict=True):
        tile_minx, _tile_miny, _tile_maxx, tile_maxy, tile_w, tile_h, _dtype, _crs = footprint
        dst_x = round((tile_minx - minx) / step_x)
        dst_y = round((maxy - tile_maxy) / step_y)
        source_filename, is_relative = _vrt_filename(vrt_path, path)

        simple = ET.SubElement(band, "SimpleSource")
        _add_text(
            simple,
            "SourceFilename",
            source_filename,
            relativeToVRT="1" if is_relative else "0",
        )
        _add_text(simple, "SourceBand", "1")
        ET.SubElement(
            simple,
            "SrcRect",
            xOff="0",
            yOff="0",
            xSize=str(tile_w),
            ySize=str(tile_h),
        )
        ET.SubElement(
            simple,
            "DstRect",
            xOff=str(dst_x),
            yOff=str(dst_y),
            xSize=str(tile_w),
            ySize=str(tile_h),
        )

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(vrt_path, encoding="UTF-8", xml_declaration=True)
    _verify_raster_readable(vrt_path)


def _vrt_dtype(dtype: str) -> str:
    mapping = {
        "uint8": "Byte",
        "uint16": "UInt16",
        "int16": "Int16",
        "uint32": "UInt32",
        "int32": "Int32",
        "float32": "Float32",
        "float64": "Float64",
    }
    return mapping.get(dtype, "Float32")


def derive_ndsm_from_dom_dgm(
    *,
    dom_path: Path,
    dgm_path: Path,
    out_path: Path,
    output_crs: str = "EPSG:25832",
) -> NdsmDeriveResult:
    """Create an nDSM raster from DOM and DGM source rasters.

    Parameters
    ----------
    dom_path : Path
        Digital surface model raster path.
    dgm_path : Path
        Digital terrain model raster path.
    out_path : Path
        Output GeoTIFF path for the derived nDSM.
    output_crs : str, default="EPSG:25832"
        CRS written to the output raster.

    Returns
    -------
    NdsmDeriveResult
        Paths to the derived nDSM and its source rasters.

    Notes
    -----
    The DOM grid is used as the output grid. DGM is bilinearly resampled onto
    that grid before subtraction, because DOM20 has the finer native resolution.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target_crs = CRS.from_string(output_crs)

    with rasterio.open(dom_path) as dom_src, rasterio.open(dgm_path) as dgm_src:
        dom = dom_src.read(1, masked=True).astype(np.float32)
        dgm_on_dom = np.full(dom.shape, np.nan, dtype=np.float32)

        src_crs_dgm = dgm_src.crs if dgm_src.crs else target_crs
        dst_crs_dom = dom_src.crs if dom_src.crs else target_crs

        reproject(
            source=rasterio.band(dgm_src, 1),
            destination=dgm_on_dom,
            src_transform=dgm_src.transform,
            src_crs=src_crs_dgm,
            src_nodata=dgm_src.nodata,
            dst_transform=dom_src.transform,
            dst_crs=dst_crs_dom,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

        ndsm = dom.filled(np.nan).astype(np.float32, copy=False) - dgm_on_dom
        ndsm = np.where(np.isfinite(ndsm), ndsm, np.nan).astype(np.float32)

        profile = dom_src.profile.copy()
        profile.update(
            driver="GTiff",
            count=1,
            dtype="float32",
            nodata=np.nan,
            crs=target_crs,
        )

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(ndsm, 1)

    _verify_raster_readable(out_path)
    return NdsmDeriveResult(path=out_path, dom_path=dom_path, dgm_path=dgm_path)
