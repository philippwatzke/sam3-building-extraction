from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from affine import Affine

from geosam.inference.sam3 import Sam3Segmenter
from geosam.raster.tiling import RasterTile, TileConfig, iter_tiles


def synthetic_tile(size: int = 1024) -> RasterTile:
    """Create a synthetic RGB tile for SAM3 image runtime smoke testing.

    Parameters
    ----------
    size : int, default=1024
        Tile side length in pixels.

    Returns
    -------
    RasterTile
        Synthetic tile with a simple rectangular bright object.
    """
    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    rgb[:, :] = (80, 110, 90)
    rgb[320:700, 350:760] = (185, 185, 180)

    return RasterTile(
        rgb=rgb,
        transform=Affine.translation(0, 0) * Affine.scale(0.2, -0.2),
        pixel_origin=(0, 0),
        tile_row=0,
        tile_col=0,
        size=size,
        center_margin=0,
        nodata_mask=np.zeros((size, size), dtype=bool),
        ownership_bounds_pixel=(0.0, float(size), 0.0, float(size)),
        nir=None,
    )


def first_raster_tile(path: Path) -> RasterTile:
    """Read the first valid tile from a raster file.

    Parameters
    ----------
    path : Path
        Path to a local DOP20 GeoTIFF or VRT.

    Returns
    -------
    RasterTile
        First valid raster tile emitted by the tiling stage.

    Raises
    ------
    RuntimeError
        If no valid raster tile is found.
    """
    config = TileConfig(size=1024, overlap=0, center_margin=0)

    for tile in iter_tiles(
        path,
        config,
        read_nir=False,
        safe_center_nodata_threshold=1.0,
    ):
        if isinstance(tile, RasterTile):
            return tile

    raise RuntimeError(f"No valid raster tile found in {path}")


def validate_image_checkpoint(path: str) -> None:
    """Reject checkpoints that are incompatible with the SAM3 image adapter.

    Parameters
    ----------
    path : str
        Checkpoint path passed to the smoke test.

    Raises
    ------
    ValueError
        If the path points to a SAM3.1 multiplex checkpoint.
    """
    checkpoint_name = Path(path).name.lower()
    if "multiplex" in checkpoint_name or "sam3.1" in checkpoint_name:
        raise ValueError(
            "This smoke test exercises the current SAM3 image adapter "
            "(`build_sam3_image_model` + `Sam3Processor`). The "
            "`sam3.1_multiplex.pt` checkpoint belongs to the SAM3.1 "
            "Object Multiplex video/tracking pipeline and is not compatible "
            "with this adapter. Use the SAM3 image checkpoint (`sam3.pt`) for "
            "this smoke test, or implement a separate SAM3.1 multiplex adapter."
        )


def main() -> int:
    """Run the SAM image-adapter runtime smoke test."""
    parser = argparse.ArgumentParser(description="Run a SAM image-adapter runtime smoke test.")
    parser.add_argument("--checkpoint", required=True, help="Path to SAM3 image checkpoint.")
    parser.add_argument("--device", default="cuda", help="Torch device, for example cuda or cpu.")
    parser.add_argument("--prompt", default="building", help="Text prompt for SAM3.")
    parser.add_argument("--raster", type=Path, default=None, help="Optional DOP20 raster or VRT.")
    parser.add_argument(
        "--require-mask",
        action="store_true",
        help="Fail if SAM3.1 returns zero masks.",
    )
    args = parser.parse_args()
    validate_image_checkpoint(args.checkpoint)

    tile = first_raster_tile(args.raster) if args.raster else synthetic_tile()

    segmenter = Sam3Segmenter(
        checkpoint_path=args.checkpoint,
        device=args.device,
        image_preprocess="none",
        min_score=0.0,
    )

    predictions = segmenter.predict(tile, args.prompt)

    print(f"prompt={args.prompt}")
    print(f"device={args.device}")
    print(f"tile_shape={tile.rgb.shape}")
    print(f"prediction_count={len(predictions)}")

    for index, prediction in enumerate(predictions[:5]):
        print(
            f"prediction[{index}]: "
            f"score={prediction.score:.4f}, "
            f"area_px={prediction.area_px}, "
            f"bbox={prediction.bbox.as_tuple()}"
        )

    if args.require_mask and not predictions:
        raise RuntimeError("SAM3 returned zero masks, but --require-mask was set.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
