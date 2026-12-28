from collections.abc import Iterable, Iterator
from typing import Protocol

from geosam.inference.masks import filter_predictions
from geosam.inference.types import InferenceConfig, MaskPrediction, TileInferenceResult
from geosam.raster.tiling import NodataTile, RasterTile


class TileSegmenter(Protocol):
    """Interface for tile-local segmentation backends.

    Notes
    -----
    Implementations can use SAM 3, another segmentation model, or a deterministic
    fake in tests. The rest of the pipeline depends only on this protocol.
    """

    def predict(self, tile: RasterTile, prompt: str) -> list[MaskPrediction]:
        """Predict tile-local masks for one text prompt.

        Parameters
        ----------
        tile : RasterTile
            Input raster tile.
        prompt : str
            Text prompt for zero-shot segmentation.

        Returns
        -------
        list[MaskPrediction]
            Raw tile-local mask predictions.

        Raises
        ------
        NotImplementedError
            If the protocol method is called directly instead of being
            implemented by a concrete segmenter.
        """
        raise NotImplementedError


def infer_tile(
    tile: RasterTile,
    *,
    prompt: str,
    segmenter: TileSegmenter,
    config: InferenceConfig,
) -> TileInferenceResult:
    """Run segmentation and deterministic filtering for one raster tile.

    Parameters
    ----------
    tile : RasterTile
        Input tile from the raster tiling stage.
    prompt : str
        Text prompt, for example ``"building"``.
    segmenter : TileSegmenter
        Segmentation backend.
    config : InferenceConfig
        Score, area, local NMS and ownership filter configuration.

    Returns
    -------
    TileInferenceResult
        Filtered inference result for the tile.
    """
    raw_predictions = segmenter.predict(tile, prompt)
    predictions = filter_predictions(
        raw_predictions,
        config,
        ownership_bounds_pixel=tile.ownership_bounds_pixel,
        pixel_origin=tile.pixel_origin,
    )

    return TileInferenceResult(
        tile_row=tile.tile_row,
        tile_col=tile.tile_col,
        pixel_origin=tile.pixel_origin,
        ownership_bounds_pixel=tile.ownership_bounds_pixel,
        predictions=predictions,
    )


def infer_tiles(
    tiles: Iterable[RasterTile | NodataTile],
    *,
    prompt: str,
    segmenter: TileSegmenter,
    config: InferenceConfig,
) -> Iterator[TileInferenceResult | NodataTile]:
    """Run tile inference over valid tiles and pass NoData records through.

    Parameters
    ----------
    tiles : Iterable[RasterTile | NodataTile]
        Tiles from the raster tiling stage.
    prompt : str
        Text prompt for segmentation.
    segmenter : TileSegmenter
        Segmentation backend.
    config : InferenceConfig
        Inference filtering configuration.

    Yields
    ------
    TileInferenceResult | NodataTile
        Inference results for valid tiles and unchanged NoData tile records.
    """
    for tile in tiles:
        # NoData tiles are already known to be invalid for inference,
        # so the model is not called for them.
        if isinstance(tile, NodataTile):
            yield tile
            continue

        yield infer_tile(
            tile,
            prompt=prompt,
            segmenter=segmenter,
            config=config,
        )
