import numpy as np
from affine import Affine

from geosam.inference.masks import create_mask_prediction
from geosam.inference.segmenter import infer_tile, infer_tiles
from geosam.inference.types import InferenceConfig, MaskPrediction
from geosam.raster.tiling import NodataTile, RasterTile


def _tile() -> RasterTile:
    return RasterTile(
        rgb=np.zeros((1024, 1024, 3), dtype=np.uint8),
        transform=Affine.identity(),
        pixel_origin=(1000, 2000),
        tile_row=1,
        tile_col=2,
        size=1024,
        center_margin=320,
        nodata_mask=np.zeros((1024, 1024), dtype=bool),
        ownership_bounds_pixel=(1320.0, 1704.0, 2320.0, 2704.0),
        nir=None,
    )


def _prediction(
    bbox: tuple[int, int, int, int],
    *,
    score: float,
) -> MaskPrediction:
    row_min, col_min, row_max, col_max = bbox
    mask = np.zeros((1024, 1024), dtype=bool)
    mask[row_min:row_max, col_min:col_max] = True
    return create_mask_prediction(mask, score=score, label="building")


class FakeSegmenter:
    def __init__(self, predictions: list[MaskPrediction]) -> None:
        self.predictions = predictions
        self.calls: list[tuple[RasterTile, str]] = []

    def predict(self, tile: RasterTile, prompt: str) -> list[MaskPrediction]:
        self.calls.append((tile, prompt))
        return self.predictions


def test_infer_tile_filters_predictions_and_preserves_tile_metadata():
    inside_high = _prediction((400, 400, 420, 420), score=0.9)
    inside_low = _prediction((430, 430, 450, 450), score=0.2)
    outside_high = _prediction((900, 900, 920, 920), score=0.95)

    tile = _tile()
    segmenter = FakeSegmenter([inside_high, inside_low, outside_high])

    result = infer_tile(
        tile,
        prompt="building",
        segmenter=segmenter,
        config=InferenceConfig(score_threshold=0.5),
    )

    assert segmenter.calls == [(tile, "building")]
    assert result.tile_row == 1
    assert result.tile_col == 2
    assert result.pixel_origin == (1000, 2000)
    assert result.ownership_bounds_pixel == (1320.0, 1704.0, 2320.0, 2704.0)
    assert result.predictions == (inside_high,)


def test_infer_tiles_passes_nodata_tiles_without_segmenter_call():
    tile = _tile()
    nodata = NodataTile(
        tile_row=0,
        tile_col=0,
        pixel_origin=(0, 0),
        transform=Affine.identity(),
        size=1024,
        center_margin=320,
        nodata_fraction=1.0,
    )
    prediction = _prediction((400, 400, 420, 420), score=0.9)
    segmenter = FakeSegmenter([prediction])

    results = list(
        infer_tiles(
            [nodata, tile],
            prompt="building",
            segmenter=segmenter,
            config=InferenceConfig(score_threshold=0.5),
        )
    )

    assert results[0] is nodata
    assert len(segmenter.calls) == 1
    assert results[1].predictions == (prediction,)
