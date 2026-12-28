import sys
from types import SimpleNamespace

import numpy as np
import pytest
from affine import Affine

from geosam.inference.sam3 import (
    Sam3Segmenter,
    SegmenterUnavailableError,
    _preprocess_rgb_for_sam,
    _to_numpy,
)
from geosam.inference.types import PixelBBox
from geosam.raster.tiling import RasterTile


class _FakeModel:
    def eval(self):
        self.eval_called = True
        return self


class _FakeProcessor:
    def __init__(self, model):
        self.model = model
        self.set_image_calls = 0
        self.set_text_prompt_calls = 0

    def set_image(self, image):
        self.set_image_calls += 1
        assert image.size == (100, 100)
        return {"image": image}

    def set_text_prompt(self, *, state, prompt):
        self.set_text_prompt_calls += 1
        assert "image" in state
        assert prompt == "building"

        mask = np.zeros((1, 100, 100), dtype=bool)
        mask[:, 10:30, 20:40] = True

        return {
            "masks": mask,
            "boxes": np.asarray([[20.2, 10.4, 39.8, 29.6]]),
            "scores": np.asarray([0.75]),
        }


def _fake_model_builder(**kwargs):
    model = _FakeModel()
    model.builder_kwargs = kwargs
    return model


def _tile() -> RasterTile:
    return RasterTile(
        rgb=np.zeros((100, 100, 3), dtype=np.uint8),
        transform=Affine.identity(),
        pixel_origin=(0, 0),
        tile_row=0,
        tile_col=0,
        size=100,
        center_margin=10,
        nodata_mask=np.zeros((100, 100), dtype=bool),
        ownership_bounds_pixel=(10.0, 90.0, 10.0, 90.0),
        nir=None,
    )


def test_sam3_segmenter_converts_official_sam_output_to_mask_predictions():
    segmenter = Sam3Segmenter(
        "local-checkpoint.pt",
        device="cpu",
        model_builder=_fake_model_builder,
        processor_cls=_FakeProcessor,
    )

    predictions = segmenter.predict(_tile(), "building")

    assert len(predictions) == 1
    assert predictions[0].score == pytest.approx(0.75)
    assert predictions[0].label == "building"
    assert predictions[0].mask.shape == (100, 100)
    assert predictions[0].mask.dtype == bool
    assert predictions[0].bbox == PixelBBox(row_min=10, row_max=30, col_min=20, col_max=40)
    assert predictions[0].area_px == 400
    assert segmenter._model.eval_called is True
    assert segmenter._model.builder_kwargs == {
        "device": "cpu",
        "checkpoint_path": "local-checkpoint.pt",
    }


def test_sam3_segmenter_allows_builder_kwargs_to_override_checkpoint_path():
    segmenter = Sam3Segmenter(
        "ignored.pt",
        device="cpu",
        model_builder=_fake_model_builder,
        processor_cls=_FakeProcessor,
        model_builder_kwargs={"checkpoint_path": "explicit.pt"},
    )

    segmenter.load()

    assert segmenter._model.builder_kwargs == {
        "device": "cpu",
        "checkpoint_path": "explicit.pt",
    }


def test_sam3_segmenter_filters_raw_scores_when_configured():
    segmenter = Sam3Segmenter(
        "local-checkpoint.pt",
        device="cpu",
        min_score=0.9,
        model_builder=_fake_model_builder,
        processor_cls=_FakeProcessor,
    )

    assert segmenter.predict(_tile(), "building") == []


def test_sam3_segmenter_ensemble_runs_original_and_clahe_passes():
    segmenter = Sam3Segmenter(
        "local-checkpoint.pt",
        device="cpu",
        image_preprocess="ensemble",
        model_builder=_fake_model_builder,
        processor_cls=_FakeProcessor,
    )

    predictions = segmenter.predict(_tile(), "building")

    assert len(predictions) == 2
    assert segmenter._processor.set_image_calls == 2
    assert segmenter._processor.set_text_prompt_calls == 2


def test_sam3_segmenter_uses_cuda_bfloat16_autocast(monkeypatch):
    calls = []

    class FakeAutocast:
        def __init__(self, device_type, dtype):
            self.device_type = device_type
            self.dtype = dtype

        def __enter__(self):
            calls.append((self.device_type, self.dtype))

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    fake_torch = SimpleNamespace(
        bfloat16="bfloat16",
        autocast=FakeAutocast,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    segmenter = Sam3Segmenter(
        "local-checkpoint.pt",
        device="cuda",
        model_builder=_fake_model_builder,
        processor_cls=_FakeProcessor,
    )

    segmenter.predict(_tile(), "building")

    assert calls == [("cuda", "bfloat16")]


def test_to_numpy_casts_bfloat16_tensor_before_numpy_export():
    class FakeFloatTensor:
        def numpy(self):
            return np.asarray([0.75], dtype=np.float32)

    class FakeBfloat16Tensor:
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            raise TypeError("Got unsupported ScalarType BFloat16")

        def float(self):
            return FakeFloatTensor()

    out = _to_numpy(FakeBfloat16Tensor())

    assert np.array_equal(out, np.asarray([0.75], dtype=np.float32))


def test_preprocess_rgb_for_sam_none_returns_uint8_rgb():
    rgb = np.asarray([[[40, 80, 200]]], dtype=np.uint8)

    out = _preprocess_rgb_for_sam(rgb, mode="none", gamma=0.8, brightness=1.2)

    assert out.dtype == np.uint8
    assert np.array_equal(out, rgb)


def test_preprocess_rgb_for_sam_gamma_lifts_shadows():
    rgb = np.asarray([[[40, 80, 200]]], dtype=np.uint8)

    out = _preprocess_rgb_for_sam(rgb, mode="gamma", gamma=0.8)

    assert out[0, 0, 0] > rgb[0, 0, 0]
    assert out[0, 0, 1] > rgb[0, 0, 1]
    assert out[0, 0, 2] > rgb[0, 0, 2]


def test_preprocess_rgb_for_sam_rejects_invalid_mode():
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="mode"):
        _preprocess_rgb_for_sam(rgb, mode="invalid")


def test_sam3_segmenter_reports_missing_sam3_package(monkeypatch):
    original_import = __import__

    def fail_import(name, *args, **kwargs):
        if name.startswith("sam3"):
            raise ImportError("missing sam3")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fail_import)

    segmenter = Sam3Segmenter()

    with pytest.raises(SegmenterUnavailableError, match="sam3 package"):
        segmenter.load()
