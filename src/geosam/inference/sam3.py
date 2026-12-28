from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from geosam.inference.masks import create_mask_prediction
from geosam.inference.types import MaskPrediction, PixelBBox
from geosam.raster.tiling import RasterTile


class SegmenterUnavailableError(RuntimeError):
    """Raised when the SAM3 adapter cannot run in the current environment."""


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        tensor = value.detach().cpu()
        try:
            return tensor.numpy().copy()
        except TypeError as exc:
            if "BFloat16" not in str(exc) or not hasattr(tensor, "float"):
                raise
            return tensor.float().numpy().copy()
    return np.asarray(value).copy()


def _as_uint8_rgb(rgb: np.ndarray) -> np.ndarray:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must have shape (height, width, 3)")
    if rgb.dtype == np.uint8:
        return rgb
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _preprocess_rgb_for_sam(
    rgb: np.ndarray,
    *,
    mode: str = "none",
    gamma: float = 1.0,
    brightness: float = 1.0,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid_size: int = 8,
    clahe_blend: float = 1.0,
) -> np.ndarray:
    """Preprocess RGB data before SAM3 inference.

    Parameters
    ----------
    rgb : np.ndarray
        RGB image with shape ``(height, width, 3)``.
    mode : str, default="none"
        Preprocessing mode: ``"none"``, ``"gamma"`` or ``"clahe"``.
    gamma : float, default=1.0
        Gamma correction exponent. Values below 1 brighten shadows.
    brightness : float, default=1.0
        Multiplicative brightness factor.
    clahe_clip_limit : float, default=2.0
        CLAHE contrast clipping limit.
    clahe_tile_grid_size : int, default=8
        CLAHE tile grid size.
    clahe_blend : float, default=1.0
        Blend factor between original RGB and CLAHE-enhanced RGB.

    Returns
    -------
    np.ndarray
        Preprocessed uint8 RGB image.

    Notes
    -----
    CLAHE is an optional experimental preprocessing step. It should not be treated
    as part of the neutral SAM3 baseline unless explicitly configured.

    """
    mode = mode.lower().strip()
    if mode not in {"none", "gamma", "clahe"}:
        raise ValueError("mode must be one of : none, gamma, clahe")
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    if brightness <= 0:
        raise ValueError("brightness must be > 0")
    if clahe_clip_limit <= 0:
        raise ValueError("clahe_clip_limit must be > 0")
    if clahe_tile_grid_size <= 0:
        raise ValueError("clahe_tile_grid_size must be > 0")
    if not 0.0 <= clahe_blend <= 1.0:
        raise ValueError("clahe_blend must be between 0 and 1")

    out = _as_uint8_rgb(rgb)

    if mode == "none":
        return out

    if mode == "clahe":
        enhanced = _clahe_luminance(
            out,
            clip_limit=clahe_clip_limit,
            tile_grid_size=clahe_tile_grid_size,
        )
        if clahe_blend == 0.0:
            out = out.copy()
        elif clahe_blend == 1.0:
            out = enhanced
        else:
            mixed = (
                out.astype(np.float32) * (1.0 - clahe_blend)
                + enhanced.astype(np.float32) * clahe_blend
            )
            out = np.clip(np.rint(mixed), 0, 255).astype(np.uint8)

    if gamma == 1.0 and brightness == 1.0:
        return out

    work = out.astype(np.float32) / 255.0
    if gamma != 1.0:
        work = np.power(work, gamma)
    if brightness != 1.0:
        work *= brightness

    return np.clip(np.rint(work * 255.0), 0, 255).astype(np.uint8)


def _clahe_luminance(
    rgb: np.ndarray,
    *,
    clip_limit: float,
    tile_grid_size: int,
) -> np.ndarray:
    try:
        import cv2
    except ImportError as exc:
        raise SegmenterUnavailableError(
            "CLAHE preprocessing requires opencv-python-headless."
        ) from exc

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size), int(tile_grid_size)),
    )
    enhanced_l = clahe.apply(l_channel)
    enhanced_lab = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)


def _sam_inference_context(device: str):
    if not str(device).lower().startswith("cuda"):
        return nullcontext()

    try:
        import torch
    except ImportError as exc:
        raise SegmenterUnavailableError("CUDA SAM3 inference requires torch.") from exc

    return torch.autocast("cuda", dtype=torch.bfloat16)


def _normalize_masks(masks: Any) -> np.ndarray:
    masks_np = _to_numpy(masks)

    if masks_np.size == 0:
        return np.empty((0, 0, 0), dtype=bool)

    if masks_np.ndim == 2:
        masks_np = masks_np[None, :, :]
    elif masks_np.ndim == 4 and masks_np.shape[1] == 1:
        masks_np = masks_np[:, 0, :, :]

    if masks_np.ndim != 3:
        raise ValueError(f"expected masks with 2 or 3 dimensions, got {masks_np.ndim}")

    return masks_np.astype(bool, copy=True)


def _normalize_boxes(boxes: Any) -> np.ndarray:
    boxes_np = _to_numpy(boxes)

    if boxes_np.size == 0:
        return np.empty((0, 4), dtype=float)

    if boxes_np.ndim == 3 and boxes_np.shape[0] == 1:
        boxes_np = boxes_np[0]

    return np.asarray(boxes_np, dtype=float)


def _normalize_scores(scores: Any) -> np.ndarray:
    scores_np = _to_numpy(scores)

    if scores_np.size == 0:
        return np.empty((0,), dtype=float)

    return np.ravel(scores_np).astype(float)


def _convert_sam_output(
    output: dict[str, Any],
    *,
    shape: tuple[int, int],
    label: str,
    min_score: float,
) -> list[MaskPrediction]:
    mask_np = _normalize_masks(output.get("masks", []))
    boxes_np = _normalize_boxes(output.get("boxes", []))
    scores_np = _normalize_scores(output.get("scores", []))

    predictions: list[MaskPrediction] = []

    for index, mask in enumerate(mask_np):
        score = float(scores_np[index]) if index < len(scores_np) else 0.0
        if score < min_score:
            continue
        if not mask.any():
            continue

        bbox = None
        if boxes_np.size > 0 and index < len(boxes_np):
            bbox = PixelBBox.from_xyxy(boxes_np[index], shape=shape)

        predictions.append(
            create_mask_prediction(
                mask,
                score=score,
                label=label,
                bbox=bbox,
            )
        )

    return predictions


class Sam3Segmenter:
    """SAM3/SAM3.1 adapter using the official Meta `sam3` image API.

    Parameters
    ----------
    checkpoint_path : str | Path | None, default=None
        Optional local checkpoint path. If omitted, the official model builder
        may use its default resolution mechanism.
    device : str, default="cuda"
        Torch device used for inference.
    min_score : float, default=0.0
        Minimum raw SAM score retained by the adapter before pipeline filters.
    image_preprocess : str, default="none"
        RGB preprocessing mode: ``"none"``, ``"gamma"``, ``"clahe"`` or
        ``"ensemble"``.
    model_builder : Callable[..., Any] | None, optional
        Test seam for injecting a fake model builder.
    processor_cls : Any | None, optional
        Test seam for injecting a fake processor class.
    model_builder_kwargs : dict[str, Any] | None, optional
        Additional keyword arguments passed to the SAM3 model builder.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        device: str = "cuda",
        min_score: float = 0.0,
        image_preprocess: str = "none",
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: int = 8,
        clahe_blend: float = 1.0,
        image_gamma: float = 1.0,
        image_brightness: float = 1.0,
        model_builder: Callable[..., Any] | None = None,
        processor_cls: Any | None = None,
        model_builder_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.min_score = min_score
        self.image_preprocess = image_preprocess
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size
        self.clahe_blend = clahe_blend
        self.image_gamma = image_gamma
        self.image_brightness = image_brightness
        self._model_builder = model_builder
        self._processor_cls = processor_cls
        self._model_builder_kwargs = dict(model_builder_kwargs or {})
        self._model = None
        self._processor = None

    def load(self) -> None:
        """Load the SAM3 image model and processor if necessary."""
        if self._model is not None:
            return

        model_builder = self._model_builder
        processor_cls = self._processor_cls

        if model_builder is None or processor_cls is None:
            try:
                from sam3.model.sam3_image_processor import Sam3Processor
                from sam3.model_builder import build_sam3_image_model
            except Exception as exc:
                raise SegmenterUnavailableError(
                    "Official Meta sam3 package is unavailable. Install the current "
                    "facebookresearch/sam3 repository for SAM3/SAM3.1 support."
                ) from exc

            model_builder = model_builder or build_sam3_image_model
            processor_cls = processor_cls or Sam3Processor

        builder_kwargs = dict(self._model_builder_kwargs)
        builder_kwargs.setdefault("device", self.device)

        if self.checkpoint_path is not None and "checkpoint_path" not in builder_kwargs:
            builder_kwargs["checkpoint_path"] = str(self.checkpoint_path)

        try:
            self._model = model_builder(**builder_kwargs)
            if hasattr(self._model, "eval"):
                self._model.eval()
            self._processor = processor_cls(self._model)
        except Exception as exc:
            raise SegmenterUnavailableError(
                "SAM3 model could not be loaded. Verify the sam3 installation, "
                f"checkpoint path and device: {self.checkpoint_path}"
            ) from exc

    def predict(self, tile: RasterTile, prompt: str) -> list[MaskPrediction]:
        """Predict tile-local masks for one text prompt."""

        if self._model is None:
            self.load()

        predictions: list[MaskPrediction] = []

        for mode in self._preprocess_modes():
            predictions.extend(self._predict_single_pass(tile, prompt, mode))

        return predictions

    def _preprocess_modes(self) -> tuple[str, ...]:
        mode = self.image_preprocess.lower().strip()

        if mode == "ensemble":
            return ("none", "clahe")
        if mode in {"none", "gamma", "clahe"}:
            return (mode,)

        raise ValueError("image_preprocess must be one of: none, gamma, clahe, ensemble")

    def _predict_single_pass(
        self,
        tile: RasterTile,
        prompt: str,
        mode: str,
    ) -> list[MaskPrediction]:
        rgb = _preprocess_rgb_for_sam(
            tile.rgb,
            mode=mode,
            gamma=self.image_gamma,
            brightness=self.image_brightness,
            clahe_clip_limit=self.clahe_clip_limit,
            clahe_tile_grid_size=self.clahe_tile_grid_size,
            clahe_blend=self.clahe_blend,
        )
        image = Image.fromarray(rgb)

        with _sam_inference_context(self.device):
            inference_state = self._processor.set_image(image)
            output = self._processor.set_text_prompt(
                state=inference_state,
                prompt=prompt,
            )

        return _convert_sam_output(
            output,
            shape=tile.rgb.shape[:2],
            label=prompt,
            min_score=self.min_score,
        )
