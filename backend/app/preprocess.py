"""Image validation + preprocessing. numpy/Pillow only (no torch), so it is testable anywhere.

`to_array` MUST stay identical to the training pipeline (training/train_cv.py):
  convert('RGB') -> resize 256x256 (bilinear, no aspect preservation) -> center crop 224 -> (x - mean*255) / (std*255)
"""
from __future__ import annotations

import io
import warnings

import numpy as np
from PIL import Image

from .config import Settings
from .errors import ApiError

ALLOWED_FORMATS = {"PNG", "JPEG"}


def decode_image(data: bytes, settings: Settings) -> Image.Image:
    """Decode untrusted bytes defensively. Trust the actual content, never the filename/content-type."""
    Image.MAX_IMAGE_PIXELS = settings.max_pixels
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as probe:
                fmt, (w, h) = probe.format, probe.size
                if fmt not in ALLOWED_FORMATS:
                    raise ApiError("unsupported_media_type", f"Only PNG and JPEG are supported (got {fmt}).", 415)
                if min(w, h) < settings.min_side:
                    raise ApiError("image_too_small", f"Image is {w}x{h}; each side must be >= {settings.min_side}px.", 422)
                if max(w, h) > settings.max_side:
                    raise ApiError("image_too_large", f"Image is {w}x{h}; each side must be <= {settings.max_side}px.", 422)
                probe.verify()
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                return im.copy()
    except ApiError:
        raise
    except Exception:  # untrusted input: Pillow can raise many types (struct.error, EOFError, SyntaxError, ...) on corrupt files
        raise ApiError("invalid_image", "The file is not a valid, readable PNG/JPEG image.", 422)


def texture_array_score(rgb256: np.ndarray) -> float:
    """Mean absolute Laplacian of the grey 256x256 image: ~0 for blank, solid or smoothly shaded images, clearly larger for
    any real scan or tissue patch. MUST stay identical to training/build_ood.py:texture_score_array (that is where the limit is measured)."""
    a = np.asarray(rgb256, dtype=np.float32).mean(2)
    lap = np.abs(4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:])
    return float(lap.mean())


def texture_score(im: Image.Image) -> float:
    return texture_array_score(np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR)))


def load_texture_limits(models_dir) -> dict[str, float]:
    """models/input_limits.json = {"ct": x, "histology": y} written by training/build_ood.py:texture_limits.
    Missing file => the texture check is simply off (the distance guard still runs)."""
    import json
    from pathlib import Path
    p = Path(models_dir) / "input_limits.json"
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    out = {k: float(raw[k]) for k in ("ct", "histology") if k in raw}
    if any(not np.isfinite(v) or v <= 0 for v in out.values()):
        raise ValueError(f"{p.name}: limits must be positive finite numbers")
    return out


def to_array(im: Image.Image, resize: int, crop: int, mean: list[float], std: list[float]) -> np.ndarray:
    rgb = im.convert("RGB").resize((resize, resize), Image.BILINEAR)
    a = np.asarray(rgb, dtype=np.float32)
    o = (resize - crop) // 2
    a = a[o:o + crop, o:o + crop]
    a = (a - np.asarray(mean, dtype=np.float32) * 255.0) / (np.asarray(std, dtype=np.float32) * 255.0)
    return np.ascontiguousarray(a.transpose(2, 0, 1))  # CHW float32
