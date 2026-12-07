"""Shared internal helpers for benchmark adapters."""

from __future__ import annotations

import base64
import inspect
import io
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from harness.world.observation import BaseClearance, VisualEvidence

ImageEncoder = Callable[[Any], bytes]


def require_mapping(value: Any, *, operation: str) -> Mapping[str, Any]:
    """Validate that an upstream simulator operation returned a mapping."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{operation} must return a mapping observation")
    return value


def require_positive_int(value: Any, *, name: str) -> int:
    """Validate that a numeric configuration parameter is a positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def is_image_array(value: Any) -> bool:
    """Return True when ``value`` looks like an HxWx3 or HxWx4 image array."""
    shape = getattr(value, "shape", ())
    return isinstance(shape, tuple) and len(shape) == 3 and shape[-1] in (3, 4)


def is_encoded_image(value: Any) -> bool:
    """Return True when ``value`` is raw image bytes or an encoded frame mapping."""
    if isinstance(value, (bytes, bytearray)) and len(value) > 0:
        return True
    if isinstance(value, Mapping):
        data_b64 = value.get("data_b64")
        if isinstance(data_b64, str) and data_b64.strip():
            return True
    return False


def extract_encoded_image(value: Any) -> tuple[bytes, str] | None:
    """Extract raw bytes and media type from pre-encoded image payloads."""
    if isinstance(value, (bytes, bytearray)):
        if not value:
            raise ValueError("Encoded image bytes must not be empty")
        return bytes(value), "image/png"
    if isinstance(value, Mapping) and "data_b64" in value:
        raw_b64 = value.get("data_b64")
        if not isinstance(raw_b64, str) or not raw_b64.strip():
            raise ValueError("Encoded frame data_b64 must be a non-empty string")
        media_type = str(value.get("media_type") or "image/png").strip().lower()
        return base64.b64decode(raw_b64), media_type
    return None


def encode_rgb_png(
    raw_image: Any,
    *,
    flip_vertical: bool = False,
    benchmark_name: str = "simulation",
) -> bytes:
    """Encode an HxWx3 RGB or HxWx4 RGBA array as PNG bytes.

    Prefers OpenCV when available and falls back to Pillow so deployments with
    either stack can project observations without adding hard dependencies to
    ``thea-simulation``.
    """
    pre_encoded = extract_encoded_image(raw_image)
    if pre_encoded is not None:
        return pre_encoded[0]

    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            f"The default {benchmark_name} image projector requires NumPy and "
            "either OpenCV or Pillow. Install the benchmark runtime "
            "dependencies or pass image_encoder."
        ) from exc

    image = np.asarray(raw_image)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(
            f"{benchmark_name} camera fields must have shape HxWx3 or HxWx4; "
            f"received {image.shape!r}"
        )
    if image.shape[2] == 4:
        image = image[:, :, :3]
    if flip_vertical:
        image = image[::-1]
    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating) and image.size:
            maximum = float(np.nanmax(image))
            if maximum <= 1.0:
                image = image * 255.0
        image = np.clip(image, 0, 255).astype(np.uint8)
    rgb = np.ascontiguousarray(image)

    try:
        import cv2
    except ImportError:
        cv2 = None
    if cv2 is not None:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        encoded_ok, payload = cv2.imencode(".png", bgr)
        if not encoded_ok:
            raise RuntimeError(
                f"OpenCV could not encode a {benchmark_name} RGB camera image"
            )
        return payload.tobytes()

    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            f"The default {benchmark_name} image projector requires OpenCV or "
            "Pillow. Install one of them or pass image_encoder."
        ) from exc

    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return buffer.getvalue()


def build_visual_evidence(
    name: str,
    raw_value: Any,
    *,
    caption: str,
    encoder: ImageEncoder,
) -> VisualEvidence:
    """Convert either pre-encoded bytes/dicts or an image array to VisualEvidence."""
    pre_encoded = extract_encoded_image(raw_value)
    if pre_encoded is not None:
        data, media_type = pre_encoded
    else:
        data = encoder(raw_value)
        media_type = "image/png"
    return VisualEvidence.from_bytes(
        name,
        data,
        media_type=media_type,
        caption=caption,
        freshness="current",
    )


def parse_base_clearance(value: Any) -> BaseClearance | None:
    """Normalize a BaseClearance record or four-direction mapping."""
    if value is None:
        return None
    if isinstance(value, BaseClearance):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("base_clearance must be a BaseClearance or mapping")
    required = ("forward_m", "backward_m", "left_m", "right_m")
    missing = [key for key in required if key not in value]
    if missing:
        raise ValueError(
            f"base_clearance mapping is missing required keys: {', '.join(missing)}"
        )
    return BaseClearance(
        forward_m=float(value["forward_m"]),
        backward_m=float(value["backward_m"]),
        left_m=float(value["left_m"]),
        right_m=float(value["right_m"]),
    )


def coerce_finite_vector(
    action: Any,
    *,
    expected_dim: int | None = None,
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    label: str = "action",
) -> list[float]:
    """Validate and convert a numeric action vector into finite Python floats."""
    if hasattr(action, "detach"):
        action = action.detach().cpu()
    if hasattr(action, "tolist"):
        action = action.tolist()
    if isinstance(action, (str, bytes)) or not isinstance(action, Sequence):
        raise TypeError(f"{label} must be a 1D sequence of finite numbers")

    values: list[float] = []
    for item in action:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(f"{label} entries must be finite numbers")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"{label} entries must be finite numbers")
        values.append(number)

    if expected_dim is not None and len(values) != expected_dim:
        raise ValueError(
            f"Expected {label} of length {expected_dim}, received {len(values)}"
        )

    if bounds is not None:
        low, high = bounds
        low_vec = coerce_finite_vector(low, label="action_bounds.low")
        high_vec = coerce_finite_vector(high, label="action_bounds.high")
        if len(low_vec) != len(values) or len(high_vec) != len(values):
            raise ValueError(
                f"{label} length {len(values)} does not match action_bounds "
                f"length ({len(low_vec)}, {len(high_vec)})"
            )
        for index, (val, lo, hi) in enumerate(
            zip(values, low_vec, high_vec, strict=True)
        ):
            if val < lo or val > hi:
                raise ValueError(
                    f"{label}[{index}]={val} is outside bounds [{lo}, {hi}]"
                )

    return values


def reset_env_with_seed(env: Any, seed: int | None) -> Any:
    """Reset an upstream environment while forwarding ``seed`` when supported.

    Prefers Gymnasium-style ``env.reset(seed=seed)`` when the signature
    explicitly accepts ``seed`` (or ``**kwargs``), and otherwise falls back to
    legacy callable ``env.seed(seed)`` before ``env.reset()``. Safely handles
    environments where ``env.seed`` is an integer attribute (as in RoboCasa365).
    """
    reset_fn = getattr(env, "reset", None)
    if seed is None:
        return reset_fn() if callable(reset_fn) else None

    if callable(reset_fn):
        try:
            sig = inspect.signature(reset_fn)
        except (TypeError, ValueError):
            sig = None
        if sig is not None:
            try:
                sig.bind(seed=int(seed))
            except TypeError:
                accepts_seed_kw = False
            else:
                accepts_seed_kw = True
            if accepts_seed_kw:
                return reset_fn(seed=int(seed))

    seed_attr = getattr(env, "seed", None)
    if callable(seed_attr):
        seed_attr(int(seed))
    return reset_fn() if callable(reset_fn) else None


def unpack_step_result(
    payload: Any,
    *,
    benchmark_name: str,
) -> tuple[Mapping[str, Any], float | None, bool, bool, Mapping[str, Any]]:
    """Normalize Gymnasium 5-tuple or Gym 4-tuple step return values."""
    if not isinstance(payload, tuple) or len(payload) not in (4, 5):
        raise TypeError(
            f"{benchmark_name} env.step() must return a four- or five-item tuple"
        )
    if len(payload) == 4:
        observation, reward, done, info = payload
        terminated = bool(done)
        truncated = False
    else:
        observation, reward, terminated, truncated, info = payload
        terminated = bool(terminated)
        truncated = bool(truncated)
    obs_map = require_mapping(observation, operation=f"{benchmark_name} step")
    reward_val = None if reward is None else float(reward)
    info_map = dict(info) if isinstance(info, Mapping) else {}
    return obs_map, reward_val, terminated, truncated, info_map
