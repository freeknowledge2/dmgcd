"""Tile image codecs: PNG (lossless) for optical/SAR/mask, JPEG q95 4:4:4 for optical as a disk fallback.

Arrays are channel-first uint8: optical ``(3,H,W)`` RGB, SAR ``(1,H,W)``, mask ``(H,W)``.
"""

from __future__ import annotations

import io
from typing import Literal

import cv2
import numpy as np

from dmgcd.errors import DataIntegrityError

__all__ = ["OpticalCodec", "OPTICAL_EXT", "encode_optical", "encode_png_gray", "decode_image", "decode_optical", "decode_gray"]

OpticalCodec = Literal["png", "jpeg95"]
OPTICAL_EXT: dict[str, str] = {"png": "png", "jpeg95": "jpg"}


def encode_optical(arr: np.ndarray, codec: OpticalCodec, png_compression: int = 3) -> bytes:
    """Encode ``uint8 (3,H,W)`` RGB as PNG (cv2, RGB->BGR) or JPEG q95 without chroma subsampling (PIL).

    Raises:
        ValueError: wrong shape/dtype or unknown codec.
        DataIntegrityError: the encoder failed.
    """
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[0] != 3:
        raise ValueError(f"optical tile must be uint8 (3,H,W), got {arr.dtype} {arr.shape}")
    hwc = np.ascontiguousarray(arr.transpose(1, 2, 0))
    if codec == "png":
        ok, buf = cv2.imencode(".png", hwc[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, int(png_compression)])
        if not ok:
            raise DataIntegrityError("cv2.imencode(.png) failed for an optical tile")
        return buf.tobytes()
    if codec == "jpeg95":
        from PIL import Image

        out = io.BytesIO()
        Image.fromarray(hwc, mode="RGB").save(out, format="JPEG", quality=95, subsampling=0)
        return out.getvalue()
    raise ValueError(f"unknown optical codec {codec!r}")


def encode_png_gray(arr: np.ndarray, png_compression: int = 3) -> bytes:
    """Encode a single-channel uint8 array ``(1,H,W)`` or ``(H,W)`` as PNG.

    Raises:
        ValueError: wrong shape/dtype. DataIntegrityError: encoder failure.
    """
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.dtype != np.uint8 or arr.ndim != 2:
        raise ValueError(f"gray tile must be uint8 (H,W) or (1,H,W), got {arr.dtype} {arr.shape}")
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(arr), [cv2.IMWRITE_PNG_COMPRESSION, int(png_compression)])
    if not ok:
        raise DataIntegrityError("cv2.imencode(.png) failed for a gray tile")
    return buf.tobytes()


def decode_image(data: bytes, name: str = "<bytes>") -> np.ndarray:
    """Decode PNG/JPEG bytes with cv2 (``IMREAD_UNCHANGED``); returns HxW or HxWxC (BGR order).

    Raises:
        DataIntegrityError: undecodable data.
    """
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise DataIntegrityError(f"cannot decode image {name}", context={"member": name})
    return img


def decode_optical(data: bytes, name: str = "<bytes>") -> np.ndarray:
    """Decode an optical tile to ``uint8 (3,H,W)`` RGB.

    Raises:
        DataIntegrityError: undecodable or not 3-channel.
    """
    img = decode_image(data, name)
    if img.ndim != 3 or img.shape[2] != 3:
        raise DataIntegrityError(f"{name}: expected a 3-channel image, got shape {img.shape}", context={"member": name})
    return np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))


def decode_gray(data: bytes, name: str = "<bytes>") -> np.ndarray:
    """Decode a single-channel tile to ``uint8 (H,W)``.

    Raises:
        DataIntegrityError: undecodable or not single-channel.
    """
    img = decode_image(data, name)
    if img.ndim != 2:
        raise DataIntegrityError(f"{name}: expected a 1-channel image, got shape {img.shape}", context={"member": name})
    return img
