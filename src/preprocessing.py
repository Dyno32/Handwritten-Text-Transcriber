"""Image preprocessing utilities for TrOCR handwritten OCR."""
from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image

ImageInput = Union[str, Path, Image.Image, np.ndarray]


def resize_and_pad(image: np.ndarray, target_size: int = 384) -> np.ndarray:
    """Resize an RGB image while preserving aspect ratio, then pad to square."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("Input image has invalid dimensions.")

    if height > width:
        new_height = target_size
        new_width = max(1, int(width * (target_size / height)))
    else:
        new_width = target_size
        new_height = max(1, int(height * (target_size / width)))

    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    pad_top = (target_size - new_height) // 2
    pad_left = (target_size - new_width) // 2
    canvas[pad_top : pad_top + new_height, pad_left : pad_left + new_width, :] = resized
    return canvas


def load_rgb_image(image: ImageInput) -> np.ndarray:
    """Load an image from a path, PIL image, or numpy array and return RGB numpy array."""
    if isinstance(image, (str, Path)):
        bgr = cv2.imread(str(image))
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {image}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))

    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        if image.ndim == 3 and image.shape[2] == 3:
            return image
        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    raise TypeError("Unsupported image input. Use path, PIL.Image, or numpy.ndarray.")
