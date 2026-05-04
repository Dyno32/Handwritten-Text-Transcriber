from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image


def separate_words(
    image_path: Union[str, Path],
    output_dir: Union[str, Path],
    min_width: int = 12,
    min_height: int = 10,
    padding: int = 10,
) -> list[Path]:
    """
    Segment handwritten words using OpenCV only.

    No Tesseract required.

    This detects dark handwriting regions, groups nearby characters into word-like crops,
    saves each crop, and returns crop paths sorted top-to-bottom and left-to-right.
    """
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    original = Image.open(image_path).convert("RGB")
    original_width, original_height = original.size

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Remove light noise and improve contrast
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # Convert handwriting to white on black background
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        35,
        15,
    )

    # Connect letters into word-like regions
    # Increase kernel width if words are being split into letters.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (18, 5))
    dilated = cv2.dilate(binary, kernel, iterations=1)

    contours, _ = cv2.findContours(
        dilated,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    boxes: list[tuple[int, int, int, int]] = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        if w < min_width or h < min_height:
            continue

        # Ignore huge boxes that are probably page borders/noise
        if w > original_width * 0.95 and h > original_height * 0.95:
            continue

        left = max(0, x - padding)
        top = max(0, y - padding)
        right = min(original_width, x + w + padding)
        bottom = min(original_height, y + h + padding)

        boxes.append((left, top, right, bottom))

    # Sort top-to-bottom, then left-to-right
    boxes = sorted(boxes, key=lambda box: (box[1] // 40, box[0]))

    crop_paths: list[Path] = []

    for index, box in enumerate(boxes):
        crop = original.crop(box)
        crop_path = output_dir / f"word_{index:04d}.png"
        crop.save(crop_path)
        crop_paths.append(crop_path)

    return crop_paths