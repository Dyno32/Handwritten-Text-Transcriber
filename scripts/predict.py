from __future__ import annotations

import argparse
from pathlib import Path

from src.model import TrOCROCR
from src.postprocess import normalize_spacing
from src.segmentation import separate_words


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TrOCR inference on an image.")
    parser.add_argument("--image", required=True, help="Path to input image.")
    parser.add_argument("--checkpoint", default="models/final_model.pth", help="Path to .pth checkpoint.")
    parser.add_argument("--segment", action="store_true", help="Split image into words before OCR.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for word crops/output files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = Path(args.checkpoint)
    ocr = TrOCROCR(checkpoint_path=checkpoint if checkpoint.exists() else None)

    if args.segment:
        word_paths = separate_words(args.image, Path(args.output_dir) / "word_crops")
        result = normalize_spacing(" ".join(ocr.predict(path) for path in word_paths)) if word_paths else ocr.predict(args.image)
    else:
        result = ocr.predict(args.image)

    print(result)


if __name__ == "__main__":
    main()
