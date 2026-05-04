from __future__ import annotations

import argparse
from pathlib import Path

from src.dataset import count_word_images, resolve_iam_data_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify IAM dataset layout before training.")
    parser.add_argument(
        "--data-path",
        default="data",
        help="Dataset folder. Default: data. Expected: ascii/words.txt and words/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        data_path = resolve_iam_data_path(args.data_path)
    except Exception as exc:
        raise SystemExit(str(exc)) from exc

    words_txt = data_path / "ascii" / "words.txt"
    words_dir = data_path / "words"
    image_count = count_word_images(data_path)

    if image_count == 0:
        raise SystemExit(f"No PNG word images found under: {words_dir}")

    print("Dataset looks valid.")
    print(f"Dataset root: {data_path}")
    print(f"Metadata file: {words_txt}")
    print(f"PNG images found: {image_count}")


if __name__ == "__main__":
    main()
