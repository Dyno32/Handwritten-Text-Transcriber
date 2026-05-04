"""Dataset path utilities for IAM handwritten words data."""
from __future__ import annotations

from pathlib import Path


REQUIRED_METADATA = Path("ascii") / "words.txt"
REQUIRED_IMAGES = Path("words")


def is_iam_dataset_root(path: str | Path) -> bool:
    """Return True when path looks like an IAM words dataset root."""
    path = Path(path)
    return (path / REQUIRED_METADATA).exists() and (path / REQUIRED_IMAGES).exists()


def resolve_iam_data_path(data_path: str | Path = "data") -> Path:
    """Resolve common IAM dataset locations.

    Preferred layout:
        data/ascii/words.txt
        data/words/...

    Also supports:
        data/iam/ascii/words.txt
        data/raw/iam/ascii/words.txt
    """
    data_path = Path(data_path)

    if data_path.suffix.lower() == ".pth":
        raise ValueError(
            f"{data_path} is a model checkpoint, not a dataset folder. "
            "Put final_model.pth in models/final_model.pth and put training data in data/."
        )

    candidates = [
        data_path,
        data_path / "iam",
        data_path / "raw" / "iam",
    ]

    for candidate in candidates:
        if is_iam_dataset_root(candidate):
            return candidate

    searched = "\n".join(f"- {candidate}" for candidate in candidates)
    raise FileNotFoundError(
        "Could not find an IAM dataset folder. Expected ascii/words.txt and words/.\n"
        f"Searched:\n{searched}\n\n"
        "Recommended layout:\n"
        "data/ascii/words.txt\n"
        "data/words/..."
    )


def count_word_images(data_path: str | Path) -> int:
    """Count PNG word images under the IAM words directory."""
    data_path = Path(data_path)
    return sum(1 for _ in (data_path / REQUIRED_IMAGES).rglob("*.png"))
