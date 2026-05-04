from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from jiwer import cer, wer
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from src.dataset import resolve_iam_data_path


class IAMTextDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, data_path: str | Path, processor: TrOCRProcessor, target_size: int = 384):
        self.dataframe = dataframe.reset_index(drop=True)
        self.data_path = Path(data_path)
        self.processor = processor
        self.target_size = target_size
        self.valid_indices = self._prevalidate_indices()

    def _image_path(self, img_id: str) -> Path:
        parts = img_id.split("-")
        return self.data_path / "words" / parts[0] / f"{parts[0]}-{parts[1]}" / f"{img_id}.png"

    def _prevalidate_indices(self) -> list[int]:
        return [idx for idx in range(len(self.dataframe)) if self._image_path(self.dataframe.loc[idx, "id"]).exists()]

    def __len__(self) -> int:
        return len(self.valid_indices)

    @staticmethod
    def resize_and_pad(img: np.ndarray, target_size: int = 384) -> np.ndarray:
        h, w = img.shape[:2]
        if h > w:
            new_h = target_size
            new_w = int(w * (target_size / h))
        else:
            new_w = target_size
            new_h = int(h * (target_size / w))
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
        pad_h = (target_size - new_h) // 2
        pad_w = (target_size - new_w) // 2
        canvas[pad_h : pad_h + new_h, pad_w : pad_w + new_w, :] = resized
        return canvas

    def __getitem__(self, index: int) -> dict:
        actual_idx = self.valid_indices[index]
        img_path = self._image_path(self.dataframe.loc[actual_idx, "id"])
        img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        img = self.resize_and_pad(img, self.target_size)
        pixel_values = self.processor(img, return_tensors="pt", do_rescale=True).pixel_values.squeeze()
        text = str(self.dataframe.loc[actual_idx, "transcription"]).strip()
        return {"pixel_values": pixel_values, "text": text}


def load_metadata(data_path: str | Path) -> pd.DataFrame:
    metadata = pd.read_csv(
        Path(data_path) / "ascii" / "words.txt",
        sep=r"\s+",
        header=None,
        skiprows=18,
        names=["id", "status", "x1", "y1", "x2", "y2", "gray_level", "tag", "transcription"],
        on_bad_lines="skip",
        quotechar='"',
        engine="python",
    )
    return metadata[metadata["status"] == "ok"][["id", "transcription"]].dropna()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained TrOCR model on IAM data.")
    parser.add_argument("--data-path", default="data", help="Dataset folder. Default: data. Expected: ascii/words.txt and words/.")
    parser.add_argument("--checkpoint", default="models/final_model.pth")
    parser.add_argument("--subset-frac", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        data_path = resolve_iam_data_path(args.data_path)
    except Exception as exc:
        raise SystemExit(str(exc)) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dataset root: {data_path}")
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    valid_data = load_metadata(data_path)
    subset_df = valid_data.groupby("transcription", group_keys=False).apply(
        lambda x: x.sample(frac=args.subset_frac, random_state=42)
    ).reset_index(drop=True)
    _, test_df = train_test_split(subset_df, test_size=0.2, random_state=42)
    test_dataset = IAMTextDataset(test_df, data_path, processor)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            pixel_values = batch["pixel_values"].to(device)
            generated_ids = model.generate(pixel_values, max_length=64, num_beams=4, early_stopping=True)
            all_preds.extend([pred.strip() or "[EMPTY]" for pred in processor.batch_decode(generated_ids, skip_special_tokens=True)])
            all_labels.extend([str(label).strip() or "[EMPTY]" for label in batch["text"]])

    print(f"WER: {wer(all_labels, all_preds) * 100:.2f}%")
    print(f"CER: {cer(all_labels, all_preds) * 100:.2f}%")
    print("\nSample predictions:")
    for pred, label in list(zip(all_preds, all_labels))[:5]:
        print(f"Prediction: {pred}")
        print(f"Ground truth: {label}")
        print("-" * 40)


if __name__ == "__main__":
    main()
