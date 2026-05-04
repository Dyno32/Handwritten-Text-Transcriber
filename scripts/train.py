from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from jiwer import cer, wer
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AdamW, TrOCRProcessor, VisionEncoderDecoderModel, get_linear_schedule_with_warmup

from src.dataset import resolve_iam_data_path


class IAMDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, data_path: str | Path, processor: TrOCRProcessor, target_size: int = 384):
        self.dataframe = dataframe.reset_index(drop=True)
        self.data_path = Path(data_path)
        self.processor = processor
        self.target_size = target_size
        self.valid_indices = self._prevalidate_indices()

    def __len__(self) -> int:
        return len(self.valid_indices)

    def _image_path(self, img_id: str) -> Path:
        parts = img_id.split("-")
        subfolder = f"{parts[0]}-{parts[1]}"
        return self.data_path / "words" / parts[0] / subfolder / f"{img_id}.png"

    def _prevalidate_indices(self) -> list[int]:
        valid_indices = []
        for idx in tqdm(range(len(self.dataframe)), desc="Validating images"):
            img_path = self._image_path(self.dataframe.loc[idx, "id"])
            if img_path.exists() and cv2.imread(str(img_path)) is not None:
                valid_indices.append(idx)
        return valid_indices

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

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        actual_idx = self.valid_indices[index]
        img_path = self._image_path(self.dataframe.loc[actual_idx, "id"])
        img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        img = self.resize_and_pad(img, self.target_size)

        pixel_values = self.processor(img, return_tensors="pt", do_rescale=True).pixel_values.squeeze()
        text = str(self.dataframe.loc[actual_idx, "transcription"]).strip()
        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            max_length=64,
            return_tensors="pt",
            truncation=True,
        ).input_ids.squeeze()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        return {"pixel_values": pixel_values, "labels": labels}


def load_metadata(data_path: str | Path) -> pd.DataFrame:
    data_path = Path(data_path)
    metadata = pd.read_csv(
        data_path / "ascii" / "words.txt",
        sep=r"\s+",
        header=None,
        skiprows=18,
        names=["id", "status", "x1", "y1", "x2", "y2", "gray_level", "tag", "transcription"],
        on_bad_lines="skip",
        quotechar='"',
        engine="python",
    )
    return metadata[metadata["status"] == "ok"][["id", "transcription"]].dropna()


def save_checkpoint(epoch: int, model, optimizer, best_val_loss: float, checkpoint_dir: Path, is_best: bool = False) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch + 1,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
    }
    torch.save(state, checkpoint_dir / "latest_checkpoint.pth")
    if is_best:
        torch.save(state, checkpoint_dir / "best_checkpoint.pth")

    for checkpoint_file in glob.glob(str(checkpoint_dir / "*.pth")):
        filename = os.path.basename(checkpoint_file)
        if filename not in {"latest_checkpoint.pth", "best_checkpoint.pth"}:
            os.remove(checkpoint_file)


def load_checkpoint(model, optimizer, path: Path):
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["epoch"], checkpoint["best_val_loss"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune TrOCR on the IAM handwritten words dataset.")
    parser.add_argument("--data-path", default="data", help="Dataset folder. Default: data. Expected: ascii/words.txt and words/.")
    parser.add_argument("--output-path", default="models", help="Where checkpoints and final model are saved.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--subset-frac", type=float, default=0.2, help="Fraction per transcription to train on.")
    parser.add_argument("--patience", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_path)
    try:
        data_path = resolve_iam_data_path(args.data_path)
    except Exception as exc:
        raise SystemExit(str(exc)) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dataset root: {data_path}")
    print(f"Device: {device}")

    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")
    model.config.decoder_start_token_id = processor.tokenizer.bos_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.to(device)

    valid_data = load_metadata(data_path)
    subset_df = valid_data.groupby("transcription", group_keys=False).apply(
        lambda x: x.sample(frac=args.subset_frac, random_state=42)
    ).reset_index(drop=True)
    train_df, val_df = train_test_split(subset_df, test_size=0.2, random_state=42)

    train_dataset = IAMDataset(train_df, data_path, processor)
    val_dataset = IAMDataset(val_df, data_path, processor)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.val_batch_size, shuffle=False, num_workers=4)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=100,
        num_training_steps=max(1, len(train_loader) * args.epochs),
    )

    start_epoch = 0
    best_val_loss = float("inf")
    no_improvement_count = 0
    latest_checkpoint = output_path / "latest_checkpoint.pth"
    if latest_checkpoint.exists():
        start_epoch, best_val_loss = load_checkpoint(model, optimizer, latest_checkpoint)
        print(f"Resuming from epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_train_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Training epoch {epoch + 1}"):
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            loss = model(pixel_values=pixel_values, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_train_loss += loss.item()

        model.eval()
        total_val_loss = 0.0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Validation epoch {epoch + 1}"):
                pixel_values = batch["pixel_values"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                outputs = model(pixel_values=pixel_values, labels=labels)
                total_val_loss += outputs.loss.item()
                generated_ids = model.generate(pixel_values, max_length=64, early_stopping=True, num_beams=4)
                preds = processor.batch_decode(generated_ids, skip_special_tokens=True)
                label_ids = labels.clone()
                label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
                texts = processor.batch_decode(label_ids, skip_special_tokens=True)
                all_preds.extend([pred.strip() or "[EMPTY]" for pred in preds])
                all_labels.extend([text.strip() or "[EMPTY]" for text in texts])

        train_loss = total_train_loss / max(1, len(train_loader))
        val_loss = total_val_loss / max(1, len(val_loader))
        val_cer = cer(all_labels, all_preds)
        val_wer = wer(all_labels, all_preds)
        print(f"Epoch {epoch + 1}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} CER={val_cer:.4f} WER={val_wer:.4f}")

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        save_checkpoint(epoch, model, optimizer, best_val_loss, output_path, is_best=is_best)
        if no_improvement_count >= args.patience:
            print("Early stopping triggered.")
            best_checkpoint = torch.load(output_path / "best_checkpoint.pth", map_location=device)
            model.load_state_dict(best_checkpoint["state_dict"])
            break

    torch.save(model.state_dict(), output_path / "final_model.pth")
    print(f"Saved final model to {output_path / 'final_model.pth'}")


if __name__ == "__main__":
    main()
