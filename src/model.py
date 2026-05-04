from __future__ import annotations

from pathlib import Path
from typing import Any, Union

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


MODEL_NAME = "microsoft/trocr-base-handwritten"


class TrOCROCR:
    def __init__(self, checkpoint_path: Union[str, Path, None] = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Use Any because Hugging Face dynamic methods confuse Pylance.
        self.processor: Any = TrOCRProcessor.from_pretrained(MODEL_NAME)
        self.model: Any = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)

        # Same config style as your notebook/training script.
        self.model.config.decoder_start_token_id = self.processor.tokenizer.bos_token_id
        self.model.config.pad_token_id = self.processor.tokenizer.pad_token_id

        if checkpoint_path is not None:
            checkpoint_path = Path(checkpoint_path)

            if checkpoint_path.exists():
                print(f"Checkpoint found: {checkpoint_path}")
                self.load_checkpoint(checkpoint_path)
            else:
                print(f"Checkpoint not found: {checkpoint_path}")
                print("Using base TrOCR model only.")

        self.model.to(self.device)
        self.model.eval()

    def load_checkpoint(self, checkpoint_path: Path) -> None:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
        )

        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        missing_keys, unexpected_keys = self.model.load_state_dict(
            state_dict,
            strict=False,
        )

        print(f"Loaded checkpoint from: {checkpoint_path}")
        print(f"Missing keys: {len(missing_keys)}")
        print(f"Unexpected keys: {len(unexpected_keys)}")

    @staticmethod
    def resize_and_pad(img: np.ndarray, target_size: int = 384) -> np.ndarray:
        h, w = img.shape[:2]

        if h <= 0 or w <= 0:
            raise ValueError("Image has invalid dimensions.")

        if h > w:
            new_h = target_size
            new_w = int(w * (target_size / h))
        else:
            new_w = target_size
            new_h = int(h * (target_size / w))

        resized = cv2.resize(
            img,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA,
        )

        canvas = np.zeros(
            (target_size, target_size, 3),
            dtype=np.uint8,
        )

        pad_h = (target_size - new_h) // 2
        pad_w = (target_size - new_w) // 2

        canvas[
            pad_h : pad_h + new_h,
            pad_w : pad_w + new_w,
            :
        ] = resized

        return canvas

    def load_image(self, image_input: Union[str, Path, Image.Image]) -> np.ndarray:
        if isinstance(image_input, Image.Image):
            return np.array(image_input.convert("RGB"))

        image_path = Path(image_input)
        img_bgr = cv2.imread(str(image_path))

        if img_bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return img_rgb

    def predict(
        self,
        image_input: Union[str, Path, Image.Image],
        max_length: int = 64,
        num_beams: int = 4,
    ) -> str:
        img_rgb = self.load_image(image_input)

        preprocessed_img = self.resize_and_pad(
            img_rgb,
            target_size=384,
        )

        pixel_values = self.processor(
            preprocessed_img,
            return_tensors="pt",
            do_rescale=True,
        ).pixel_values

        pixel_values = pixel_values.to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                pixel_values,
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=True,
            )

        predicted_text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )[0]

        print("Predicted Text:", repr(predicted_text))

        return predicted_text.strip()