from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional, Tuple

import streamlit as st
from PIL import Image

from src.model import TrOCROCR
from src.postprocess import normalize_spacing
from src.segmentation import separate_words


# -----------------------------
# Page setup
# -----------------------------
st.set_page_config(
    page_title="Handwritten OCR - TrOCR",
    page_icon="📝",
    layout="centered",
)

st.title("Handwritten OCR with TrOCR")
st.write(
    "Upload a handwritten word, line, or page image and extract text using your "
    "fine-tuned TrOCR model."
)


# -----------------------------
# Helpers
# -----------------------------
def get_checkpoint_stamp(path: str) -> Optional[Tuple[int, int]]:
    """
    Returns a small fingerprint of the checkpoint file.

    This helps Streamlit reload the model if final_model.pth changes
    but the path stays the same.
    """
    path = path.strip()

    if not path:
        return None

    checkpoint = Path(path)

    if not checkpoint.exists():
        return None

    stat = checkpoint.stat()
    return stat.st_size, int(stat.st_mtime)


@st.cache_resource(show_spinner="Loading TrOCR model...")
def load_ocr_model(path: str, checkpoint_stamp: Optional[Tuple[int, int]]) -> TrOCROCR:
    """
    Load TrOCR model once and cache it.

    checkpoint_stamp is included only to force cache refresh when the model file changes.
    """
    path = path.strip()

    if path:
        checkpoint = Path(path)

        if checkpoint.exists():
            print(f"Loading OCR model with checkpoint: {checkpoint}")
            return TrOCROCR(checkpoint_path=checkpoint)

        print(f"Checkpoint not found at {path}. Loading base TrOCR model.")

    return TrOCROCR(checkpoint_path=None)


def run_direct_ocr(
    ocr: TrOCROCR,
    image_path: Path,
    max_length: int,
    num_beams: int,
) -> str:
    """Run OCR directly on the uploaded image."""
    return ocr.predict(
        image_path,
        max_length=max_length,
        num_beams=num_beams,
    )


def run_segmented_ocr(
    ocr: TrOCROCR,
    image_path: Path,
    output_dir: Path,
    max_length: int,
    num_beams: int,
) -> tuple[str, list[Path]]:
    """
    Split image into word crops, run OCR on every crop, then join predictions.
    Requires Tesseract.
    """
    word_paths = separate_words(image_path, output_dir)

    if not word_paths:
        return "", []

    predictions: list[str] = []

    for word_path in word_paths:
        prediction = ocr.predict(
            word_path,
            max_length=max_length,
            num_beams=num_beams,
        )
        predictions.append(prediction)

    text = normalize_spacing(" ".join(predictions))
    return text, word_paths


# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.header("Model settings")

    checkpoint_path = st.text_input(
        "Checkpoint path",
        value="models/final_model.pth",
        help="Place your trained .pth file in the models folder.",
    )

    checkpoint = Path(checkpoint_path.strip()) if checkpoint_path.strip() else None

    if checkpoint and checkpoint.exists():
        st.success(f"Model found: {checkpoint}")
    elif checkpoint_path.strip():
        st.error(f"Model not found: {checkpoint_path}")
    else:
        st.warning("No checkpoint path provided. The app will use the base TrOCR model.")

    use_segmentation = st.checkbox(
        "Split full image into words first",
        value=False,
        help=(
            "Use this only for full-page or multi-word images. "
            "It requires Tesseract OCR installed on your system."
        ),
    )

    max_length = st.slider(
        "Max generated length",
        min_value=16,
        max_value=128,
        value=64,
        step=8,
    )

    num_beams = st.slider(
        "Beam search width",
        min_value=1,
        max_value=8,
        value=4,
        step=1,
    )

    debug_mode = st.checkbox(
        "Show debug info",
        value=True,
        help="Shows raw model output and image details.",
    )

    if st.button("Clear model cache"):
        st.cache_resource.clear()
        st.success("Model cache cleared. Run OCR again to reload the model.")


# -----------------------------
# Upload image
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload image",
    type=["png", "jpg", "jpeg", "bmp", "webp"],
)

if uploaded_file is None:
    st.info("Upload an image to start.")
    st.stop()


image = Image.open(uploaded_file).convert("RGB")

st.image(
    image,
    caption="Uploaded image",
    width="stretch",
)

if debug_mode:
    st.write("Image details:")
    st.write(
        {
            "filename": uploaded_file.name,
            "mode": image.mode,
            "size": image.size,
        }
    )


# -----------------------------
# OCR action
# -----------------------------
if st.button("Run OCR", type="primary"):
    checkpoint_stamp = get_checkpoint_stamp(checkpoint_path)

    ocr = load_ocr_model(
        checkpoint_path,
        checkpoint_stamp,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        input_path = tmpdir_path / uploaded_file.name

        image.save(input_path)

        result = ""
        word_paths: list[Path] = []

        with st.spinner("Running OCR..."):
            if use_segmentation:
                try:
                    result, word_paths = run_segmented_ocr(
                        ocr=ocr,
                        image_path=input_path,
                        output_dir=tmpdir_path / "word_crops",
                        max_length=max_length,
                        num_beams=num_beams,
                    )

                    if not word_paths:
                        st.warning(
                            "No word crops detected. Falling back to direct OCR on the full image."
                        )
                        result = run_direct_ocr(
                            ocr=ocr,
                            image_path=input_path,
                            max_length=max_length,
                            num_beams=num_beams,
                        )

                except Exception as exc:
                    st.warning(f"Word segmentation failed: {exc}")
                    st.info(
                        "Install Tesseract OCR or keep segmentation turned off. "
                        "Falling back to direct OCR."
                    )

                    result = run_direct_ocr(
                        ocr=ocr,
                        image_path=input_path,
                        max_length=max_length,
                        num_beams=num_beams,
                    )

            else:
                result = run_direct_ocr(
                    ocr=ocr,
                    image_path=input_path,
                    max_length=max_length,
                    num_beams=num_beams,
                )

        # -----------------------------
        # Output
        # -----------------------------
        st.subheader("Extracted text")

        if debug_mode:
            st.write("Raw OCR output:")
            st.code(repr(result), language="python")

        cleaned_result = normalize_spacing(result)

        if not cleaned_result.strip():
            st.error("The model returned empty text.")

            st.info(
                "Try these checks:\n\n"
                "1. Upload one cropped handwritten word first, not a full page.\n"
                "2. Keep segmentation OFF unless Tesseract is installed.\n"
                "3. Set Beam search width to 1 and Max generated length to 32 for testing.\n"
                "4. Check the terminal for checkpoint loading messages.\n"
                "5. If many checkpoint keys are missing or unexpected, final_model.pth may not match this TrOCR architecture."
            )

        else:
            st.success("OCR completed.")
            st.text_area(
                "OCR output",
                value=cleaned_result,
                height=160,
            )

            st.download_button(
                "Download text",
                data=cleaned_result,
                file_name="ocr_output.txt",
                mime="text/plain",
            )

        if use_segmentation and word_paths:
            with st.expander("Detected word crops"):
                st.write(f"Detected {len(word_paths)} word crops.")
                st.image(
                    [str(path) for path in word_paths[:20]],
                    width=120,
                )

                if len(word_paths) > 20:
                    st.caption("Showing first 20 crops only.")