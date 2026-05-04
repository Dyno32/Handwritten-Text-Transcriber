"""Optional OCR post-processing helpers."""
from __future__ import annotations


def normalize_spacing(text: str) -> str:
    """Collapse extra spaces from OCR output."""
    return " ".join(text.split())


def correct_with_llama_cpp(ocr_text: str, gguf_model_path: str) -> str:
    """Optionally correct OCR text with a local llama.cpp GGUF model.

    Install llama-cpp-python separately if you want to use this. It is intentionally
    not part of the default app path because it is heavy and requires a local model.
    """
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise ImportError("Install llama-cpp-python to use LLaMA correction.") from exc

    llm = Llama(model_path=gguf_model_path, n_ctx=512, n_threads=4)
    prompt = f"""
You are an expert OCR correction system. Correct spelling and grammar while preserving the original meaning.
Return only the corrected text.

OCR Text: {ocr_text}

Corrected Text:
"""
    response = llm(prompt, max_tokens=512, temperature=0.3, top_p=0.9, stop=["\n\n"])
    return response["choices"][0]["text"].strip()
