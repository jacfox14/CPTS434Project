# scripts/generate.py
# Inference: generate a Socratic question from a student answer.
# Run from project root: python scripts/generate.py

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer
from tqdm.auto import tqdm

DEFAULT_CHECKPOINT_PATH = os.environ.get("CHECKPOINT_PATH", "./checkpoints/best")

_model = None
_tokenizer = None
_device = None


def _resolve_device(device: str | None = None) -> str:
    if device is not None:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(
    checkpoint_path: str | None = None,
    device: str | None = None,
):
    """Load (or reload) the T5 checkpoint into module-level globals.

    Returns (model, tokenizer, device). Safe to call multiple times.
    """
    global _model, _tokenizer, _device
    path = checkpoint_path or DEFAULT_CHECKPOINT_PATH
    _device = _resolve_device(device)
    _model = T5ForConditionalGeneration.from_pretrained(path).to(_device)
    _tokenizer = T5Tokenizer.from_pretrained(path)
    _model.eval()
    return _model, _tokenizer, _device


def _ensure_loaded():
    if _model is None:
        load_model()


def generate_question(
    answer_text: str,
    num_beams:  int = 4,
    max_length: int = 64,
) -> str:
    """Generate a single Socratic question from a student answer."""
    _ensure_loaded()
    input_text = "generate question: " + answer_text
    input_ids  = _tokenizer(
        input_text, return_tensors="pt", truncation=True, max_length=512
    ).input_ids.to(_device)

    with torch.no_grad():
        outputs = _model.generate(
            input_ids,
            num_beams      = num_beams,
            max_length     = max_length,
            early_stopping = True,
        )
    return _tokenizer.decode(outputs[0], skip_special_tokens=True)


def generate_questions_batch(
    answer_texts: list[str],
    num_beams:    int  = 4,
    max_length:   int  = 64,
    batch_size:   int  = 16,
    show_progress: bool = True,
) -> list[str]:
    """Generate questions for a list of answers, chunked to avoid OOM.

    Args:
        answer_texts: list of student answer strings.
        num_beams:    beam search width.
        max_length:   max output tokens.
        batch_size:   number of examples per forward pass.
        show_progress: render a tqdm bar (set False in non-interactive logs).

    Returns:
        List of generated questions, same length as answer_texts.
    """
    _ensure_loaded()

    results: list[str] = []
    iterator = range(0, len(answer_texts), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="T5 generate", unit="batch")

    for start in iterator:
        chunk = answer_texts[start : start + batch_size]
        input_texts = ["generate question: " + ans for ans in chunk]
        encoding = _tokenizer(
            input_texts,
            return_tensors = "pt",
            padding        = True,
            truncation     = True,
            max_length     = 512,
        ).to(_device)

        with torch.no_grad():
            outputs = _model.generate(
                **encoding,
                num_beams      = num_beams,
                max_length     = max_length,
                early_stopping = True,
            )
        results.extend(
            _tokenizer.decode(out, skip_special_tokens=True) for out in outputs
        )
    return results


# ── Interactive mode ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    load_model()
    print(f"Using device: {_device}")
    print("Socratic Question Generator (type 'quit' to exit)\n")
    while True:
        answer = input("Student answer: ").strip()
        if answer.lower() in ("quit", "exit", "q"):
            break
        if not answer:
            continue
        question = generate_question(answer)
        print(f"Generated question: {question}\n")
