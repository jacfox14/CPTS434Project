# scripts/generate.py
# Interactive inference: generate a Socratic question from a student answer.
# Run from project root: python scripts/generate.py

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

CHECKPOINT_PATH = "./checkpoints/best"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model     = T5ForConditionalGeneration.from_pretrained(CHECKPOINT_PATH).to(device)
tokenizer = T5Tokenizer.from_pretrained(CHECKPOINT_PATH)
model.eval()


def generate_question(
    answer_text: str,
    num_beams:  int = 4,
    max_length: int = 64,
) -> str:
    """Generate a single Socratic question from a student answer.

    Args:
        answer_text: The student's written answer.
        num_beams:   Beam search width (higher = better quality, slower).
        max_length:  Maximum tokens in the generated question.

    Returns:
        Generated question string.
    """
    input_text = "generate question: " + answer_text
    input_ids  = tokenizer(
        input_text, return_tensors="pt", truncation=True, max_length=512
    ).input_ids.to(device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            num_beams    = num_beams,
            max_length   = max_length,
            early_stopping = True,
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def generate_questions_batch(
    answer_texts: list[str],
    num_beams:    int = 4,
    max_length:   int = 64,
) -> list[str]:
    """Generate questions for a batch of student answers (used during evaluation).

    Args:
        answer_texts: List of student answer strings.
        num_beams:    Beam search width.
        max_length:   Maximum tokens in each generated question.

    Returns:
        List of generated question strings, same length as answer_texts.
    """
    input_texts = ["generate question: " + ans for ans in answer_texts]
    encoding    = tokenizer(
        input_texts,
        return_tensors = "pt",
        padding        = True,
        truncation     = True,
        max_length     = 512,
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **encoding,
            num_beams    = num_beams,
            max_length   = max_length,
            early_stopping = True,
        )
    return [tokenizer.decode(out, skip_special_tokens=True) for out in outputs]


# ── Interactive mode ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Socratic Question Generator (type 'quit' to exit)\n")
    while True:
        answer = input("Student answer: ").strip()
        if answer.lower() in ("quit", "exit", "q"):
            break
        if not answer:
            continue
        question = generate_question(answer)
        print(f"Generated question: {question}\n")
