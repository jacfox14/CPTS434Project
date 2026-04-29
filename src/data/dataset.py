# src/data/dataset.py
# Loads SQuAD v2, filters, tokenizes, and splits into train/val/test.

import os
import random
import numpy as np
from datasets import load_dataset, DatasetDict
from transformers import T5Tokenizer

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── Constants ─────────────────────────────────────────────────────────────────
TASK_PREFIX       = "generate question: "
MIN_ANSWER_WORDS  = 3     # filter out very short / empty answers
MAX_INPUT_LEN     = 512   # T5's context window
MAX_TARGET_LEN    = 128   # max generated question length


def filter_examples(example: dict) -> bool:
    """Return True if the example should be kept.

    Removes:
      - Unanswerable examples (SQuAD v2 has ~50k of these)
      - Answers shorter than MIN_ANSWER_WORDS
      - Examples with an empty question string
    """
    answers = example["answers"]["text"]
    if not answers:                               # unanswerable (SQuAD v2)
        return False
    answer_text = answers[0].strip()
    if len(answer_text.split()) < MIN_ANSWER_WORDS:
        return False
    if not example["question"].strip():           # empty question
        return False
    return True


def load_and_preprocess(
    tokenizer_name:    str = "t5-small",
    max_input_length:  int = MAX_INPUT_LEN,
    max_target_length: int = MAX_TARGET_LEN,
    val_ratio:         float = 0.1,
    save_path:         str | None = "./data/processed",
) -> tuple[DatasetDict, T5Tokenizer]:
    """Load SQuAD v2, filter, tokenize, and split into train/val/test.

    Args:
        tokenizer_name:    Hugging Face model ID for the tokenizer.
        max_input_length:  Maximum token length for model inputs.
        max_target_length: Maximum token length for label sequences.
        val_ratio:         Fraction of training data to use as validation.
        save_path:         Directory to save processed splits, or None to skip.

    Returns:
        splits    - DatasetDict with keys 'train', 'validation', 'test'
        tokenizer - T5Tokenizer instance (needed for decoding later)
    """
    # ── Load tokenizer once — NOT inside the map function ────────────────────
    tokenizer = T5Tokenizer.from_pretrained(tokenizer_name)

    # ── Load raw data ─────────────────────────────────────────────────────────
    print("Loading SQuAD v2...")
    raw = load_dataset("squad_v2")

    # ── Filter unanswerable and short-answer examples ─────────────────────────
    raw_train = raw["train"].filter(filter_examples)
    raw_val   = raw["validation"].filter(filter_examples)
    print(f"After filtering - train: {len(raw_train):,}  val: {len(raw_val):,}")

    # ── Tokenization ─────────────────────────────────────────────────────────
    def preprocess(examples: dict) -> dict:
        # In batched mode, examples["answers"]["text"] is a list of lists -
        # one list of valid answer strings per example.
        # SQuAD provides multiple valid answers per question; we take the first [0].
        # Unanswerable questions (SQuAD v2) have an empty list; we fall back to "".
        answers = examples["answers"]["text"]
        inputs  = [TASK_PREFIX + (a[0] if a else "") for a in answers]
        targets = examples["question"]

        model_inputs = tokenizer(
            inputs,
            max_length=max_input_length,
            truncation=True,
            padding="max_length",
        )

        # text_target= is the correct kwarg in transformers >= 4.40
        # (as_target_tokenizer() was deprecated and removed in v5)
        labels = tokenizer(
            text_target=targets,
            max_length=max_target_length,
            truncation=True,
            padding="max_length",
        )

        # Replace pad token ID in labels with -100 so cross-entropy ignores them
        labels["input_ids"] = [
            [(tok if tok != tokenizer.pad_token_id else -100) for tok in label]
            for label in labels["input_ids"]
        ]
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    print("Tokenizing training split...")
    tokenized_train = raw_train.map(
        preprocess,
        batched=True,
        batch_size=256,
        remove_columns=raw_train.column_names,
    )

    print("Tokenizing test split...")
    tokenized_test = raw_val.map(
        preprocess,
        batched=True,
        batch_size=256,
        remove_columns=raw_val.column_names,
    )

    # ── Train / Validation split ──────────────────────────────────────────────
    print(f"Splitting training set (val_ratio={val_ratio})...")
    split = tokenized_train.train_test_split(test_size=val_ratio, seed=SEED)

    splits = DatasetDict({
        "train":      split["train"],
        "validation": split["test"],
        "test":       tokenized_test,   # SQuAD val split used as held-out test
    })

    print(
        f"Split sizes - "
        f"train: {len(splits['train']):,}  "
        f"val: {len(splits['validation']):,}  "
        f"test: {len(splits['test']):,}"
    )

    # ── Optional: save to disk ────────────────────────────────────────────────
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        splits.save_to_disk(save_path)
        print(f"Saved processed splits to {save_path}")

    return splits, tokenizer
