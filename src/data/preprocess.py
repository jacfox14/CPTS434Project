# src/data/preprocess.py
# Preprocessing smoke test and utility helpers for dataset validation.

import sys
import os

# Allow running from project root: python src/data/preprocess.py
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


def run_smoke_test(save_path: "str | None" = None) -> bool:
    """Load, preprocess, and validate one batch from the pipeline.

    Args:
        save_path: If provided, processed splits are saved here.
                   Pass None to skip saving (faster for smoke testing).

    Returns:
        True if all assertions pass, raises AssertionError otherwise.
    """
    from src.data.dataset import load_and_preprocess

    print("=" * 60)
    print("Running preprocessing smoke test...")
    print("=" * 60)

    splits, tokenizer = load_and_preprocess(save_path=save_path)
    sample = splits["train"][0]

    # ── Field presence ────────────────────────────────────────────────────────
    assert "input_ids"      in sample, "FAIL: Missing input_ids"
    assert "attention_mask" in sample, "FAIL: Missing attention_mask"
    assert "labels"         in sample, "FAIL: Missing labels"
    print("  [PASS] All expected fields present (input_ids, attention_mask, labels)")

    # ── Padding token replaced with -100 in labels ────────────────────────────
    pad_ids_remaining = [tok for tok in sample["labels"]
                         if tok == tokenizer.pad_token_id]
    assert len(pad_ids_remaining) == 0, (
        f"FAIL: {len(pad_ids_remaining)} pad tokens not replaced with -100"
    )
    print("  [PASS] All padding tokens in labels replaced with -100")

    # ── Input length respected ────────────────────────────────────────────────
    input_len = len(sample["input_ids"])
    assert input_len <= 512, f"FAIL: input_ids length {input_len} exceeds 512"
    print(f"  [PASS] input_ids length = {input_len} (<= 512)")

    # ── Labels length respected ───────────────────────────────────────────────
    labels_len = len(sample["labels"])
    assert labels_len <= 128, f"FAIL: labels length {labels_len} exceeds 128"
    print(f"  [PASS] labels length = {labels_len} (<= 128)")

    # ── Decode and sanity-check one sample ───────────────────────────────────
    input_text = tokenizer.decode(sample["input_ids"], skip_special_tokens=True)
    label_ids  = [tok for tok in sample["labels"] if tok != -100]
    label_text = tokenizer.decode(label_ids, skip_special_tokens=True)

    assert input_text.startswith("generate question:"), (
        f"FAIL: task prefix missing from decoded input: {input_text[:60]}"
    )
    assert len(label_text.strip()) > 0, "FAIL: decoded label is empty"
    print(f"  [PASS] Decoded input  : {input_text[:80]}")
    print(f"  [PASS] Decoded label  : {label_text}")

    # ── Split sizes are non-empty ─────────────────────────────────────────────
    for split_name in ("train", "validation", "test"):
        size = len(splits[split_name])
        assert size > 0, f"FAIL: '{split_name}' split is empty"
        print(f"  [PASS] {split_name!r} split has {size:,} examples")

    print("=" * 60)
    print("Smoke test PASSED")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = run_smoke_test(save_path=None)
    sys.exit(0 if success else 1)
