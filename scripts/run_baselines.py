# scripts/run_baselines.py
# First-pass comparison: runs both baselines on 200 test examples and saves
# raw outputs to results/baseline_outputs.json for evaluation in Milestone 5+.
# Run from project root: python scripts/run_baselines.py

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from datasets import load_dataset
from src.models.template_baseline  import generate_template_questions_batch
from src.models.retrieval_baseline import RetrievalBaseline
from src.utils.helpers             import ensure_dir, save_json

POOL_PATH       = "./data/custom/question_pool_expanded.json"
POOL_FALLBACK   = "./data/custom/question_pool_seed.json"   # written if expanded not found
OUTPUT_PATH     = "./results/baseline_outputs.json"
N_EXAMPLES      = 200


def _load_pool() -> RetrievalBaseline:
    """Load the retrieval baseline from the expanded pool, or seed pool if unavailable."""
    if os.path.exists(POOL_PATH):
        print(f"Loading expanded pool from {POOL_PATH}...")
        return RetrievalBaseline.load_pool(POOL_PATH)

    print(f"Expanded pool not found at {POOL_PATH}.")
    print("Run 'python scripts/build_question_pool.py' first for a larger pool.")
    print("Falling back to default seed pool for now...")

    # Save the default seed pool so the path is available for later steps
    ensure_dir(os.path.dirname(POOL_FALLBACK))
    baseline = RetrievalBaseline()   # uses DEFAULT_QUESTION_POOL
    baseline.save_pool(POOL_FALLBACK)
    return baseline


def main() -> None:
    ensure_dir(os.path.dirname(OUTPUT_PATH))

    # ── Load raw test examples (baselines need plain text) ────────────────────
    print("Loading SQuAD v2 validation split...")
    raw      = load_dataset("squad_v2")
    # Load raw SQuAD dataset directly; baselines operate on text, not tokenized IDs
    raw_test = [ex for ex in raw["validation"] if ex["answers"]["text"]][:N_EXAMPLES]

    answer_texts = [ex["answers"]["text"][0] for ex in raw_test]
    reference_qs = [ex["question"]           for ex in raw_test]
    print(f"Loaded {len(answer_texts)} examples.")

    # ── Template baseline ─────────────────────────────────────────────────────
    print("\nRunning template baseline...")
    template_qs = generate_template_questions_batch(answer_texts)
    print(f"  Generated {len(template_qs)} questions.")

    # ── Retrieval baseline ────────────────────────────────────────────────────
    print("\nRunning retrieval baseline...")
    retrieval    = _load_pool()
    retrieved_qs = retrieval.retrieve_batch(answer_texts)
    print(f"  Retrieved {len(retrieved_qs)} questions.")

    # ── Save outputs ──────────────────────────────────────────────────────────
    outputs = {
        "n_examples":  len(answer_texts),
        "answers":     answer_texts,
        "reference":   reference_qs,
        "template":    template_qs,
        "retrieval":   retrieved_qs,
    }
    save_json(outputs, OUTPUT_PATH)
    print(f"\nSaved {len(answer_texts)}-example outputs to {OUTPUT_PATH}")

    # ── Spot-check 5 examples ─────────────────────────────────────────────────
    print("\n── Spot-check (first 5 examples) ────────────────────────────────────")
    for i in range(min(5, len(answer_texts))):
        print(f"\n  Example {i+1}:")
        print(f"    Answer    : {answer_texts[i]}")
        print(f"    Reference : {reference_qs[i]}")
        print(f"    Template  : {template_qs[i]}")
        print(f"    Retrieval : {retrieved_qs[i]}")


if __name__ == "__main__":
    main()
