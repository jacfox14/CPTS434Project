# scripts/build_question_pool.py
# Mines open-ended questions from SQuAD v2 training split to build a
# larger, more diverse retrieval pool for the embedding-based baseline.
# Run from project root: python scripts/build_question_pool.py

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import random
from datasets import load_dataset
from src.utils.helpers import ensure_dir

SEED           = 42
POOL_SIZE      = 500
OUTPUT_PATH    = "./data/custom/question_pool_expanded.json"

# Question starters associated with open-ended, reasoning-focused questions.
# "who", "when", "where", "which" tend toward factual recall — excluded.
OPEN_ENDED_STARTERS = (
    "why",
    "how",
    "what",
    "explain",
    "describe",
    "in what way",
    "to what extent",
)
MIN_WORDS = 6
MAX_WORDS = 20

random.seed(SEED)


def is_open_ended(question: str) -> bool:
    """Return True if the question starts with an open-ended interrogative."""
    q = question.strip().lower()
    return q.startswith(OPEN_ENDED_STARTERS)


def in_word_range(question: str) -> bool:
    """Return True if question length is within the desired word range."""
    n = len(question.split())
    return MIN_WORDS <= n <= MAX_WORDS


def build_pool() -> list[str]:
    """Download SQuAD v2, filter for open-ended questions, and sample POOL_SIZE."""
    print("Loading SQuAD v2...")
    dataset = load_dataset("squad_v2")

    print("Filtering for open-ended questions...")
    candidates = [
        ex["question"].strip()
        for ex in dataset["train"]
        if is_open_ended(ex["question"]) and in_word_range(ex["question"])
    ]
    print(f"  Candidates before dedup: {len(candidates):,}")

    # Deduplicate
    candidates = list(set(candidates))
    print(f"  After deduplication:     {len(candidates):,}")

    # Sample the target pool size (or use all if fewer available)
    size = min(POOL_SIZE, len(candidates))
    random.shuffle(candidates)
    pool = candidates[:size]
    print(f"  Final pool size:         {len(pool)}")
    return pool


def main() -> None:
    ensure_dir(os.path.dirname(OUTPUT_PATH))
    pool = build_pool()

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(pool, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(pool)}-question pool to {OUTPUT_PATH}")
    print("\nSample questions:")
    for q in pool[:5]:
        print(f"  - {q}")


if __name__ == "__main__":
    main()
