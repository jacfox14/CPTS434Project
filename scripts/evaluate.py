# scripts/evaluate.py
# Run automated evaluation (BLEU-4, ROUGE-L, BERTScore) on T5, template, and
# retrieval baselines over the held-out test split.
# Run from project root: python scripts/evaluate.py

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from datasets import load_dataset, DatasetDict
from transformers import T5Tokenizer

from src.evaluation.metrics     import compute_metrics
from src.models.template_baseline  import generate_template_questions_batch
from src.models.retrieval_baseline import RetrievalBaseline
from scripts.generate              import generate_questions_batch
from src.utils.helpers             import ensure_dir, save_json

RESULTS_DIR      = "./results"
POOL_PATH        = "./data/custom/question_pool_expanded.json"
CHECKPOINT_PATH  = "./checkpoints/best"
N_EVAL_EXAMPLES  = 200   # number of test examples to evaluate


def main() -> None:
    ensure_dir(RESULTS_DIR)

    # ── Load raw test examples (baselines need plain text) ────────────────────
    print("Loading test examples from SQuAD v2 validation split...")
    raw = load_dataset("squad_v2")
    raw_test = [ex for ex in raw["validation"] if ex["answers"]["text"]]
    raw_test = raw_test[:N_EVAL_EXAMPLES]

    answer_texts = [ex["answers"]["text"][0] for ex in raw_test]
    reference_qs = [ex["question"]           for ex in raw_test]
    print(f"Evaluating on {len(answer_texts)} examples.")

    results: dict[str, dict] = {}

    # ── Template baseline ─────────────────────────────────────────────────────
    print("Running template baseline...")
    template_qs    = generate_template_questions_batch(answer_texts)
    results["template"] = compute_metrics(template_qs, reference_qs)

    # ── Retrieval baseline ────────────────────────────────────────────────────
    print("Running retrieval baseline...")
    retrieval      = RetrievalBaseline.load_pool(POOL_PATH)
    retrieved_qs   = retrieval.retrieve_batch(answer_texts)
    results["retrieval"] = compute_metrics(retrieved_qs, reference_qs)

    # ── T5 model ──────────────────────────────────────────────────────────────
    print("Running T5 model...")
    t5_qs          = generate_questions_batch(answer_texts)
    results["t5"]  = compute_metrics(t5_qs, reference_qs)

    # ── Save full outputs and metrics ─────────────────────────────────────────
    outputs = {
        "answers":   answer_texts,
        "reference": reference_qs,
        "template":  template_qs,
        "retrieval": retrieved_qs,
        "t5":        t5_qs,
    }
    save_json(outputs,  os.path.join(RESULTS_DIR, "eval_outputs.json"))
    save_json(results,  os.path.join(RESULTS_DIR, "eval_metrics.json"))

    # ── Print summary table ───────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print(f"{'System':<12} {'BLEU-4':>8} {'ROUGE-L':>9} {'BERTScore':>10}")
    print("-" * 55)
    for system, metrics in results.items():
        bleu  = metrics.get("BLEU-4",       0.0)
        rouge = metrics.get("ROUGE-L",      0.0)
        bert  = metrics.get("BERTScore-F1", 0.0)
        print(f"{system:<12} {bleu:>8.4f} {rouge:>9.4f} {bert:>10.4f}")
    print("=" * 55)
    print(f"Full outputs saved to {RESULTS_DIR}/eval_outputs.json")
    print(f"Metrics saved to      {RESULTS_DIR}/eval_metrics.json")


if __name__ == "__main__":
    main()
