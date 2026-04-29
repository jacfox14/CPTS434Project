# scripts/evaluate.py
# Run automated evaluation (BLEU-4, ROUGE-L, BERTScore-F1) on T5, template,
# and retrieval baselines over the held-out SQuAD v2 validation answerable
# subset. Designed to run unattended on Colab.
#
# Usage:
#   python scripts/evaluate.py --n-eval 1000 --seed 42
#   python scripts/evaluate.py --n-eval 500  --batch-size 8 --num-beams 4 \
#       --checkpoint /content/drive/MyDrive/cs434/checkpoints/best \
#       --results-dir ./results/main

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import load_dataset

from src.evaluation.metrics      import compute_metrics, compute_metrics_per_example
from src.models.template_baseline   import generate_template_questions_batch
from src.models.retrieval_baseline  import RetrievalBaseline
from src.utils.helpers              import ensure_dir, save_json
from src.utils.run_config           import seed_all, write_run_config, dump_pip_freeze
from scripts.generate               import load_model, generate_questions_batch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Socratic-question systems.")
    p.add_argument("--n-eval",      type=int, default=1000,
                   help="Number of answerable validation examples to use.")
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--num-beams",   type=int, default=4)
    p.add_argument("--max-length",  type=int, default=64)
    p.add_argument("--batch-size",  type=int, default=16,
                   help="T5 generation batch size. Drop to 8 if you OOM.")
    p.add_argument("--checkpoint",  type=str, default="./checkpoints/best",
                   help="Path to the fine-tuned T5 checkpoint directory.")
    p.add_argument("--pool-path",   type=str,
                   default="./data/custom/question_pool_expanded.json",
                   help="Path to the retrieval pool JSON.")
    p.add_argument("--results-dir", type=str, default="./results/main",
                   help="Where to write eval_outputs.json, eval_metrics.json, etc.")
    p.add_argument("--skip-pip-freeze", action="store_true",
                   help="Skip pip freeze capture (slow on some Colab kernels).")
    return p.parse_args()


def _print_metrics_table(results: dict[str, dict]) -> None:
    print("\n" + "=" * 55)
    print(f"{'System':<12} {'BLEU-4':>8} {'ROUGE-L':>9} {'BERTScore':>10}")
    print("-" * 55)
    for system, metrics in results.items():
        bleu  = metrics.get("BLEU-4",       0.0)
        rouge = metrics.get("ROUGE-L",      0.0)
        bert  = metrics.get("BERTScore-F1", 0.0)
        print(f"{system:<12} {bleu:>8.4f} {rouge:>9.4f} {bert:>10.4f}")
    print("=" * 55)


def main() -> None:
    args = parse_args()
    seed_all(args.seed)
    ensure_dir(args.results_dir)

    t_start = time.time()

    # ── Test slice ────────────────────────────────────────────────────────────
    print(f"Loading SQuAD v2 validation split, taking first {args.n_eval} answerable...")
    raw = load_dataset("squad_v2")
    raw_test = [ex for ex in raw["validation"] if ex["answers"]["text"]]
    raw_test = raw_test[: args.n_eval]

    answer_texts = [ex["answers"]["text"][0] for ex in raw_test]
    reference_qs = [ex["question"]            for ex in raw_test]
    print(f"Evaluating on {len(answer_texts)} examples.")

    results:    dict[str, dict] = {}
    per_example: dict[str, dict] = {}
    timings:    dict[str, float] = {}

    # ── Template baseline ─────────────────────────────────────────────────────
    print("\n[1/3] Template baseline...")
    t0 = time.time()
    template_qs = generate_template_questions_batch(answer_texts)
    timings["template_gen_s"] = time.time() - t0

    # ── Retrieval baseline ────────────────────────────────────────────────────
    print("\n[2/3] Retrieval baseline...")
    t0 = time.time()
    retrieval    = RetrievalBaseline.load_pool(args.pool_path)
    retrieved_qs = retrieval.retrieve_batch(answer_texts)
    timings["retrieval_gen_s"] = time.time() - t0

    # ── T5 ────────────────────────────────────────────────────────────────────
    print(f"\n[3/3] T5 model ({args.checkpoint})...")
    t0 = time.time()
    load_model(checkpoint_path=args.checkpoint)
    t5_qs = generate_questions_batch(
        answer_texts,
        num_beams  = args.num_beams,
        max_length = args.max_length,
        batch_size = args.batch_size,
    )
    timings["t5_gen_s"] = time.time() - t0

    # ── Metrics ───────────────────────────────────────────────────────────────
    print("\nComputing corpus + per-example metrics for all systems...")
    for name, preds in [
        ("template",  template_qs),
        ("retrieval", retrieved_qs),
        ("t5",        t5_qs),
    ]:
        print(f"  - {name}")
        t0 = time.time()
        results[name]    = compute_metrics(preds, reference_qs)
        per_example[name] = compute_metrics_per_example(preds, reference_qs)
        timings[f"{name}_metrics_s"] = time.time() - t0

    # ── Persist outputs ───────────────────────────────────────────────────────
    outputs = {
        "answers":   answer_texts,
        "reference": reference_qs,
        "template":  template_qs,
        "retrieval": retrieved_qs,
        "t5":        t5_qs,
    }
    save_json(outputs,     os.path.join(args.results_dir, "eval_outputs.json"))
    save_json(results,     os.path.join(args.results_dir, "eval_metrics.json"))
    save_json(per_example, os.path.join(args.results_dir, "eval_per_example.json"))

    timings["total_s"] = time.time() - t_start
    write_run_config(
        os.path.join(args.results_dir, "run_config.json"),
        args            = vars(args),
        checkpoint_path = args.checkpoint,
        extra           = {"timings_s": timings, "n_examples": len(answer_texts)},
    )
    if not args.skip_pip_freeze:
        dump_pip_freeze(os.path.join(args.results_dir, "pip_freeze.txt"))

    _print_metrics_table(results)
    print(f"\nWall-clock: {timings['total_s']:.1f}s "
          f"(T5 gen: {timings.get('t5_gen_s', 0):.1f}s)")
    print(f"Artifacts in: {args.results_dir}/")
    for fn in ("eval_outputs.json", "eval_metrics.json",
               "eval_per_example.json", "run_config.json", "pip_freeze.txt"):
        path = os.path.join(args.results_dir, fn)
        if os.path.exists(path):
            print(f"  - {fn}")


if __name__ == "__main__":
    main()
