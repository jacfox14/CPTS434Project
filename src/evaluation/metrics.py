# src/evaluation/metrics.py
# Automated evaluation metrics: BLEU-4, ROUGE-L, and BERTScore-F1.
# Provides both corpus-level summary and per-example scores (needed for
# paired-bootstrap significance testing).

import evaluate
from bert_score import score as bert_score_fn

# Load metric objects once at module level (avoids repeated downloads)
_bleu  = evaluate.load("bleu")
_rouge = evaluate.load("rouge")


def compute_metrics(
    predictions: list[str],
    references:  list[str],
) -> dict[str, float]:
    """Compute corpus-level BLEU-4, ROUGE-L, and mean BERTScore-F1."""
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions ({len(predictions)}) and references "
            f"({len(references)}) must have the same length."
        )

    bleu_result  = _bleu.compute(
        predictions = predictions,
        references  = [[r] for r in references],
    )
    rouge_result = _rouge.compute(
        predictions = predictions,
        references  = references,
    )

    _P, _R, F1 = bert_score_fn(predictions, references, lang="en", verbose=False)

    return {
        "BLEU-4":       bleu_result["bleu"],
        "ROUGE-L":      rouge_result["rougeL"],
        "BERTScore-F1": F1.mean().item(),
    }


def compute_metrics_per_example(
    predictions: list[str],
    references:  list[str],
) -> dict[str, list[float]]:
    """Per-example ROUGE-L and BERTScore-F1 (for bootstrap significance).

    BLEU-4 is omitted because sentence-level BLEU is degenerate on short
    references; bootstrap deltas are computed on ROUGE-L and BERTScore-F1.
    Returns a dict with keys 'rougeL' and 'bertscore_f1', each a list of
    floats the same length as predictions.
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions ({len(predictions)}) and references "
            f"({len(references)}) must have the same length."
        )

    rouge_per = _rouge.compute(
        predictions = predictions,
        references  = references,
        use_aggregator = False,
    )["rougeL"]

    _P, _R, F1 = bert_score_fn(predictions, references, lang="en", verbose=False)

    return {
        "rougeL":        [float(x) for x in rouge_per],
        "bertscore_f1":  [float(x) for x in F1.tolist()],
    }
