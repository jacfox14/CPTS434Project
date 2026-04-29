# src/evaluation/metrics.py
# Automated evaluation metrics: BLEU-4, ROUGE-L, and BERTScore-F1.

import evaluate
from bert_score import score as bert_score_fn

# Load metric objects once at module level (avoids repeated downloads)
_bleu  = evaluate.load("bleu")
_rouge = evaluate.load("rouge")


def compute_metrics(
    predictions: list[str],
    references:  list[str],
) -> dict[str, float]:
    """Compute BLEU-4, ROUGE-L, and BERTScore-F1 for a set of predictions.

    Args:
        predictions: List of model-generated question strings.
        references:  List of ground-truth question strings (same length).

    Returns:
        Dictionary with keys 'BLEU-4', 'ROUGE-L', 'BERTScore-F1'.

    Raises:
        ValueError: If predictions and references have different lengths.
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions ({len(predictions)}) and references "
            f"({len(references)}) must have the same length."
        )

    bleu_result  = _bleu.compute(
        predictions = predictions,
        references  = [[r] for r in references],   # BLEU expects list of lists
    )
    rouge_result = _rouge.compute(
        predictions = predictions,
        references  = references,
    )

    # BERTScore uses contextual BERT embeddings for semantic similarity
    _P, _R, F1 = bert_score_fn(predictions, references, lang="en", verbose=False)

    return {
        "BLEU-4":       bleu_result["bleu"],
        "ROUGE-L":      rouge_result["rougeL"],
        "BERTScore-F1": F1.mean().item(),
    }
