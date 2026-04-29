# src/evaluation/human_eval.py
# Utilities for collecting and summarising human evaluation scores.
# Evaluators rate generated questions on 3 criteria, each on a 1-5 scale.

import json
import statistics
from dataclasses import dataclass, asdict


CRITERIA = ("relevance", "depth", "usefulness")

RUBRIC = {
    "relevance":   "Does the question address the content of the student's answer?",
    "depth":       "Does the question encourage deeper reasoning (not a yes/no answer)?",
    "usefulness":  "Would an instructor plausibly ask this in a classroom setting?",
}


@dataclass
class EvalEntry:
    """A single human evaluation record."""
    answer:     str
    question:   str
    system:     str           # 'template', 'retrieval', or 't5'
    relevance:  int           # 1-5
    depth:      int           # 1-5
    usefulness: int           # 1-5

    def __post_init__(self) -> None:
        for criterion in CRITERIA:
            score = getattr(self, criterion)
            if not (1 <= score <= 5):
                raise ValueError(
                    f"Score for '{criterion}' must be 1-5, got {score}."
                )

    @property
    def mean_score(self) -> float:
        """Average score across all three criteria."""
        return statistics.mean(getattr(self, c) for c in CRITERIA)


def save_entries(entries: list[EvalEntry], path: str) -> None:
    """Serialise a list of EvalEntry objects to JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump([asdict(e) for e in entries], f, indent=2)


def load_entries(path: str) -> list[EvalEntry]:
    """Load EvalEntry objects from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [EvalEntry(**record) for record in raw]


def summarise(entries: list[EvalEntry]) -> dict[str, dict[str, float]]:
    """Compute mean and std for each system and criterion.

    Args:
        entries: All human evaluation entries (may span multiple systems).

    Returns:
        Nested dict: { system_name: { criterion: {"mean": x, "std": y} } }
    """
    systems: dict[str, list[EvalEntry]] = {}
    for entry in entries:
        systems.setdefault(entry.system, []).append(entry)

    summary: dict[str, dict] = {}
    for system, sys_entries in systems.items():
        summary[system] = {}
        for criterion in CRITERIA:
            scores = [getattr(e, criterion) for e in sys_entries]
            summary[system][criterion] = {
                "mean": statistics.mean(scores),
                "std":  statistics.pstdev(scores),
                "n":    len(scores),
            }
        mean_scores = [e.mean_score for e in sys_entries]
        summary[system]["overall"] = {
            "mean": statistics.mean(mean_scores),
            "std":  statistics.pstdev(mean_scores),
            "n":    len(mean_scores),
        }
    return summary


def print_summary(summary: dict[str, dict]) -> None:
    """Pretty-print the human evaluation summary table."""
    header = f"{'System':<12} {'Relevance':>10} {'Depth':>8} {'Useful':>8} {'Overall':>9}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for system, data in summary.items():
        r = data.get("relevance",  {}).get("mean", 0.0)
        d = data.get("depth",      {}).get("mean", 0.0)
        u = data.get("usefulness", {}).get("mean", 0.0)
        o = data.get("overall",    {}).get("mean", 0.0)
        print(f"{system:<12} {r:>10.2f} {d:>8.2f} {u:>8.2f} {o:>9.2f}")
    print("=" * len(header))
