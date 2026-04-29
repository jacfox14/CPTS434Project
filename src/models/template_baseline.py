# src/models/template_baseline.py
# Rule-based Socratic question generator using spaCy noun-chunk extraction
# and categorised question templates.

import random
import re

# ── Seed ──────────────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)

# ── Template bank ────────────────────────────────────────────────────────────
# Six Socratic categories, each with three templates.
# The placeholder {} is filled with a key phrase extracted from the answer.

TEMPLATES: dict[str, list[str]] = {
    "clarification": [
        "Can you explain what you mean by '{}'?",
        "What do you mean when you say '{}'?",
        "Could you clarify your statement about '{}'?",
    ],
    "evidence": [
        "What evidence supports your claim about '{}'?",
        "How do you know that '{}' is true?",
        "What sources would back up your point about '{}'?",
    ],
    "assumption": [
        "What assumptions are you making about '{}'?",
        "Is it always the case that '{}'?",
        "Under what conditions might '{}' not hold?",
    ],
    "implication": [
        "What are the implications of '{}'?",
        "If '{}' is true, what follows from that?",
        "How does '{}' affect the broader concept?",
    ],
    "perspective": [
        "Is there another way to look at '{}'?",
        "What would someone who disagrees with '{}' say?",
        "How might someone from a different background view '{}'?",
    ],
    "deepening": [
        "Why do you think '{}'?",
        "Can you give an example that illustrates '{}'?",
        "What is the significance of '{}'?",
    ],
}

ALL_TEMPLATES: list[str] = [t for ts in TEMPLATES.values() for t in ts]

# ── spaCy lazy-load ───────────────────────────────────────────────────────────
_nlp = None  # initialised on first use to avoid slow import at module load


def _get_nlp():
    """Lazily load the spaCy English model, falling back gracefully if unavailable."""
    global _nlp
    if _nlp is not None:
        return _nlp
    try:
        import spacy
        _nlp = spacy.load("en_core_web_sm")
    except (ImportError, OSError):
        _nlp = None  # spaCy or model not installed — word-split fallback used
    return _nlp


# ── Key-phrase extraction ─────────────────────────────────────────────────────

def extract_key_phrase(answer_text: str) -> str:
    """Extract the most meaningful noun phrase from an answer string.

    Uses spaCy noun-chunk detection when available; falls back to the first
    four words of the answer (after stripping a leading article) otherwise.

    Args:
        answer_text: Raw student answer string.

    Returns:
        A lower-cased key phrase string (never empty).
    """
    if not answer_text.strip():
        return "that"   # safe fallback for empty input

    nlp = _get_nlp()
    if nlp is not None:
        doc = nlp(answer_text)
        chunks = list(doc.noun_chunks)
        if chunks:
            # Pick the longest noun chunk as the most informative
            return max(chunks, key=lambda nc: len(nc.text)).text.lower()

    # Fallback: strip leading article and take first four words
    cleaned = re.sub(r"^(the|a|an)\s+", "", answer_text.lower().strip())
    words = cleaned.split()
    return " ".join(words[:4]) if words else "that"


# ── Question generation ───────────────────────────────────────────────────────

def generate_template_question(
    answer_text: str,
    category: str | None = None,
) -> str:
    """Generate a Socratic question from a student answer using templates.

    Args:
        answer_text: The student's written answer.
        category:    Optionally restrict to one template category.
                     Valid values: 'clarification', 'evidence', 'assumption',
                     'implication', 'perspective', 'deepening'.
                     If None or invalid, a template is chosen at random from
                     all categories.

    Returns:
        A filled-in Socratic question string.
    """
    key_phrase = extract_key_phrase(answer_text)

    if category and category in TEMPLATES:
        template = random.choice(TEMPLATES[category])
    else:
        template = random.choice(ALL_TEMPLATES)

    return template.format(key_phrase)


def generate_template_questions_batch(
    answer_texts: list[str],
    category: str | None = None,
) -> list[str]:
    """Batch version of generate_template_question.

    Args:
        answer_texts: List of student answer strings.
        category:     Optional template category (applied uniformly to batch).

    Returns:
        List of generated question strings, same length as answer_texts.
    """
    return [generate_template_question(a, category) for a in answer_texts]
