# src/evaluation/baseline_tests.py
# Full test suite for both baseline systems and key-phrase extraction.
# Run from project root: python -m src.evaluation.baseline_tests

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.models.template_baseline import (
    generate_template_question,
    generate_template_questions_batch,
    extract_key_phrase,
    TEMPLATES,
    ALL_TEMPLATES,
)

# ── Test fixtures ─────────────────────────────────────────────────────────────
NORMAL_ANSWERS = [
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen.",
    "The mitochondria is the powerhouse of the cell.",
    "Newton's second law states that F = ma.",
    "The Civil War ended in 1865 with the surrender at Appomattox.",
    "A function is a mapping from a domain to a codomain.",
    "Democracy is a system of government in which citizens vote for leaders.",
]

EDGE_CASE_ANSWERS = [
    "",          # empty string
    "Yes.",      # very short
    "a",         # single character
    "   ",       # whitespace only
]

ALL_ANSWERS = NORMAL_ANSWERS + EDGE_CASE_ANSWERS

_pass = 0
_fail = 0

def check(label: str, condition: bool, detail: str = "") -> None:
    global _pass, _fail
    if condition:
        _pass += 1
        print(f"  [PASS] {label}")
    else:
        _fail += 1
        print(f"  [FAIL] {label}" + (f" — {detail}" if detail else ""))


# ── 1. Key phrase extraction ───────────────────────────────────────────────────

def test_key_phrase_extraction() -> None:
    print("\n── 1. Key Phrase Extraction ──────────────────────────────────────────")
    for ans in ALL_ANSWERS:
        phrase = extract_key_phrase(ans)
        check(
            f"extract_key_phrase({ans[:40]!r}) is non-empty string",
            isinstance(phrase, str) and len(phrase) > 0,
            f"got {phrase!r}",
        )

    # Whitespace-only answer should return safe fallback
    phrase = extract_key_phrase("   ")
    check("Whitespace-only returns safe fallback", len(phrase) > 0, repr(phrase))

    # Empty string returns safe fallback
    phrase = extract_key_phrase("")
    check("Empty string returns safe fallback", len(phrase) > 0, repr(phrase))


# ── 2. Template bank structure ─────────────────────────────────────────────────

def test_template_bank() -> None:
    print("\n── 2. Template Bank Structure ────────────────────────────────────────")
    check("6 categories defined", len(TEMPLATES) == 6, str(list(TEMPLATES)))
    for cat, tmps in TEMPLATES.items():
        check(f"Category {cat!r} has 3 templates", len(tmps) == 3)
        for t in tmps:
            check(f"Template {t[:30]!r} has placeholder", "{}" in t)
    check("ALL_TEMPLATES has 18 entries", len(ALL_TEMPLATES) == 18)


# ── 3. Template baseline — single generation ──────────────────────────────────

def test_template_single() -> None:
    print("\n── 3. Template Baseline — Single Generation ─────────────────────────")
    for ans in ALL_ANSWERS:
        q = generate_template_question(ans)
        check(
            f"Non-empty string output for {ans[:35]!r}",
            isinstance(q, str) and len(q.strip()) > 0,
        )
        check(
            f"Output is a question for {ans[:35]!r}",
            "?" in q,
            repr(q),
        )

    # Category restriction
    for cat in TEMPLATES:
        q = generate_template_question("The Earth orbits the Sun.", category=cat)
        valid_prefix = any(
            t.split("'")[0].strip() in q or t.split("{")[0].strip() in q
            for t in TEMPLATES[cat]
        )
        check(f"Category {cat!r} yields a valid question", "?" in q)

    # Invalid category falls back gracefully
    q = generate_template_question("Some answer.", category="__invalid__")
    check("Invalid category falls back to all templates", "?" in q, repr(q))


# ── 4. Template baseline — batch generation ───────────────────────────────────

def test_template_batch() -> None:
    print("\n── 4. Template Baseline — Batch Generation ──────────────────────────")
    batch = generate_template_questions_batch(ALL_ANSWERS)
    check("Batch output length matches input", len(batch) == len(ALL_ANSWERS))
    check("All batch outputs are non-empty strings",
          all(isinstance(q, str) and len(q.strip()) > 0 for q in batch))
    check("All batch outputs are questions",
          all("?" in q for q in batch))

    # Empty batch
    empty_batch = generate_template_questions_batch([])
    check("Empty batch returns empty list", empty_batch == [])


# ── 5. Retrieval baseline (with mock) ─────────────────────────────────────────

def test_retrieval_baseline() -> None:
    print("\n── 5. Retrieval Baseline ─────────────────────────────────────────────")
    import types, math, json, tempfile

    # Inject sentence_transformers mock
    class _Tensor:
        def __init__(self, d): self.data = d
        def __getitem__(self, i):
            v = self.data[i]
            return _Tensor(v) if isinstance(v, list) else _Tensor([v])
        def topk(self, k):
            flat = self.data
            idx  = sorted(range(len(flat)), key=lambda i: -flat[i])[:k]
            class R:
                pass
            r = R()
            r.indices = _TList(idx)
            return r
        def argmax(self, dim=None):
            if self.data and isinstance(self.data[0], list):
                return _Tensor([row.index(max(row)) for row in self.data])
            return _Tensor([self.data.index(max(self.data))])
        def tolist(self): return self.data

    class _TList:
        def __init__(self, d): self.data = d
        def tolist(self): return self.data

    class _Model:
        def encode(self, texts, **kw):
            if isinstance(texts, str): texts = [texts]
            vecs = [[len(t.split()), len(t), 1.0] for t in texts]
            return _Tensor(vecs[0] if len(vecs) == 1 else vecs)

    def _cos_sim(a, b):
        def dot(u, v): return sum(x*y for x, y in zip(u, v))
        def norm(v): return math.sqrt(sum(x*x for x in v)) or 1.0
        rows = a.data if isinstance(a.data[0], list) else [a.data]
        pool = b.data if isinstance(b.data[0], list) else [b.data]
        return _Tensor([[dot(r, p)/(norm(r)*norm(p)) for p in pool] for r in rows])

    # Only install if not already present
    if "sentence_transformers" not in sys.modules:
        m = types.ModuleType("sentence_transformers")
        m.SentenceTransformer = lambda n: _Model()
        u = types.ModuleType("sentence_transformers.util")
        u.cos_sim = _cos_sim
        m.util = u
        sys.modules["sentence_transformers"]      = m
        sys.modules["sentence_transformers.util"] = u

    from src.models.retrieval_baseline import RetrievalBaseline, DEFAULT_QUESTION_POOL

    check("Default pool >= 20 questions", len(DEFAULT_QUESTION_POOL) >= 20)
    check("All pool entries are question strings",
          all(isinstance(q, str) and "?" in q for q in DEFAULT_QUESTION_POOL))

    baseline = RetrievalBaseline()
    check("RetrievalBaseline initialised", baseline.question_pool is not None)

    for ans in ALL_ANSWERS:
        result = baseline.retrieve(ans)
        check(f"retrieve({ans[:35]!r}) returns non-empty string",
              isinstance(result, str) and len(result) > 0)

    top3 = baseline.retrieve("Some student answer.", top_k=3)
    check("top_k=3 returns list of 3", isinstance(top3, list) and len(top3) == 3)
    check("top_k=3 results are distinct", len(set(top3)) == 3)

    batch = baseline.retrieve_batch(ALL_ANSWERS)
    check("retrieve_batch length matches input", len(batch) == len(ALL_ANSWERS))
    check("All batch results non-empty", all(isinstance(q,str) and q for q in batch))

    orig = len(baseline.question_pool)
    baseline.extend_pool(["What are the long-term consequences?"])
    check("extend_pool grows pool by 1", len(baseline.question_pool) == orig + 1)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "pool.json")
        baseline.save_pool(path)
        check("save_pool creates file", os.path.exists(path))
        loaded = json.load(open(path))
        check("Saved pool matches in-memory pool", loaded == baseline.question_pool)
        restored = RetrievalBaseline.load_pool(path)
        check("load_pool restores correct pool", restored.question_pool == baseline.question_pool)
        json.dump([], open(os.path.join(tmp, "bad.json"), "w"))
        try:
            RetrievalBaseline.load_pool(os.path.join(tmp, "bad.json"))
            check("load_pool rejects empty file", False, "No exception raised")
        except ValueError:
            check("load_pool raises ValueError on empty file", True)


# ── Entry point ───────────────────────────────────────────────────────────────

def run_all() -> int:
    """Run all tests. Returns 0 on success, 1 on any failure."""
    global _pass, _fail
    _pass = _fail = 0

    print("=" * 65)
    print("Baseline Test Suite")
    print("=" * 65)

    test_key_phrase_extraction()
    test_template_bank()
    test_template_single()
    test_template_batch()
    test_retrieval_baseline()

    print("\n" + "=" * 65)
    print(f"Results: {_pass} passed, {_fail} failed")
    print("=" * 65)
    return 0 if _fail == 0 else 1


if __name__ == "__main__":
    sys.exit(run_all())
