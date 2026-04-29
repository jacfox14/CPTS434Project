# src/models/retrieval_baseline.py
# Embedding-based question retrieval using SentenceTransformers.
# At inference time, the student answer is encoded and the most
# semantically similar question in the pool is returned.

import json


# ── Default seed question pool ────────────────────────────────────────────────
DEFAULT_QUESTION_POOL: list[str] = [
    # Clarification
    "Can you elaborate on what you mean?",
    "Could you clarify that point further?",
    "What exactly do you mean by that?",
    # Evidence
    "What evidence supports that claim?",
    "How did you arrive at that conclusion?",
    "What sources would back up your point?",
    # Assumptions
    "What assumptions are you making here?",
    "Is that always true, or only in certain cases?",
    "What would have to be true for that to hold?",
    # Implications
    "What are the broader implications of that?",
    "If that is true, what follows from it?",
    "How does that connect to the bigger picture?",
    # Perspective
    "Is there another way to interpret that?",
    "What would a skeptic say about that?",
    "How might someone who disagrees respond?",
    # Deepening
    "Why do you think that is the case?",
    "Can you give a concrete example?",
    "What is the significance of this idea?",
    "What are the key assumptions behind this?",
    "What are the limitations of this view?",
]


class RetrievalBaseline:
    """Embedding-based question retrieval.

    Pre-encodes a pool of questions at initialisation, then retrieves the
    most semantically similar question for any given student answer.

    Example:
        baseline = RetrievalBaseline()
        question = baseline.retrieve("Force equals mass times acceleration.")
    """

    def __init__(
        self,
        question_pool: list[str] | None = None,
        model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        """Initialise the retrieval baseline.

        Args:
            question_pool: List of candidate question strings. Defaults to
                           DEFAULT_QUESTION_POOL if None.
            model_name:    SentenceTransformer model identifier.
        """
        from sentence_transformers import SentenceTransformer
        self.model         = SentenceTransformer(model_name)
        self.question_pool = list(question_pool or DEFAULT_QUESTION_POOL)
        self._build_index()

    def _build_index(self) -> None:
        """Pre-compute and cache embeddings for the entire question pool."""
        print(f"Building retrieval index over {len(self.question_pool)} questions...")
        from sentence_transformers import util as st_util  # noqa: F401 (imported for type reference)
        self.pool_embeddings = self.model.encode(
            self.question_pool,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        print("Index built.")

    def retrieve(self, answer_text: str, top_k: int = 1) -> "str | list[str]":
        """Retrieve the most similar question(s) to a given answer.

        Args:
            answer_text: The student's answer string.
            top_k:       Number of candidates to return.

        Returns:
            A single question string when top_k=1, otherwise a list.
        """
        from sentence_transformers import util as st_util
        answer_embedding = self.model.encode(answer_text, convert_to_tensor=True)
        # util.cos_sim returns shape (1, pool_size); [0] extracts the 1D row
        scores_1d   = st_util.cos_sim(answer_embedding, self.pool_embeddings)[0]
        top_indices = scores_1d.topk(top_k).indices.tolist()

        if top_k == 1:
            return self.question_pool[top_indices[0]]
        return [self.question_pool[i] for i in top_indices]

    def retrieve_batch(self, answer_texts: list[str]) -> list[str]:
        """Retrieve the best-matching question for each answer in a list.

        Encodes all answers in one forward pass for efficiency.

        Args:
            answer_texts: List of student answer strings.

        Returns:
            List of retrieved question strings, same length as answer_texts.
        """
        from sentence_transformers import util as st_util
        answer_embeddings = self.model.encode(
            answer_texts,
            convert_to_tensor=True,
            show_progress_bar=True,
        )
        # scores shape: (N, pool_size); argmax along dim=1 → best index per answer
        scores      = st_util.cos_sim(answer_embeddings, self.pool_embeddings)
        best_indices = scores.argmax(dim=1).tolist()
        return [self.question_pool[i] for i in best_indices]

    def extend_pool(self, new_questions: list[str]) -> None:
        """Add new questions to the pool and rebuild the index.

        Args:
            new_questions: List of question strings to add.
        """
        self.question_pool.extend(new_questions)
        self._build_index()

    def save_pool(self, path: str) -> None:
        """Persist the question pool to a JSON file.

        Args:
            path: Output file path (will be created if needed).
        """
        import os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.question_pool, f, indent=2, ensure_ascii=False)
        print(f"Question pool ({len(self.question_pool)} items) saved to {path}")

    @classmethod
    def load_pool(
        cls,
        path: str,
        model_name: str = "all-MiniLM-L6-v2",
    ) -> "RetrievalBaseline":
        """Load a RetrievalBaseline from a saved question pool JSON file.

        Args:
            path:       Path to a JSON file containing a list of question strings.
            model_name: SentenceTransformer model identifier.

        Returns:
            A fully initialised RetrievalBaseline instance.
        """
        with open(path, "r", encoding="utf-8") as f:
            pool = json.load(f)
        if not isinstance(pool, list) or not pool:
            raise ValueError(f"Question pool at {path!r} must be a non-empty list.")
        return cls(question_pool=pool, model_name=model_name)
