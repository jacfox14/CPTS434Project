# src/models/t5_model.py
# Thin wrapper around T5ForConditionalGeneration for question generation.

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer


class T5QuestionGenerator:
    """Wraps a fine-tuned T5 model for Socratic question generation.

    Usage:
        generator = T5QuestionGenerator.from_checkpoint("./checkpoints/best")
        question  = generator.generate("Photosynthesis converts sunlight into glucose.")
    """

    def __init__(
        self,
        model:     T5ForConditionalGeneration,
        tokenizer: T5Tokenizer,
        device:    str = "cpu",
    ) -> None:
        self.model     = model.to(device)
        self.tokenizer = tokenizer
        self.device    = device
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        device: str | None = None,
    ) -> "T5QuestionGenerator":
        """Load a fine-tuned model from a saved checkpoint directory.

        Args:
            checkpoint_path: Path to directory containing model and tokenizer files.
            device:          'cuda', 'cpu', or None to auto-detect.

        Returns:
            Initialised T5QuestionGenerator.
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model     = T5ForConditionalGeneration.from_pretrained(checkpoint_path)
        tokenizer = T5Tokenizer.from_pretrained(checkpoint_path)
        return cls(model, tokenizer, device)

    def generate(
        self,
        answer_text: str,
        num_beams:   int = 4,
        max_length:  int = 64,
    ) -> str:
        """Generate a Socratic question for a single student answer.

        Args:
            answer_text: The student's written answer.
            num_beams:   Beam search width.
            max_length:  Maximum tokens in the generated question.

        Returns:
            Generated question string.
        """
        input_text = "generate question: " + answer_text
        input_ids  = self.tokenizer(
            input_text,
            return_tensors = "pt",
            truncation     = True,
            max_length     = 512,
        ).input_ids.to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                num_beams    = num_beams,
                max_length   = max_length,
                early_stopping = True,
            )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def generate_batch(
        self,
        answer_texts: list[str],
        num_beams:    int = 4,
        max_length:   int = 64,
    ) -> list[str]:
        """Generate questions for a batch of student answers.

        Args:
            answer_texts: List of student answer strings.
            num_beams:    Beam search width.
            max_length:   Maximum tokens in each generated question.

        Returns:
            List of generated question strings.
        """
        input_texts = ["generate question: " + ans for ans in answer_texts]
        encoding    = self.tokenizer(
            input_texts,
            return_tensors = "pt",
            padding        = True,
            truncation     = True,
            max_length     = 512,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **encoding,
                num_beams    = num_beams,
                max_length   = max_length,
                early_stopping = True,
            )
        return [
            self.tokenizer.decode(out, skip_special_tokens=True)
            for out in outputs
        ]
