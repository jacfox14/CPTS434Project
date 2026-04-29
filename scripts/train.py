# scripts/train.py
# Fine-tunes T5-small on the preprocessed SQuAD v2 question-generation task.
# Run from project root: python scripts/train.py

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import wandb
from transformers import (
    T5ForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from src.data.dataset import load_and_preprocess
from src.utils.helpers import set_seed

# ── Reproducibility ───────────────────────────────────────────────────────────
set_seed(42)

# ── W&B ───────────────────────────────────────────────────────────────────────
wandb.init(project="cs434-socratic-qa")

# ── Data ──────────────────────────────────────────────────────────────────────
print("Loading and preprocessing data...")
splits, tokenizer = load_and_preprocess(save_path="./data/processed")
train_dataset = splits["train"]
val_dataset   = splits["validation"]

# ── Model ─────────────────────────────────────────────────────────────────────
print("Loading T5-small...")
model = T5ForConditionalGeneration.from_pretrained("t5-small")

# ── Training arguments ────────────────────────────────────────────────────────
training_args = Seq2SeqTrainingArguments(
    output_dir                = "./checkpoints",
    num_train_epochs          = 3,
    per_device_train_batch_size = 16,
    per_device_eval_batch_size  = 16,
    warmup_steps              = 500,
    weight_decay              = 0.01,
    learning_rate             = 5e-5,          # recommended starting LR for T5
    logging_dir               = "./results/logs",
    evaluation_strategy       = "epoch",
    save_strategy             = "epoch",
    load_best_model_at_end    = True,          # auto-select best checkpoint
    metric_for_best_model     = "rougeL",
    greater_is_better         = True,
    predict_with_generate     = True,
    fp16                      = torch.cuda.is_available(),  # mixed precision if GPU
    report_to                 = "wandb",
)

# ── Trainer ───────────────────────────────────────────────────────────────────
trainer = Seq2SeqTrainer(
    model         = model,
    args          = training_args,
    train_dataset = train_dataset,
    eval_dataset  = val_dataset,
    tokenizer     = tokenizer,
)

# ── Train ─────────────────────────────────────────────────────────────────────
print("Starting training...")
trainer.train()

# ── Save best model ───────────────────────────────────────────────────────────
trainer.save_model("./checkpoints/best")
tokenizer.save_pretrained("./checkpoints/best")
print("Training complete. Best model saved to ./checkpoints/best")
