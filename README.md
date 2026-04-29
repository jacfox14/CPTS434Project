# CS434 — Smart Follow-Up Question Generation

Fine-tuning T5-small to generate Socratic follow-up questions from student answers.

**Course:** CPT_S 434 | **Student:** Jacob Fox (ID: 11807538)

## Setup

See `MilestonePlan.md` for full step-by-step instructions.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Reproducing Data

```bash
python scripts/download_data.py
```

Raw datasets are gitignored (too large). They are downloaded automatically via the Hugging Face `datasets` library when you run any training or evaluation script.

## Training

```bash
python scripts/train.py
```

## Evaluation

```bash
python scripts/evaluate.py
```

## Project Structure

```
CS434Project/
├── data/            # Raw, processed, and custom datasets
├── notebooks/       # Exploration and prototyping notebooks
├── src/
│   ├── data/        # Dataset loading and preprocessing
│   ├── models/      # T5 model, template baseline, retrieval baseline
│   ├── evaluation/  # BLEU, ROUGE, BERTScore, human eval utilities
│   └── utils/       # Shared helpers
├── scripts/         # train.py, evaluate.py, generate.py
├── checkpoints/     # Saved model weights (gitignored)
└── results/         # Evaluation outputs and logs
```

## References

- Vaswani et al., "Attention Is All You Need" (2017)
- Raffel et al., "Exploring the Limits of Transfer Learning with T5" (2019)
- Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers" (2019)
