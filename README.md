# Square 1 AI — Starter: LoRA Adaptation from Scratch

> Starter kit for a **Square 1 AI · Advanced Generative AI** project. Function stubs + contract tests (they FAIL until you implement them) + the provided dataset. The dataset is 100% synthetic and Square 1-owned. MIT licensed.

---

# LoRA Adaptation from Scratch — starter

Starter for Square 1 AI **Advanced Generative AI · Project 3**. Implement LoRA in
NumPy — freeze a base model, train a tiny low-rank adapter, and prove it beats the
frozen base on held-out data. No GPU, no LLM, no framework hiding the math.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Get the data
Download the dataset from your project page (Resources → Dataset) and unzip it into
`data/` so you have:
```
data/pretrain.csv
data/finetune_train.csv
data/finetune_test.csv
```

## Your task
Three tests define the contract — they fail until you implement the stubs in
`lora/lora.py`:
```bash
pytest -q
python -m lora.cli
```

Pipeline: fit a frozen base weight `W0` on `pretrain.csv` → implement
`lora_param_count`, `lora_forward` (`x @ W0 + (alpha/r) * (x @ A @ B)`), and
`merge` (`W0 + (alpha/r) * A @ B`) → `train_lora` learns `A` (d_in × r) and
`B` (r × d_out) by gradient descent with `W0` **frozen** → evaluate **base** vs
**adapted** accuracy on the held-out `finetune_test.csv` and write
`outputs/metrics.csv` (`base_acc, adapted_acc, param_count`).

Standard LoRA init: small random `A`, **zero** `B`, so the adapter starts as a
no-op and only improves from there. Use rank `r = 2` and `alpha = 2.0` to match
the contract tests; then try other ranks as a stretch.

Full brief, rubric, and references are on your Square 1 project page. MIT licensed.
