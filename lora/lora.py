"""
LoRA primitives + training, in plain NumPy.

The model is a linear classifier:  scores = x @ W   where  W has shape
(d_in, d_out)  and the predicted class is argmax over d_out.

LoRA freezes the pretrained weight W0 and adds a trainable low-rank delta:

    scores = x @ W0 + (alpha / r) * (x @ A @ B)

with  A : (d_in, r)  and  B : (r, d_out),  r << min(d_in, d_out).
Only A and B are trained; W0 never changes.

The tests in tests/ define the contract for the three primitives below. Make
them pass, then implement train_lora and wire everything up in cli.py.
"""
from __future__ import annotations
import numpy as np


def lora_param_count(d_in: int, d_out: int, r: int) -> int:
    """Number of TRAINABLE parameters in a LoRA adapter for a (d_in, d_out) weight.

    A is (d_in, r) and B is (r, d_out), so the count is r * (d_in + d_out).
    W0 is frozen and does NOT count.
    """
    raise NotImplementedError("Implement lora_param_count")


def lora_forward(x, W0, A, B, alpha: float, r: int):
    """Forward pass of the LoRA-adapted linear layer.

    TODO: return  x @ W0 + (alpha / r) * (x @ A @ B).
      - x  : (n, d_in)
      - W0 : (d_in, d_out)   frozen base
      - A  : (d_in, r)       trainable
      - B  : (r, d_out)      trainable
    Result shape: (n, d_out). Compute (x @ A) @ B (not x @ (A @ B)) so the work
    stays low-rank, but either order must give the same numbers.
    """
    raise NotImplementedError("Implement lora_forward")


def merge(W0, A, B, alpha: float, r: int):
    """Fold the adapter into a single weight matrix for inference.

    TODO: return  W0 + (alpha / r) * (A @ B),  shape (d_in, d_out).
    A merged forward (x @ merged) must equal lora_forward(x, W0, A, B, ...).
    """
    raise NotImplementedError("Implement merge")


def train_lora(X, y, W0, r: int = 2, alpha: float = 2.0, d_out: int = 4,
               lr: float = 0.05, epochs: int = 400, seed: int = 0):
    """Train a LoRA adapter (A, B) on (X, y) with W0 FROZEN.

    TODO:
      - init A small-random (e.g. N(0, 0.01)), B all zeros  (so the delta starts at 0)
      - gradient descent on softmax cross-entropy using lora_forward for the logits
      - update only A and B; never touch W0
      - return (A, B)
    """
    raise NotImplementedError("Implement train_lora")
