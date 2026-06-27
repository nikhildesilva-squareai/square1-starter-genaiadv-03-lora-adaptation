"""Contract tests — fail against the starter stubs; make them pass.

Tiny, hand-computed examples only — never the big CSVs. These pin the LoRA math:
  1. lora_param_count == r * (d_in + d_out)
  2. lora_forward == x @ W0 + (alpha/r) * (x @ A @ B)   on a worked example
  3. merge        == W0 + (alpha/r) * (A @ B)           on a worked example

Worked example (d_in=2, d_out=2, r=1, alpha=2.0  ->  alpha/r = 2.0):
  x  = [[1, 2]]
  W0 = [[1, 0],
        [0, 1]]
  A  = [[1],
        [1]]
  B  = [[1, 2]]

  A @ B               = [[1, 2], [1, 2]]
  (alpha/r) * (A @ B) = [[2, 4], [2, 4]]
  merge = W0 + that   = [[3, 4], [2, 5]]

  x @ W0              = [1, 2]
  (x @ A) @ B         = [3] @ [[1, 2]] = [3, 6]
  (alpha/r)*(x@A@B)   = [6, 12]
  lora_forward        = [1+6, 2+12] = [7, 14]   (== x @ merge, a good cross-check)
"""
import numpy as np
from lora import lora_param_count, lora_forward, merge


def _tiny():
    x = np.array([[1.0, 2.0]])
    W0 = np.array([[1.0, 0.0], [0.0, 1.0]])
    A = np.array([[1.0], [1.0]])
    B = np.array([[1.0, 2.0]])
    alpha, r = 2.0, 1
    return x, W0, A, B, alpha, r


def test_lora_param_count_formula():
    # r * (d_in + d_out): 2*(16+4)=40, 4*(768+768)=6144, 1*(2+2)=4
    assert lora_param_count(16, 4, 2) == 40
    assert lora_param_count(768, 768, 4) == 6144
    assert lora_param_count(2, 2, 1) == 4


def test_lora_forward_matches_hand_computed():
    x, W0, A, B, alpha, r = _tiny()
    out = lora_forward(x, W0, A, B, alpha, r)
    expected = np.array([[7.0, 14.0]])
    assert np.allclose(out, expected)


def test_merge_matches_hand_computed():
    x, W0, A, B, alpha, r = _tiny()
    merged = merge(W0, A, B, alpha, r)
    expected = np.array([[3.0, 4.0], [2.0, 5.0]])
    assert np.allclose(merged, expected)
    # merged forward must equal the unmerged LoRA forward
    assert np.allclose(x @ merged, np.array([[7.0, 14.0]]))
