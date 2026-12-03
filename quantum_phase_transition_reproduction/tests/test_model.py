import numpy as np
import torch

from src.model import MLP, softmax_np


def test_architecture_shapes():
    model = MLP(1600, 2000, 100)
    x = torch.randn(8, 1600)
    logits = model(x)
    assert logits.shape == (8, 100)
    assert model.W2().shape == (100, 2000)
    assert model.W1().shape == (2000, 1600)


def test_softmax_rows_sum_to_one():
    rng = np.random.default_rng(0)
    p = softmax_np(rng.normal(size=(5, 100)))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.all(p >= 0)