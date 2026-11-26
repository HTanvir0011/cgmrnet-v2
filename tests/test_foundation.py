import importlib.util
from pathlib import Path

import numpy as np
import torch

spec = importlib.util.spec_from_file_location('foundation_run', Path(__file__).parents[1] / 'kaggle' / 'foundation_run.py')
foundation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(foundation)


def test_each_phase_becomes_a_grey_image_scaled_per_slice():
    slices = np.zeros((3, 3, 224, 224), np.uint8)
    slices[0, 1, :, 112:] = 200  # slice 0, early phase: half dark, half bright
    slices[2, 2] = 7  # a flat slice stays all zero instead of dividing by zero
    x = foundation.prepare(slices)
    assert x.shape == (9, 3, 1024, 1024)
    assert torch.equal(x[:, 0], x[:, 1]) and torch.equal(x[:, 0], x[:, 2])  # grey copied to 3 channels
    assert x[1].min() == 0 and x[1].max() == 1  # image 1 = slice 0, early phase, scaled to [0, 1]
    assert x[8].abs().max() == 0


def test_features_average_tokens_then_slices_per_phase():
    tokens = torch.zeros(9, 64, 64, 768)
    for s in range(3):
        for ph in range(3):
            tokens[s * 3 + ph] = 10 * ph + s  # phase sets the level, slice adds 0-2
    f = foundation.features(tokens, 3)
    assert f.shape == (3 * 768,)
    assert np.allclose(f.reshape(3, 768), np.array([1.0, 11.0, 21.0])[:, None])
