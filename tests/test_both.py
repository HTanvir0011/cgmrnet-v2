import numpy as np
import pytest

torch = pytest.importorskip('torch')

from cgmr import both, fusion, method4  # noqa: E402
from cgmr.b1_clinical import run as b1_run  # noqa: E402
from cgmr.geometry import CHANNELS  # noqa: E402


def inputs(n, k, points, rng):
    """A Method 2 bag (k habitats + 3 shells: 16 values and the instance type) and a Method 4 cloud per patient."""
    bags = torch.as_tensor(rng.normal(size=(n, k + 3, 16 + k + 3)), dtype=torch.float32)
    clouds = torch.as_tensor(rng.normal(size=(n, points, len(CHANNELS))), dtype=torch.float32)
    return bags, clouds


def test_both_starts_at_b1_and_joins_the_two_embeddings():
    cfg = dict(both.Method.defaults, k=3)
    encoder = both.Method().encoder(cfg).eval()
    x, code, offset = inputs(4, 3, 64, np.random.default_rng(0)), torch.eye(4), torch.randn(4)
    logit, _ = fusion.Residual(encoder)(x, code, offset)
    assert torch.equal(logit, offset)
    assert encoder.embed(x, code).shape == (4, 64 + 128)
    assert not hasattr(encoder.m2, 'out') and not hasattr(encoder.m4, 'out')  # one shared score layer
    concat = fusion.build_model('concat', both.Method().encoder(cfg), type('C', (), {'columns': list('abcde')}))
    assert concat(x, code, torch.randn(4, 5))[0].shape == (4,)  # A1 runs on Both too


def test_both_nested_run_is_paired_with_b1_and_covers_everyone(cohort_and_folds, monkeypatch):
    monkeypatch.setattr(method4, 'POINTS', 64)  # small clouds keep the test fast; the code path is the same
    cohort, folds = cohort_and_folds
    rng, n = np.random.default_rng(1), len(cohort)
    method = both.Method()
    method.m2.voxels = [rng.normal(size=(200, 3)).astype(np.float32) for _ in range(n)]
    method.m2.shells = [rng.normal(size=(3, 16)).astype(np.float32) for _ in range(n)]
    method.m4.feats = rng.normal(size=(n, 128, len(CHANNELS))).astype(np.float16)
    predictions, inner, selection = fusion.run_nested(method, cohort, folds, 'primary', {'k2_lam0.5': {'k': 2, 'lam': 0.5}},
                                                      'cpu', epochs=1, log=lambda *_: None)
    assert predictions.pid.is_unique and len(predictions) == n and len(inner) == 4 * n
    b1, _ = b1_run(cohort, folds, 'primary')
    merged = predictions.merge(b1[['pid', 'p']], on='pid', suffixes=('', '_b1_file'))
    np.testing.assert_allclose(merged.p_b1, merged.p_b1_file, atol=1e-6)
    assert set(selection) == {str(f) for f in range(5)}
