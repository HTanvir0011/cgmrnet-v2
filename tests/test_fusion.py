import numpy as np
import pytest

torch = pytest.importorskip('torch')

from cgmr import fusion, method2, method4  # noqa: E402
from cgmr.b1_clinical import run as b1_run  # noqa: E402
from cgmr.geometry import CHANNELS  # noqa: E402


def test_model_starts_exactly_at_the_clinical_model():
    model = fusion.Residual(method2.InstanceMIL(10, 0.0))
    x, code, offset = torch.randn(5, 7, 10), torch.eye(4)[[0, 1, 2, 3, 0]], torch.randn(5)
    logit, _ = model(x, code, offset)
    assert torch.equal(logit, offset)
    h = torch.randn(5, 7, 64)
    assert torch.equal(fusion.FiLM(64)(h, code), h)


def test_rank_loss_uses_only_pairs_inside_a_stratum():
    f = torch.tensor([2.0, 0.0, 5.0, -1.0])
    y = torch.tensor([1, 0, 1, 0])
    stratum = torch.tensor([0, 0, 1, 1])
    expected = (np.log1p(np.exp(-2.0)) + np.log1p(np.exp(-6.0))) / 2  # the cross-stratum pairs (0, 3), (2, 1) are out
    assert fusion.rank_loss(f, y, stratum).item() == pytest.approx(expected, rel=1e-6)


def test_batches_take_four_and_four_from_two_mixed_strata():
    y = np.r_[np.ones(6), np.zeros(6), np.ones(5), np.zeros(9), np.ones(3)].astype(int)
    stratum = np.r_[np.zeros(12), np.ones(14), np.full(3, 2)].astype(int)  # stratum 2 holds only pCR
    sampler = fusion.StratumBatches(y, stratum, seed=0)
    for _ in range(50):
        b = sampler()
        assert len(b) == 16 and set(stratum[b]) == {0, 1}
        for s in (0, 1):
            assert (y[b][stratum[b] == s] == 1).sum() == 4 and (y[b][stratum[b] == s] == 0).sum() == 4


def test_orthogonal_draws_are_rotations_and_reflections():
    q = method4.orthogonal(np.random.default_rng(0), 2000)
    np.testing.assert_allclose(q @ q.transpose(0, 2, 1), np.broadcast_to(np.eye(3), q.shape), atol=1e-5)
    det = np.linalg.det(q)
    assert np.allclose(np.abs(det), 1, atol=1e-5) and 0.45 < (det < 0).mean() < 0.55


def test_clouds_move_positions_and_normals_together():
    rng = np.random.default_rng(0)
    u = rng.normal(size=(3, 2048, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)  # points on a sphere: the outward normal is the position direction
    feats = rng.normal(size=(3, 2048, len(CHANNELS))).astype(np.float16)
    feats[..., method4.NORMAL], feats[..., method4.POSITION] = u, 20 * u
    clouds = method4.Clouds(torch.as_tensor(feats), np.arange(3), seed=0)
    for x in [clouds.batch(torch.arange(3))] + clouds.views(torch.arange(3)):
        n, p = x[..., method4.NORMAL], x[..., method4.POSITION]
        assert torch.allclose(n.norm(dim=-1), torch.ones(1), atol=2e-3)
        cos = (n * p).sum(-1) / p.norm(dim=-1)
        assert cos.min() > 0.99  # still aligned after the joint rotation, despite the 0.2 mm jitter
    first, again = clouds.views(torch.arange(3)), clouds.views(torch.arange(3))
    assert all(torch.equal(a, b) for a, b in zip(first, again))


def test_dgcnn_ignores_point_order():
    torch.manual_seed(0)
    encoder = method4.DGCNN(0.0).eval()
    x, code = torch.randn(2, 64, len(CHANNELS)), torch.eye(4)[[0, 3]]
    perm = torch.randperm(64)
    with torch.no_grad():
        a, b = encoder(x, code), encoder(x[:, perm], code)
    assert a.shape == (2,) and torch.allclose(a, b, atol=1e-5)


def test_habitats_are_fit_on_training_patients_only():
    rng = np.random.default_rng(0)
    voxels = [rng.normal(size=(300, 3)).astype(np.float32) for _ in range(6)]
    shells = [rng.normal(size=(3, 16)).astype(np.float32) for _ in range(6)]
    a = method2.Bags(voxels, shells, np.arange(4), k=3, seed=0, device='cpu').x
    voxels[5] = voxels[5] * 10 + 7  # change a patient outside the training part
    b = method2.Bags(voxels, shells, np.arange(4), k=3, seed=0, device='cpu').x
    assert a.shape == (6, 3 + 3, 16 + 3 + 3)
    assert torch.equal(a[:5], b[:5]) and not torch.equal(a[5], b[5])


def test_nested_run_is_paired_with_b1_and_covers_everyone(cohort_and_folds):
    cohort, folds = cohort_and_folds
    rng = np.random.default_rng(1)
    method = method2.Method()
    method.voxels = [rng.normal(size=(200, 3)).astype(np.float32) for _ in range(len(cohort))]
    method.shells = [rng.normal(size=(3, 16)).astype(np.float32) for _ in range(len(cohort))]
    grid = {'k2_lam0.5': {'k': 2, 'lam': 0.5}}
    predictions, inner, selection = fusion.run_nested(method, cohort, folds, 'primary', grid, 'cpu',
                                                      epochs=1, log=lambda *_: None)
    assert predictions.pid.is_unique and len(predictions) == len(cohort)
    assert len(inner) == 4 * len(cohort)  # each outer split validates every non-test patient once
    b1, _ = b1_run(cohort, folds, 'primary')
    merged = predictions.merge(b1[['pid', 'p']], on='pid', suffixes=('', '_b1_file'))
    np.testing.assert_allclose(merged.p_b1, merged.p_b1_file, atol=1e-6)
    assert set(selection) == {str(f) for f in range(5)}
