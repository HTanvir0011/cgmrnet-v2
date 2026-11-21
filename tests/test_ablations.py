import numpy as np
import pytest

torch = pytest.importorskip('torch')

from cgmr import fusion, method2, method4  # noqa: E402
from cgmr.b1_clinical import ClinicalModel  # noqa: E402
from cgmr.b1_clinical import run as b1_run  # noqa: E402
from cgmr.geometry import CHANNELS  # noqa: E402


def test_joint_frame_starts_at_b1(cohort_and_folds):
    cohort, _ = cohort_and_folds
    clin = ClinicalModel(1.0).fit(cohort)
    model = fusion.build_model('joint', method2.InstanceMIL(10, 0.0), clin)
    side = torch.tensor((clin._matrix(cohort) - clin.mean) / clin.std, dtype=torch.float32)
    logit, _ = model(torch.randn(len(cohort), 5, 10), torch.zeros(len(cohort), 4), side)
    np.testing.assert_allclose(logit.detach().numpy(), clin.logit(cohort), atol=1e-4)
    assert any(p is model.clin.weight for p in model.parameters())  # trained, not frozen


def test_concat_frame_scores_the_fused_logit():
    model = fusion.build_model('concat', method2.InstanceMIL(10, 0.0), type('C', (), {'columns': list('abcde')}))
    logit, f = model(torch.randn(4, 7, 10), torch.zeros(4, 4), torch.randn(4, 5))
    assert logit.shape == (4,) and f is logit


@pytest.mark.parametrize('variant, kept', [('A3', {'k2_lam0', 'k3_lam0', 'k4_lam0'}),
                                           ('H3', {'k2_lam0', 'k2_lam0.5', 'k2_lam1'}),
                                           ('H5-k4', {'k4_lam0', 'k4_lam0.5', 'k4_lam1'})])
def test_variant_grid_filters(variant, kept):
    _, keep = fusion.VARIANTS[variant]
    assert {n for n, c in method2.Method.grid.items() if keep(c)} == kept


@pytest.mark.parametrize('parts, n', [('both', 3 + 3), ('habitats', 3), ('shells', 3)])
def test_bags_keep_the_chosen_instances(parts, n):
    rng = np.random.default_rng(0)
    voxels = [rng.normal(size=(200, 3)).astype(np.float32) for _ in range(5)]
    shells = [rng.normal(size=(3, 16)).astype(np.float32) for _ in range(5)]
    x = method2.Bags(voxels, shells, np.arange(4), k=3, seed=0, device='cpu', parts=parts).x
    assert x.shape == (5, n, 16 + n)
    assert method2.Method().encoder({'k': 3, 'parts': parts, 'dropout': 0.0}).l1.in_features == 16 + n


def test_s_ablations_keep_geometry_and_their_profile_part():
    sizes = {name: len(method4.kept_channels(name)) for name in ('geometry', 'surface', 'inner', 'outer')}
    assert sizes == {'geometry': 8, 'surface': 8 + 3, 'inner': 8 + 9 + 2, 'outer': 8 + 15}
    position = set(range(method4.POSITION.start, method4.POSITION.stop))
    assert all(position <= set(method4.kept_channels(name)) for name in sizes)
    feats = np.random.default_rng(0).normal(size=(2, 2048, len(CHANNELS))).astype(np.float16)
    x = method4.Clouds(torch.as_tensor(feats), np.arange(2), seed=0, channels='geometry').views(torch.arange(2))[0]
    dropped = sorted(set(range(len(CHANNELS))) - set(method4.kept_channels('geometry')))
    assert torch.count_nonzero(x[..., dropped]) == 0 and torch.count_nonzero(x[..., method4.POSITION]) > 0


@pytest.mark.parametrize('switches', [{'frame': 'concat'}, {'frame': 'joint'}, {'film': False}])
def test_ablation_runs_stay_paired_with_b1(cohort_and_folds, switches):
    cohort, folds = cohort_and_folds
    rng = np.random.default_rng(1)
    method = method2.Method()
    method.voxels = [rng.normal(size=(200, 3)).astype(np.float32) for _ in range(len(cohort))]
    method.shells = [rng.normal(size=(3, 16)).astype(np.float32) for _ in range(len(cohort))]
    predictions, _, _ = fusion.run_nested(method, cohort, folds, 'primary', {'k2_lam0.5': {'k': 2, 'lam': 0.5}},
                                          'cpu', epochs=1, log=lambda *_: None, switches=switches)
    assert predictions.pid.is_unique and len(predictions) == len(cohort) and predictions.p.notna().all()
    b1, _ = b1_run(cohort, folds, 'primary')
    merged = predictions.merge(b1[['pid', 'p']], on='pid', suffixes=('', '_b1_file'))
    np.testing.assert_allclose(merged.p_b1, merged.p_b1_file, atol=1e-6)
