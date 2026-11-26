import numpy as np
import pandas as pd
import pytest

from cgmr import gates
from cgmr.b1_clinical import GRID_C
from cgmr.b1_clinical import run as b1_run
from cgmr.baselines import GRID_L1, run_baseline
from cgmr.common import save_json
from cgmr.data import robustness_sample
from cgmr.geometry import move_edge
from cgmr.robustness import icc31, stable_features


def test_icc31_known_cases():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    assert icc31(a, a) == pytest.approx(1.0)
    assert icc31(a, a + 5) == pytest.approx(1.0)  # consistency ICC ignores a constant offset
    assert abs(icc31(a, rng.normal(size=500))) < 0.15
    assert 0.75 < icc31(a, a + rng.normal(scale=0.3, size=500)) < 0.98


def test_stable_features_need_every_perturbation():
    icc = pd.DataFrame({'feature': ['a', 'a', 'b', 'b', 'c', 'c'], 'perturbation': ['p', 'q'] * 3,
                        'icc': [0.9, 0.8, 0.9, 0.7, 0.95, np.nan]})
    assert stable_features(icc) == ['a']


def test_robustness_sample_is_proportional_and_fixed():
    trial = np.repeat(['ispy2', 'duke', 'ispy1'], [982, 296, 172])
    cohort = pd.DataFrame({'pid': [f'p{i:04d}' for i in range(len(trial))], 'trial': trial})
    sample = robustness_sample(cohort)
    counts = cohort.set_index('pid').loc[sample].trial.value_counts().to_dict()
    assert len(sample) == len(set(sample)) == 200
    assert counts == {'ispy2': 135, 'duke': 41, 'ispy1': 24}
    assert sample == robustness_sample(cohort)


def test_move_edge_by_one_voxel():
    mask = np.zeros((9, 9, 9), bool)
    mask[2:7, 2:7, 2:7] = True
    assert move_edge(mask, 0) is mask
    assert move_edge(mask, -1).sum() == 27
    assert move_edge(mask, 1).sum() == 125 + 6 * 25  # 6-connected: one layer on each face only


@pytest.mark.parametrize('penalty, grid', [('l2', GRID_C), ('l1', GRID_L1)])
def test_baseline_is_paired_with_b1(cohort_and_folds, penalty, grid):
    cohort, folds = cohort_and_folds
    rng = np.random.default_rng(2)
    cohort = cohort.assign(img_a=rng.normal(size=len(cohort)), img_b=rng.normal(size=len(cohort)))
    cohort.loc[:5, 'img_a'] = np.nan  # patients without imaging keep B1's inputs
    predictions, inner, selection = run_baseline(cohort, folds, 'primary', ['img_a', 'img_b'], penalty, grid)
    assert predictions.pid.is_unique and len(predictions) == len(cohort) and predictions.p.notna().all()
    assert len(inner) == 4 * len(cohort)
    b1, _ = b1_run(cohort, folds, 'primary')
    merged = predictions.merge(b1[['pid', 'p']], on='pid', suffixes=('', '_b1_file'))
    np.testing.assert_allclose(merged.p_b1, merged.p_b1_file, atol=1e-12)
    assert all(s['chosen'] in {f'C{c:g}' for c in grid} for s in selection.values())


def write_run(root, name, deltas_wanted):
    """A fake run whose outer split f has p informative (dC_strat > 0) when deltas_wanted[f] is True."""
    rng = np.random.default_rng(0)
    rows = []
    for outer, informative in enumerate(deltas_wanted):
        y = np.tile([0, 1], 40)
        noise = rng.normal(size=80)
        rows.append(pd.DataFrame({'pid': [f'{outer}-{i}' for i in range(80)], 'trial': 'ispy2', 'subtype': 'tnbc',
                                  'pcr': y, 'p_b1': noise, 'p': noise + (2.0 * y if informative else 0.0),
                                  'config': 'C1', 'outer': outer}))
    run = root / name / 'primary'
    run.mkdir(parents=True)
    pd.concat(rows).to_csv(run / 'inner_predictions.csv', index=False)
    save_json(run / 'selection.json', {str(f): {'chosen': 'C1'} for f in range(5)})


def test_gates_count_folds_and_refuse_an_early_no_go(tmp_path):
    write_run(tmp_path, 'B3', [True, True, True, False, False])
    write_run(tmp_path, 'M2', [True, True, False, False, False])
    g1 = gates.evaluate(1, tmp_path)
    assert g1['decision'] == 'go' and g1['models']['B3']['folds_passed'] == 3
    assert g1['missing'] == ['B5', 'B6', 'B7', 'B9']
    g2 = gates.evaluate(2, tmp_path)
    assert g2['decision'] == 'no-go' and g2['models']['M2']['folds_passed'] == 2
    (tmp_path / 'B3').rename(tmp_path / 'B3_old')
    write_run(tmp_path, 'B3', [False] * 5)
    assert gates.evaluate(1, tmp_path)['decision'] == 'incomplete'  # no pass yet, but B5, B6, B7 and B9 have not run
