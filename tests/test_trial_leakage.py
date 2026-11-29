import json
import sys

import numpy as np
import pandas as pd
import pytest

from cgmr import trial_leakage as tl
from cgmr.fusion import save_embeddings
from cgmr.geometry import region_descriptor

TRIALS = np.array(['ispy2', 'duke', 'ispy1'])


def tables(root, n, seed=0):
    """A synthetic study cohort and its fold table (folds 0-4) in tables/."""
    rng = np.random.default_rng(seed)
    cohort = pd.DataFrame({'pid': [f'p{i:03d}' for i in range(n)], 'key': np.arange(n),
                           'trial': TRIALS[rng.choice(3, n, p=[0.6, 0.25, 0.15])]})
    folds = cohort[['pid', 'trial']].assign(cv_fold=np.arange(n) % 5)
    (root / 'tables').mkdir(parents=True)
    cohort.to_csv(root / 'tables' / 'cohort.csv', index=False)
    folds.to_csv(root / 'tables' / 'folds.csv', index=False)
    return cohort, folds


def write_m4_run(run_dir, cohort, folds, chosen, rng):
    """Method 4's layout: every fit's validation and test patients under two configs, of which only lam1 carries
    the trial."""
    onehot = (cohort.trial.to_numpy()[:, None] == TRIALS).astype(float)
    rows = []
    for outer in range(5):
        for run in sorted(set(range(5)) - {outer}):
            for config, signal in (('lam0', 0.0), ('lam1', 3.0)):
                for part, f in (('val', run), ('test', outer)):
                    m = (folds.cv_fold == f).to_numpy()
                    z = rng.normal(size=(m.sum(), 16))
                    z[:, 13:] += signal * onehot[m]
                    rows.append({'key': cohort.key.to_numpy()[m], 'z': z.astype(np.float16), 'part': part,
                                 'config': config, 'outer': outer, 'run': run})
    run_dir.mkdir(parents=True)
    save_embeddings(run_dir / 'embeddings.npz', rows)
    (run_dir / 'selection.json').write_text(json.dumps({str(o): {'chosen': chosen} for o in range(5)}))


def test_method4_is_tested_inside_each_fit_at_the_chosen_config(tmp_path):
    cohort, folds = tables(tmp_path, 400)
    run_dir = tmp_path / 'm4'
    write_m4_run(run_dir, cohort, folds, 'lam1', np.random.default_rng(1))
    result = tl.embedding_test(run_dir, cohort, folds)
    assert len(result['fits']) == 20 and all(f['patients'] == 160 for f in result['fits'])  # its two folds
    assert result['auc'] > 0.9
    (run_dir / 'selection.json').write_text(json.dumps({str(o): {'chosen': 'lam0'} for o in range(5)}))
    assert tl.embedding_test(run_dir, cohort, folds)['auc'] < tl.THRESHOLD
    with np.load(run_dir / 'embeddings.npz') as z:
        e = {f: z[f][1:] for f in z.files}  # one patient missing from the first lam0 fit
    np.savez_compressed(run_dir / 'embeddings.npz', **e)
    with pytest.raises(ValueError, match='once each'):
        tl.embedding_test(run_dir, cohort, folds)


def test_kinetic_features_are_the_tumour_and_shell_statistics(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / 'habitat_inputs').mkdir()
    kinetics = {0: rng.normal(size=(4096, 3)).astype(np.float16), 1: rng.normal(size=(50, 3)).astype(np.float16)}
    shells = {k: rng.normal(size=(3, 16)).astype(np.float32) for k in kinetics}  # a small tumour has fewer voxels
    for k in kinetics:
        np.savez(tmp_path / 'habitat_inputs' / f'{k}.npz', kinetics=kinetics[k], shells=shells[k])
    x = tl.kinetic_features(tmp_path, [0, 1])
    assert x.shape == (2, 60)
    for i, k in enumerate(kinetics):
        assert np.allclose(x[i, :15], region_descriptor(kinetics[k].astype(np.float32), 1.0)[1:])
        assert np.allclose(x[i, 15:], shells[k][:, 1:].ravel())
    assert np.isclose(x[1, 0], kinetics[1][:, 0].astype(np.float32).mean())  # the tumour's mean wash-in first
    centre, scale = rng.normal(size=(2, 3)), rng.uniform(0.5, 2.0, size=(2, 3))  # REF: per patient and map
    normalised = tl.kinetic_features(tmp_path, [0, 1], (centre, scale))
    for i in range(2):
        stats = x[i].reshape(4, 3, 5)  # tumour and three shells x maps x (mean, SD, p10, p50, p90)
        expected = (stats - centre[i][:, None]) / scale[i][:, None]
        expected[:, :, 1] = stats[:, :, 1] / scale[i]
        assert np.allclose(normalised[i].reshape(4, 3, 5), expected, atol=1e-4)


def test_main_flags_the_inputs_that_carry_the_trial(tmp_path, monkeypatch):
    n = 300
    cohort, folds = tables(tmp_path, n)
    rng = np.random.default_rng(2)
    geometry, habitat = tmp_path / 'closed', tmp_path / 'unclosed'
    geometry.mkdir()
    (habitat / 'habitat_inputs').mkdir(parents=True)
    volume = np.exp(rng.normal(10, 0.3, n) + (cohort.trial == 'duke').to_numpy())  # Duke's tumours are larger
    shape = pd.DataFrame({'pid': cohort.pid, 'key': cohort.key, 'volume_mm3': volume,
                          'shape_index_mean': rng.normal(size=n), 'curvedness_mean': rng.normal(size=n)})
    shape.iloc[1:].to_csv(geometry / 'shape_features.csv', index=False)  # one mesh excluded from the shape analyses
    for k in cohort.key:
        np.savez(habitat / 'habitat_inputs' / f'{k}.npz', kinetics=rng.normal(size=(200, 3)).astype(np.float16),
                 shells=rng.normal(size=(3, 16)).astype(np.float32))
    (tmp_path / 'stable.json').write_text(json.dumps({'features': ['volume_mm3', 'shape_index_mean']}))
    write_m4_run(tmp_path / 'runs' / 'M4' / 'primary', cohort, folds, 'lam1', rng)
    monkeypatch.setattr(sys, 'argv', ['trial_leakage', '--output-dir', str(tmp_path), '--geometry', str(geometry),
                                      '--habitat-geometry', str(habitat), '--stable', str(tmp_path / 'stable.json'),
                                      '--m4-run', str(tmp_path / 'runs' / 'M4' / 'primary')])
    tl.main()
    result = json.loads((tmp_path / 'trial_leakage' / 'main' / 'trial_leakage.json').read_text())
    assert result['shape']['patients'] == n - 1 and result['shape']['features'] == 2
    assert result['kinetic_maps']['patients'] == n and result['kinetic_maps']['features'] == 60
    assert {k: r['exceeds_threshold'] for k, r in result.items()} == {'shape': True, 'kinetic_maps': False,
                                                                      'method4': True}
    assert result['shape']['ci'][0] < result['shape']['auc'] < result['shape']['ci'][1]
    assert result['method4']['sensitivity_analysis'] == 'isotropic 1 mm resampling before meshing'
    assert result['kinetic_maps']['sensitivity_analysis'] is None
