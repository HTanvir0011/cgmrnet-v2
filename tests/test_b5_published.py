import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cgmr.b5_published import measures, scores


def fake(n=400, seed=0):
    """An informative published score and a retrained one that is noise: four inner runs per patient."""
    rng = np.random.default_rng(seed)
    cohort = pd.DataFrame({'pid': [f'P{i}' for i in range(n)], 'trial': rng.choice(['ispy2', 'duke'], n),
                           'subtype': rng.choice(['tnbc', 'her2pos'], n)})
    signal = rng.normal(size=n)
    cohort['pcr'] = (rng.random(n) < expit(1.5 * signal - 0.5)).astype(int)
    metadata = pd.DataFrame({'pid': cohort.pid, 'test': rng.choice([0, 1, 2], n)})
    published = pd.DataFrame({'pid': cohort.pid, 'DL_pred_pcr_mean': 0.5 + 0.01 * signal, 'DL_pred_pcr_min': 0.0})
    inner = pd.DataFrame({'pid': np.repeat(cohort.pid.to_numpy(), 4), 'p': rng.random(4 * n)})
    return cohort, metadata, published, inner


def test_scores_pair_each_patient_and_refuse_gaps():
    cohort, metadata, published, inner = fake()
    frame = scores(cohort, metadata, published, inner)
    assert len(frame) == len(cohort) and np.allclose(frame.retrained, inner.groupby('pid').p.mean().loc[frame.pid])
    with pytest.raises(ValueError, match='published'):
        scores(cohort, metadata, published.iloc[1:], inner)


def test_measures_find_the_informative_score_and_pair_the_difference():
    cohort, metadata, published, inner = fake()
    r = measures(scores(cohort, metadata, published, inner), n_boot=200)
    d = r['published_minus_retrained']
    assert r['published']['auc']['estimate'] > 0.7 and r['retrained']['auc']['estimate'] < 0.6
    assert d['auc']['ci_low'] > 0 and d['c_strat']['ci_low'] > 0 and 'p' not in r['published']['auc']
    assert set(r['published']['auc_by_trial']) == {'duke', 'ispy2'} and r['patients'] == len(cohort)
