import shutil
import sys

import numpy as np
import pandas as pd
import pytest

from cgmr import primary_test as pt
from cgmr.ablations import c_strat
from test_ensemble import write_runs


def write_candidates(root):
    """Fake runs in the runners' layout: B3 (informative over B1) plays E1, B7 (noise) Methods 2 and 4, B5 (image
    only) Both; B1's own run holds their paired p_b1."""
    write_runs(root)
    for source, name in (('B7', 'M2'), ('B7', 'M4'), ('B5', 'Both'), ('B3', 'E1')):
        shutil.copytree(root / source, root / name)
    b1 = pd.read_csv(root / 'B3' / 'primary' / 'predictions.csv')
    b1 = b1.assign(p=b1.p_b1).drop(columns=['p_b1', 'config'])
    (root / 'B1' / 'primary').mkdir(parents=True)
    b1.to_csv(root / 'B1' / 'primary' / 'predictions.csv', index=False)
    return b1


def test_each_split_takes_the_best_candidate_and_a_tie_goes_to_the_first(tmp_path):
    write_candidates(tmp_path)
    selection = pt.choose(tmp_path)
    assert [s['chosen'] for s in selection.values()] == ['E1'] * 5 and all(s['margin'] > 0 for s in selection.values())
    shutil.rmtree(tmp_path / 'M4')
    shutil.copytree(tmp_path / 'E1', tmp_path / 'M4')  # level with E1 and earlier in the protocol's order
    assert [s['chosen'] for s in pt.choose(tmp_path).values()] == ['M4'] * 5


def test_the_test_takes_each_split_from_its_choice_against_b1(tmp_path):
    b1 = write_candidates(tmp_path)
    selection = pt.choose(tmp_path)
    selection['2']['chosen'] = 'M2'  # one split from another candidate
    final = pt.final_predictions(tmp_path, selection, pt.IDS + ['p_b1', 'p'])
    pt.check(final, b1)
    e1, m2 = (pd.read_csv(tmp_path / n / 'primary' / 'predictions.csv') for n in ('E1', 'M2'))
    expected = pd.concat([e1[e1.outer != 2], m2[m2.outer == 2]]).set_index('pid').p
    assert np.allclose(final.set_index('pid').p.sort_index(), expected.sort_index())
    result = pt.primary_test(final, b1, n_boot=200)
    d = result['delta_c_strat']
    assert np.isclose(d['estimate'], c_strat(final, 'p') - c_strat(b1, 'p'))
    assert d['ci_low'] < d['estimate'] < d['ci_high']
    assert result['success'] and result['meaningful'] and not (result['informative_null'] or result['inconclusive'])


def test_the_sealed_run_never_reads_the_outer_predictions(tmp_path, monkeypatch):
    write_candidates(tmp_path / 'runs')
    for name in pt.CANDIDATES:
        path = tmp_path / 'runs' / name / 'primary' / 'predictions.csv'
        pd.read_csv(path).drop(columns='p').to_csv(path, index=False)
    monkeypatch.setattr(sys, 'argv', ['primary_test', '--output-dir', str(tmp_path)])
    pt.main()
    assert (tmp_path / 'primary_test' / 'final_pipeline.json').exists()
    assert not (tmp_path / 'primary_test' / 'primary_test.json').exists()
    monkeypatch.setattr(sys, 'argv', ['primary_test', '--output-dir', str(tmp_path), '--unseal'])
    with pytest.raises(ValueError, match=r"\['p'\]"):  # the test itself needs them
        pt.main()


@pytest.mark.parametrize('break_it, message', [
    (lambda f: f.iloc[1:], 'every patient'),
    (lambda f: f.assign(outer=(f.outer + 1) % 5), 'disagree on outer'),
    (lambda f: f.assign(p_b1=f.p_b1 * 1.01), 'not paired'),
])
def test_the_final_pipeline_must_match_b1s_run(tmp_path, break_it, message):
    b1 = write_candidates(tmp_path)
    final = pt.final_predictions(tmp_path, pt.choose(tmp_path), pt.IDS + ['p_b1'])
    pt.check(final, b1)
    with pytest.raises(ValueError, match=message):
        pt.check(break_it(final), b1)
