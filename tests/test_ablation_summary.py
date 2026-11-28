import shutil

import numpy as np
import pandas as pd

from cgmr.ablations import c_strat, summarise
from cgmr.gates import fold_deltas
from test_ensemble import write_runs


def test_a_variant_is_compared_with_the_main_run_on_its_own_patients(tmp_path):
    write_runs(tmp_path)  # fake B3, B5 and B7 runs in the runners' layout, paired with the same B1
    shutil.copytree(tmp_path / 'B3', tmp_path / 'M2')
    shutil.copytree(tmp_path / 'B7', tmp_path / 'M2-X')
    path = tmp_path / 'M2-X' / 'primary' / 'inner_predictions.csv'
    variant = pd.read_csv(path)
    variant[variant.key % 10 != 0].to_csv(path, index=False)  # like H6: some patients have no input
    table = summarise(tmp_path, 'M2').set_index(['variant', 'outer'])
    assert (table.loc['main', 'd_main'] == 0).all()
    x = table.loc['X']
    main = pd.read_csv(tmp_path / 'M2' / 'primary' / 'inner_predictions.csv')
    main = main[(main.config == 'C1') & (main.outer == 0) & (main.key % 10 != 0)]
    assert np.isclose(x.loc[0, 'c_strat_main'], c_strat(main, 'p'))  # the main run on the variant's patients
    deltas = fold_deltas(tmp_path / 'M2-X' / 'primary')
    assert np.allclose(x.d_b1, [deltas[str(o)] for o in x.index])  # the same dC_strat as the gates


def test_a_variant_can_be_the_reference(tmp_path):  # Method 4's ablations fit λ = 0 only, so A3 is their reference
    write_runs(tmp_path)
    shutil.copytree(tmp_path / 'B3', tmp_path / 'M4')
    shutil.copytree(tmp_path / 'B7', tmp_path / 'M4-A3')
    table = summarise(tmp_path, 'M4', reference='A3').set_index(['variant', 'outer'])
    assert (table.loc['A3', 'd_A3'] == 0).all()
    assert np.allclose(table.loc['main', 'd_A3'], table.loc['main', 'c_strat'] - table.loc['A3', 'c_strat'])
