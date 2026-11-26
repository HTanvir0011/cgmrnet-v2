import numpy as np
import pandas as pd

from cgmr.qa import check


def test_qa_rules_on_a_small_cohort():
    cohort = pd.DataFrame({'key': range(6), 'trial': ['ispy2'] * 4 + ['duke'] * 2, 'spacing_z': 2.0,
                           'spacing_xy': 0.7, 'tum_vol_meta': [10.0] * 6})
    qa = pd.DataFrame({'key': range(5), 'error': [np.nan, np.nan, np.nan, np.nan, 'ValueError: empty expert mask'],
                       'seconds': 10.0, 'spacing_slice': 2.0, 'spacing_row': [0.7, 0.7, 0.71, 0.9, np.nan],
                       'spacing_col': [0.7, 0.7, 0.71, 0.9, np.nan], 'vol_mask_ml': [9.0, 11.0, 10.0, 10.0, np.nan],
                       'pass_qa': [True, True, True, False, np.nan], 'flag_topology': [True, True, False, True, np.nan],
                       'flag_multifocal': False, 'touches_crop_border': [False, False, False, True, np.nan]})
    summary, by_trial = check(qa, cohort)
    assert summary['processed'] == 5 and summary['errors'] == 1 and summary['not_processed_keys'] == [5]
    assert summary['error_keys'] == [4] and summary['spacing_outliers'] == [3]
    assert summary['inplane_within_2pct'] == 0.75 and not summary['spacing_rule_pass']  # 0.71 is within 2%; 0.9 is not
    assert summary['not_genus0_share'] == 0.75 and summary['contingency_applies']
    assert by_trial.loc['duke', 'errors'] == 1 and by_trial.loc['ispy2', 'touches_border'] == 1
    assert by_trial.loc['ispy2', 'volume_ratio_median'] == 1.0
