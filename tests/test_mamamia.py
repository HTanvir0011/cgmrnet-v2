import zipfile

import numpy as np
import pandas as pd
import pytest

from cgmr.mamamia import chemo_classes, mama_mia_id, unpack


def test_ids_map_each_trial():
    assert mama_mia_id('Breast_MRI_002', 'duke') == 'DUKE_002'
    assert mama_mia_id('ISPY1_1001', 'ispy1') == 'ISPY1_1001'
    assert mama_mia_id('ACRIN-6698-102212', 'ispy2') == 'ISPY2_102212'


def test_chemo_classes_follow_the_recorded_agents():
    clinical = pd.DataFrame({
        'dataset': ['ISPY2', 'ISPY2', 'ISPY2', 'NACT', 'DUKE', 'ISPY1'],
        'nac_agent': ['Paclitaxel + ABT 888 + Carboplatin', 'T-DM1 + Pertuzumab', 'Paclitaxel + Pembrolizumab',
                      'FEC100', np.nan, np.nan],
        'anti_her2_neu_therapy': [np.nan, np.nan, np.nan, np.nan, 1.0, np.nan]})
    c = chemo_classes(clinical)
    assert c.loc[0].tolist() == [1, 0, 1, 0, 0]  # backbone, anti-HER2, platinum/PARP, immunotherapy, other
    assert c.loc[1].tolist() == [0, 1, 0, 0, 0]
    assert c.loc[2].tolist() == [1, 0, 0, 1, 0]
    assert c.loc[3].tolist() == [1, 0, 0, 0, 0]  # FEC100 holds an anthracycline
    assert c.loc[4, 'chemo_anti_her2'] == 1 and c.loc[4].isna().sum() == 4  # Duke: anti-HER2 only
    assert c.loc[5].isna().all()  # I-SPY1: nothing recorded


def test_study_cohort_drops_patients_without_a_mama_mia_case(tmp_path):
    from cgmr.data import load_tables
    (tmp_path / 'tables').mkdir()
    pd.DataFrame({'pid': ['a', 'b', 'c'], 'mama_mia_id': ['A', np.nan, 'C']}).to_csv(tmp_path / 'tables' / 'cohort.csv', index=False)
    pd.DataFrame({'pid': ['a', 'b', 'c'], 'cv_fold': [0, 1, 2]}).to_csv(tmp_path / 'tables' / 'folds.csv', index=False)
    cohort, folds = load_tables(tmp_path)
    assert cohort.pid.tolist() == ['a', 'c'] and folds.cv_fold.tolist() == [0, 2]


def test_unpack_renames_and_refuses_escapes(tmp_path):
    good = tmp_path / 'good.zip'
    with zipfile.ZipFile(good, 'w') as z:
        z.writestr('mama_mia/segmentations/expert/DUKE_001.niigz', b'x')
        z.writestr('mama_mia/clinical_and_imaging_info.xlsx', b'y')
    assert unpack(good, tmp_path / 'root') == 2
    assert (tmp_path / 'root' / 'segmentations' / 'expert' / 'DUKE_001.nii.gz').exists()
    bad = tmp_path / 'bad.zip'
    with zipfile.ZipFile(bad, 'w') as z:
        z.writestr('../outside.txt', b'z')
    with pytest.raises(ValueError):
        unpack(bad, tmp_path / 'root')
