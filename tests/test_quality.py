import numpy as np

from cgmr.build_quality import compare


def cube(shift=0):
    mask = np.zeros((20, 40, 40), bool)
    mask[5:15, 10 + shift:30 + shift, 10:30] = True
    return mask


def test_identical_masks_agree_perfectly():
    q = compare(cube(), cube(), (2.0, 1.0, 1.0))
    assert q == {'dice': 1.0, 'hd95_mm': 0.0, 'assd_mm': 0.0, 'missed': False}


def test_a_two_voxel_shift_is_measured_in_mm():
    q = compare(cube(), cube(shift=2), (2.0, 0.5, 0.5))  # 2 voxels at 0.5 mm along a 20-voxel side
    assert abs(q['dice'] - 18 / 20) < 1e-9
    assert 0 < q['assd_mm'] < q['hd95_mm'] <= 1.0 + 1e-9


def test_a_missed_tumour():
    q = compare(cube(), np.zeros((20, 40, 40), bool), (2.0, 1.0, 1.0))
    assert q['missed'] and q['dice'] == 0 and np.isnan(q['hd95_mm'])
