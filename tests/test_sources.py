"""MAMA-MIA loading (protocol 2) and the builders on one synthetic MAMA-MIA-like case."""
import gzip
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from cgmr import build_crops, build_geometry, mamamia, sources


def write_niigz(path, array, zooms):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(nib.Nifti1Image(np.asarray(array), np.diag([*zooms, 1.0])).to_bytes()))


def write_case(root, case, phases, mask, zooms):
    for p, image in enumerate(phases):
        write_niigz(root / 'images' / case / f'{case}_{p:04d}.niigz', image, zooms)
    write_niigz(root / 'segmentations' / 'expert' / f'{case}.niigz', mask.astype(np.uint8), zooms)


def test_load_case_moves_the_slice_axis_first_and_cuts_the_window(tmp_path):
    shape = (300, 280, 20)
    ramp = np.broadcast_to(np.arange(shape[0], dtype=np.float32)[:, None, None] + 1, shape)  # file axis 0 index + 1
    mask = np.zeros(shape, bool)
    mask[245:256, 35:46, 8:12] = True
    write_case(tmp_path, 'DUKE_001', [1000 * p + ramp for p in range(4)], mask, (0.7, 0.7, 2.0))
    (pre, early, late), m, spacing = mamamia.load_case(tmp_path, 'DUKE_001')
    assert spacing == pytest.approx((2.0, 0.7, 0.7))
    automatic = np.zeros(shape, bool)
    automatic[248:253, 38:43, 9:11] = True
    write_niigz(tmp_path / 'automatic' / 'DUKE_001.nii.gz', automatic.astype(np.uint8), (0.7, 0.7, 2.0))
    _, a, _ = mamamia.load_case(tmp_path, 'DUKE_001', tmp_path / 'automatic')
    assert a.shape == m.shape and a.sum() == automatic.sum() and (a <= m).all()  # same window as the expert mask
    assert pre.shape == early.shape == late.shape == m.shape == (20, 256, 256)
    # file axis 0 is now axis 1; centred on the tumour (x = 250), its window is clipped to start at 300 - 256 = 44
    assert (pre[0, 0, 0], early[0, 0, 0], late[0, 0, 0]) == (45, 1045, 3045)  # phases 0, 1 and the last
    assert m.sum() == mask.sum()


@pytest.mark.parametrize('zooms, order', [((2.0, 0.8, 0.8), (0, 1, 2)), ((1.0, 1.0, 1.0), (2, 0, 1))])
def test_load_case_takes_the_thickest_axis_as_slices(tmp_path, zooms, order):
    shape = (12, 60, 50)
    mask = np.zeros(shape, bool)
    mask[5:7, 20:30, 20:30] = True
    write_case(tmp_path, 'ISPY1_1001', [np.full(shape, p + 1.0) for p in range(3)], mask, zooms)
    images, m, spacing = mamamia.load_case(tmp_path, 'ISPY1_1001')
    assert m.shape == tuple(shape[a] for a in order) and spacing == pytest.approx(tuple(zooms[a] for a in order))
    assert [float(i.mean()) for i in images] == [1.0, 2.0, 3.0]


def test_load_case_refuses_missing_phases_and_empty_masks(tmp_path):
    shape = (8, 8, 8)
    write_case(tmp_path, 'A_1', [np.ones(shape)] * 2, np.ones(shape, bool), (1, 1, 1))
    with pytest.raises(FileNotFoundError):
        mamamia.load_case(tmp_path, 'A_1')
    write_case(tmp_path, 'A_2', [np.ones(shape)] * 3, np.zeros(shape, bool), (1, 1, 1))
    with pytest.raises(ValueError):
        mamamia.load_case(tmp_path, 'A_2')


def test_kaggle_cases_hold_no_labels_and_key_nact_apart(tmp_path):
    n, rng = 300, np.random.default_rng(0)
    (tmp_path / 'tables').mkdir()
    cohort = pd.DataFrame({'pid': [f'p{i:03d}' for i in range(n)], 'key': np.arange(n),
                           'trial': rng.choice(['ispy2', 'duke', 'ispy1'], n), 'pcr': rng.integers(0, 2, n),
                           'mama_mia_id': [f'C_{i}' if i % 50 else np.nan for i in range(n)]})
    cohort.to_csv(tmp_path / 'tables' / 'cohort.csv', index=False)
    cohort[['pid', 'key', 'trial']].assign(cv_fold=0).to_csv(tmp_path / 'tables' / 'folds.csv', index=False)
    clinical = pd.DataFrame({'patient_id': ['NACT_07', 'NACT_12', 'DUKE_001'], 'dataset': ['NACT', 'NACT', 'DUKE']})
    table = sources.kaggle_cases(tmp_path, clinical)
    assert list(table.columns) == ['key', 'pid', 'trial', 'mama_mia_id', 'robustness']
    assert len(table) == n - 6 + 2 and table.robustness.sum() == 200
    nact = table[table.trial == 'nact']
    assert nact.key.tolist() == [10007, 10012] and not nact.robustness.any()


def test_builders_run_on_a_mama_mia_case(tmp_path):
    shape, zooms = (120, 110, 24), (0.8, 0.8, 2.0)
    x, y, z = np.meshgrid(*[(np.arange(n) - n / 2) * s for n, s in zip(shape, zooms)], indexing='ij')
    tumour = (x / 12) ** 2 + (y / 10) ** 2 + (z / 8) ** 2 <= 1
    pre = np.full(shape, 100, np.float32)
    phases = [pre, pre + 80 * tumour, pre + 70 * tumour, pre + 60 * tumour]
    write_case(tmp_path / 'mama_mia', 'DUKE_001', phases, tumour, zooms)
    row = SimpleNamespace(pid='DUKE_001', key=7, trial='duke', mama_mia_id='DUKE_001')
    source = ('mamamia', tmp_path / 'mama_mia')

    out = tmp_path / 'geometry'
    for sub in ('surface_profiles', 'habitat_inputs', 'meshes'):
        (out / sub).mkdir(parents=True)
    record, shape_row, shells = build_geometry.process((row, source, out, 'default', 0))
    assert record['error'] == ''
    assert abs(record['vol_mask_ml'] - 4 / 3 * np.pi * 12 * 10 * 8 / 1000) < 0.1 * 4.02
    assert np.isnan(record['tum_vol_meta']) and not record['touches_crop_border'] and shape_row['key'] == 7
    assert record['repair_rounds'] == 1 and not record['excluded_shape']
    with np.load(out / 'surface_profiles' / '7.npz') as f:
        assert f['features'].shape[0] == 2048 and np.isfinite(f['features']).all()
    assert (out / 'habitat_inputs' / '7.npz').exists() and (out / 'meshes' / 'DUKE_001.ply').exists()

    crops = tmp_path / 'crops'
    crops.mkdir()
    assert build_crops.process((row, source, crops))['error'] == ''
    with np.load(crops / '7.npz') as f:
        assert f['slices'].shape == (3, 3, 224, 224) and f['cube'].shape == (3, 64, 64, 64)
        assert f['slices'][:, 1].mean() > f['slices'][:, 0].mean()  # the early phase enhances


def test_a_mesh_still_open_after_the_second_repair_loses_only_its_shape_row(tmp_path, monkeypatch):
    shape, zooms = (60, 60, 16), (0.8, 0.8, 2.0)
    x, y, z = np.meshgrid(*[(np.arange(n) - n / 2) * s for n, s in zip(shape, zooms)], indexing='ij')
    tumour = (x / 10) ** 2 + (y / 9) ** 2 + (z / 7) ** 2 <= 1
    pre = np.full(shape, 100, np.float32)
    write_case(tmp_path / 'mama_mia', 'DUKE_002', [pre, pre + 80 * tumour, pre + 60 * tumour], tumour, zooms)
    clean = build_geometry.g.clean_mesh

    def with_a_fin(*args, **kwargs):  # a triangle hanging off one edge: not edge-manifold
        verts, faces = clean(*args, **kwargs)
        a, b = faces[0, :2]
        return np.vstack([verts, verts[[a, b]].mean(0) + 3.0]), np.vstack([faces, [[a, b, len(verts)]]])

    monkeypatch.setattr(build_geometry.g, 'clean_mesh', with_a_fin)
    monkeypatch.setattr(build_geometry.g, 'repair_mesh', lambda verts, faces: (verts, faces))  # a repair that fails
    out = tmp_path / 'geometry'
    for sub in ('surface_profiles', 'habitat_inputs', 'meshes'):
        (out / sub).mkdir(parents=True)
    row = SimpleNamespace(pid='DUKE_002', key=8, trial='duke', mama_mia_id='DUKE_002')
    record, shape_row, shells = build_geometry.process((row, ('mamamia', tmp_path / 'mama_mia'), out, 'default', 0))
    assert record['error'] == '' and record['repair_rounds'] == 2 and record['excluded_shape']
    assert shape_row is None and shells and (out / 'surface_profiles' / '8.npz').exists()
