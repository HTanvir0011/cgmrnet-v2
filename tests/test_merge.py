import json

import numpy as np
import pandas as pd
import pytest

from cgmr.merge_geometry import merge


def folder(root, rows, value):
    """A geometry folder with the builder's files for (key, closed, vertex, excluded) rows; value seeds the numbers."""
    for sub in ('surface_profiles', 'habitat_inputs', 'meshes'):
        (root / sub).mkdir(parents=True)
    qa, shape, shells = [], [], []
    for key, closed, vertex, excluded in rows:
        v = value(key)
        qa.append({'pid': f'P{key}', 'key': key, 'trial': 'duke', 'error': '', 'closed_edge_manifold': closed,
                   'vertex_manifold': vertex, 'vol_err_pct': v, 'seconds': np.random.rand(), 'excluded_shape': excluded})
        if not excluded:
            shape.append({'pid': f'P{key}', 'key': key, 'volume_mm3': 100 * v})
        shells += [{'pid': f'P{key}', 'key': key, 'shell': s, 'fraction': v + i} for i, s in enumerate(('0-2mm', '2-4mm'))]
        np.savez(root / 'surface_profiles' / f'{key}.npz', features=np.full((4, 3), v, np.float16))
        np.savez(root / 'habitat_inputs' / f'{key}.npz', kinetics=np.full(5, v), shells=np.full((2, 2), v))
        (root / 'meshes' / f'P{key}.ply').write_text(str(v))
    pd.DataFrame(qa).drop(columns='excluded_shape' if value(0) == 0 else []).to_csv(root / 'mesh_qa.csv', index=False)
    pd.DataFrame(shape).to_csv(root / 'shape_features.csv', index=False)
    pd.DataFrame(shells).to_csv(root / 'shells.csv', index=False)
    return root


def test_merge_replaces_failing_patients_and_checks_controls(tmp_path):
    base = folder(tmp_path / 'base', [(1, True, True, False), (2, False, True, False), (3, True, False, False),
                                      (4, True, True, False)], lambda k: 0 if k == 0 else k)
    patch = folder(tmp_path / 'patch', [(2, True, True, False), (3, False, True, True), (4, True, True, False)],
                   lambda k: 1 if k == 0 else (k if k == 4 else 10 * k))
    record = merge(base, patch)
    assert record['replaced'] == [2, 3] and record['controls'] == [4]
    assert record['excluded_shape'] == [3] and record['still_failing_manifold'] == [3]
    qa = pd.read_csv(base / 'mesh_qa.csv')
    assert qa.key.tolist() == [1, 2, 3, 4] and qa.set_index('key').vol_err_pct.to_dict() == {1: 1, 2: 20, 3: 30, 4: 4}
    assert pd.read_csv(base / 'shape_features.csv').key.tolist() == [1, 2, 4]  # 3 lost its shape row
    with np.load(base / 'surface_profiles' / '3.npz') as f:
        assert f['features'][0, 0] == 30  # the surface input is kept
    assert (base / 'meshes' / 'P2.ply').read_text() == '20' and (base / 'replaced' / 'meshes' / 'P2.ply').read_text() == '2'
    assert pd.read_csv(base / 'replaced' / 'mesh_qa.csv').key.tolist() == [2, 3]
    assert json.loads((base / 'patches.json').read_text())[0]['replaced'] == [2, 3]


def test_merge_stops_when_a_control_differs(tmp_path):
    base = folder(tmp_path / 'base', [(1, False, True, False), (4, True, True, False)], lambda k: k)
    patch = folder(tmp_path / 'patch', [(1, True, True, False), (4, True, True, False)], lambda k: k + 0.5)
    with pytest.raises(SystemExit, match='control'):
        merge(base, patch)
    assert pd.read_csv(base / 'mesh_qa.csv').vol_err_pct.tolist() == [1, 4]  # nothing was written
    record = merge(base, patch, accept_gaps=True)
    assert record['replaced'] == [1] and set(record['accepted_control_gaps']) == {'4'}
    assert record['accepted_control_gaps']['4']['shape_features.csv'] == pytest.approx(0.5 / 400 * 100)
    assert pd.read_csv(base / 'mesh_qa.csv').vol_err_pct.tolist() == [1.5, 4]  # the control keeps its base values
