"""Merges a patch run of cgmr.build_geometry into a full run (protocol 7.3's second repair, added 2026-11-26).

Run: python -m cgmr.merge_geometry --base <geometry>/<folder> --patch <patch output>/geometry/<folder>
A base patient whose cleaned mesh failed the manifold checks takes the patch's rows and files (mesh_qa.csv,
shape_features.csv, shells.csv, surface_profiles/, habitat_inputs/, meshes/). Every other patch patient is a
control: the builder is deterministic for meshes that pass, so the patch must reproduce the base, and the merge
stops if it does not, unless --accept-gaps (controls keep their base values; the gaps by file go into the record).
The replaced rows and files are kept in <base>/replaced/; patches.json records the patch.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import save_json

TOLERANCE = 1e-6  # relative, for the controls
IGNORE = {'seconds', 'repair_rounds', 'excluded_shape'}  # columns that may differ for an untouched patient


def failing(qa):
    ok = qa.error.astype('string').fillna('').eq('')
    return set(qa.key[ok & ~(qa.closed_edge_manifold.astype(bool) & qa.vertex_manifold.astype(bool))].astype(int))


def numeric_gap(a, b):
    """Largest relative difference between two numeric arrays (NaN on both sides counts as equal)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return np.inf
    both_nan = np.isnan(a) & np.isnan(b)
    gap = np.abs(a - b) / np.maximum(np.abs(a), 1e-12)
    return float(np.nanmax(np.where(both_nan, 0, gap), initial=0))


def row_gap(base, patch, key):
    b, p = base[base.key == key], patch[patch.key == key]
    if len(b) != len(p):
        return np.inf
    columns = [c for c in b.columns if c in p.columns and c not in IGNORE and pd.api.types.is_numeric_dtype(b[c])]
    return numeric_gap(b[columns].to_numpy(float), p[columns].to_numpy(float)) if columns else 0.0


def npz_gap(a, b):
    if not a.exists() or not b.exists():
        return 0.0 if a.exists() == b.exists() else np.inf
    with np.load(a) as x, np.load(b) as y:
        if set(x.files) != set(y.files):
            return np.inf
        return max((numeric_gap(x[f], y[f]) for f in x.files), default=0.0)


def read(path):
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:  # a run whose patients were all excluded writes an empty shape table
        return pd.DataFrame(columns=['key'])


def merge(base, patch, accept_gaps=False):
    base, patch = Path(base), Path(patch)
    names = ('mesh_qa.csv', 'shape_features.csv', 'shells.csv')
    tables, patched = {n: read(base / n) for n in names}, {n: read(patch / n) for n in names}
    qa = tables['mesh_qa.csv'].assign(**{c: v for c, v in (('repair_rounds', 1), ('excluded_shape', False))
                                         if c not in tables['mesh_qa.csv']})
    bad, ok_base = failing(qa), set(qa.key[qa.error.astype('string').fillna('').eq('')].astype(int))
    keys = set(patched['mesh_qa.csv'].key.astype(int))
    replace, controls = sorted(keys & bad), sorted((keys - bad) & ok_base)
    gaps = {}
    for key in controls:
        pid = qa.pid[qa.key == key].iloc[0]
        gaps[key] = {n: row_gap(tables[n], patched[n], key) for n in names}
        gaps[key].update({sub: npz_gap(base / sub / f'{key}.npz', patch / sub / f'{key}.npz')
                          for sub in ('surface_profiles', 'habitat_inputs')})
        gaps[key]['mesh'] = 0.0 if (base / 'meshes' / f'{pid}.ply').exists() else np.inf
    differ = {k: v for k, v in gaps.items() if not max(v.values()) <= TOLERANCE}
    if differ and not accept_gaps:
        raise SystemExit(f'the patch does not reproduce {len(differ)} control patients (relative gap by file): {differ}')
    kept = base / 'replaced'
    for sub in ('surface_profiles', 'habitat_inputs', 'meshes'):
        (kept / sub).mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table = qa if name == 'mesh_qa.csv' else table
        old = table[table.key.isin(replace)]
        old.to_csv(kept / name, mode='a', header=not (kept / name).exists(), index=False)
        new = patched[name][patched[name].key.isin(replace)]
        merged = pd.concat([table[~table.key.isin(replace)], new], ignore_index=True)
        merged.sort_values('key', kind='stable').to_csv(base / name, index=False)
    for key in replace:
        pid = qa.pid[qa.key == key].iloc[0]
        for sub, name in (('surface_profiles', f'{key}.npz'), ('habitat_inputs', f'{key}.npz'), ('meshes', f'{pid}.ply')):
            if (base / sub / name).exists():
                shutil.move(base / sub / name, kept / sub / name)
            if (patch / sub / name).exists():
                shutil.copy2(patch / sub / name, base / sub / name)
    new_qa = pd.read_csv(base / 'mesh_qa.csv')
    record = {'merged': time.strftime('%Y-%m-%dT%H:%M:%S'), 'patch': str(patch),
              'patch_config': json.loads((patch / 'config.json').read_text()) if (patch / 'config.json').exists() else None,
              'replaced': replace, 'controls': controls,
              'control_max_gap': max((max(v.values()) for v in gaps.values()), default=0.0),
              'accepted_control_gaps': {str(k): v for k, v in differ.items()},
              'excluded_shape': sorted(new_qa.key[new_qa.excluded_shape.fillna(False).astype(bool)].astype(int).tolist()),
              'still_failing_manifold': sorted(failing(new_qa))}
    history = json.loads((base / 'patches.json').read_text()) if (base / 'patches.json').exists() else []
    save_json(base / 'patches.json', history + [record])
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--patch', type=Path, required=True)
    parser.add_argument('--accept-gaps', action='store_true',
                        help='merge although controls differ (run-to-run mesh noise); the gaps go into patches.json')
    args = parser.parse_args()
    record = merge(args.base, args.patch, args.accept_gaps)
    print(f"{args.base.name}: replaced {len(record['replaced'])}, controls {len(record['controls'])} "
          f"(max gap {record['control_max_gap']:.2g}), excluded from shape {record['excluded_shape']}, "
          f"still failing {record['still_failing_manifold']}")


if __name__ == '__main__':
    main()
