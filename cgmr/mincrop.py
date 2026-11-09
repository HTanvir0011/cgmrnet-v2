"""Reads BreastDCEDL MinCrop volumes: (Z, 256, 256) arrays with identity affines; spacing comes from the metadata.

Archives differ in folder names (I-SPY: dce/, Duke: crop_min_dce/), so files are found by name pattern, as in v1.
The acquisition number in the file name is the true phase index, not the array position.
"""
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

FOLDER = {'ispy1': 'BreastDCEDL_ISPY1_min_crop', 'ispy2': 'BreastDCEDL_ISPY2_min_crop', 'duke': 'BreastDCEDL_DUKE_min_crop'}
TRIAL_OF_TAG = {'duke': 'duke', 'spy1_vis1': 'ispy1', 'spy2_vis1': 'ispy2'}
PHASE_RE = re.compile(r'^(.*?)_(duke|spy1_vis1|spy2_vis1)_dce_aqc_(\d+)\.nii(?:\.gz)?$')
MASK_RE = re.compile(r'^(.*?)_(duke|spy1_vis1|spy2_vis1)_mask\.nii(?:\.gz)?$')


def build_index(root, cohort):
    """One row per usable file. Files outside their own trial's archive folder (the I-SPY1 copies
    inside the I-SPY2 archive) and files of non-eligible patients are ignored."""
    trial_of = dict(zip(cohort.pid, cohort.trial))
    rows = []
    for path in Path(root).rglob('*.nii*'):
        match, kind = PHASE_RE.match(path.name), 'phase'
        if not match:
            match, kind = MASK_RE.match(path.name), 'mask'
        if not match:
            continue
        pid, trial = match[1], TRIAL_OF_TAG[match[2]]
        if trial_of.get(pid) != trial or FOLDER[trial] not in path.parts:
            continue
        rows.append({'pid': pid, 'kind': kind, 'acq': int(match[3]) if kind == 'phase' else -1, 'path': str(path)})
    index = pd.DataFrame(rows, columns=['pid', 'kind', 'acq', 'path'])
    duplicated = index.duplicated(['pid', 'kind', 'acq'])
    if duplicated.any():
        raise ValueError(f'duplicate files, e.g. {index[duplicated].head(3).to_dict("records")}')
    return index


def paths_for(index, row):
    """(pre, early, late) phase paths and the mask path for one cohort row; None where a file is missing."""
    files = index[index.pid == row.pid]
    phase = dict(zip(files.acq[files.kind == 'phase'], files.path[files.kind == 'phase']))
    mask = files.path[files.kind == 'mask']
    return [phase.get(int(a)) for a in (row.acq_pre, row.acq_early, row.acq_late)], (mask.iloc[0] if len(mask) else None)


def volume(path):
    array = np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)
    if array.ndim != 3 or array.shape[1:] != (256, 256):
        raise ValueError(f'unexpected MinCrop layout {array.shape} in {path}; do not guess axes')
    if not np.isfinite(array).all():
        raise ValueError(f'non-finite values in {path}')
    return array


def phases(paths):
    arrays = [volume(p) for p in paths]
    if len({a.shape for a in arrays}) != 1:
        raise ValueError(f'phase shapes differ: {[a.shape for a in arrays]}')
    return arrays


def binary_mask(path):
    array = volume(path)
    values = set(np.unique(array).tolist())
    # the release stores binary masks as 0/1 or 0/255
    if not (values <= {0.0, 1.0} or values <= {0.0, 255.0}):
        raise ValueError(f'non-binary mask {path}: {sorted(values)[:5]}')
    return array > 0


def spacing(row):
    return float(row.spacing_z), float(row.spacing_xy), float(row.spacing_xy)
