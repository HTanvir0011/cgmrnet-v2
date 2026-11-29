"""MAMA-MIA import (protocol section 2): case matching, the five chemotherapy classes, and a label cross-check.

Run: python -m cgmr.mamamia
Adds mama_mia_id and the chemo_* classes to <output-dir>/tables/cohort.csv (rows, labels and folds unchanged) and
writes tables/mama_mia_match.csv (per-patient pCR and receptor agreement), tables/mama_mia_summary.json and
tables/external.csv (NACT-Pilot's model inputs, without its labels).
MAMA-MIA records agents for I-SPY2 and NACT-Pilot, only anti-HER2 therapy for Duke, and nothing for I-SPY1; the
missing classes are median-imputed per training part like any B1 input.
"""
import gzip
import shutil
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from .common import base_args, save_json
from .data import CHEMO, EXTERNAL, NACT_KEY

AGENT_CLASSES = {
    'chemo_anthra_taxane': ('paclitaxel', 'taxane', 'anthracycline', 'fec100'),
    'chemo_anti_her2': ('trastuzumab', 'pertuzumab', 't-dm1', 'neratinib'),
    'chemo_platinum_parp': ('carboplatin', 'abt 888'),
    'chemo_immunotherapy': ('pembrolizumab',),
    'chemo_other_targeted': ('amg 386', 'ganitumab', 'ganetespib', 'mk-2206'),
}
assert list(AGENT_CLASSES) == CHEMO


def mama_mia_id(pid, trial):
    """Breast_MRI_002 -> DUKE_002, ISPY1_1001 -> ISPY1_1001, ACRIN-6698-102212 -> ISPY2_102212."""
    if trial == 'duke':
        return f"DUKE_{int(pid.rsplit('_', 1)[1]):03d}"
    if trial == 'ispy1':
        return pid
    return f"ISPY2_{pid.rsplit('-', 1)[1]}"


def chemo_classes(clinical):
    """One 0/1 column per class from the recorded agents; NaN where MAMA-MIA records nothing."""
    agents = clinical.nac_agent.str.lower()
    out = pd.DataFrame({name: agents.map(lambda a, keys=keys: float(any(k in a for k in keys)) if isinstance(a, str)
                                         else np.nan)
                        for name, keys in AGENT_CLASSES.items()}, index=clinical.index)
    duke = (clinical.dataset == 'DUKE').to_numpy()
    out.loc[duke, 'chemo_anti_her2'] = clinical.anti_her2_neu_therapy[duke]  # Duke records anti-HER2 therapy only
    return out


def external_table(clinical):
    """NACT-Pilot's model inputs (protocol 2-3), keyed 10000 + case number, without the label. BreastDCEDL, the study's
    source of age and race, has no NACT-Pilot; MAMA-MIA's age agrees with it within a year, and its 'caucasian' and
    'african american' with our white and black, in every matched study patient (DECISIONS). Subtype follows HR and
    HER2 and is unknown when they leave it open; missing inputs stay missing (imputed per training part, as in B1)."""
    nact = clinical[clinical.dataset == 'NACT']
    hr, her2, ethnicity = nact.hr, nact.her2, nact.ethnicity
    subtype = np.select([her2 == 1, (hr == 1) & (her2 == 0), (hr == 0) & (her2 == 0)],
                        ['her2pos', 'hrpos_her2neg', 'tnbc'], 'unknown')
    table = pd.DataFrame({
        'pid': nact.index, 'key': [NACT_KEY + int(c.split('_')[1]) for c in nact.index], 'trial': 'nact',
        'subtype': subtype, 'age': nact.age,
        'race_white': (ethnicity == 'caucasian').astype(float).where(ethnicity.notna()),
        'race_black': (ethnicity == 'african american').astype(float).where(ethnicity.notna()),
        'hr': hr, 'her2': her2, **{c: nact[c] for c in CHEMO}, 'mama_mia_id': nact.index})
    return table.sort_values('key').reset_index(drop=True)


WINDOW = 256  # in-plane voxels around the tumour, as BreastDCEDL MinCrop


def read_nifti(path):
    path = Path(path)
    if path.name.endswith('.niigz'):  # the Kaggle copy names its gzip files '.niigz'
        return nib.Nifti1Image.from_bytes(gzip.decompress(path.read_bytes()))
    return nib.load(path)


def load_masks(root, case, masks=None):
    """The expert mask and, from the folder masks (<case>.nii.gz, e.g. automatic), another mask of the same case, with
    the slice axis (the thickest) first and cut to a 256 x 256 in-plane window around the expert mask.
    Returns (expert, other or None, (axis order, full shape, window), spacing in mm from the NIfTI header)."""
    experts = sorted((Path(root) / 'segmentations' / 'expert').glob(f'{case}.ni*'))
    if not experts:
        raise FileNotFoundError(f'{case}: no expert mask')
    expert_img = read_nifti(experts[0])
    zooms = np.asarray(expert_img.header.get_zooms()[:3], float)
    axis = 2 if zooms[2] >= zooms[:2].max() - 1e-3 else int(np.argmax(zooms))
    order = [axis] + [a for a in range(3) if a != axis]
    expert = np.asarray(expert_img.dataobj).transpose(order) > 0.5
    if not expert.any():
        raise ValueError(f'{case}: empty expert mask')
    centre = np.argwhere(expert).mean(0)
    window = [slice(None)]
    for n, c in zip(expert.shape[1:], centre[1:]):
        start = int(np.clip(round(c) - WINDOW // 2, 0, max(n - WINDOW, 0)))
        window.append(slice(start, start + WINDOW))
    window = tuple(window)
    other = None
    if masks is not None:
        found = sorted(Path(masks).glob(f'{case}.ni*'))
        if not found:
            raise FileNotFoundError(f'{case}: no mask in {masks}')
        other = np.asarray(read_nifti(found[0]).dataobj).transpose(order) > 0.5
        if other.shape != expert.shape:
            raise ValueError(f'{case}: mask in {masks} has shape {other.shape}, the expert mask {expert.shape}')
        other = other[window]
    return expert[window], other, (order, expert.shape, window), tuple(zooms[order])


def load_case(root, case, masks=None):
    """Pre-contrast, first post-contrast and last phases with a tumour mask, in load_masks' layout and window: the
    expert mask, or the other mask when masks is given, so that only the mask differs between sources."""
    phases = sorted((Path(root) / 'images' / case).glob(f'{case}_*.ni*'))
    if len(phases) < 3:
        raise FileNotFoundError(f'{case}: {len(phases)} phases')
    expert, other, (order, shape, window), spacing = load_masks(root, case, masks)
    if other is not None and not other.any():
        raise ValueError(f'{case}: empty mask in {masks}')
    images = []
    for path in (phases[0], phases[1], phases[-1]):
        image = np.asarray(read_nifti(path).dataobj, dtype=np.float32).transpose(order)
        if image.shape != shape:
            raise ValueError(f'{case}: phase {path.name} shape {image.shape} differs from the mask {shape}')
        images.append(image[window])
    return tuple(images), expert if other is None else other, spacing


def unpack(archive, root):
    """Extracts a MAMA-MIA archive into root, dropping its top 'mama_mia/' folder and renaming the Kaggle copy's
    '.niigz' files to '.nii.gz'. Refuses members that would land outside root."""
    root = Path(root).resolve()
    count = 0
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if member.is_dir():
                continue
            name = member.filename.removeprefix('mama_mia/').replace('.niigz', '.nii.gz')
            target = (root / name).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f'archive member escapes the data folder: {member.filename}')
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, open(target, 'wb') as dst:
                shutil.copyfileobj(src, dst, 8 << 20)
            count += 1
    return count


def main():
    parser = base_args(__doc__)
    parser.add_argument('--clinical', type=Path, default=None,
                        help='MAMA-MIA clinical_and_imaging_info.xlsx (default: <data-root>/mama_mia/)')
    parser.add_argument('--unpack', type=Path, default=None, help='extract this MAMA-MIA archive into <data-root>/mama_mia first')
    args = parser.parse_args()
    if args.unpack:
        print(f'unpacked {unpack(args.unpack, args.data_root / "mama_mia")} files')
    clinical = pd.read_excel(args.clinical or args.data_root / 'mama_mia' / 'clinical_and_imaging_info.xlsx',
                             sheet_name='dataset_info')
    clinical = pd.concat([clinical, chemo_classes(clinical)], axis=1).set_index('patient_id')
    tables = args.output_dir / 'tables'
    cohort = pd.read_csv(tables / 'cohort.csv')
    cohort['mama_mia_id'] = [mama_mia_id(p, t) for p, t in zip(cohort.pid, cohort.trial)]
    found = cohort.mama_mia_id.isin(clinical.index).to_numpy()
    matched = clinical.reindex(cohort.mama_mia_id)
    for column in CHEMO:
        cohort[column] = matched[column].to_numpy()
    cohort.loc[~found, 'mama_mia_id'] = np.nan
    match = pd.DataFrame({'pid': cohort.pid, 'trial': cohort.trial, 'mama_mia_id': cohort.mama_mia_id,
                          'pcr': cohort.pcr, 'pcr_mama_mia': matched.pcr.to_numpy(),
                          'hr': cohort.hr, 'hr_mama_mia': matched.hr.to_numpy(),
                          'her2': cohort.her2, 'her2_mama_mia': matched.her2.to_numpy()})
    cohort.to_csv(tables / 'cohort.csv', index=False)
    match.to_csv(tables / 'mama_mia_match.csv', index=False)

    def agree(a, b):
        known = match[a].notna() & match[b].notna()
        return {'compared': int(known.sum()), 'disagree': int((match[a] != match[b])[known].sum())}

    summary = {
        'matched_by_trial': match.groupby('trial').mama_mia_id.agg(lambda s: f'{s.notna().sum()}/{len(s)}').to_dict(),
        'pcr': agree('pcr', 'pcr_mama_mia'), 'hr': agree('hr', 'hr_mama_mia'), 'her2': agree('her2', 'her2_mama_mia'),
        'chemo_known_by_trial': cohort.groupby('trial')[CHEMO].agg(lambda s: int(s.notna().sum())).to_dict('index'),
    }
    external = external_table(clinical)
    external.to_csv(tables / EXTERNAL, index=False)
    summary['external'] = {'patients': len(external), 'subtypes': external.subtype.value_counts().to_dict(),
                           'inputs_known': external[['age', 'race_white', 'hr', 'her2'] + CHEMO].notna().sum().to_dict()}
    save_json(tables / 'mama_mia_summary.json', summary)
    for key, value in summary.items():
        print(f'{key}: {value}')


if __name__ == '__main__':
    main()
