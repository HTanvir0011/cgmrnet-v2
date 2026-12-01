"""Pack C:/BDCL/outputs for a private Kaggle dataset with no real patient ID (the project's Kaggle rule).

Every TCIA ID (pid) and MAMA-MIA ID is replaced by the patient's pseudonymous key `k<key>` (cohort and NACT-Pilot
tables), in file names, in text files and inside the zips the runs left; an ID outside those tables gets `x<n>`.
The mapping stays on the laptop. Binary arrays and meshes are copied as they are (they hold no IDs). The result is one
zip per top-level folder and one per geometry setting, each checked afterwards for any remaining ID; the script stops
if one is found.

Run: python kaggle/pack_outputs.py --out C:/BDCL/kaggle_upload/cgmrnet-v2-outputs
"""
import argparse
import io
import re
import zipfile
from pathlib import Path

import pandas as pd

TEXT = {'.csv', '.json', '.md', '.txt', '.log', '.py', '.ipynb', '.yaml', '.yml', '.tex'}
STORED = {'.npz', '.ply', '.pt', '.png', '.pdf', '.zip'}  # already compressed or binary: store, do not deflate
ANY_ID = re.compile(r'ACRIN-6698-\d+|Breast_MRI_\d+|ISPY[12][_-]\d+|DUKE_\d+|NACT_\d+|ACRIN-\d+|UCSF-\d+', re.I)


def mapping(outputs):
    table = pd.concat([pd.read_csv(outputs / 'tables' / 'cohort.csv', usecols=['pid', 'key', 'mama_mia_id']),
                       pd.read_csv(outputs / 'tables' / 'external.csv', usecols=['pid', 'key', 'mama_mia_id'])])
    names = {}
    for row in table.itertuples():
        for real in (row.pid, row.mama_mia_id):
            if isinstance(real, str) and real:
                names[real] = f'k{row.key}'
    return names


class Pseudonymiser:
    def __init__(self, names):
        self.names = dict(names)
        self.extra = {}
        self.known = re.compile('|'.join(re.escape(k) for k in sorted(self.names, key=len, reverse=True)))

    def _one(self, real):
        if real in self.names:
            return self.names[real]
        return self.extra.setdefault(real, f'x{len(self.extra) + 1}')

    def __call__(self, text):
        text = self.known.sub(lambda m: self.names[m.group(0)], text)
        return ANY_ID.sub(lambda m: self._one(m.group(0)), text)  # IDs outside the tables


def add_file(z, arcname, data, suffix, fix):
    if suffix in TEXT:
        data = fix(data.decode('utf-8', errors='surrogateescape')).encode('utf-8', errors='surrogateescape')
    elif suffix == '.zip':
        data = repack(data, fix)
    z.writestr(zipfile.ZipInfo(fix(arcname), date_time=(2026, 12, 1, 0, 0, 0)), data,
               compress_type=zipfile.ZIP_STORED if suffix in STORED else zipfile.ZIP_DEFLATED)


def repack(data, fix):
    """A zip inside the outputs (Kaggle run downloads): the same treatment for its members."""
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as src, zipfile.ZipFile(out, 'w') as dst:
        for info in src.infolist():
            if not info.is_dir():
                add_file(dst, info.filename, src.read(info), Path(info.filename).suffix.lower(), fix)
    return out.getvalue()


def unpacked_copy(f):
    """True when every member of zip f already sits unpacked next to it, byte for byte (Kaggle run downloads keep
    both). Kaggle unpacks uploaded archives in place, so such a zip would collide with its own copy and the dataset
    would never be created."""
    with zipfile.ZipFile(f) as z:
        members = [i for i in z.infolist() if not i.is_dir()]
        return bool(members) and all((f.parent / i.filename).is_file()
                                     and (f.parent / i.filename).read_bytes() == z.read(i) for i in members)


def check(zip_path):
    """Every member name and every text member must be free of real IDs (nested zips included)."""
    def scan(z, where):
        for info in z.infolist():
            assert not ANY_ID.search(info.filename), f'{where}: ID in name {info.filename}'
            suffix = Path(info.filename).suffix.lower()
            if suffix in TEXT:
                m = ANY_ID.search(z.read(info).decode('utf-8', errors='replace'))
                assert not m, f'{where}/{info.filename}: ID {m.group(0)} left'
            elif suffix == '.zip':
                with zipfile.ZipFile(io.BytesIO(z.read(info))) as inner:
                    scan(inner, f'{where}/{info.filename}')
    with zipfile.ZipFile(zip_path) as z:
        scan(z, zip_path.name)
        return len(z.infolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--outputs', type=Path, default=Path('C:/BDCL/outputs'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--only', nargs='+', default=None, help='rebuild only these zips (names without .zip)')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fix = Pseudonymiser(mapping(args.outputs))
    groups, skipped = {}, []
    for f in sorted(args.outputs.rglob('*')):
        if not f.is_file() or '.git' in f.parts:
            continue
        if f.suffix.lower() == '.zip' and unpacked_copy(f):
            skipped.append(f.relative_to(args.outputs).as_posix())
            continue
        rel = f.relative_to(args.outputs)
        if rel.parts[0] == 'geometry' and len(rel.parts) > 2:
            name = f'geometry_{rel.parts[1]}'
        elif rel.parts[0] == 'geometry' or len(rel.parts) == 1:
            name = 'top_level'
        else:
            name = rel.parts[0]
        groups.setdefault(name, []).append((f, rel))
    print(f'{len(skipped)} zips left out, their members already unpacked beside them: {", ".join(skipped)}')
    for name, files in groups.items():
        if args.only and name not in args.only:
            continue
        target = args.out / f'{name}.zip'
        with zipfile.ZipFile(target, 'w', allowZip64=True) as z:
            for f, rel in files:
                add_file(z, rel.as_posix(), f.read_bytes(), f.suffix.lower(), fix)
        n = check(target)
        print(f'{target.name:55} {n:6d} files {target.stat().st_size / 2**20:9.1f} MB  checked: no real ID')
    print(f'{len(groups)} zips; {len(fix.names)} mapped IDs, {len(fix.extra)} IDs outside the tables given x<n>')


if __name__ == '__main__':
    main()
