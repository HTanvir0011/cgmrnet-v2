"""Copy the study's summary results (no patient-level rows) from the outputs folder into results/ for the repository.

A file is left out when it is patient-level: a CSV with an ID column (pid, key, ...) or more than 200 rows, any text
file that contains a study patient ID, and the arrays in EXCLUDE. Everything else in FOLDERS is copied as it is.
Run: python reports/export_results.py [--outputs C:/BDCL/outputs]  -> results/ and results/MANIFEST.csv
"""
import argparse
import csv
import re
import shutil
from pathlib import Path

FOLDERS = ['ablations', 'b5_published', 'gate3', 'gates', 'h2', 'paper', 'primary_test', 'quality', 'robustness',
           'secondary', 'trial_leakage']
EXCLUDE = {'test_points.npz'}  # per-point inputs of 285 test patients
ID_COLS = {'pid', 'key', 'patient', 'patient_id', 'case', 'case_id', 'subject'}
ID_TEXT = re.compile(r'(ISPY[12]_\d+|DUKE_\d+|NACT_\d+)', re.I)
TEXT = {'.csv', '.json', '.md', '.txt', '.log'}


def patient_level(f):
    if f.name in EXCLUDE:
        return 'excluded array'
    if f.suffix == '.csv':
        with open(f, newline='', encoding='utf-8', errors='replace') as h:
            rows = list(csv.reader(h))
        if rows and {c.strip().lower() for c in rows[0]} & ID_COLS:
            return 'ID column'
        if len(rows) > 201:
            return f'{len(rows) - 1} rows'
    if f.suffix in TEXT and ID_TEXT.search(f.read_text(encoding='utf-8', errors='replace')):
        return 'patient ID in text'
    return ''


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--outputs', type=Path, default=Path('C:/BDCL/outputs'))
    args = parser.parse_args()
    dest = Path(__file__).resolve().parents[1] / 'results'
    rows = []
    for folder in FOLDERS:
        for f in sorted((args.outputs / folder).rglob('*')):
            if not f.is_file():
                continue
            rel = f.relative_to(args.outputs)
            reason = patient_level(f)
            if not reason:
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest / rel)
            rows.append({'file': rel.as_posix(), 'copied': 'no' if reason else 'yes', 'reason': reason,
                         'kb': round(f.stat().st_size / 1024, 1)})
    with open(dest / 'MANIFEST.csv', 'w', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, fieldnames=['file', 'copied', 'reason', 'kb'])
        w.writeheader()
        w.writerows(rows)
    kept = sum(r['copied'] == 'yes' for r in rows)
    print(f'copied {kept} of {len(rows)} files to {dest}; left out {len(rows) - kept} patient-level files')


if __name__ == '__main__':
    main()
