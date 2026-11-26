"""Writes a Kaggle CPU kernel that builds features from MAMA-MIA: features.py (kaggle/features_run.py with cgmr/, the
protocol, BUILD.json and the case table embedded) and kernel-metadata.json (private, no GPU, Internet on for pip, the
MAMA-MIA copy attached). The case table (cgmr.sources.kaggle_cases) holds keys, trials and MAMA-MIA case IDs only:
no labels and no clinical values leave the laptop.

Run: python kaggle/build_features_kernel.py --username <user> --name geometry --steps geometry crops robustness
                                            --out <empty folder>, then kaggle kernels push -p <folder>
"""
import argparse
import base64
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'kaggle'))
import features_run  # noqa: E402
from cgmr.common import code_sha256, git_commit  # noqa: E402
from cgmr.sources import kaggle_cases  # noqa: E402

DATASET = 'lethanhbinh2003/mama-mia-2025'  # the unofficial Kaggle copy of MAMA-MIA (protocol 2)


def code_zip(cases, build):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted((REPO / 'cgmr').glob('*.py')):
            z.write(path, path.relative_to(REPO).as_posix())
        for name in ('PROTOCOL.md', 'PROTOCOL.sha256'):
            if (REPO / 'protocol' / name).exists():
                z.write(REPO / 'protocol' / name, f'protocol/{name}')
        z.writestr('cases.csv', cases.to_csv(index=False))
        z.writestr('BUILD.json', json.dumps(build, indent=2))
    return base64.b64encode(buf.getvalue()).decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--username', required=True)
    parser.add_argument('--name', required=True, help='the kernel is cgmrnet-v2-features-<name>')
    parser.add_argument('--steps', nargs='+', required=True, choices=sorted(features_run.STEPS))
    parser.add_argument('--smoke', action='store_true', help='7 cases: one robustness and one other case per trial')
    parser.add_argument('--keys', type=int, nargs='+', default=None,
                        help='only these patients, e.g. a patch run merged back with cgmr.merge_geometry')
    parser.add_argument('--tables-root', type=Path, default=Path('C:/BDCL/outputs'))
    parser.add_argument('--clinical', type=Path, default=Path('C:/BDCL/data/mama_mia/clinical_and_imaging_info.xlsx'))
    parser.add_argument('--kernel-sources', nargs='*', default=[],
                        help='kernels whose output to attach, e.g. <user>/cgmrnet-v2-automatic-masks for the auto steps')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    import pandas as pd
    cases = kaggle_cases(args.tables_root, pd.read_excel(args.clinical, sheet_name='dataset_info'))
    if args.keys:
        unknown = set(args.keys) - set(cases.key)
        if unknown:
            parser.error(f'keys not in the case table: {sorted(unknown)}')
        cases = cases[cases.key.isin(args.keys)].reset_index(drop=True)
    changes = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', 'cgmr', 'protocol'],
                             capture_output=True, text=True).stdout.strip()
    build = {'git_commit': git_commit(), 'uncommitted_changes': bool(changes), 'code_sha256': code_sha256(),
             'cases': len(cases), 'cases_by_trial': cases.trial.value_counts().to_dict(),
             'keys': sorted(int(k) for k in args.keys) if args.keys else None}
    source = Path(features_run.__file__).read_text(encoding='utf-8')
    assert source.count('CODE_ZIP = None') == 1 and source.count('CONFIG = None') == 1
    config = json.dumps({'steps': args.steps, 'smoke': args.smoke})
    source = (source.replace('CODE_ZIP = None', f"CODE_ZIP = '{code_zip(cases, build)}'")
                    .replace('CONFIG = None', f'CONFIG = {config!r}'))
    slug = f'cgmrnet-v2-features-{args.name}'
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'features.py').write_text(source, encoding='utf-8')
    meta = {'id': f'{args.username}/{slug}', 'title': slug, 'code_file': 'features.py', 'language': 'python',
            'kernel_type': 'script', 'is_private': 'true', 'enable_gpu': 'false', 'enable_tpu': 'false',
            'enable_internet': 'true', 'dataset_sources': [DATASET], 'competition_sources': [], 'kernel_sources': args.kernel_sources,
            'model_sources': []}
    (args.out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(f"wrote {args.out}: {slug}, {len(cases)} cases {build['cases_by_trial']}, steps {args.steps}, "
          f"smoke {args.smoke}, commit {build['git_commit']}{' + uncommitted changes' if changes else ''}")


if __name__ == '__main__':
    main()
