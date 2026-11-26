"""Writes the Kaggle GPU kernel for B9's MRI-CORE embeddings (kaggle/foundation_run.py with the build record embedded)
and kernel-metadata.json: private, T4 GPU, Internet on for the MRI-CORE code and weights, the crops kernel attached.
No labels and no clinical values are involved.

Run: python kaggle/build_foundation_kernel.py --username <user> --out <empty folder>, then kaggle kernels push -p <folder>
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from cgmr.common import git_commit  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--username', required=True)
    parser.add_argument('--crops-kernel', default=None, help='default: <username>/cgmrnet-v2-features-crops')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    changes = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', 'kaggle/foundation_run.py'],
                             capture_output=True, text=True).stdout.strip()
    build = {'git_commit': git_commit(), 'uncommitted_changes': bool(changes)}
    source = (REPO / 'kaggle' / 'foundation_run.py').read_text(encoding='utf-8')
    assert source.count('BUILD = None') == 1
    source = source.replace('BUILD = None', f'BUILD = {build!r}')
    slug = 'cgmrnet-v2-b9-mri-core'
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'foundation.py').write_text(source, encoding='utf-8')
    meta = {'id': f'{args.username}/{slug}', 'title': slug, 'code_file': 'foundation.py', 'language': 'python',
            'kernel_type': 'script', 'is_private': 'true', 'enable_gpu': 'true', 'enable_tpu': 'false',
            'enable_internet': 'true', 'machine_shape': 'NvidiaTeslaT4', 'dataset_sources': [], 'competition_sources': [],
            'kernel_sources': [args.crops_kernel or f'{args.username}/cgmrnet-v2-features-crops'], 'model_sources': []}
    (args.out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(f"wrote {args.out}: {slug}, commit {build['git_commit']}{' + uncommitted changes' if changes else ''}")


if __name__ == '__main__':
    main()
