"""Writes the Kaggle GPU kernel for MAMA-MIA's out-of-fold automatic masks: nnunet.py (kaggle/nnunet_run.py with its
settings) and kernel-metadata.json (private, 2 x T4, Internet on for pip, the MAMA-MIA copy attached). No patient data.

Run: python kaggle/build_nnunet_kernel.py --username <kaggle user> [--smoke] --out <empty folder>,
     then kaggle kernels push -p <folder>
"""
import argparse
import json
from pathlib import Path

from build_features_kernel import DATASET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--username', required=True)
    parser.add_argument('--smoke', action='store_true', help='2 cases per fold')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    source = (Path(__file__).parent / 'nnunet_run.py').read_text(encoding='utf-8')
    assert source.count('CONFIG = None') == 1
    slug = 'cgmrnet-v2-automatic-masks' + ('-smoke' if args.smoke else '')
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'nnunet.py').write_text(source.replace('CONFIG = None', f"CONFIG = {json.dumps({'smoke': args.smoke})!r}"),
                                        encoding='utf-8')
    meta = {'id': f'{args.username}/{slug}', 'title': slug, 'code_file': 'nnunet.py', 'language': 'python',
            'kernel_type': 'script', 'is_private': 'true', 'enable_gpu': 'true', 'enable_tpu': 'false',
            'enable_internet': 'true', 'machine_shape': 'NvidiaTeslaT4', 'dataset_sources': [DATASET],
            'competition_sources': [], 'kernel_sources': [], 'model_sources': []}
    (args.out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(f'wrote {args.out}: {slug}')


if __name__ == '__main__':
    main()
