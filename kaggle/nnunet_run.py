"""Kaggle GPU kernel: automatic tumour masks from MAMA-MIA's own five nnU-Net fold models, out of fold (protocol 2):
each case is segmented by the fold model that did not train on it (`kfold_splits.csv`), from the first post-contrast
phase, without test-time mirroring. Uses only the attached MAMA-MIA copy; nothing comes from the laptop.

Writes /kaggle/working/automatic_masks.zip (<case>.nii.gz, in each image's own grid) and nnunet_run.json.
kaggle/build_nnunet_kernel.py writes the kernel; CONFIG = {"smoke": true} keeps 2 cases per fold.
"""
import argparse
import json
import multiprocessing
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

CONFIG = None  # the builder puts the run settings here
PHASE = '0001'  # first post-contrast phase; the models take one phase ("T1")
MODEL = 'nnUNet_pretrained_weights/full_image_dce_mri_tumor_segmentation'


def find_root():
    hits = sorted(Path('/kaggle/input').glob('**/kfold_splits.csv'))
    if not hits:
        raise FileNotFoundError('attach the MAMA-MIA dataset: no kfold_splits.csv under /kaggle/input')
    return hits[0].parent


def segment(root, work, gpu, gpus, smoke):
    """One worker per GPU: every fold model in turn, on this worker's share of that fold's cases."""
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)  # before torch is imported in this process
    import pandas as pd
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    splits = pd.read_csv(root / 'kfold_splits.csv')
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                                perform_everything_on_device=True, device=torch.device('cuda', 0), allow_tqdm=False)
    inputs, outputs = work / f'in{gpu}', work / 'out'
    inputs.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    log = []
    for fold in sorted(splits.fold.unique()):
        cases = sorted(splits.patient_id[splits.fold == fold])
        cases = (cases[:2] if smoke else cases)[gpu::gpus]
        todo = []
        for case in cases:
            image = root / 'images' / case / f'{case}_{PHASE}.niigz'
            if not image.exists():
                log.append({'case': case, 'fold': int(fold), 'error': f'no phase {PHASE}'})
                continue
            link = inputs / f'{case}_0000.nii.gz'  # nnU-Net reads by extension; the copy names its files .niigz
            if not link.exists():
                link.symlink_to(image)
            todo.append(case)
        started = time.time()
        predictor.initialize_from_trained_model_folder(str(root / MODEL), use_folds=(int(fold),),
                                                       checkpoint_name='checkpoint_final.pth')
        predictor.predict_from_files([[str(inputs / f'{c}_0000.nii.gz')] for c in todo],
                                     [str(outputs / c) for c in todo], save_probabilities=False, overwrite=False,
                                     num_processes_preprocessing=2, num_processes_segmentation_export=2)
        seconds = (time.time() - started) / max(len(todo), 1)
        log += [{'case': c, 'fold': int(fold), 'error': '' if (outputs / f'{c}.nii.gz').exists() else 'no output',
                 'seconds_mean': round(seconds, 1)} for c in todo]
        print(f'gpu {gpu} fold {fold}: {len(todo)} cases, {seconds:.1f} s per case', flush=True)
    (work / f'log{gpu}.json').write_text(json.dumps(log))


def main():
    config = json.loads(CONFIG) if CONFIG else {}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=Path('/tmp/nnunet'))
    args = parser.parse_args()
    root, smoke = find_root(), config.get('smoke', False)
    for name in ('nnUNet_raw', 'nnUNet_preprocessed', 'nnUNet_results'):
        os.environ.setdefault(name, str(args.work / name))
    out, started = Path('/kaggle/working'), time.time()
    pip = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'nnunetv2'], capture_output=True, text=True)
    (out / 'pip.log').write_text(pip.stdout + pip.stderr)
    if pip.returncode:
        raise SystemExit(f'pip install nnunetv2 failed: {pip.stderr[-2000:]}')
    listing = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
    gpus = max(sum(line.startswith('GPU') for line in listing.splitlines()), 1)
    # forked workers: torch is not yet imported here, so each worker can pick its own GPU
    workers = [multiprocessing.get_context('fork').Process(target=segment, args=(root, args.work, g, gpus, smoke))
               for g in range(gpus)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    codes = [worker.exitcode for worker in workers]
    import torch
    log = [row for g in range(gpus) if (args.work / f'log{g}.json').exists()
           for row in json.loads((args.work / f'log{g}.json').read_text())]
    masks = sorted((args.work / 'out').glob('*.nii.gz'))
    with zipfile.ZipFile(out / 'automatic_masks.zip', 'w', zipfile.ZIP_STORED) as z:
        for mask in masks:
            z.write(mask, f'automatic/{mask.name}')
    from importlib.metadata import version
    run = {'smoke': smoke, 'phase': PHASE, 'mirroring': False, 'gpus': gpus, 'exit_codes': codes, 'masks': len(masks),
           'errors': [r for r in log if r['error']], 'minutes': round((time.time() - started) / 60, 1),
           'nnunetv2': version('nnunetv2'), 'torch': torch.__version__, 'log': log}
    (out / 'nnunet_run.json').write_text(json.dumps(run, indent=1))
    print(json.dumps({k: v for k, v in run.items() if k != 'log'}, indent=1))


if __name__ == '__main__':
    main()
