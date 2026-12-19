#!/usr/bin/env python3
"""Compare OpenBLAS DGEMM medians against a serial LP64 build."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path


def measure(model, threads, output):
    feature = 'openblas-dynamic-lp64'
    if model != 'serial':
        feature += '-' + model
    label = f'{model}-{threads}'
    directory = output / label
    env = dict(os.environ, CRITERION_HOME=str(directory), RIVET_OPENBLAS_BENCH=label,
               OPENBLAS_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
               OMP_DYNAMIC='FALSE')
    subprocess.run([
        'cargo', 'bench', '--no-default-features', '-F', feature, '--bench', 'cblas',
        '--', 'openblas/', '--noplot', '--sample-size', '20', '--warm-up-time', '0.5',
        '--measurement-time', '1',
    ], env=env, check=True)
    medians = {}
    for path in directory.rglob('new/estimates.json'):
        metadata = json.loads(path.with_name('benchmark.json').read_text())
        size = int(metadata['value_str'])
        medians[size] = json.loads(path.read_text())['median']['point_estimate']
    if not medians:
        raise RuntimeError(f'no Criterion results for {label}')
    return medians


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, nargs='+', default=[4],
                        help='worker counts to compare in addition to one (default 4)')
    args = parser.parse_args()
    if min(args.threads) < 1:
        parser.error('thread counts must be positive')

    with tempfile.TemporaryDirectory() as temp:
        results = {'serial-1': measure('serial', 1, Path(temp))}
        for model in ['pthread', 'openmp']:
            for count in sorted({1, *args.threads}):
                results[f'{model}-{count}'] = measure(model, count, Path(temp))

    print('\nDGEMM (dynamic LP64)\n    N  model-threads  median ms  GFLOP/s  vs serial')
    for size, baseline in sorted(results['serial-1'].items()):
        for label, medians in results.items():
            ns = medians[size]
            print(f'{size:5}  {label:13}  {ns/1e6:9.4f}  {2*size**3/ns:7.2f}  {baseline/ns:8.2f}x')


if __name__ == '__main__':
    main()
