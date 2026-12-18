"""Verify the checkout and reconstruct the experimental results on a CPU."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
STEPS = [
    ('paired_records', 'experiments/check_stage1.py', 'experiments/r3_paired/results'),
    ('paired_statistics', 'experiments/a100_pairs.py'),
    ('stein_identity', 'experiments/test_v9_ieee_access.py'),
    ('product_budget', 'experiments/test_r3_budget.py'),
    ('circuits', 'experiments/test_r3_products.py'),
    ('coordinates', 'experiments/test_r31_coordinates.py'),
    ('shifted_basis', 'experiments/test_shifted_four.py'),
    ('rational_lemma', 'real_circuit/check_lemma.py'),
    ('degree_sixteen_examples', 'real_circuit/check_examples.py', '.'),
    ('tables_and_figures', 'experiments/rebuild_results.py'),
]


def main():
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        raise SystemExit('Enable Python assertions. Remove -O and unset PYTHONOPTIMIZE.')
    cmd = [sys.executable, '-X', 'utf8', '-B']
    subprocess.run(cmd + ['verify_manifest.py'], cwd=ROOT, check=True)
    parent = ROOT / 'generated'
    if parent.is_symlink():
        raise SystemExit('The generated directory must not be a symbolic link.')
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cheb-') as scratch:
        work = Path(scratch)
        for folder in ('experiments', 'real_circuit', 'expected'):
            shutil.copytree(ROOT / folder, work / folder, ignore=shutil.ignore_patterns('__pycache__'))
        results = work / 'paper' / 'ieee_access_final'
        logs = results / 'logs'
        logs.mkdir(parents=True)
        for label, script, *args in STEPS:
            proc = subprocess.run(cmd + [script, *args], cwd=work,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if proc.returncode:
                sys.stderr.write(proc.stdout.decode('utf-8', 'replace'))
                raise SystemExit(f'Failed at {label}')
            (logs / (label + '.txt')).write_bytes(proc.stdout)
            print('PASS', label, flush=True)
        summary = json.loads((results / 'audit/numerical_summary.json').read_bytes())
        summary['completed'] = [item[0] for item in STEPS]
        target = Path(tempfile.mkdtemp(prefix='run-', dir=parent))
        shutil.copytree(results, target, dirs_exist_ok=True)
        (target / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(summary, indent=2))
        print('Output directory', target.relative_to(ROOT))


if __name__ == '__main__':
    main()
