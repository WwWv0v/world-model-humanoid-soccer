"""Portable entry points around the unchanged experiment/evaluation core."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from .soccer_small.common import ROOT, UPSTREAM, load_config, sha256, write_json


def verify_results():
    from .soccer_small.paired_compare import build_report
    output = ROOT / 'results/paired_8192'
    plan = json.loads((output / 'plan.json').read_text())
    report = build_report(plan, output)
    published = json.loads((output / 'comparison.json').read_text())
    for key in ('scores', 'ranking', 'best_ours', 'total_trials', 'paired_comparisons'):
        if report[key] != published[key]:
            raise RuntimeError('Published result disagrees with raw trials: ' + key)
    print(json.dumps({'verified_trials': report['total_trials'], 'ranking': report['ranking'],
                      'all_paired_intervals_recomputed': True}, indent=2))


def compare(output):
    from .soccer_small.assets import verify_assets
    from .soccer_small.benchmark import protocol_identity
    from .soccer_small.paired_compare import gpu_identity
    verify_assets()
    output = output.resolve()
    if output.exists():
        raise ValueError('Use a fresh output directory')
    plan = json.loads((ROOT / 'results/paired_8192/plan.json').read_text())
    manifest = json.loads((ROOT / 'artifacts/checkpoints.json').read_text())
    exports = {m['id']: m for m in manifest['models']}
    plan['evaluation_config'] = load_config(ROOT / 'configs/evaluate_8192.json')
    if protocol_identity(plan['evaluation_config']) != plan['protocol_sha256']:
        raise RuntimeError('Published evaluation protocol changed')
    for path, digest in plan['code_sha256'].items():
        if sha256(ROOT / path) != digest:
            raise RuntimeError('Published evaluation source changed: ' + path)
    for model in plan['models']:
        if model['id'] == 'author':
            model['checkpoint'] = str(UPSTREAM / 'logs/model.pth')
        else:
            model['checkpoint'] = str(ROOT / exports[model['id']]['path'])
            model['source_checkpoint_sha256'] = model['sha256']
            model['sha256'] = exports[model['id']]['sha256']
        if sha256(model['checkpoint']) != model['sha256']:
            raise RuntimeError('Checkpoint hash mismatch: ' + model['id'])
    plan['gpu'] = gpu_identity()
    output.parent.mkdir(parents=True, exist_ok=True)
    ready = output.parent / (output.name + '.ready.json')
    write_json(ready, {'status': 'complete', 'purpose': 'standalone comparison; no training queue'})
    plan['wait_for_queue'] = str(ready)
    plan_path = output.parent / (output.name + '.plan.json')
    write_json(plan_path, plan)
    subprocess.run([sys.executable, '-m', 'scripts.soccer_small.paired_compare', '--plan', str(plan_path),
                    '--output', str(output)], cwd=ROOT, check=True)


def align(path):
    from .soccer_small.benchmark import freeze_public_protocol
    config = load_config(path)
    target = Path(config['author_benchmark']['alignment_report'])
    if not target.is_absolute():
        target = ROOT / target
    audit = target.parent / 'empirical'
    if target.exists() or audit.exists():
        raise ValueError('Alignment output already exists; preserve it and choose a fresh configured path')
    result = subprocess.run([sys.executable, '-m', 'scripts.soccer_small.cli', 'reference-audit',
                             '--config', str(path.resolve()), '--output', str(audit), '--device', 'cuda:0'], cwd=ROOT)
    report_path = audit / 'report.json'
    if result.returncode not in (0, 2) or not report_path.is_file():
        raise RuntimeError('Reference evaluation failed; no protocol frozen')
    audit_report = json.loads(report_path.read_text())
    expected_code = 0 if audit_report['passed'] else 2
    if result.returncode != expected_code:
        raise RuntimeError('Reference audit result and exit code disagree')
    frozen = freeze_public_protocol(config, report_path)
    write_json(target, frozen)
    print(json.dumps({'frozen': str(target), 'empirical_author_reference_reproduced': frozen[
        'empirical_author_reference_reproduced'], 'scope': frozen['comparison_scope']}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('verify-results')
    p = sub.add_parser('compare')
    p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('align')
    p.add_argument('--config', type=Path, default=ROOT / 'configs/train_4070.json')
    args = parser.parse_args()
    if args.command == 'verify-results':
        verify_results()
    elif args.command == 'compare':
        compare(args.output)
    else:
        align(args.config)


if __name__ == '__main__':
    main()
