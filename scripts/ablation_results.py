"""Recompute the fixed-model comparisons and paired continuation ablations."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results' / 'continuation_ablation'
OLD = DATA.parent / 'paired_continuation'
SPEEDS = (0., .3, .5)
SEEDS = (42, 123, 2027, 31415)
SECTIONS = {'all': slice(None), 'rolling': slice(1, 3), '0.0': 0, '0.3': 1, '0.5': 2}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def load():
    training = read(DATA / 'training.json')
    schedule = training['D42']['accepted']
    assert len(schedule) == 499 and schedule == sorted(set(schedule))
    assert 19886 < min(schedule) and max(schedule) <= 20486
    specs = {'on': list(range(19887, 20487)), 'off': [], 'D': schedule, 'matched': schedule}
    sizes = {}
    for key, item in training.items():
        arm, seed = item['arm'], item['seed']
        assert key == arm + str(seed) and item['transitions'] == 600 * 4096 * 24
        assert item['accepted'] == specs[arm]
        ref = training['D' + str(seed)]
        assert all(item[k] == ref[k] for k in ('initial_state', 'learner_sha256'))
        if key not in ('on42', 'D42'):
            sizes['screen', key] = 1024
    for item in read(ROOT / 'artifacts' / 'checkpoint_20486_off.json')['models']:
        assert item['source_checkpoint_sha256'] == training['off2027']['checkpoint_sha256']
    for name in ('off2027', 'on42', 'D42'):
        sizes['large', name] = 8192
    for name in ('off2027', 'D42', 'matched2027', 'D2027'):
        sizes['holdout', name] = 1024 if name in ('off2027', 'D42') else 512
    samples = {k: np.full((3, n, 4), np.nan) for k, n in sizes.items()}
    samples['export', 'off2027'] = np.full((1, 1024, 4), np.nan)
    for source in ['trials', 'on', 'D']:
        path = DATA / 'trials.csv.gz'
        if source != 'trials':
            path = OLD / (source + '_20486.csv.gz')
            assert read(OLD / (source + '_20486.json'))['final_sha256'] == training[source + '42']['checkpoint_sha256']
        with gzip.open(path, 'rt') as f:
            for row in csv.DictReader(f):
                key = (row['batch'], row['arm'] + row['seed']) if source == 'trials' else ('large', source + '42')
                i, j = SPEEDS.index(float(row['speed'])), int(row['trial'])
                if key[0] == 'export':
                    assert i == 2
                    i = 0
                x = samples[key]
                assert 0 <= j < x.shape[1] and np.isnan(x[i, j, 0])
                x[i, j] = [float(row[k] or 0) for k in ('goal', 'fall', 'kick', 'kick_time_s')]
    for x in samples.values():
        assert np.isfinite(x).all() and np.isin(x[:, :, :3], (0, 1)).all()
        assert ((x[:, :, 3] > 0) == x[:, :, 2]).all()
    for name in ('on42', 'D42'):
        samples['screen', name] = samples['large', name][:, :1024]
    return samples


def stats(x):
    g, f, k, t = x.reshape(-1, 4).T
    return dict(trials=len(g), goals=int(g.sum()), goal_pct=round(float(g.mean() * 100), 5),
                falls=int(f.sum()), kicks=int(k.sum()), mean_kick_s=round(float(t[k > 0].mean()), 6))


def verify_replay():
    manifest = read(ROOT / 'docs' / 'assets' / 'policy-comparison.json')
    folder = ROOT / manifest['recordings']
    assert folder == DATA / 'visualization' and read(folder / 'paired_conditions.json')['passed']
    model = read(ROOT / 'artifacts' / 'checkpoint_20486_off.json')['models'][1]
    assert manifest['replay_checkpoint_sha256'] == model['sha256']
    assert manifest['source_checkpoint_sha256'] == model['source_checkpoint_sha256']
    gif = ROOT / manifest['gif']['path']
    assert hashlib.sha256(gif.read_bytes()).hexdigest() == manifest['gif']['sha256']
    readme = (ROOT / 'README.md').read_text(encoding='utf8')
    assert all(s in readme for s in (manifest['gif']['path'], manifest['player_video']['url'],
                                     manifest['original_download_url']))
    offset = 0
    assert len(manifest['timeline']) == 12
    for i, tag in enumerate(('0', '03', '05')):
        pair = []
        for who in ('author', 'ours'):
            path = folder / (who + '_v' + tag)
            meta = read(path / 'result.json')
            pair.append(meta)
            assert meta['speed_m_s'] == SPEEDS[i] and meta['recorded_env_indices'] == list(range(4))
            assert meta['checkpoint_sha256'] == (model['sha256'] if who == 'ours'
                                                 else manifest['author_checkpoint_sha256'])
            trajectory = path / 'trajectory.npz'
            assert hashlib.sha256(trajectory.read_bytes()).hexdigest() == meta['trajectory_sha256']
            with np.load(trajectory) as poses:
                assert all(poses[k].shape[:2] == (meta['frames'], 4) for k in poses)
        for key in ('initial_state_observation_sha256', 'physics_tensors_sha256', 'seed', 'backend'):
            assert pair[0][key] == pair[1][key]
        for j in range(4):
            clip = manifest['timeline'][4 * i + j]
            assert (clip['speed_m_s'], clip['trial'], clip['first_frame']) == (SPEEDS[i], j + 1, offset)
            assert clip['terminal_s'] == max(m['events'][j]['terminal_seconds'] for m in pair)
            offset += clip['frames']
    assert offset == manifest['original_video']['frames']


def compute():
    samples = load()
    idx = np.random.default_rng(20261226).integers(0, 256, (10000, 256))

    def compare(a, b):
        output = {}
        for label, part in SECTIONS.items():
            d = (a[part] - b[part])[..., 0].reshape(-1, 256)
            # Keep speeds and all trials of the same environment slot together.
            interval = np.percentile(100 * d.mean(axis=0)[idx].mean(axis=1), [2.5, 97.5])
            output[label] = dict(net=int(d.sum()), gained=int((d > 0).sum()), lost=int((d < 0).sum()),
                                 delta_pp=round(float(d.mean() * 100), 5), ci95_pp=interval.round(4).tolist())
        return output

    groups = {}
    for (batch, name), x in samples.items():
        if batch == 'export':
            continue
        groups.setdefault(batch, {})[name] = {k: stats(x[v]) for k, v in SECTIONS.items()}
    for arms, seeds, label in [('D off', SEEDS, 'four_seeds'), ('D off on', SEEDS[:3], 'three_seeds'),
                               ('D off on matched', (42, 2027), 'matched_pair_seeds')]:
        groups[label] = {}
        for arm in arms.split():
            x = np.concatenate([samples['screen', arm + str(seed)] for seed in seeds], axis=1)
            groups[label][arm] = {k: stats(x[v]) for k, v in SECTIONS.items()}
    a, b = samples['large', 'off2027'], samples['large', 'D42']
    c, d = samples['export', 'off2027'], samples['holdout', 'off2027'][2:]
    comparisons = dict(large_off2027_minus_D42=compare(a, b),
                       after_1024=compare(a[:, 1024:], b[:, 1024:]),
                       holdout_off2027_minus_D42=compare(samples['holdout', 'off2027'], samples['holdout', 'D42']),
                       holdout_matched_minus_D2027=compare(samples['holdout', 'matched2027'], samples['holdout', 'D2027']))
    for seed in SEEDS:
        for arm in ('off', 'on', 'matched'):
            if ('screen', arm + str(seed)) in samples:
                comparisons['screen_D_minus_%s_%s' % (arm, seed)] = compare(
                    samples['screen', 'D' + str(seed)], samples['screen', arm + str(seed)])
    return dict(metrics=groups, comparisons=comparisons,
                excluded_first_1024=dict(off2027=stats(a[:, 1024:]), D42=stats(b[:, 1024:])),
                screen_overlap_changed=int(np.sum(a[:, :1024, 0] != samples['screen', 'off2027'][:, :, 0])),
                export_test=dict(export=stats(c), full=stats(d), changed=int(np.sum(c[..., 0] != d[..., 0]))),
                trials_sha256=hashlib.sha256((DATA / 'trials.csv.gz').read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='compare against the published summary')
    args = parser.parse_args()
    result = compute()
    if args.check:
        verify_replay()
        if result != read(DATA / 'summary.json'):
            raise SystemExit('Published summary does not match the trial records')
        print('Verified fixed checkpoints, training pairs, holdout export test and replay metadata.')
    else:
        print(json.dumps(result, indent=2))
