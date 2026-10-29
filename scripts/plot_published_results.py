"""Regenerate the README figure (optional: pip install matplotlib)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / 'results/paired_8192/comparison.json').read_text())
    fig, ax = plt.subplots(figsize=(10, 4.7), layout='constrained')
    colors = ['#2d8fff', '#61717d', '#eea63f']
    labels = ['Author release', 'Ours: 17,400', 'Ours: 19,886']
    x = np.arange(4)
    for i, (key, color, label) in enumerate(zip(report['scores'], colors, labels)):
        score = report['scores'][key]
        values = [s['goal_rate'] * 100 for s in score['summary']] + [score['mean_goal_rate'] * 100]
        bars = ax.bar(x + (i-1)*.25, values, .24, color=color, label=label)
        ax.bar_label(bars, labels=['{:.2f}'.format(v) for v in values], fontsize=9, padding=3)
    ax.set_xticks(x, ['0 m/s', '0.3 m/s', '0.5 m/s', 'Equal-weight mean'])
    ax.set_ylim(0, 102)
    ax.set_ylabel('Goal rate (%)')
    ax.set_title('Same RTX 4070, matched seeds, same evaluator\n8,192 trials per speed per model')
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='lower left', ncols=3, frameon=False)
    fig.text(.5, -.03, 'Published-conditions reconstruction; single training seed. Not the unreleased author evaluator.',
             ha='center', fontsize=9, color='#555555')
    path = root / 'docs/assets/goal_rates.png'
    fig.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
    print(path)


if __name__ == '__main__':
    main()
