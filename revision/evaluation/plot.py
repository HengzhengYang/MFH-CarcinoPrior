"""Redraw Fig. 3 and Fig. S5 from the submitted machine-readable tables."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


SOURCE = Path(__file__).resolve().parent.parent / 'source_data'
MODELS = ['Fourteen members', 'Five members', 'MFH-CarcinoPrior']
COLORS = ['#7a8997', '#316f8f', '#aa4f37']


def select(table, dataset, condition, value):
    with (SOURCE / f'Table_S{table}.csv').open(encoding='utf-8-sig', newline='') as f:
        return {row['model']: row for row in csv.DictReader(f)
                if row['dataset'] == dataset and row[condition] == value}


def dots(ax, labels, data, colors, letter, title):
    xx = np.arange(len(labels))
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    for x, (row, col), color in zip(xx, data, colors):
        v, lo, hi = [float(row[col + suffix]) for suffix in ('', '_lo', '_hi')]
        ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt='o', color=color,
                    elinewidth=1.4, capsize=3, ms=6)
        ax.annotate(f'{v:.3f}', (x, hi), xytext=(0, 5), textcoords='offset points',
                    ha='center', fontsize=9)
    ax.set(xticks=xx, xticklabels=labels, ylim=(0, 1.07),
           yticks=np.arange(0, 1.01, .25), xlim=(-.55, len(xx) - .45))
    ax.set_title(letter + '   ' + title, loc='left', fontsize=11, fontweight='bold', pad=9)


def figure(dataset):
    metrics = select(36, dataset, 'aggregation', 'pooled')
    operating = select(38, dataset, 'threshold_source', 'development_OOF_MCC')
    full = dataset == 'ISSCAN 199'
    fig = plt.figure(figsize=(10.8, 6.7 if full else 3.9))
    grid = fig.add_gridspec(2 if full else 1, 6, left=.065, right=.98, bottom=.15 if full else .23,
                            top=.85 if full else .76, hspace=.65, wspace=.85)
    counts = '135 positive, 64 negative' if full else '64 positive, 64 negative'
    fig.suptitle(dataset + '  |  ' + counts, x=.065, y=.985, ha='left',
                 fontsize=16, fontweight='bold')
    if full:
        panels = [
            (metrics, ['ROC_AUC', 'AUPRC'], ['ROC-AUC', 'AUPRC'], 'Three-member discrimination'),
            (operating, ['Sensitivity', 'Specificity', 'Balanced_Accuracy', 'MCC'],
             ['Sensitivity', 'Specificity', 'Balanced acc.', 'MCC'], 'Three-member operating point (0.4253)'),
        ]
        for k, (table, cols, labels, title) in enumerate(panels):
            dots(fig.add_subplot(grid[0, k * 3:k * 3 + 3]), labels,
                 [(table[MODELS[-1]], col) for col in cols], [COLORS[-1]] * len(cols), 'ab'[k], title)
    panels = [(metrics, 'ROC_AUC', 'ROC-AUC'), (metrics, 'AUPRC', 'AUPRC'),
              (operating, 'MCC', 'MCC at fixed thresholds')]
    for k, (table, col, title) in enumerate(panels):
        dots(fig.add_subplot(grid[-1, k * 2:k * 2 + 2]), ['14', '5', '3'],
             [(table[model], col) for model in MODELS], COLORS, ('cde' if full else 'abc')[k], title)
    cutoffs = ', '.join(f'{i} = {float(operating[m]["threshold_value"]):.4f}'
                        for i, m in zip([14, 5, 3], MODELS))
    fig.text(.065, .045, 'Ensemble size: 14, 5 and 3 members. Development OOF MCC thresholds: '
             + cutoffs + '.\nIntervals: 95% class-stratified bootstrap, 10,000 replicates; thresholds held fixed.',
             ha='left', fontsize=9)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/evaluation'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    for name, dataset in [('Figure_3', 'ISSCAN 199'), ('Figure_S5', 'Balanced-128')]:
        fig = figure(dataset)
        for fmt in ('png', 'pdf'):
            path = args.output / f'{name}.{fmt}'
            with path.open('xb') as file:
                fig.savefig(file, format=fmt, dpi=300, facecolor='white')
            print(path)
        plt.close(fig)


if __name__ == '__main__':
    main()
