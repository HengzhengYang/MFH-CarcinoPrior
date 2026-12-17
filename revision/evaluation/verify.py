"""Check the released predictions against Tables S36–S40 and S74.

No model loading, training or Internet access. Use --bootstrap to replay the
10,000 shared draws per view in addition to the point estimates.
"""

import argparse
import csv
import hashlib
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

from metrics import (CLASS, PROB, classify, component_ids, delong, mcc_threshold,
                     paired_summary, probability_metrics, weights)


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'source_data'
REF = 'MFH-CarcinoPrior'
DEV, EXT, BAL = 'development', 'ISSCAN 199', 'Balanced-128'
FOLDS = range(5)


def display(value):
    """Use the article's decimal tie convention, including 0.73125 on ISSCAN."""
    return str(Decimal(str(value)).quantize(Decimal('0.0001'), rounding=ROUND_HALF_UP))


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def table(suffix, size):
    rows = read(SOURCE / f'Table_S{suffix}.csv')
    require(len(rows) == size, f'Unexpected S{suffix} size')
    return rows


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(value, expected, context, atol=1e-10):
    np.testing.assert_allclose(value, np.asarray(expected, dtype=float),
                               rtol=0, atol=atol, err_msg=context)


def col(rows, field, dtype=float):
    return np.array([r[field] for r in rows], dtype=dtype)


def scores(rows, name):
    p = col(rows, name)
    require(np.all((0 <= p) & (p <= 1)), f'Invalid probability in {name}')
    return p


def isolated(rows, group, fold):
    seen = {}
    for r in rows:
        require(seen.setdefault(r[group], r[fold]) == r[fold], f'{group} crosses {fold}')


def check_inputs(dev, ext):
    training = read(HERE.parents[1] / 'data/training_provenance/model_units_primary_conflict_excluded.csv')
    for rows, field, n, positives, key in (
            (dev, 'final_label', 1494, 738, 'model_unit_id'),
            (ext, 'binary_label', 199, 135, 'candidate_model_unit_id')):
        ids = col(rows, key, str)
        labels = col(rows, field, int)
        require(len(rows) == n and list(ids) == sorted(set(ids)), f'Invalid {key} list')
        require(set(labels) == {0, 1} and labels.sum() == positives, f'Invalid {field}')
    require(len(set(col(ext, 'standardized_inchikey', str))) == 199, 'External identity')
    require(set(col(ext, 'is_balanced_128', int)) == {0, 1}, 'External membership')
    manifest = {r['model_unit_id']: (r['cv_group_id'], r['final_label']) for r in training}
    require(manifest == {r['model_unit_id']: (r['cv_group_id'], r['final_label']) for r in dev},
            'Development IDs, groups or labels differ from the primary data')
    for key in ('cv_group_id', 'scaffold_group_id', 'component_id'):
        isolated(dev, key, 'outer_fold')
    groups = component_ids(col(dev, 'cv_group_id', str), col(dev, 'scaffold_group_id', str))
    require(len(set(groups)) == 899, 'Expected 899 connected components')
    close(groups, col(dev, 'component_id'), 'Component assignment')
    require(set(col(dev, 'outer_fold', int)) == set(FOLDS), 'Outer folds')


def check_calibration(dev, ext):
    """Check training-set hashes, inner validation isolation and saved Platt maps."""
    inner = read(HERE / 'calibration_inner_scores.csv')
    lookup = {r['model_unit_id']: r for r in dev}
    for r in inner:
        r['component_id'] = lookup[r['model_unit_id']]['component_id']
    folds = {str(f): [r for r in inner if r['outer_fold'] == str(f)] for f in FOLDS}
    require(len(inner) == 5976, 'Inner prediction count')
    for f, rows in folds.items():
        expected = sorted(r['model_unit_id'] for r in dev if r['outer_fold'] != f)
        require(sorted(r['model_unit_id'] for r in rows) == expected, 'Outer training IDs')
        require(set(col(rows, 'inner_fold', int)) == set(FOLDS), 'Inner fold IDs')
        isolated(rows, 'component_id', 'inner_fold')
    for r in table(74, 24):
        model, fold = r['model'], r['outer_fold']
        train = dev if fold == 'full' else folds[fold]
        test = ext if fold == 'full' else [v for v in dev if v['outer_fold'] == fold]
        ids = '\n'.join(sorted(v['model_unit_id'] for v in train))
        require(len(train) == int(r['training_n']) and
                hashlib.sha256(ids.encode()).hexdigest() == r['fit_ids_sha256'], 'S74 fit IDs')
        x, u = scores(test, model), scores(train, model)
        if model != 'CarcinoPred-EL':
            clipped = np.count_nonzero((u < 1e-7) | (u > 1 - 1e-7))
            require(clipped == int(r['fit_clipped_n']), 'S74 clipping count')
            x = np.clip(x, 1e-7, 1 - 1e-7)
            x = np.log(x / (1 - x))
        mapped = 1 / (1 + np.exp(-(float(r['slope']) * x + float(r['intercept']))))
        # The original sigmoid was evaluated on a GPU in float32.
        close(mapped, scores(test, model + ' + Platt'), f'S74 {model} {fold}', 2e-7)


def check_nested(dev):
    """Score each outer test, pool decisions, then independently average fold metrics."""
    manifest = {r['model_unit_id']: r for r in dev}
    rows = read(HERE / 'nested_probabilities.csv')
    summary = table(39, 224)
    expected = {(r['design'], r['configuration'], r['outer_fold']): r for r in summary}
    require(len(expected) == len(summary), 'Duplicate S39 setting')
    designs = {r['design'] for r in rows}
    configs = set(rows[0]) - {'design', 'outer_fold', 'model_unit_id'}
    require(len(designs) == 2 and len(configs) == 16, 'Nested design or configuration count')
    for design in sorted(designs):
        sample = [r for r in rows if r['design'] == design]
        require(sorted(r['model_unit_id'] for r in sample) == sorted(manifest), 'Nested IDs')
        for r in sample:
            original = manifest[r['model_unit_id']]
            r['cv_group_id'] = original['cv_group_id']
            if design == 'scaffold_group_nested_cv':
                require(r['outer_fold'] == original['outer_fold'], 'Scaffold outer fold')
        isolated(sample, 'cv_group_id', 'outer_fold')
        y = np.array([int(manifest[r['model_unit_id']]['final_label']) for r in sample])
        folds = col(sample, 'outer_fold', int)
        require(set(folds) == set(FOLDS), 'Nested fold count')
        for config in sorted(configs):
            p = scores(sample, config)
            call = np.zeros(len(y), dtype=bool)
            parts = []
            for fold in (*FOLDS, 'pooled', 'fold_mean'):
                r = expected[design, config, str(fold)]
                mask = folds == fold if isinstance(fold, int) else np.ones(len(y), dtype=bool)
                require(int(r['n']) == mask.sum(), 'S39 size')
                if isinstance(fold, int):
                    call[mask] = p[mask] >= float(r['threshold'])
                if fold == 'fold_mean':
                    actual = np.mean(parts, axis=0)
                else:
                    actual = np.r_[probability_metrics(y[mask], p[mask]), classify(y[mask], call[mask])[7]]
                    if isinstance(fold, int):
                        parts.append(actual)
                close(actual, [r[name] for name in (*PROB, 'MCC')], f'S39 {design} {config} {fold}')
                if config == 'Constrained adaptive' and fold == 'pooled':
                    print(f'Nested adaptive, {design}, pooled ROC-AUC {display(actual[0])}')


def check_external_members(ext):
    def family(member):
        if member.endswith(('_MACCS', '_ECFP4')):
            return 'fingerprint'
        return 'language' if member.endswith('_Logistic') else 'graph'

    for row in table('36_models', 7):
        branches = defaultdict(list)
        for member in row['members'].split('|'):
            branches[family(member)].append(scores(ext, member + '_probability'))
        mean = np.mean([np.mean(v, axis=0) for v in branches.values()], axis=0)
        close(mean, scores(ext, row['model']), f"External ensemble {row['model']}")

    def ranks(x):
        _, inverse, count = np.unique(x, return_inverse=True, return_counts=True)
        return (count.cumsum() - (count - 1) / 2)[inverse]

    y = col(ext, 'binary_label', int)
    for row in table(40, 6):
        if row['dataset'] != EXT:
            continue
        a, b = [scores(ext, row[key] + '_probability') for key in ('member_i', 'member_j')]
        for prefix, x, z in [('p', a, b), ('residual', y - a, y - b)]:
            close(np.corrcoef(x, z)[0, 1], row[prefix + '_Pearson'], 'S40 Pearson')
            close(np.corrcoef(ranks(x), ranks(z))[0, 1], row[prefix + '_Spearman'], 'S40 Spearman')
        i, j = (a >= 0.5) != y, (b >= 0.5) != y
        both, neither, left, right = [(x & z).mean() for x, z in ((i, j), (~i, ~j), (i, ~j), (~i, j))]
        q = (both * neither - left * right) / (both * neither + left * right)
        keys = ('both_wrong', 'both_correct', 'only_i_wrong', 'only_j_wrong', 'disagreement_rate', 'Yule_Q')
        close([both, neither, left, right, left + right, q], [row[k] for k in keys], 'S40 errors')


def check_interval(samples, row, keys, context):
    lo, hi = np.nanquantile(samples, [0.025, 0.975], axis=0)
    for suffix, values in [('_lo', lo), ('_hi', hi)]:
        close(values, [row[k + suffix] or np.nan for k in keys], context)


def check_display(dev):
    """Check original comparator results at the four-decimal display precision."""
    def shown(n):
        return read(HERE.parent / 'display_tables' / f'Table_S{n}.csv')

    def rounded(values, target, name):
        close(values, target, name, atol=0.00005000001)

    def unpack(cell):
        return cell.replace('±', ' ').replace('–', ' ').split()

    y = col(dev, 'final_label', int)
    fold = col(dev, 'outer_fold', int)
    close(np.bincount(fold), [282, 59, 560, 321, 272], 'S22 fold sizes')
    by_model = {r['Model']: r for r in shown(16)}
    for row in shown(15):
        name = row['Model']
        p = scores(dev, name)
        parts = np.array([probability_metrics(y[fold == f], p[fold == f]) for f in FOLDS])
        for i, key in enumerate(('ROC-AUC', 'AUPRC', 'Brier', 'Log loss')):
            rounded([parts[:, i].mean(), parts[:, i].std(ddof=1)], unpack(row[key]), f'S15 {name} {key}')
        r = by_model[name]
        t = mcc_threshold(y, p)
        result = classify(y, p >= t)
        close(result[:4], r['TN/FP/FN/TP'].split('/'), f'S16 {name} counts')
        rounded([t, result[7]], [r['Threshold'], r['MCC']], f'S16 {name} threshold and MCC')

    for dataset, n in ((EXT, 17), (BAL, 19)):
        prob = {r['model']: r for r in table(36, 60)
                if r['dataset'] == dataset and r['aggregation'] == 'pooled'}
        calls = {r['model']: r for r in table(38, 60)
                 if r['dataset'] == dataset and r['threshold_source'] == 'development_OOF_MCC'}
        for row in shown(n):
            name = row['Model']
            for key, cell in row.items():
                if key == 'Model':
                    continue
                metric = key.splitlines()[0].replace('-', '_').replace(' ', '_')
                suffixes = ('', '_lo', '_hi') if '95%' in key else ('',)
                rounded([float(prob[name][metric + s]) for s in suffixes],
                        unpack(cell), f'S{n} {name} {metric}')
        for row in shown(n + 1):
            key = row['Metric'].splitlines()[0]
            metric = {'Balanced accuracy': 'Balanced_Accuracy', 'Fixed cutoff': 'threshold_value'}.get(key, key)
            suffixes = ('', '_lo', '_hi') if metric == 'MCC' else ('',)
            for name, cell in row.items():
                if name != 'Metric':
                    rounded([float(calls[name][metric + s]) for s in suffixes],
                            unpack(cell), f'S{n + 1} {name} {metric}')


def check_tables(dev, ext, bootstrap):
    balanced = [r for r in ext if r['is_balanced_128'] == '1']
    require(len(balanced) == 128 and col(balanced, 'binary_label').sum() == 64, 'Balanced-128 labels')
    folds = col(dev, 'outer_fold', int)
    reference, fixed, paired = table(36, 60), table(38, 60), table(37, 96)
    thresholds = {}
    for dataset, rows in ((DEV, dev), (EXT, ext), (BAL, balanced)):
        y = col(rows, 'final_label' if dataset == DEV else 'binary_label', int)
        groups = col(dev, 'component_id', int) if dataset == DEV else None
        w = weights(y, groups) if bootstrap else None
        results, samples = {}, {}
        for r in reference:
            if r['dataset'] != dataset:
                continue
            require(int(r['n']) == len(y) and int(r['positive']) == y.sum(), 'S36 counts')
            model = r['model']
            p = scores(rows, model)
            if r['aggregation'] == 'pooled':
                result = results[model] = probability_metrics(y, p)
                if dataset == DEV:
                    thresholds[model] = mcc_threshold(y, p)
                if bootstrap:
                    samples[model] = probability_metrics(y, p, w)
                    check_interval(samples[model], r, PROB, f'S36 {dataset} {model}')
            else:
                require(dataset == DEV and r['aggregation'] == 'unweighted_fold_mean', 'S36 aggregation')
                result = np.mean([probability_metrics(y[folds == f], p[folds == f]) for f in FOLDS], axis=0)
            close(result, [r[k] for k in PROB], f'S36 {dataset} {model}')
            if model == REF:
                print(f"{dataset} {r['aggregation']} ROC-AUC {display(result[0])}")
        require(len(results) == 15, 'S36 model count')
        for r in fixed:
            if r['dataset'] != dataset:
                continue
            model = r['model']
            t = float(r['threshold_value'])
            cutoff = 0.5 if r['threshold_source'] == 'common_fixed_0.50' else thresholds[model]
            close(t, cutoff, f'S38 {model} cutoff', 1e-12)
            call = scores(rows, model) >= t
            close(classify(y, call), [r[k] or np.nan for k in CLASS], f'S38 {dataset} {model}')
            if bootstrap:
                check_interval(classify(y, call, w), r, CLASS, f'S38 {dataset} {model}')
        for r in paired:
            if r['dataset'] != dataset:
                continue
            j, model = PROB.index(r['metric']), r['comparator']
            context = f"S37 {dataset} {model} {r['metric']}"
            require(r['reference'] == REF and r['replicates'] == '10000' and r['seed'] == '20261211', context)
            close(results[REF][j] - results[model][j], r['delta'], context)
            if j == 0:
                close(delong(y, scores(rows, REF), scores(rows, model)), r['p_DeLong'], context)
            if bootstrap:
                result = paired_summary(samples[REF][:, j] - samples[model][:, j])
                close(result, [r[k] for k in ('CI_low', 'CI_high', 'p_bootstrap')], context)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap', action='store_true', help='also check intervals and bootstrap p-values')
    args = parser.parse_args()
    dev, ext = [read(HERE / (name + '_probabilities.csv')) for name in ('development', 'external')]
    check_inputs(dev, ext)
    check_calibration(dev, ext)
    check_nested(dev)
    check_display(dev)
    check_external_members(ext)
    check_tables(dev, ext, args.bootstrap)
    print('PASS: S15-S20 displays, S36-S39 point estimates, external S40, S74 maps and split integrity.')
    if args.bootstrap:
        print('PASS: S36-S38 bootstrap intervals and S37 paired bootstrap p-values.')


if __name__ == '__main__':
    main()
