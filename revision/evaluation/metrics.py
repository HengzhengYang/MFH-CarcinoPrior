"""Fixed-prediction statistics for the evaluation tables. Only NumPy is required."""

import math

import numpy as np


PROB = ('ROC_AUC', 'AUPRC', 'Brier', 'Log_loss')
CLASS = ('TN', 'FP', 'FN', 'TP', 'Sensitivity', 'Specificity',
         'Balanced_Accuracy', 'MCC', 'PPV', 'NPV', 'F1')


def ratio(a, b, missing=0.0):
    return np.divide(a, b, out=np.full(np.shape(a + b), float(missing)), where=b != 0)


def classification(tn, fp, fn, tp):
    se, sp = ratio(tp, tp + fn), ratio(tn, tn + fp)
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return np.array([tn, fp, fn, tp, se, sp, (se + sp) / 2,
                     ratio(tp * tn - fp * fn, denominator),
                     ratio(tp, tp + fp, np.nan), ratio(tn, tn + fn, np.nan),
                     ratio(2 * tp, 2 * tp + fp + fn)]).T


def classify(y, predicted, weights=None):
    counts = np.column_stack(((y == 0) & ~predicted, (y == 0) & predicted,
                              (y == 1) & ~predicted, (y == 1) & predicted))
    values = counts.sum(axis=0, dtype=float) if weights is None else weights @ counts.astype(float)
    return classification(*values.T)


def mcc_threshold(y, p):
    """Development cutoff. Break MCC ties by proximity to 0.5, then lower value."""
    order = np.argsort(p)
    candidates = np.unique(np.r_[0.0, 0.5, 1.0, p])
    i = np.searchsorted(p[order], candidates)
    fn = np.r_[0, np.cumsum(y[order])][i].astype(float)
    tp = y.sum() - fn
    mcc = classification(i - fn, len(y) - i - tp, fn, tp)[:, 7]
    return min(candidates[mcc >= mcc.max() - 1e-12], key=lambda v: (abs(v - 0.5), v))


def probability_metrics(y, p, weights=None):
    """Tie-aware ROC area, average precision, Brier score and binary log loss.

    Each row of weights holds case multiplicities for one resample.
    """
    order = np.argsort(-p, kind='stable')
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(p[order]))]
    q = np.clip(p, 1e-15, 1 - 1e-15)
    loss = -y * np.log(q) - (1 - y) * np.log1p(-q)
    point = weights is None
    if point:
        weights = np.ones((1, len(y)))
    result = []
    for i in range(0, len(weights), 200):
        w = weights[i:i + 200].astype(float)
        b = w[:, order]
        pos = np.add.reduceat(b * y[order], starts, axis=1)
        neg = np.add.reduceat(b * (1 - y[order]), starts, axis=1)
        tp, fp = pos.cumsum(1), neg.cumsum(1)
        n1, n0 = tp[:, -1], fp[:, -1]
        auc = ((tp - pos / 2) * neg).sum(1) / (n1 * n0)
        ap = (pos * ratio(tp, tp + fp)).sum(1) / n1
        brier = (w @ ((p - y) ** 2)) / (n1 + n0)
        nll = (w @ loss) / (n1 + n0)
        result.append(np.column_stack((auc, ap, brier, nll)))
    return result[0][0] if point else np.concatenate(result)


def delong(y, p, q):
    """Two-sided paired DeLong test at the individual compound level."""
    def components(x):
        d = x[y == 1, None] - x[y == 0][None, :]
        v = (d > 0) + 0.5 * (d == 0)
        return v.mean(1), v.mean(0)

    a, b = components(p)
    c, d = components(q)
    se = np.sqrt(np.var(a - c, ddof=1) / len(a) + np.var(b - d, ddof=1) / len(b))
    delta = abs((a - c).mean())
    return math.erfc(delta / (se * math.sqrt(2))) if se else float(delta < 1e-15)


def weights(y, component=None, repeats=10000, seed=20261211):
    """Sample connected groups in development and within classes externally."""
    rng = np.random.default_rng(seed)
    if component is not None:
        groups, index = np.unique(component, return_inverse=True)
        k = len(groups)
        return rng.multinomial(k, [1 / k] * k, size=repeats).astype('uint16')[:, index]
    w = np.zeros((repeats, len(y)), dtype='uint16')
    for label in [0, 1]:
        idx = np.where(y == label)[0]
        k = len(idx)
        w[:, idx] = rng.multinomial(k, [1 / k] * k, size=repeats)
    return w


def paired_summary(difference):
    """Percentile intervals and two-sided empirical tail probabilities."""
    tail = np.minimum((difference <= 0).sum(0), (difference >= 0).sum(0))
    p = np.minimum(1, 2 * (1 + tail) / (1 + len(difference)))
    low, high = np.quantile(difference, [0.025, 0.975], axis=0)
    return low, high, p


def component_ids(cv_groups, scaffolds):
    """Dense joint group IDs for rows ordered by model_unit_id.

    Process identity edges then scaffold edges. Join the first occurrence
    to the current root and enumerate the resulting roots in ascending order.
    This also preserves the component ordering used for bootstrap draws.
    """
    parent = list(range(len(cv_groups)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for column in (cv_groups, scaffolds):
        first = {}
        for i, key in enumerate(column):
            j = first.setdefault(key, i)
            parent[root(j)] = root(i)
    roots = [root(i) for i in range(len(parent))]
    order = {r: i for i, r in enumerate(sorted(set(roots)))}
    return np.array([order[r] for r in roots])
