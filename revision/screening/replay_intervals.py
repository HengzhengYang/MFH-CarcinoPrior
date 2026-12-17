"""Optional replay of S42 and S70 from fixed predictions and the evaluation partitions."""
import sys

import numpy as np

from check_screening import CUTOFF, HERE, check_values, index, quantile, read, table

sys.path.insert(0, str(HERE.parent / "evaluation"))
from metrics import probability_metrics, weights


def interval(samples):
    good = samples[np.isfinite(samples)]
    low, high = np.quantile(good, [.025, .975])
    return low, high, len(good)


def check_budgets(view, ids, y, p, w):
    order = np.lexsort((ids, -p))
    n, positives = w.sum(1), w @ y
    for row in table(42):
        if row["view"] != view:
            continue
        value = float(row["value"])
        if row["rule"] == "score":
            selected = p >= value
            count = w @ selected.astype(float)
            hits = w @ (selected * y)
        else:
            # Reapply the ceiling within each sample and retain multiplicity at the boundary.
            count = np.ceil(value * n)
            hits = np.empty(len(w))
            for start in range(0, len(w), 200):
                batch = w[start:start + 200][:, order]
                stop = start + len(batch)
                before = np.cumsum(batch, axis=1) - batch
                take = np.clip(count[start:stop, None] - before, 0, batch)
                hits[start:stop] = take @ y[order]
        precision = hits / count
        for name, values in (("precision", precision), ("recall", hits / positives),
                             ("EF", precision / (positives / n))):
            low, high, valid = interval(values)
            check_values(row, **{name + "_low": low, name + "_high": high, name + "_valid": valid})


def check_strata(view, rows, y, p, w):
    sd = np.array([float(row["SD"]) for row in rows])
    warnings = np.array([int(row["views_warned"]) for row in rows])
    masks = {"warn_count": (warnings == 0, warnings >= 2)}
    for name, q in (("SD_tertiles", 3), ("SD_quartiles", 4)):
        masks[name] = (sd <= quantile(sd, 1 / q), sd > quantile(sd, (q - 1) / q))
    for name, pair in masks.items():
        samples = []
        for keep in pair:
            ww = w[:, keep]
            calc = probability_metrics(y[keep], p[keep], ww)
            correct = ((p[keep] >= CUTOFF) == y[keep]).astype(float)
            samples.append({"accuracy": (ww @ correct) / ww.sum(1),
                            "Brier": calc[:, 2], "ROC_AUC": calc[:, 0]})
        for row in table(70):
            if row["view"] == view and row["stratifier"] == name:
                key = row["metric"]
                low, high, valid = interval(samples[1][key] - samples[0][key])
                check_values(row, CI_low=low, CI_high=high, valid=valid)


def main():
    labeled = read(HERE / "labeled_profiles.csv")
    dev = index(read(HERE.parent / "evaluation/development_probabilities.csv"), "model_unit_id")
    for view in ("development", "ISSCAN 199"):
        rows = [r for r in labeled if r["view"] == view]
        ids = np.array([r["id"] for r in rows])
        p = np.array([float(r["score"]) for r in rows])
        y = np.array([float(r["label"]) for r in rows])
        component = np.array([int(dev[i]["component_id"]) for i in ids]) if view == "development" else None
        w = weights(y, component=component, repeats=10000, seed=20261211)
        # Some resamples contain zero selected cases or a stratum with only one class.
        with np.errstate(divide="ignore", invalid="ignore"):
            check_budgets(view, ids, y, p, w)
            check_strata(view, rows, y, p, w)
        print(f"{view} matched S42 and S70 intervals and finite resample counts.")


if __name__ == "__main__":
    main()
