"""Check SM1–SM2 label provenance and matched refits using saved values only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, matthews_corrcoef, roc_auc_score

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "training_provenance"
UNIT = "model_unit_id"
KEY = ["scenario", "model", "evaluation", "statistic"]
METRICS = ["roc_auc", "auprc", "brier", "log_loss", "mcc"]


def table(n):
    return pd.read_csv(HERE.parent / "source_data" / f"Table_S{n}.csv")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def units(name):
    return pd.read_csv(DATA / f"model_units_{name}.csv", index_col=UNIT)


def provenance(primary):
    raw = pd.read_csv(DATA / "training_record_disposition_frozen.csv", index_col="training_record_id")
    rules = pd.read_csv(DATA / "scenario_record_disposition_frozen.csv")
    rules = rules[rules.scenario_id == "primary_conflict_excluded"].set_index("training_record_id")
    sources = {
        "CPDB": "CPDB", "NTP/NICEATM": "NTP_NICEATM", "IARC": "IARC_NICEATM",
        "NTP RoC": "RoC_NICEATM", "EPA IRIS": "EPA_IRIS_NICEATM",
        "ToxRefDB": "ToxRefDB_3.0_supplemental_negative",
        "TDC Carcinogens Lagunin": "TDC_Carcinogens_Lagunin_supplemental_negative",
    }
    check(len(raw) == 1668 and raw.index.is_unique, "Record inventory")
    for _, row in table(29).iterrows():
        tag = sources[row.Source]
        block = raw[raw.evidence_sources.map(lambda s: tag in s.split("; "))]
        disposition = rules.loc[block.index]
        kept = disposition[disposition.final_included == 1]
        labels = primary.loc[kept.final_model_unit_id.unique(), "final_label"]
        a = int(block.integrated_label.sum())
        b = int((disposition.label_rule_included == 0).sum())
        c = int(((disposition.label_rule_included == 1) & (disposition.structure_included == 0)).sum())
        values = [f"{a} / {len(block)-a}", f"{b} / {c}",
                  int(block.loc[kept.index].statement_only_conflict.sum()), len(kept),
                  f"{labels.sum()} / {len(labels)-labels.sum()}"]
        check(values == row.iloc[2:].tolist(), f"S29 {tag} {values}")

    tox = table(77).set_index("training_record_id")
    check(len(tox) == 144 and tox.index.is_unique, "S77 identifiers")
    check(set(raw.index[raw.evidence_sources.str.contains("ToxRefDB")]) == set(tox.index), "S77 scope")
    for col in ["chemical_name", "casrn", "evidence_details"]:
        check(tox[col].equals(raw.loc[tox.index, col]), f"S77 {col}")
    counts = tox.evidence_details.str.extract(r"studies=(\d+)")[0].astype(int)
    check(counts.equals(tox.frozen_study_count), "S77 reported counts")
    check(tox.matched_study_ids.map(json.loads).map(len).equals(tox.matched_n), "S77 matched counts")
    print("S29 and S77 verified. Reported and reconciled study counts differ in",
          (counts != tox.matched_n).sum(), "records.")


def check_design(primary, core):
    records = pd.read_csv(HERE / "scenario_units.csv")
    check(not records.duplicated(["scenario", UNIT]).any(), "Duplicate scenario units")
    arms = {k: g.set_index(UNIT).final_label for k, g in records.groupby("scenario")}
    shared = primary.index.intersection(core.index)
    check(len(shared) == 1176 and primary.loc[shared, "final_label"].equals(
        core.loc[shared, "final_label"]), "Shared population")
    negative = primary[primary.final_label == 0]
    src = negative.evidence_sources
    bio = src.str.contains("CPDB|NTP_NICEATM")
    tox = negative.index[src.str.contains("ToxRefDB") & ~bio]
    tdc = negative.index[src.str.contains("TDC_") & ~bio]
    source = pd.Series("bioassay", index=negative.index)
    source.loc[tox], source.loc[tdc] = "ToxRefDB", "TDC"
    check(source.value_counts().to_dict() == {"bioassay": 525, "ToxRefDB": 141, "TDC": 90}, "S30")
    expected = {
        "primary": primary, "core": core, "core_reg": primary.drop(tox.union(tdc)),
        "core_tox": pd.concat([core, negative.loc[tox]]), "core_tdc": pd.concat([core, negative.loc[tdc]]),
        "no_tdc": primary.drop(tdc),
    }
    for k, frame in expected.items():
        check(frame.final_label.sort_index().equals(arms[k].sort_index()), k)

    dev = pd.read_csv(HERE.parent / "evaluation/development_probabilities.csv", index_col=UNIT)
    samples = [name for name in arms if name.startswith("sample_")]
    check(len(arms) == 11 and len(samples) == 5, "Scenario inventory")
    for name in samples:
        y = arms[name]
        check(y.value_counts().to_dict() == {1: 668, 0: 540}, name)
        check(y.equals(primary.loc[y.index, "final_label"]), name)
        selected = dev.loc[y.index].scaffold_group_id
        check(dev.scaffold_group_id.isin(selected).sum() == 1208, f"Partial group in {name}")
    return arms, shared, source, dev


def measures(g):
    y, p = g.y.to_numpy(), g.prob.to_numpy()
    return np.array([roc_auc_score(y, p), average_precision_score(y, p),
                     np.mean((p-y)**2), log_loss(y, p, labels=[0, 1]), matthews_corrcoef(y, g.call)])


def refits(arms, shared, dev, intervals):
    external = pd.read_csv(HERE.parent / "evaluation/external_probabilities.csv",
                           index_col="candidate_model_unit_id").binary_label
    data = pd.read_csv(HERE / "ensemble_per_unit.csv")
    check(len(data) == 32490 and not data.duplicated(["scenario", "model", UNIT]).any(), "Refit IDs")
    check((data.call == (data.prob >= data.threshold)).all(), "Matched thresholds")
    check(data.groupby(["scenario", "model", "fold"]).threshold.nunique().eq(1).all(), "Cutoffs")
    check(data.dropna(subset=["group"]).groupby("group").fold.nunique().eq(1).all(), "Split groups")
    metrics = {}
    s31 = table(31).set_index(KEY)
    s32 = table(32).set_index(["scenario", "model"])
    aliases = {"primary": "primary_reference", "core_reg": "bioassay_neg_only", "no_tdc": "exclude_tdc"}
    for (name, model), records in data.groupby(["scenario", "model"]):
        df = records.set_index(UNIT)
        oof = df[df.fold != 5]
        ext = df[df.fold == 5]
        check(arms[name].sort_index().equals(oof.y.sort_index()), f"{name} labels")
        check(external.sort_index().equals(ext.y.sort_index()), f"{name} external labels")
        ids = oof.index.intersection(dev.index)
        check(dev.loc[ids].outer_fold.equals(oof.loc[ids].fold), name)
        check(dev.loc[ids].scaffold_group_id.equals(oof.loc[ids].group), name)
        subsets = {"pooled_oof": oof, "ISSCAN199": ext}
        if name in ("primary", "core"):
            subsets["common_oof"] = oof.loc[shared]
        for scope, group in subsets.items():
            key = (name, model, scope, "estimate")
            metrics[key] = measures(group)
            row = s31.loc[key]
            check([row.n, row.positive, row.train_n] == [len(group), group.y.sum(), len(oof)], str(key))
        if name in aliases:
            row = s32.loc[aliases[name], model]
            np.testing.assert_allclose(metrics[name, model, "pooled_oof", "estimate"], row[METRICS].astype(float),
                                       rtol=0, atol=1e-10)
            if intervals:
                match_intervals(oof, row)
    for model in ["three", "baseline14"]:
        for scope in ["pooled_oof", "ISSCAN199"]:
            sample = [v for (name, m, s, _), v in metrics.items()
                      if name.startswith("sample_") and m == model and s == scope]
            metrics["five_matched_samples", model, scope, "mean"] = np.mean(sample, axis=0)
            metrics["five_matched_samples", model, scope, "sample_sd"] = np.std(sample, axis=0, ddof=1)
    for key, estimate in metrics.items():
        np.testing.assert_allclose(estimate, s31.loc[key, METRICS].astype(float),
                                   rtol=0, atol=1e-10, err_msg=str(key))
    check(len(metrics) == 56 and all(k[2] == "historical_scenario_specific_nested_oof"
                                     for k in set(s31.index) - set(metrics)), "S31 coverage")
    print("S31 matched refits (56 rows) and S32 point estimates (6 rows) verified.")


def match_intervals(oof, row):
    # Resample entire scaffold groups in sorted order, keeping all observations per group.
    rng = np.random.default_rng(20261210)
    groups = list(oof.groupby("group").indices.values())
    values = []
    for _ in range(2000):
        pick = rng.integers(0, len(groups), len(groups))
        frame = oof.iloc[np.concatenate([groups[i] for i in pick])]
        if frame.y.nunique() == 2:
            values.append(measures(frame))
    check(len(values) == row.valid_bootstraps, "S32 bootstrap count")
    for bound, suffix in zip(np.quantile(values, [.025, .975], axis=0), ["lo", "hi"]):
        np.testing.assert_allclose(bound, [row[f"{k}_{suffix}"] for k in METRICS], rtol=0, atol=1e-10)


def negative_diagnostics(source, dev, intervals):
    data = pd.read_csv(HERE / "negative_oof_per_unit.csv")
    s33 = table(33).set_index(["model", "source"])
    s69 = table(69).set_index(["model", "contrast", "statistic"])
    check(len(data) == 1512 and not data.duplicated(["model", UNIT]).any(), "Negative IDs")
    check((data.positive == (data.p >= data.threshold)).all(), "Negative calls")
    for model, frame in data.groupby("model"):
        check(frame.set_index(UNIT).source.sort_index().equals(source.sort_index()), model)
        check((frame.fold.values == dev.loc[frame[UNIT]].outer_fold.values).all(), "Negative folds")
        check((frame.scaffold.values == dev.loc[frame[UNIT]].scaffold_group_id.values).all(), "Scaffolds")
        counts = pd.crosstab(frame.scaffold, frame.source)
        if intervals:
            k = len(counts)
            weights = np.random.default_rng(20261210).multinomial(k, np.full(k, 1/k), size=2000)
            denom = weights @ counts.to_numpy()
        for label, subset in frame.groupby("source"):
            row = s33.loc[model, label]
            check(row.n == len(subset) and row.n_called_positive == subset.positive.sum(), "S33")
            for col in ["p", "nn_positive_tanimoto"]:
                x = subset[col]
                q1, q3 = x.quantile([.25, .75])
                np.testing.assert_allclose([x.mean(), x.median(), q1, q3, q3-q1],
                    [row[f"{col}_{m}"] for m in ("mean", "median", "q25", "q75", "iqr")], atol=1e-12)
        for col in ["p", "nn_positive_tanimoto", "positive"]:
            sums = frame.pivot_table(index="scaffold", columns="source", values=col,
                                     aggfunc="sum", fill_value=0).reindex_like(counts).to_numpy()
            means = sums.sum(0) / counts.to_numpy().sum(0)
            for label in ["ToxRefDB", "TDC"]:
                i, j = counts.columns.get_loc(label), counts.columns.get_loc("bioassay")
                row = s69.loc[model, f"{label} minus bioassay", f"mean {col}"]
                np.testing.assert_allclose(means[i]-means[j], row.estimate, atol=1e-12)
                if intervals:
                    boot = (weights @ sums) / denom
                    np.testing.assert_allclose(np.quantile(boot[:, i]-boot[:, j], [.025, .975]),
                                               [row.lo, row.hi], atol=1e-12)
    print("S33 negative-source summaries and S69 contrasts verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals", action="store_true", help="Also replay S32 and S69 bootstrap intervals")
    args = parser.parse_args()
    primary = units("primary_conflict_excluded")
    core = units("core_bioassay_only_relabelled")
    provenance(primary)
    arms, shared, source, development = check_design(primary, core)
    refits(arms, shared, development, args.intervals)
    negative_diagnostics(source, development, args.intervals)
    if args.intervals:
        print("S32 and S69 bootstrap intervals verified.")
