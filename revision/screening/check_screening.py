"""Cross-check archived screening results with the supplementary tables (stdlib only)."""
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, pstdev

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "source_data"
DATA = HERE.parents[1] / "data"
DEVELOPMENT = DATA / "training_provenance/model_units_primary_conflict_excluded.csv"
CUTOFF = 0.42534557978312176
MEMBERS = ("RandomForest_MACCS_probability", "MPNN_probability",
           "MolFormer_CUDA_Logistic_probability")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def table(number):
    return read(SOURCE / f"Table_S{number}.csv")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def index(rows, field="id"):
    lookup = {row[field]: row for row in rows}
    require(len(lookup) == len(rows) and "" not in lookup, f"Duplicate or empty {field}")
    return lookup


def check_values(row, **values):
    for key, value in values.items():
        if isinstance(value, str):
            ok = row[key] == value
        else:
            ok = math.isclose(float(row[key]), value, rel_tol=1e-11, abs_tol=1e-12)
        if not ok:
            name = row.get("id", row.get("view", row.get("family", "")))
            raise ValueError(f"{name} {key}: stored {row[key]!r}, expected {value!r}")


def quantile(values, q):
    ordered = sorted(values)
    # pandas qcut passes probabilities through percentile units.
    # The floating-point round trip matters for the 199-row tertiles.
    position = (len(ordered) - 1) * (100 * q / 100)
    i, j = math.floor(position), math.ceil(position)
    return ordered[i] + (position - i) * (ordered[j] - ordered[i])


def check_profiles(rows):
    for row in rows:
        p = [float(row[k]) for k in MEMBERS]
        require(all(0 <= x <= 1 for x in p), row["id"])
        check_values(row, score=sum(p) / 3, SD=pstdev(p), Range=max(p) - min(p))
        flags = {}
        for name in ("ECFP4", "MACCS", "MPNN", "MolFormer"):
            x, limit = float(row[name]), float(row[name + "_limit"])
            flags[name] = x < limit if name in ("ECFP4", "MACCS") else x > limit
            check_values(row, **{name + "_warn": flags[name]})
        fp = flags["ECFP4"] or flags["MACCS"]
        check_values(row, fingerprint_warn=fp, views_warned=fp + flags["MPNN"] + flags["MolFormer"])


def check_mfh(unseen, priority):
    pairs = read(DATA / "source_structure/mapping_pair_provenance_frozen.csv")
    mapping = {(x["standardized_inchikey"], x["standardized_smiles"]) for x in pairs}
    require(len(mapping) == 5003 and len({r["inchikey"] for r in unseen}) == 4840, "Mapping size")
    for row in unseen:
        require((row["inchikey"], row["smiles"]) in mapping, row["id"])
        check_values(row, score_ge_075=float(row["score"]) >= .75,
                     score_ge_080=float(row["score"]) >= .80)
    require(sum(int(r["score_ge_080"]) for r in unseen) == 39, "0.80 count")
    for row in table(41):
        picked = [r for r in unseen if float(r["score"]) >= float(row["threshold"])]
        warnings = sum(float(r["ECFP4_warn"]) for r in picked)
        check_values(row, n=len(picked), fraction=len(picked) / len(unseen),
                     AD_warn_n=warnings, AD_warn_rate=warnings / len(picked),
                     pyrene_selected=str(any(r["inchikey"] == "BBEAQIROQSPTKN-UHFFFAOYSA-N"
                                              for r in picked)))
    for row, subset in zip(table(26)[1:], (unseen, list(priority.values()))):
        count = sum(int(float(r["ECFP4_warn"])) for r in subset)
        check_values(row, **{"Molecules": f"{len(subset):,}", "AD warnings": count,
                             "Warning fraction (%)": f"{100 * count / len(subset):.2f}"})
    s46 = index(table(46))
    require(priority.keys() == s46.keys(), "S46 priority membership")
    for mid, archived in s46.items():
        for key, value in archived.items():
            if key not in ("label", "view"):
                require(priority[mid][key] == value, f"S46 {mid} {key}")
    require(Counter(min(2, int(row["views_warned"])) for row in priority.values())
            == {0: 82, 1: 19, 2: 10}, "Priority warning counts")
    groups = {111: list(priority.values()), 4840: unseen,
              4729: [r for r in unseen if r["id"] not in priority]}
    for row in table(71):
        field = row["metric"].replace("Warned representations", "views_warned")
        field = field.replace(" warning fraction", "_warn")
        xs = [float(r[field]) for r in groups[int(row["n"])]]
        check_values(row, mean=sum(xs) / len(xs), median=median(xs),
                     q25=quantile(xs, .25), q75=quantile(xs, .75))


def check_labeled(labeled, development):
    groups = defaultdict(list)
    for row in labeled:
        groups[row["view"]].append(row)
    require({k: len(v) for k, v in groups.items()} == {"development": 1494, "ISSCAN 199": 199},
            "Labeled set sizes")
    public = index(read(DEVELOPMENT), "model_unit_id")
    require(development.keys() == public.keys(), "Development membership")
    evaluation = HERE.parent / "evaluation"
    nested = index([r for r in read(evaluation / "nested_probabilities.csv")
                    if r["design"] == "scaffold_group_nested_cv"], "model_unit_id")
    require(nested.keys() == development.keys(), "Nested development membership")
    for mid, row in development.items():
        members = {k: float(nested[mid][k.rsplit("_probability", 1)[0]]) for k in MEMBERS}
        check_values(row, label=int(public[mid]["final_label"]),
                     score=float(nested[mid]["Fixed three"]), **members)
    external = index(read(evaluation / "external_probabilities.csv"), "candidate_model_unit_id")
    require(external.keys() == index(groups["ISSCAN 199"]).keys(), "ISSCAN membership")
    for row in groups["ISSCAN 199"]:
        source = external[row["id"]]
        check_values(row, label=int(source["binary_label"]), score=float(source["MFH-CarcinoPrior"]),
                     **{k: float(source[k]) for k in MEMBERS})
    for row in table(42):
        group = groups[row["view"]]
        value = float(row["value"])
        if row["rule"] == "budget":
            order = sorted(group, key=lambda r: (-float(r["score"]), r["id"]))
            picked = order[:math.ceil(value * len(group))]
        else:
            picked = [r for r in group if float(r["score"]) >= value]
        tp = sum(float(r["label"]) for r in picked)
        positives = sum(float(r["label"]) for r in group)
        precision = tp / len(picked)
        check_values(row, n=len(group), selected=len(picked), true_positive=tp,
                     precision=precision, recall=tp / positives,
                     EF=precision / (positives / len(group)))
    for row in table(43):
        t, prior = float(row["threshold"]), float(row["prevalence"])
        positives = [r for r in development.values() if float(r["label"]) == 1]
        negatives = [r for r in development.values() if float(r["label"]) == 0]
        se = sum(float(r["score"]) >= t for r in positives) / len(positives)
        sp = sum(float(r["score"]) < t for r in negatives) / len(negatives)
        check_values(row, sensitivity=se, specificity=sp,
                     expected_PPV=prior * se / (prior * se + (1 - prior) * (1 - sp)))
    for row in table(44) + table(45):
        group = groups[row["view"]]
        if "lower_inclusive" in row:
            lo, hi = float(row["lower_inclusive"]), float(row["upper_exclusive"])
            subset = [r for r in group if lo <= float(r["ECFP4"]) < hi]
        elif row["stratifier"] == "warn_count":
            subset = [r for r in group if min(int(r["views_warned"]), 2) == int(row["level"])]
        else:
            q = {"SD_tertiles": 3, "SD_quartiles": 4}[row["stratifier"]]
            level = int(row["level"])
            sd = [float(r["SD"]) for r in group]
            lo = quantile(sd, level / q) if level else -math.inf
            hi = quantile(sd, (level + 1) / q)
            subset = [r for r in group if lo < float(r["SD"]) <= hi]
        pairs = [(float(r["label"]), float(r["score"])) for r in subset]
        check_values(row, n=len(pairs), positives=sum(y for y, _ in pairs),
                     n_high=sum(p >= .75 for _, p in pairs),
                     Brier=sum((p - y) ** 2 for y, p in pairs) / len(pairs),
                     accuracy=sum((p >= CUTOFF) == y for y, p in pairs) / len(pairs))
    strata = defaultdict(dict)
    for row in table(45):
        strata[row["view"], row["stratifier"]][int(row["level"])] = row
    for row in table(70):
        levels = strata[row["view"], row["stratifier"]]
        key = row["metric"]
        check_values(row, high_minus_low=float(levels[max(levels)][key]) - float(levels[0][key]))
    for row in table(51):
        for side in ("a_", "b_"):
            mid = row[side + "id"]
            check_values(development[mid], score=float(row[side + "OOF_score"]),
                         label=float(row[side + "label"]))
            check_values(public[mid], canonical_isomeric_smiles=row[side + "smiles"])


def check_annotations(unseen, priority, development, ann):
    require(ann.keys() == index(unseen).keys() | development.keys(), "Annotation membership")
    rules = {r["rule"] for r in table(72)}
    require(len(rules) == 37 and len(table(72)) == 56, "S72 rule count")
    for row in ann.values():
        require(not row["alerts"] or set(row["alerts"].split("|")) <= rules, row["id"])
    groups = {
        "priority_vs_remaining": (priority, [r["id"] for r in unseen if r["id"] not in priority]),
        "development_positive_vs_negative": tuple(
            [i for i, r in development.items() if float(r["label"]) == y] for y in (1, 0)
        )
    }
    for row in table(49) + table(50):
        for side, mids in zip(("1", "0"), groups[row["contrast"]]):
            values = {"n" + side: len(mids)}
            if "rule" in row:
                rule = row["rule"]
                alerts = [ann[mid]["alerts"] for mid in mids]
                hits = sum(bool(x) if rule == "ANY" else rule in x.split("|") for x in alerts)
                values.update({"hit" + side: hits, "rate" + side: hits / len(mids)})
            else:
                xs = [float(ann[mid][row["property"]]) for mid in mids]
                values.update({"median" + side: median(xs), "q25_" + side: quantile(xs, .25),
                               "q75_" + side: quantile(xs, .75)})
            check_values(row, **values)


def check_families(priority, ann):
    membership = index(table(55), "structure_id")
    require(membership.keys() == priority.keys(), "S55 membership")
    by_family = defaultdict(list)
    for mid, row in membership.items():
        check_values(row, inchikey=priority[mid]["inchikey"], score=float(priority[mid]["score"]))
        by_family[row["family"]].append(mid)
    selected = index(table(54))
    require(selected.keys() == {k for k, v in membership.items() if v["role"] != "other family member"},
            "S54 representative and singleton identities")
    for mid, row in selected.items():
        family = membership[mid]["family"]
        check_values(row, role=membership[mid]["role"], family=family, size=len(by_family[family]),
                     score=float(priority[mid]["score"]), alerts=ann[mid]["alerts"],
                     PAH_core=ann[mid]["PAH_core"])
    reps = {i for i, r in selected.items() if r["role"] == "representative"}
    require(len(reps) == 14 and len(selected) - len(reps) == 46, "S54 roles")
    require(reps == {r["representative"] for r in table(53)}, "S53 representatives")
    for row in table(53):
        mids = by_family[row["family"]]
        scores = [float(priority[mid]["score"]) for mid in mids]
        rep = row["representative"]
        require(rep in mids, row["family"])
        check_values(row, n=len(mids), score_min=min(scores), score_median=median(scores),
                     score_max=max(scores), rep_score=float(priority[rep]["score"]))
    for row in table(52):
        current = set(row["medoids"].split("|"))
        require(current <= priority.keys(), "S52 medoid outside priority tier")
        check_values(row, families=len(current), retained_reps=len(reps & current),
                     representative_jaccard=len(reps & current) / len(reps | current))
        if float(row["cutoff"]) == .4:
            require(current == reps and int(row["singletons"]) == 46, "S52 reference partition")


def check_shap(priority):
    shap = index(read(HERE / "priority_shap.csv"))
    require(shap.keys() == priority.keys(), "SHAP membership")
    top = defaultdict(list)
    for row in table(48):
        top[row["id"]].append(row)
    require(top.keys() == priority.keys(), "S48 membership")
    for mid, row in shap.items():
        attrs = [float(row[f"key_{j}"]) for j in range(167)]
        base = float(row["expected_probability"])
        magnitude = sorted(map(abs, attrs), reverse=True)
        require(len({r["key"] for r in top[mid]}) == len(top[mid]) == 10, f"S48 {mid}")
        for rank, record in enumerate(sorted(top[mid], key=lambda r: int(r["rank"])), 1):
            value = attrs[int(record["key"])]
            check_values(record, rank=rank, SHAP=value, expected_probability=base,
                         RF_probability=base + sum(attrs))
            require(abs(value) == magnitude[rank - 1], f"S48 rank {mid} {rank}")


def main():
    unseen = read(HERE / "mfh_unseen.csv")
    labeled = read(HERE / "labeled_profiles.csv")
    require(len(index(unseen + labeled)) == 6533 and len(unseen) == 4840, "Profile counts")
    priority = index([row for row in unseen if float(row["score"]) >= .75])
    development = index([row for row in labeled if row["view"] == "development"])
    ann = index(read(HERE / "structure_annotations.csv"))
    check_profiles(unseen + labeled)
    check_mfh(unseen, priority)
    check_labeled(labeled, development)
    check_annotations(unseen, priority, development, ann)
    check_families(priority, ann)
    check_shap(priority)
    print("PASS: 4,840 unseen, 1,494 development and 199 external profiles")
    print("111 at 0.75, 39 at 0.80, 14 representatives, 46 singletons, 1,110 S48 records")


if __name__ == "__main__":
    main()
