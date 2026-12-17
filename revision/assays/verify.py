"""Check material links, independent assay matches and the 45 S58 contrasts."""
import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.metrics import roc_auc_score

REV = Path(__file__).resolve().parents[1]
DATA = REV.parent / "data"
ENDPOINTS = ["Ames", "NR-AhR", "SR-ARE", "SR-p53", "SR-ATAD5"]
CUTOFF = 0.42534557978312176


def table(number):
    return pd.read_csv(REV / "source_data" / f"Table_S{number}.csv")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_screen():
    screen = pd.read_csv(REV / "screening/mfh_unseen.csv", index_col="id")
    primary = pd.read_csv(DATA / "training_provenance/model_units_primary_conflict_excluded.csv")
    external = pd.read_csv(REV / "evaluation/external_probabilities.csv")
    check(len(screen) == 4840 and screen.index.is_unique and screen.inchikey.is_unique, "Screen keys")
    check(not screen.inchikey.isin(primary.standardized_inchikey).any(), "Development leakage")
    prefix = screen.inchikey.str[:14]
    screen["dev_prefix"] = prefix.isin(primary.standardized_inchikey.str[:14])
    screen["external_exact"] = screen.inchikey.isin(external.standardized_inchikey)
    screen["external_prefix"] = prefix.isin(external.standardized_inchikey.str[:14])
    priority = screen[screen.score >= .75]
    overlap = table(55).set_index("structure_id")
    check(len(overlap) == 111 and set(overlap.index) == set(priority.index), "S55 IDs")
    check(overlap.inchikey.equals(screen.loc[overlap.index].inchikey), "S55 chemical keys")
    check(overlap.exact_hit.equals(screen.loc[overlap.index].external_exact), "S55 exact overlap")
    check((overlap.prefix_only | overlap.exact_hit).equals(screen.loc[overlap.index].external_prefix),
          "S55 connectivity overlap")
    for row in overlap[overlap.exact_hit | overlap.prefix_only].itertuples():
        ex = external[external.standardized_inchikey.str[:14] == row.inchikey[:14]]
        check(set(ex.candidate_model_unit_id) == set(row.prefix_external_ids.split(" | ")), row.Index)
        check(set(ex.binary_label) == {int(float(x)) for x in str(row.prefix_labels).split(" | ")}, row.Index)
    return screen


def check_materials(screen):
    links = pd.read_csv(DATA / "source_structure/mapping_pair_provenance_frozen.csv", index_col="mapping_pair_id")
    pairs = table("56_pairs").set_index("mapping_pair_id")
    details = table(56).set_index("mapping_pair_id").loc[pairs.index]
    check(len(pairs) == 39 and pairs.index.is_unique and links.index.is_unique, "S56 pairs")
    check(pairs.tier.value_counts().to_dict() == {"A": 2, "B": 10, "C": 27}, "S56 tiers")
    for col in ["family", "material", "tier", "herb_ids", "ingredient_ids"]:
        check(details[col].equals(pairs[col]), f"S56 {col}")
    check(details.inchikey.equals(links.loc[pairs.index].standardized_inchikey), "S56 provenance")
    check((details.inchikey.values == screen.loc[pairs.structure_id].inchikey.values).all(), "S56 molecule")
    monitoring = table(57)
    check(monitoring.row_type.value_counts().to_dict() ==
          {"proposed monitoring": 39, "published measurement": 7}, "S57 scope")
    plans = monitoring[monitoring.row_type == "proposed monitoring"]
    # S57 uses a literal structure ID in the two "Singleton" rows.
    singleton = plans.family.eq("Singleton")
    plans = plans.copy()
    plans.loc[singleton, "family"] = plans.loc[singleton, "analyte"].map(
        table(54).set_index("id").family)
    check(set(zip(plans.family, plans.material)) == set(zip(pairs.family, pairs.material)), "S57 links")


def match_files(ames, tox21, screen, matches):
    # Optional upstream check. The snapshot digests in S73 refer to the original file bytes.
    from rdkit import Chem, rdBase

    def key(smiles):
        try:
            mol = Chem.MolFromSmiles(smiles)
            return Chem.MolToInchiKey(mol) if mol is not None else ""
        except (ValueError, TypeError, RuntimeError):
            return ""

    qc = table(73).set_index("endpoint")
    matched = []
    for path, endpoints in [(ames, ENDPOINTS[:1]), (tox21, ENDPOINTS[1:])]:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        check(qc.loc[endpoints].sha256.eq(digest).all(), f"Snapshot mismatch for {path.name}")
        if endpoints == ["Ames"]:
            data = pd.read_csv(path, sep=r"\s+", header=None, names=["smiles", "reference", "Ames"],
                               dtype=str, keep_default_na=False)
        else:
            data = pd.read_csv(path).rename(columns={"mol_id": "reference"})
        with rdBase.BlockLogs():
            data["key"] = data.smiles.map(key)
        valid = data.key.ne("")
        for endpoint in endpoints:
            binary = data[endpoint].astype(str).isin(["1", "0", "1.0", "0.0"])
            rows = data[valid & binary].copy()
            rows["call"] = rows[endpoint].astype(float).astype(int)
            grouped = rows.groupby("key").agg(
                n=("call", "nunique"), positive=("call", "first"), records=("call", "size"),
                record_ids=("reference", lambda g: " | ".join(sorted(set(g.dropna().astype(str))))),
            )
            columns = ["raw_rows", "valid_structure_rows", "nonmissing_endpoint",
                       "valid_labeled_rows", "valid_unique_keys", "discordant_keys_excluded"]
            observed = [len(data), valid.sum(), data[endpoint].notna().sum(),
                        len(rows), len(grouped), (grouped.n > 1).sum()]
            check(qc.loc[endpoint, columns].tolist() == observed, f"S73 {endpoint} {observed}")
            filtered = grouped[(grouped.n == 1) & grouped.index.isin(screen.inchikey)]
            matched.append(filtered.reset_index().assign(endpoint=endpoint))
    cols = ["positive", "records", "record_ids"]
    compare = lambda df: df.set_index(["key", "endpoint"])[cols].sort_index()
    pd.testing.assert_frame_equal(compare(pd.concat(matched)), compare(matches), check_dtype=False)
    print("S73 snapshot digests, curation counts and S58 matched calls verified.")


def summarize(screen, matches):
    pools = {
        "development_excluded": screen,
        "development_and_ISSCAN_excluded": screen[~screen.external_exact],
        "connectivity_disjoint_both": screen[~(screen.dev_prefix | screen.external_prefix)],
    }
    rows = []
    for scope, eligible in pools.items():
        pool = eligible.rename_axis("id").reset_index().sort_values(["score", "id"], ascending=[False, True])
        retained = matches[matches.id.isin(pool.id)]
        thresholds = {
            "locked_0.4253": pool.score >= CUTOFF,
            "priority_0.75": pool.score >= .75,
            "top_5pct": np.arange(len(pool)) < math.ceil(.05 * len(pool)),
        }
        for endpoint in ENDPOINTS:
            g = retained[retained.endpoint == endpoint]
            pos = g.positive == 1
            auc = roc_auc_score(g.positive, g.score)
            p_rank = mannwhitneyu(g[pos].score, g[~pos].score, alternative="two-sided").pvalue
            for rule, mask in thresholds.items():
                selected = g.id.isin(pool[mask].id)
                high, other = g[selected].positive, g[~selected].positive
                n, k, a, b = len(high), len(other), int(high.sum()), int(other.sum())
                odds, p = fisher_exact([[a, n-a], [b, k-b]], alternative="two-sided")
                rows.append(dict(scope=scope, endpoint=endpoint, rule=rule, eligible=len(pool),
                                 matched=len(g), coverage=len(g)/len(pool), priority_pool=int(mask.sum()),
                                 comparison_pool=int((~mask).sum()), high_matched=n, high_positive=a,
                                 high_rate=high.mean(), other_matched=k, other_positive=b,
                                 other_rate=other.mean(), OR=odds, Fisher_p=p,
                                 EF=high.mean()/g.positive.mean(), ROC_AUC=auc, MWU_p=p_rank))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ames", type=Path, help="Hansen .smi snapshot identified in S35 and S73")
    parser.add_argument("--tox21", type=Path, help="Tox21 .csv.gz snapshot identified in S73")
    args = parser.parse_args()
    if (args.ames is None) != (args.tox21 is None):
        parser.error("Provide both source files to check upstream curation.")
    screen = read_screen()
    check_materials(screen)
    matches = table("58_matches")
    check(len(matches) == 1955 and matches.id.nunique() == 558, "S58 matches")
    check(not matches.duplicated(["id", "endpoint"]).any(), "Multiple calls for one structure and endpoint")
    projected = screen.loc[matches.id].reset_index(drop=True)
    check(projected.inchikey.equals(matches.key), "S58 keys")
    np.testing.assert_allclose(projected.score, matches.score, atol=1e-14, rtol=0)
    for col in ("external_exact", "external_prefix", "dev_prefix"):
        check(matches[col].equals(projected[col]), col)
    if args.ames:
        match_files(args.ames, args.tox21, screen, matches)
    cols = ["scope", "endpoint", "rule"]
    expected = table(58).set_index(cols).sort_index()
    observed = summarize(screen, matches).set_index(cols).sort_index()
    pd.testing.assert_frame_equal(observed, expected, check_dtype=False, rtol=1e-10, atol=1e-12)
    print("S55–S58 verified. 39 material links, 1,955 calls on 558 molecules, 45 contrasts.")


if __name__ == "__main__":
    main()
