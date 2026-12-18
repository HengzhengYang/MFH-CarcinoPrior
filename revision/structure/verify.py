"""Read-only verification of the structural tables and companion files (standard library)."""
import csv
import gzip
import math
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "source_data"
CONDITIONS = {"AHR": ("Apo", "Pyrene", "W62"), "CYP1A1": ("Apo", "Pyrene", "HJJ")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def table(number, count):
    rows = list(read_csv(SOURCE / f"Table_S{number}.csv"))
    require(len(rows) == count, f"Unexpected row count in S{number}")
    return rows


def check_network():
    evidence = table(62, 65)
    for row in evidence:
        # A raw prediction can be retained as support without passing the selection threshold.
        require((row["prediction_based_raw"] == "True") == (row["source"] == "SwissTargetPrediction"),
                row["source_record_id"])
        require((row["prediction_based"] == "True") == (row["source_gate"] == "PASS_PREDICTION"),
                row["source_record_id"])
        for key, value in row.items():
            if key.endswith("_raw") and key != "prediction_based_raw":
                require(row[key[:-4]] == value, f"S62 mismatched {key} in {row['source_record_id']}")
    eligible = [r for r in evidence if r["principal_eligible"] == "True"]
    np1 = {r["hgnc_symbol"] for r in eligible if r["np_grade"] == "NP1"}
    require(np1 == {"ACHE", "CYP1A1", "CYP1A2", "CYP1B1"}, "S62 NP1 target mismatch")
    ahr = {r["family"] for r in eligible if r["hgnc_symbol"] == "AHR"}
    require(ahr == {"F006", "F008", "F014"}, "S62 AHR support mismatch")

    terms = defaultdict(list)
    for row in table(75, 23344):
        terms[row["scenario"], row["collection"]].append(row)
    # Adjust over all tested terms before applying the three-hit reporting rule.
    for key, entries in terms.items():
        require(len({r["term"] for r in entries}) == len(entries), (key, "Duplicate S75 term"))
        entries.sort(key=lambda r: float(r["p"]))
        q = 1.0
        for rank in range(len(entries), 0, -1):
            item = entries[rank - 1]
            q = min(q, len(entries) * float(item["p"]) / rank)
            require(math.isclose(float(item["q"]), q, rel_tol=1e-8, abs_tol=1e-12), (key, item["term"]))
            reported = q <= 0.05 and int(item["hits"]) >= 3
            require(item["reported"] == ("Yes" if reported else "No"), (key, item["term"], "S75 reporting"))
    scenarios = {"principal": 62, "p_ge_0.25": 16, "p_ge_0.50": 8, "NP1_only": 4}
    collections = ("GO_BP", "GO_CC", "GO_MF", "Reactome")
    expected = set(product(scenarios, ("functional", "physical"), collections))
    for row in table(61, 32):
        scenario, coll = row["scenario"], row["collection"]
        key = (scenario, row["network"], coll)
        expected.remove(key)
        symbols = set(row["target_symbols"].split("|"))
        require(len(symbols) == scenarios[scenario] == int(row["n_targets"]), key)
        require(np1 <= symbols and ("AHR" in symbols) == (scenario == "principal"), key)
        subset = terms[scenario, coll]
        require(len(subset) == int(row["tested"]), key)
        require(all(r["n"] == row["mapped_n"] for r in subset), key)
        significant = sum(float(r["q"]) <= 0.05 for r in subset)
        reported = {r["term"] for r in subset if r["reported"] == "Yes"}
        base = {r["term"] for r in terms["principal", coll] if r["reported"] == "Yes"}
        recovered = len(reported & base)
        cols = ("significant_full", "reported_ge3", "baseline_reported", "reproduced")
        require((significant, len(reported), len(base), recovered) == tuple(int(row[k]) for k in cols), key)
        require(math.isclose(float(row["fraction_reproduced"]), recovered / len(base)), key)
    require(not expected, "S61 missing rows")
    print("S61, S62, S75: 65 evidence records and 23,344 tests checked.")


def check_poses():
    """Read the first reported score. No receptor, docking engine or rescoring is used."""
    groups = defaultdict(list)
    modes = 0
    for row in table(63, 90):
        target, state, seed = row["target"], row["state"], int(row["seed"])
        require(re.fullmatch(r"C(0[1-9]|1[0-5])-STATE-01", state), state)
        require(target in CONDITIONS and seed in range(2026082501, 2026082504), row["pose"])
        rel = f"docking/{state[:3]}/{target}_{state}_{seed}.pdbqt"
        require(row["pose"] == rel, f"S63 unexpected path {row['pose']}")
        path = HERE / rel
        ligand = path.with_name(state + ".pdbqt").read_text(encoding="ascii")
        text = path.read_text(encoding="ascii")
        smiles = "REMARK SMILES " + row["state_smiles"] + "\n"
        require(smiles in ligand and smiles in text, f"S63 state mismatch in {rel}")
        scores = re.findall(r"^REMARK VINA RESULT:\s+(\S+)", text, flags=re.M)
        require(1 <= len(scores) <= 20 and len(scores) == text.count("ENDMDL"), rel)
        require(text.startswith("MODEL 1\n") and text.rstrip().endswith("ENDMDL"), rel)
        require(float(scores[0]) == float(row["score_kcal_mol"]), f"S63 Top-1 mismatch in {rel}")
        groups[target, state].append(row)
        modes += len(scores)
    require(len(groups) == 30, "S63 control panel incomplete")
    for key, rows in groups.items():
        require({int(r["seed"]) for r in rows} == set(range(2026082501, 2026082504)), key)
        median = statistics.median(float(r["score_kcal_mol"]) for r in rows)
        require(all(float(r["state_median"]) == median == float(r["selected_score"]) for r in rows), key)
    print(f"S63: 15 prepared ligands, 90 files, {modes} modes and 30 within-grid medians checked.")


def frame_key(row):
    return row["target"], row["condition"], int(row["repeat"])


def check_frames():
    runs = {(t, c, r) for t, cs in CONDITIONS.items() for c in cs for r in (1, 2, 3)}
    n = Counter()
    cy = iter(read_csv(SOURCE / "CYP1A1_production.csv.gz"))
    for row in read_csv(HERE / "frame_geometry.csv.gz"):
        key = frame_key(row)
        n[key] += 1
        require(math.isclose(float(row["time_ns"]), n[key] / 10), f"Frame times in {key}")
        if key[0] == "CYP1A1" and n[key] > 150:
            prod = next(cy)
            require(frame_key(prod) == key and prod["time_ns"] == row["time_ns"], key)
            for k in ("alpha_min", "K_min", "tilt_deg", "d222", "d254", "hbond222"):
                require(row[k] == prod[k] or math.isclose(float(row[k]), float(prod[k])), (key, k))
    require(set(n) == runs and set(n.values()) == {1000} and next(cy, None) is None, "Frame count")
    heme = table(64, 16)
    require(Counter(r["n"] for r in heme) == {"850": 12, "1": 4}, "S64 windows")
    for row in table(65, 84):
        require(frame_key(row) in runs and (row["n_early"], row["n_prod"]) == ("50", "850"), "S65")

    diagnostics = table(66, 108)
    expected_traces = {(*frame_key(r), r["metric"]): r for r in diagnostics
                       if not r["metric"].startswith("boost_")}
    require(len(expected_traces) == 54, "S66 series count")
    for channel in ("boost_P", "boost_D", "boost_total"):
        require({frame_key(r) for r in diagnostics if r["metric"] == channel} == runs, channel)
    last, counts = {}, Counter()
    for row in read_csv(HERE / "cumulative_traces.csv.gz"):
        key = (*frame_key(row), row["metric"])
        counts[key] += 1
        last[key] = float(row["cumulative_mean"])
    require(set(counts) == set(expected_traces), "S66 series identity")
    for key, row in expected_traces.items():
        require(counts[key] == int(row["n"]), key)
        require(math.isclose(last[key], float(row["mean"]), abs_tol=1e-9), key)
    print("S64-S66: 18 runs, 18,000 frame records, 7,650 CYP1A1 production rows and 54 traces checked.")


def check_classes():
    with zipfile.ZipFile(HERE / "cluster_features.npz") as z:
        require(set(z.namelist()) == {"ca.npy", "side.npy"} and z.testzip() is None, "Feature archive")
    for row in table(67, 60):
        require(int(row["n"]) == sum(map(int, row["cluster_sizes"].split(","))) == 7650, row["feature"])
    for row in table(68, 40):
        if row["repeat"] != "equal_repeat":
            require(float(row["n_state1"]) + float(row["n_state2"]) == 850, "S68 repeat")
        require(0 <= int(row["valid_draws"]) <= 2000, "S68 draw count")
    print("S67-S68: archive CRC, class sizes and contact draw counts checked.")


if __name__ == "__main__":
    check_network()
    check_poses()
    check_frames()
    check_classes()
