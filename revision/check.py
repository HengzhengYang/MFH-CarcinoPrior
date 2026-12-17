"""Verify this revision offline. No weights, model inference, fitting or docking."""
import argparse
import ast
import csv
import gzip
import hashlib
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def require(test, what):
    if not test:
        raise ValueError(what)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def tab(name):
    name = f"Table_{name}.csv"
    for section in ("source_data", "display_tables"):
        path = HERE / section / name
        if path.is_file():
            return read(path)
    raise FileNotFoundError(name)


def verify_files():
    manifest = HERE / "manifest.csv"
    files = read(manifest)
    names = {r["path"] for r in files}
    actual = {f.relative_to(HERE).as_posix() for f in HERE.rglob("*")
              if f.is_file() and f != manifest and "__pycache__" not in f.parts}
    require(len(names) == len(files) and names == actual,
            f"Unexpected or missing revision files: {sorted(names ^ actual)}")
    for item in files:
        name = item["path"]
        path = HERE / name
        require(not path.is_symlink() and HERE in path.resolve().parents, name)
        data = path.read_bytes()
        require(len(data) == int(item["bytes"]) and hashlib.sha256(data).hexdigest() == item["sha256"],
                f"File differs from manifest: {name}")
        if name.endswith((".csv", ".csv.gz")):
            opener = gzip.open if name.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream)
                header = next(reader)
                require(len(header) == len(set(header)), f"Duplicate fields in {name}")
                count = 0
                for count, record in enumerate(reader, 1):
                    require(len(record) == len(header), f"Column count in {name}, record {count}")
                require(count == int(item["rows"]), f"Record count in {name}")
        elif name.endswith(".py"):
            ast.parse(data, filename=name)
    numbers = {int(m.group(1)) for name in names if (m := re.search(r"/Table_S(\d+)[ab]?\.csv$", name))}
    require(numbers == set(range(1, 78)), "Supplementary table coverage")
    print(f"SHA-256 and file checks passed for {len(files)} files. Tables 1–2 and S1–S77 present.", flush=True)


def close(x, y, label):
    require(math.isclose(float(x), float(y), abs_tol=.00005000001, rel_tol=0), f"{label}: {x} vs {y}")


def check_tables():
    # Follow the aggregation used in each displayed table. Compare at display precision.
    scores = {(x["dataset"], x["aggregation"], x["model"]): x for x in tab("S36")}
    fixed = {(x["dataset"], x["model"]): x for x in tab("S38") if x["threshold_source"] == "development_OOF_MCC"}
    reference = "MFH-CarcinoPrior"
    ext = "ISSCAN 199"
    def compare(row, source, extra):
        for key in ["ROC-AUC", "AUPRC", "Brier", extra]:
            close(row[key], source[key.replace("-", "_").replace(" ", "_")], key)

    table2 = tab(2)
    require(len(table2) == 20, "Table 2")
    for r in table2:
        name = r["Model"].removesuffix(" (refit)")
        key = ("development", "unweighted_fold_mean") if r["Evaluation"] == "Development scaffold macro" else (ext, "pooled")
        compare(r, scores[key + (name,)], "Log loss")
    baseline = [r for r in tab("S10") if r["Scenario"] == "Primary conflict-excluded"]
    table1 = tab(1)
    require(len(table1) == 4 and len(baseline) == 2, "Table 1 / S10")
    for row, source in zip(table1[:2], baseline):
        for field in ["ROC-AUC", "AUPRC", "Brier", "MCC"]:
            close(row[field], source[field], f"S10 {field}")
    for i, key in [(2, ("development", "unweighted_fold_mean", reference)), (3, (ext, "pooled", reference))]:
        mcc = tab("S5")[0]["MCC fixed, macro"] if i == 2 else fixed[ext, reference]["MCC"]
        compare(table1[i], dict(scores[key], MCC=mcc), "MCC")
    for r in tab("S7"):
        dataset = r["View"]
        name = {"3-member": reference, "5-member": "Five members", "14-member": "Fourteen members"}[r["Model"]]
        thresholds = fixed[dataset, name]
        for key in ("Sensitivity", "Specificity", "Balanced accuracy", "MCC"):
            close(r[key], thresholds[key.replace(" ", "_").replace("accuracy", "Accuracy")], f"S7 {key}")
        for key in ("ROC-AUC", "AUPRC"):
            close(r[key], scores[dataset, "pooled", name][key.replace("-", "_")], f"S7 {key}")
        close(r["Fixed cutoff"], thresholds["threshold_value"], "S7 threshold")
        close(r["Accuracy"], (float(thresholds["TP"])+float(thresholds["TN"]))/int(r["n"]), "S7 accuracy")

    nested = {(r["design"], r["outer_fold"]): r for r in tab("S39")
              if r["configuration"] == "Constrained adaptive"}
    designs = {"Group-random": "group_random_nested_cv", "Scaffold-group": "scaffold_group_nested_cv"}
    for r in tab("S23a"):
        compare(r, nested[designs[r["Split design"]], "pooled"], "MCC")
    for r in tab("S23b"):
        group = nested[designs[r["Split design"]], str(int(r["Outer fold"])-1)]
        names = [r[c].replace("–", "_").replace("RBF-SVM", "RBF_SVM")
                 .replace("MolFormer_logistic", "MolFormer_CUDA_Logistic") for c in
                 ("Fingerprint member", "Graph member", "Language-model member")]
        require(set(names) == set(group["members"].split("|")), f"S23 members {names}")
    print("Main tables, S7 fixed thresholds and S23 nested results agree at display precision.", flush=True)


def check_eligibility():
    pairs = read(ROOT / "data/source_structure/mapping_pair_provenance_frozen.csv")
    removed = read(ROOT / "data/chemical_eligibility/TASK04_D234_SINGLE_ELEMENT_EXCLUSION_REGISTRY.csv")
    excluded = {row["standardized_inchikey"] for row in removed}
    eligible = [r for r in pairs if r["standardized_inchikey"] not in excluded]
    unseen = read(HERE / "screening/mfh_unseen.csv")
    raw = {r["standardized_inchikey"] for r in pairs}
    seen = {r["standardized_inchikey"] for r in eligible}
    require(len(pairs) == len({r["mapping_pair_id"] for r in pairs}) == 11703, "Pairs")
    require(len(raw) == 5003 and len(excluded) == 26 and len(eligible) == 11642, "S8 counts")
    require(len({r["mfh_id"] for r in eligible}) == 106 and len(seen) == 4977, "S8 eligibility")
    require(len(unseen) == 4840 and len(seen - {r["inchikey"] for r in unseen}) == 137, "S8 overlap")
    require(sum(int(r["manual_supplement_flag"]) for r in pairs) == 14, "S24 supplements")
    print("Verified 11,703 source pairs, 4,977 eligible molecules and 4,840 unseen molecules.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", action="store_true", help="Also check the stored analysis results")
    parser.add_argument("--intervals", action="store_true", help="Include analysis and bootstrap replays")
    args = parser.parse_args()
    verify_files()
    check_tables()
    check_eligibility()
    checks = [["screening/check_screening.py"], ["structure/verify.py"]]
    if args.analysis or args.intervals:
        eval_options = ["--bootstrap"] if args.intervals else []
        source_options = ["--intervals"] if args.intervals else []
        checks.extend([["evaluation/verify.py", *eval_options], ["sensitivity/verify.py", *source_options], ["assays/verify.py"],
                       ["structure/diagnostics.py"]])
        if args.intervals:
            checks.append(["screening/replay_intervals.py"])
    for script, *options in checks:
        subprocess.run([sys.executable, "-B", str(HERE / script), *options], check=True)
    print("All requested revision checks passed.")


if __name__ == "__main__":
    main()
