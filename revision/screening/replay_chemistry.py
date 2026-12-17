"""Optional RDKit replay of the alert panel, descriptors and family analysis in SM3."""
import argparse
import math
from collections import defaultdict

from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize as st
from rdkit.ML.Cluster import Butina

from check_screening import DEVELOPMENT, HERE, check_values, index, read, require, table
from ring_alerts import ring_alerts


def load_panel():
    """S72 supplies all literal patterns, with several alternatives for some rules."""
    rules = defaultdict(list)
    for row in table(72):
        if row["rule"] in ("SA18_gen", "SA19_gen"):
            continue
        query = Chem.MolFromSmarts(row["SMARTS"])
        require(query is not None, row["rule"])
        rules[row["rule"]].append(query)
    require(len(rules) == 35 and sum(map(len, rules.values())) == 54, "S72 patterns")
    return rules


def annotate(smiles, rules):
    mol = Chem.MolFromSmiles(smiles)
    hits = {rule for rule, queries in rules.items()
            if any(mol.HasSubstructMatch(q, useChirality=True) for q in queries)}
    hits.update(ring_alerts(mol))
    # This separate descriptor requires shared bonds between aromatic carbon rings.
    rings = [set(r) for r in mol.GetRingInfo().BondRings()
             if all(b.GetIsAromatic() and b.GetBeginAtom().GetAtomicNum() == 6
                    and b.GetEndAtom().GetAtomicNum() == 6
                    for b in (mol.GetBondWithIdx(i) for i in r))]
    fused = any(a & b for j, a in enumerate(rings) for b in rings[:j])
    return dict(alerts="|".join(sorted(hits)), PAH_core=str(fused), MW=Descriptors.MolWt(mol),
                LogP=Descriptors.MolLogP(mol), TPSA=Descriptors.TPSA(mol),
                aromatic_rings=Descriptors.NumAromaticRings(mol),
                HBD=Descriptors.NumHDonors(mol), HBA=Descriptors.NumHAcceptors(mol))


def alerts(unseen):
    smiles = {r["model_unit_id"]: r["canonical_isomeric_smiles"] for r in read(DEVELOPMENT)}
    smiles.update({r["id"]: r["smiles"] for r in unseen})
    expected = index(read(HERE / "structure_annotations.csv"))
    require(expected.keys() == smiles.keys(), "Annotation membership")
    rules = load_panel()
    for mid, sm in smiles.items():
        check_values(expected[mid], **annotate(sm, rules))
    print(f"Matched {len(smiles)} sets of structural annotations.")


def canonical(smiles):
    mol = st.Cleanup(Chem.MolFromSmiles(smiles))
    mol = st.FragmentParent(mol)
    mol = st.Uncharger().uncharge(mol)
    return Chem.MolToSmiles(st.TautomerEnumerator().Canonicalize(mol))


def families(unseen):
    # Canonicalization here applies only to the family analysis.
    scores = {r["id"]: float(r["score"]) for r in unseen}
    canon = {r["id"]: canonical(r["smiles"]) for r in unseen if scores[r["id"]] >= .50}
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    fp = {i: gen.GetFingerprint(Chem.MolFromSmiles(sm)) for i, sm in canon.items()}

    def distances(threshold):
        ids = sorted((i for i in canon if scores[i] >= threshold), key=lambda i: (canon[i], i))
        fps = [fp[i] for i in ids]
        lower = [1 - s for k in range(1, len(fps))
                 for s in DataStructs.BulkTanimotoSimilarity(fps[k], fps[:k])]
        return ids, lower

    def cluster(ids, lower, cutoff):
        clusters = Butina.ClusterData(lower, len(ids), 1 - cutoff, isDistData=True, reordering=False)
        return [[ids[i] for i in group] for group in clusters]

    for row in table(41):
        ids, lower = distances(float(row["threshold"]))
        groups = cluster(ids, lower, .40)
        check_values(row, families=sum(len(g) > 1 for g in groups),
                     singletons=sum(len(g) == 1 for g in groups))

    ids, lower = distances(.75)
    pos = {mid: i for i, mid in enumerate(ids)}

    def similarity(a, b):
        i, j = sorted((pos[a], pos[b]), reverse=True)
        return 1 - lower[i * (i - 1) // 2 + j]

    def medoid(group):
        def criterion(i):
            values = [similarity(i, j) for j in sorted(group) if j != i]
            return -math.fsum(values) / len(values), -min(values), canon[i], i
        return min(group, key=criterion)

    expected = defaultdict(set)
    for row in table(55):
        expected[row["family"]].add(row["structure_id"])
    for row in table(52):
        cutoff = float(row["cutoff"])
        groups = cluster(ids, lower, cutoff)
        multi = [g for g in groups if len(g) > 1]
        check_values(row, families=len(multi), singletons=len(groups) - len(multi),
                     max_family_fraction=max(map(len, groups)) / len(ids),
                     non_singleton_coverage=sum(map(len, multi)) / len(ids),
                     medoids="|".join(sorted(medoid(g) for g in multi)))
        if cutoff == .40:
            require(set(map(frozenset, groups)) == set(map(frozenset, expected.values())),
                    "S55 reference partition")
    print("Matched S41 family counts, S52 partitions and medoids, and S55 membership at 0.40.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=("alerts", "families"))
    args = parser.parse_args()
    rows = read(HERE / "mfh_unseen.csv")
    if args.analysis == "alerts":
        alerts(rows)
    else:
        families(rows)
