"""Optional replay of S47–S48 with the trusted RF–MACCS artifact."""
import hashlib
import json

import joblib
import numpy as np
import shap
from rdkit import Chem
from rdkit.Chem import MACCSkeys

from check_screening import DEVELOPMENT, HERE, index, read, require, table


def main():
    root = HERE.parents[1]
    forest_path = root / "weights/e005/RandomForest_MACCS.joblib"
    reference = root / "docs/existing_model_reference/MODEL_LOCK_E005.json"
    members = json.loads(reference.read_text(encoding="utf-8"))["selected_member_artifacts"]
    expected = next(r["base_model_sha256"] for r in members
                    if r["base_model_path"].endswith("/" + forest_path.name))
    require(hashlib.sha256(forest_path.read_bytes()).hexdigest() == expected,
            "Random forest hash differs from the release reference. Check Git LFS.")
    forest = joblib.load(forest_path)["model"]
    train = index(read(DEVELOPMENT), "model_unit_id")
    dev = [r["id"] for r in read(HERE / "labeled_profiles.csv") if r["view"] == "development"]
    priority = table(46)
    smiles = [train[mid]["canonical_isomeric_smiles"] for mid in dev] + [r["smiles"] for r in priority]
    x = np.array([np.asarray(MACCSkeys.GenMACCSKeys(Chem.MolFromSmiles(sm))) for sm in smiles],
                 dtype=float)
    explainer = shap.TreeExplainer(forest, feature_perturbation="tree_path_dependent")
    out = explainer.shap_values(x)
    positive = out[1] if isinstance(out, list) else out[:, :, 1]
    base = explainer.expected_value[1]
    np.testing.assert_allclose(base + positive.sum(axis=1), forest.predict_proba(x)[:, 1],
                               atol=1e-6, rtol=0)

    importance = np.mean(np.abs(positive[:len(dev)]), axis=0)
    for row in table(47):
        key = int(row["key"])
        require(np.argsort(-importance)[int(row["rank"]) - 1] == key, "S47 key order")
        np.testing.assert_allclose(importance[key], float(row["mean_absolute_SHAP"]), atol=1e-9)

    full = index(read(HERE / "priority_shap.csv"))
    positions = {row["id"]: len(dev) + i for i, row in enumerate(priority)}
    for mid, i in positions.items():
        archived = [float(full[mid][f"key_{j}"]) for j in range(167)]
        np.testing.assert_allclose(float(full[mid]["expected_probability"]), base, atol=1e-9)
        np.testing.assert_allclose(archived, positive[i], atol=1e-9)
    for row in table(48):
        i, key = positions[row["id"]], int(row["key"])
        require(x[i, key] == int(row["bit"]), "S48 bit value")
        np.testing.assert_allclose(positive[i, key], float(row["SHAP"]), atol=1e-9)
    print("Matched S47 global ranking and S48 local contributions, including all 167 archived keys.")


if __name__ == "__main__":
    main()
