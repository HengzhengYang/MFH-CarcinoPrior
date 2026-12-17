# Screening and applicability diagnostics

The screening denominator is **4,840 structure-unseen molecules**. The source mapping contains 5,003 structures. Removing 26 element-only entries leaves 4,977 eligible molecules, of which 137 overlap development under the study's structural identity rules. Scores of at least 0.75 select 111 molecules. The subset at 0.80 contains 39. These tiers prioritize follow-up. Source mappings alone cannot establish exposure or a material's carcinogenicity.

## Check the published results

Run from the repository root with Python 3.10 or later. This check uses only the standard library and reads the [source tables](../source_data/) and [evaluation files](../evaluation/).

```bash
python -B revision/screening/check_screening.py
```

The check compares stored scores, population SDs, ranges, applicability flags, budget counts, selected stratum statistics, alert frequencies, property quartiles and family assignments. It checks the 111 priority profiles against S46 and all 1,110 signed local contributions in S48 against the full RF attribution matrix. It does not load models or recompute fingerprints, embeddings, tests or bootstrap intervals.

## Data and joins

| File | Records | Key and interpretation |
| --- | ---: | --- |
| [mfh_unseen.csv](mfh_unseen.csv) | 4,840 | One row per screening `id`. Join `inchikey` and `smiles` to `standardized_inchikey` and `standardized_smiles` in the [source mapping](../../data/source_structure/mapping_pair_provenance_frozen.csv). Each molecule can have multiple associations. |
| [labeled_profiles.csv](labeled_profiles.csv) | 1,693 | `view` separates 1,494 development queries and 199 post-selection ISSCAN queries. `id` joins to `model_unit_id` or `candidate_model_unit_id` in the evaluation files. External structures are omitted. |
| [structure_annotations.csv](structure_annotations.csv) | 6,334 | Development and unseen MFH IDs. Pipe-separated `alerts` are empty if no rule fires. `PAH_core` separately requires two all-carbon aromatic rings sharing a bond. The remaining columns contain the six descriptors in S50. |
| [priority_shap.csv](priority_shap.csv) | 111 | One row per priority ID. The expected probability plus the 167 signed entries `key_0` through `key_166` recovers the positive-class probability of the RF before Platt calibration. S48 reports the ten largest absolute contributions per row. |

Both profile files retain the calibrated member probabilities. Their mean is `score`. `SD` uses the population denominator of three and `Range` is the largest minus the smallest probability. The binary columns `score_ge_075` and `score_ge_080` use inclusive cutoffs. The separate development classification cutoff is 0.42534557978312176.

For SM3, development scores come from the **Fixed three** column of [nested_probabilities.csv](../evaluation/nested_probabilities.csv) under `scaffold_group_nested_cv`. These predictions use the three fixed members in outer test folds. The model comparison in [development_probabilities.csv](../evaluation/development_probabilities.csv) uses a different set of cross-fitted predictions. ISSCAN scores match [external_probabilities.csv](../evaluation/external_probabilities.csv). The illustrated prevalence shifts in S43 depend on assumed transfer of sensitivity and specificity. MFH prevalence is unknown.

## Reading the diagnostics

- **S26, S41–S46, S70–S71 and Figs. S26, S28.** Development reference sets exclude the entire test fold. External and MFH queries use all 1,494 development molecules. `ECFP4` and `MACCS` are maximum Tanimoto similarities. A value strictly below the fifth percentile of leave-one-out reference maxima triggers a warning. `MPNN` and `MolFormer` are minimum cosine distances in penultimate graph and mean-pooled language embeddings. Distances strictly above the corresponding 95th percentile trigger warnings. Each row supplies the limits. Either fingerprint flag contributes one to `views_warned`. Of the 111 priorities, five have ECFP4 warnings and 29 have at least one warning across representations. Fold-specific embedding arrays and intermediate model checkpoints are outside this release.
- **S47–S51, S72 and Fig. S27.** S47 summarizes development TreeSHAP importance. [S72](../source_data/Table_S72.csv) identifies the source of each rule in the [Toxtree mutant module](https://github.com/ideaconsult/toxtree-mirror/tree/7697436a361f4eb0aa03dcdde22817c06ba61c48/toxtree/toxtree-plugins/toxtree-mutant). The panel uses 54 SMARTS alternatives across 35 rules and the original study implementation of [SA18 and SA19](ring_alerts.py). The two RDKit topology approximations can differ from CDK ring perception. The panel covers a subset of the [Benigni–Bossa rulebase](https://publications.jrc.ec.europa.eu/repository/handle/JRC43157).
- **S52–S55.** Join `id` to `structure_id` in [S55](../source_data/Table_S55.csv) for all 111 family assignments. S53 covers 14 nonsingleton families comprising 65 molecules. S54 lists one representative per nonsingleton family plus 46 singletons. For clustering, standardized parent tautomers are sorted by their canonical SMILES and ID. Butina uses 2,048-bit radius-2 Morgan fingerprints without chirality or reordering. The selected similarity cutoff of 0.40 corresponds to distance 0.60. Each representative maximizes mean within-family similarity excluding self, with ties decided by highest minimum similarity, then canonical SMILES and ID.

## Optional analysis code

These scripts adapt the study calculations to repository-relative inputs. They compare results with archived values and write no replacement files. They are separate from the standard-library check. Use the compatible NumPy and RDKit versions in [requirements-inference.txt](../../requirements-inference.txt).

```bash
python -B revision/screening/replay_intervals.py
python -B revision/screening/replay_chemistry.py alerts
python -B revision/screening/replay_chemistry.py families
```

The interval script uses NumPy and the [evaluation statistics](../evaluation/metrics.py). It resamples connected components for development and classes for ISSCAN, with 10,000 draws and seed 20261211. It reapplies each fractional budget with upward rounding, breaking ties by ID. S70 excludes nonfinite replicates separately by metric. The chemistry script checks RDKit annotations against both stored subsets or reconstructs the S41 and S52 family analyses.

To replay TreeSHAP, install a compatible `shap` build alongside the inference dependencies. The script loads a joblib model. Use only trusted code and a trusted, fully materialized Git LFS checkout. Verify the release before loading the model.

```bash
python -B tools/check_release.py
python -B revision/screening/replay_shap.py
```
