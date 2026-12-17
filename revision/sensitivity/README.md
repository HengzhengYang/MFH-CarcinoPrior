# Training evidence and sensitivity analyses

Run from the repository root after installing the [analysis requirements](../requirements.txt).

```bash
python -B revision/sensitivity/verify.py
python -B revision/sensitivity/verify.py --intervals
```

The first command checks the record counts, scenario membership, held-out calls, and summary metrics. The second also repeats the 2,000 scaffold-group resamples for S32 and S69. Both read existing values and leave the input files unchanged.

## Populations

The [training provenance](../../data/training_provenance/) links 1,668 source records to 1,494 Primary units. S29 counts source mentions nonexclusively. S30 assigns each negative unit to one source group, prioritizing bioassay evidence. Of the 756 negatives, 525 have bioassay support, 141 rely on ToxRefDB and 90 on TDC. Source differences can affect discrimination.

[Table S77](../source_data/Table_S77.csv) keeps both counts for each of the 144 ToxRefDB input records. Four records have one study in the original evidence string and two matched study IDs in the later reconciliation. The reconciliation preserves the training labels. The verifier checks IDs, reported counts and matched list lengths. Reconstructing those lists from the full upstream study database requires the original snapshot.

[scenario_units.csv](scenario_units.csv) contains 14,056 memberships. Join `model_unit_id` against the Primary and Core tables in the training provenance directory. The 1,208 Core units include 32 absent from Primary. The 1,176 shared units have identical labels.

| Scenario in S31 | Membership |
| --- | --- |
| `primary`, `core` | Primary conflict-excluded and Core bioassay-only populations |
| `core_reg` | Primary positives and bioassay-supported negatives, 1,263 units |
| `core_tox`, `core_tdc` | Core plus the respective supplementary negative group |
| `no_tdc` | Primary excluding the 90 TDC-only negatives |
| `sample_20261201` through `sample_20261205` | Five draws of intact Primary scaffold groups with 668 positives and 540 negatives each |

## Matched refits

[ensemble_per_unit.csv](ensemble_per_unit.csv) has 32,490 rows. The composite key is `scenario`, `model`, `model_unit_id`. Within an arm, `three` denotes the three fixed member types and `baseline14` averages within each representation family before averaging families. `y` is the binary label. `call` applies the row's recorded `threshold` to `prob`.

Folds 0–4 are outer tests and `group` is the scaffold group. For test fold *f*, the next fold modulo five supplied calibration data within the training partition. Fold 5 denotes ISSCAN 199, for which the calibrator used held-out development scores. The arm-specific fits shared the fold assignment and seed schedule. Training settings were inherited from Primary. The saved ensemble outputs support evaluation without the intermediate checkpoints.

[S31](../source_data/Table_S31.csv) reports pooled out-of-fold, shared-test and external metrics. For the triplet, the matched Primary and Core ISSCAN ROC-AUCs are **0.7098 and 0.7333**. The selected model's external assessment is **0.7313** in [S36](../source_data/Table_S36.csv). The sensitivity runs used a separate calibration schedule. Only the latter score describes the released model.

The verifier reconstructs 56 of 58 S31 rows, including means and sample SDs across the five draws. The remaining two rows summarize the original scenario-specific nested baseline from [S10](../display_tables/Table_S10.csv). Table 1 takes its original 14-member MCCs from S10. The `Fixed fourteen` rows in S39 belong to the later ablation analysis with its own training-derived calls. Use the thresholds associated with each analysis.

## Source-specific diagnostics

[negative_oof_per_unit.csv](negative_oof_per_unit.csv) supplies the original nested outer-test scores for 756 negative units under each of two configurations. Each record includes the fold-specific threshold and distance information expressed as maximum ECFP4 Tanimoto similarity to a training positive. The verifier checks counts, calls, probabilities, similarity distributions and the supplementary-negative minus bioassay contrasts. S32 and S69 sample intact scaffold groups with seed 20261210. Differences are descriptive and cannot isolate a causal source effect.
