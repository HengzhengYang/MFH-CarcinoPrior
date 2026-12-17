# Evaluation from stored predictions

Run these commands from the repository root. The first two need only NumPy. The second repeats the bootstrap checks and takes longer. The optional plotting command uses Matplotlib and writes PNG and PDF files to a new or empty directory.

```bash
python -B revision/evaluation/verify.py
python -B revision/evaluation/verify.py --bootstrap
python -B revision/evaluation/plot.py --output outputs/evaluation
```

Tested with Python 3.10.20, NumPy 2.2.6 and Matplotlib 3.10.9. The scripts use the supplied predictions and [source tables](../source_data/). They run offline without training, loading model weights or contacting a database.

## Which estimate to use

| Question | Data and aggregation | ROC-AUC | Source |
|---|---|---:|---|
| How did the selected triplet perform across development folds? | Five scaffold folds, equal weight | 0.7960 | [S36](../source_data/Table_S36.csv), development, unweighted fold mean |
| How did the same cross-fitted scores rank all 1,494 development units together? | Pooled development scores | 0.7889 | [S36](../source_data/Table_S36.csv), development, pooled |
| How did the selection procedure perform when repeated inside each outer training set? | Scaffold, constrained adaptive, pooled outer tests | 0.7816 | [S39](../source_data/Table_S39.csv) |
| How did the fixed triplet perform under the nested fitting protocol? | Scaffold, fixed three, pooled outer tests | 0.7868 | [S39](../source_data/Table_S39.csv) |
| How did the selected triplet perform externally? | ISSCAN 199, post-selection assessment | 0.7313 | [S36](../source_data/Table_S36.csv), Fig. 3 |
| How sensitive was the external result to class balance? | Balanced-128, nested in ISSCAN 199 | 0.7349 | [S36](../source_data/Table_S36.csv), Fig. S5 |

The full-development scores informed pruning and the choice of threshold. The nested procedure made its adaptive choices within each outer training partition. The fixed-three nested scores also supply the development diagnostics in the applicability analysis. Matched sensitivity refits have their own calibration schedule and are reported separately in [S31](../source_data/Table_S31.csv). ISSCAN has 135 positive and 64 negative units. The Balanced-128 flag selects 64 of each for a descriptive sensitivity analysis. The external ROC-AUC in S36 is exactly 0.73125 and is displayed as 0.7313 with decimal half-up rounding.

## Files and joins

| File | Rows | Contents |
|---|---:|---|
| [development_probabilities.csv](development_probabilities.csv) | 1,494 | One record per `model_unit_id`. Join to the [primary development units](../../data/training_provenance/model_units_primary_conflict_excluded.csv). The first six fields give ID, binary label, outer scaffold fold, identity group, scaffold group and joint component. The remaining 15 columns are the S36 scores. |
| [external_probabilities.csv](external_probabilities.csv) | 199 | One record per `candidate_model_unit_id`, with the study's binary label, nested membership flag and standardized InChIKey. The 15 S36 scores are followed by the calibrated probabilities of all 14 members. The original ISSCAN source files are excluded. |
| [nested_probabilities.csv](nested_probabilities.csv) | 2,988 | One row per design and development ID. Join labels by `model_unit_id`. The 16 probability columns match S39 configurations. Match on `design`, `outer_fold` and configuration name to obtain the retained members and training-derived threshold. |
| [calibration_inner_scores.csv](calibration_inner_scores.csv) | 5,976 | For each scaffold outer fold, every training unit has one inner held-out prediction per method family. The four method columns combine the 100 original inner score blocks. `subsplit_seed` is the recorded seed for internal training splits. |

The original split grouped development units by identity or scaffold. Joint components connect units sharing either group, including transitive links. [metrics.py](metrics.py) numbers the 899 components from the ID-sorted development rows to preserve the bootstrap draw order. Each identity group and scaffold is confined to one scaffold test fold. The random-group design in S39 only requires identity isolation.

[S34](../source_data/Table_S34.csv) describes the four retrained method-family implementations and [S35](../source_data/Table_S35.csv) documents overlap with available published lists. The calibrated columns apply the sigmoid in [S74](../source_data/Table_S74.csv) to the native CarcinoPred-EL probability or the logit transform `log(p / (1 - p))` of each other model's probability after clipping to [1e-7, 1 − 1e-7]. Each outer calibration used only inner held-out scores from its training set. Each external map used all 1,494 native development out-of-fold scores. The verifier checks fit-ID hashes and applies the recorded slopes and intercepts with a 2e-7 tolerance for float32 arithmetic. It does not refit the calibrators.

## Checks and interpretation

- **S15–S22.** The checker reconstructs fold means and sample SDs in S15 and the optimal development calls in S16. It cross-checks both external views in S17–S20 against S36 and S38. [S21](../display_tables/Table_S21.csv) preserves the original pooled intervals. For the four comparator models [S22](../display_tables/Table_S22.csv) records a development resampling seed of 2026080208. The paired analysis in S36–S37 uses 20261211. The corresponding interval bounds differ slightly. The bootstrap replay targets S36–S38. The original S21 comparator intervals are supplied at display precision only.

- **S36 and S40.** AUPRC uses average precision. [S36 model lists](../source_data/Table_S36_models.csv) specify the fixed ensembles. They average calibrated members within each representation family, then weight the represented families equally. The verifier checks external ensemble arithmetic and external correlations and errors in [S40](../source_data/Table_S40.csv). Development S40 is supplied in aggregate. The nested individual scores come from different fits.
- **S37.** [Paired contrasts](../source_data/Table_S37.csv) subtract the comparator from MFH-CarcinoPrior. Larger ROC-AUC and average precision favor the reference, as do smaller Brier score and log loss. Each view shares 10,000 draws across models with seed 20261211. Development draws sample 899 components with replacement. External draws resample within class. The percentile intervals condition on fixed predictions. The two-sided bootstrap p-values use the smaller tail with a plus-one correction. DeLong comparisons use individual compounds. The tests have no multiplicity correction.
- **S38.** [External classifications](../source_data/Table_S38.csv) compare each score with its development MCC cutoff using `>=` and separately with 0.50. For MFH-CarcinoPrior, the full cutoff 0.42534557978312176 yields 116 true positives, 35 false positives, 29 true negatives and 19 false negatives on ISSCAN 199. The rounded 0.4253 is for display.
- **S39.** All 47,808 outer-test scores are represented. The verifier applies the recorded fold thresholds, checks the 224 fold, pooled and equal-fold-mean summaries and preserves the distinction between adaptive and fixed membership. The underlying selection fits are outside this replay.
