# MFH-CarcinoPrior

**Source-linked screening and prioritization of potential carcinogenicity in medicine-food homologous constituents using multi-representation ensemble learning**

MFH-CarcinoPrior links molecular hazard scores to medicine-food homologous (MFH) materials. It prioritizes compounds for chemical verification and toxicological follow-up. Database associations alone cannot establish occurrence or exposure. A model score cannot quantify an individual's cancer risk or establish the safety of a material.

[Check the reported results](revision/README.md) · [Find a table or figure](revision/TABLES_AND_FIGURES.md) · [Browse screening scores](revision/screening/mfh_unseen.csv) · [Run a prediction](#predict-from-smiles)

## Results and data

The **18 December 2026 revision** adds per-molecule predictions, evaluation partitions, sensitivity analyses, experimental matches, control docking files and structural diagnostics. The [source tables](revision/source_data/) preserve all 59 data files from the accompanying source archive. [Display tables](revision/display_tables/) supply the remaining tables at manuscript precision. Together they cover Tables 1–2 and S1–S77. The [file manifest](revision/manifest.csv) lists SHA-256 digests, sizes and row counts.

| Evaluation | ROC-AUC | Interpretation |
| --- | ---: | --- |
| Development, [five scaffold folds](revision/source_data/Table_S36.csv) | **0.7960** | Equal-weight mean of five fold estimates for the selected ensemble |
| Development, [pooled out-of-fold scores](revision/source_data/Table_S37.csv) | **0.7889** | Same 1,494 units pooled for paired comparisons |
| [Nested scaffold validation](revision/source_data/Table_S39.csv) | **0.7816** | Pooled outer-test predictions when member selection is repeated inside training folds |
| [ISSCAN 199](revision/evaluation/external_probabilities.csv) | **0.7313** | Post-selection external assessment of the fixed three-member model |

ISSCAN contains 135 positives and 64 negatives. The [development cutoff](revision/source_data/Table_S38.csv) identified 116 positives and flagged 35 negatives. Balanced-128 is a nested sensitivity subset of this same cohort. [Matched refits](revision/sensitivity/) use a distinct calibration schedule. [S28](revision/source_data/Table_S28.csv) records when external results first became available.

The [training records](data/training_provenance/) yield 1,494 Primary units from 1,668 records. The [mapping](data/source_structure/mapping_pair_provenance_frozen.csv) contains 11,703 pairs across 106 materials and 5,003 structures, including 11,689 HERB-derived and 14 manually supplemented pairs. Excluding 26 element-only entries leaves 4,977 molecules. Of these, **4,840** were structurally unseen during development. Scores ≥0.75 selected **111** priorities, including 39 with scores ≥0.80. The 0.75 cutoff defines the experimental follow-up budget and differs from the classification threshold.

| Question | Start here |
| --- | --- |
| How did labels and negative-source restrictions affect results? | [Evidence and matched refits](revision/sensitivity/) |
| Which folds, comparators, calibration maps and paired tests were used? | [Evaluation](revision/evaluation/) |
| Which structures were prioritized, and which have applicability warnings? | [Screening, families, alerts and TreeSHAP](revision/screening/) |
| What analytical evidence and measured endpoints are available? | [Material links, Ames and Tox21](revision/assays/) |
| How do the target evidence, docking controls and simulation diagnostics relate? | [Structural analysis](revision/structure/) |

## Check the reported results

Run from the repository root with Python 3.10. The first command uses the standard library. Analysis checks use stored data and run without model weights. The [revision guide](revision/README.md) covers confidence intervals, figure rendering and optional dependencies.

```bash
python -B revision/check.py
python -m pip install -r revision/requirements.txt
python -B revision/check.py --analysis
```

## Predict from SMILES

The E005 ensemble averages the calibrated probabilities from random forest–MACCS, MPNN and a logistic classifier on frozen MolFormer embeddings. Its classification threshold is **0.42534557978312176**. The manuscript displays 0.4253. The prediction CLI uses the full value.

Use a trusted Git LFS checkout. The seven LFS files include the model weights and calibrators plus the approximately 187 MB MolFormer encoder. Install a platform-appropriate PyTorch build in your Python 3.10 environment before installing the inference requirements.

```bash
git lfs pull
python -B tools/check_release.py
python -m pip install -r requirements-inference.txt
python -B predict.py --smiles "CCO" "c1ccccc1" --output outputs/predictions.csv
python -B predict.py --input examples/smiles.csv --id-column id --output outputs/batch_predictions.csv
```

The output includes all three calibrated probabilities, `p_E005`, the threshold comparison and SMILES status. `--device auto` selects CUDA when available and CPU otherwise. To choose explicitly, use `--device cpu` or `--device cuda`. The CLI refuses to overwrite an existing output. Invalid rows retain their IDs with blank probabilities and cause exit code 2. The CLI canonicalizes SMILES. Salt removal, neutralization and tautomer selection are outside its scope. It flags MolFormer input truncated beyond 256 tokens.

## Reuse and scope

- [Data guide](docs/DATA_GUIDE.md) and [original code guide](docs/CODE_GUIDE.md) explain the original inputs and historical training and screening code. Historical runners depend on project-specific paths and resources. The portable entry points are `predict.py` and the scripts under [revision/](revision/).
- [Inference smoke tests](docs/INFERENCE_TEST_REPORT.md) cover the prior CPU and CUDA checks. Run `python -B -m unittest discover -s tests -v` in the inference environment to exercise the CLI.
- Model loading uses Python deserialization and local MolFormer code with `trust_remote_code=True`. Only load trusted assets. See the [MolFormer Apache 2.0 license](weights/molformer_backbone/LICENSE-APACHE-2.0.txt) and [data sources and third-party notices](revision/SOURCES.md). See also the [release checklist](docs/RELEASE_CHECKLIST.md).
- The analysis files support checks of saved predictions and derived results. Recreating all training runs, database searches, receptor preparation and raw simulation trajectories requires additional inputs. The data and code guides identify these limits.
