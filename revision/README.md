# Reproducing the revised results

[Table and figure index](TABLES_AND_FIGURES.md) · [Data sources and terms](SOURCES.md) · [File manifest](manifest.csv) · [Prediction instructions](../README.md#predict-from-smiles)

This directory accompanies the 18 December 2026 manuscript and supplement. It lets readers check the results from stored predictions, evidence records, docking outputs and trajectory measurements. Run commands from the **repository root**. The checks read the original training and material records in [data/](../data/) as well as this directory.

## Run the checks

With Python 3.10, start with the standard library check. All three modes work offline once the dependencies are installed. None loads model weights.

```bash
python -B revision/check.py
```

For the statistical checks, use a Python 3.10 virtual environment with the [analysis dependencies](requirements.txt). Choose either of the following modes. The interval mode includes all analysis checks.

```bash
python -m pip install -r revision/requirements.txt
python -B revision/check.py --analysis
python -B revision/check.py --intervals
```

| Mode | Coverage |
| --- | --- |
| Default | SHA-256, CSV structure and counts, table coverage, main tables, S7 and S23, material eligibility, stored screening summaries, target evidence and control pose scores |
| `--analysis` | Also checks S15–S20, prediction metrics, partitions, calibration, matched refits, material and assay joins, production geometry and time-series summaries |
| `--intervals` | Also repeats the 2,000-draw source analyses and 10,000-draw paired and screening analyses. These intervals condition on the saved predictions. |

Each command stops on a mismatch. A successful run ends with `All requested revision checks passed.` Keep generated files outside this directory. [check.py](check.py) verifies the complete file list under `revision/` except the manifest itself and Python bytecode caches. Paths are relative to this directory. Row counts exclude headers, account for quoted line breaks and use decompressed CSV content. Hashes cover the exact stored bytes, including compression and line endings. Use [the original checker](../tools/check_release.py) separately for the original assets and model files.

## Follow an analysis

| Module | Starting point |
| --- | --- |
| [Training evidence and sensitivity](sensitivity/) | Follow a model unit through source restrictions or sample-size controls. Compare matched refits on the same test population. |
| [Evaluation](evaluation/) | Recover scaffold folds, connected components, all 199 ISSCAN entries, the nested Balanced-128 flag, comparator probabilities and adaptive or fixed outer tests. |
| [Screening](screening/) | Join the 4,840 molecules to their material associations, examine four applicability measures and trace the 111 priorities to families, alerts and local feature contributions. |
| [Experimental evidence](assays/) | Separate published measurements from proposed monitoring, then check the Ames and Tox21 results. Original dataset matching is optional. |
| [Targets and structural analysis](structure/) | Check 65 target records, 90 control output files and selected diagnostics derived from 18 trajectories. |

The selected model's fold mean, pooled out-of-fold estimate and nested adaptive estimate address different questions. [S28](source_data/Table_S28.csv) records prediction storage at stage 5 and the first documented external performance report at stage 6, before pruning. ISSCAN is a **post-selection external assessment**. Balanced-128 is a subset of the same 199 compounds. The matched refits and the fixed-three nested screening diagnostics have their own probability files. Consult the [evaluation guide](evaluation/) before combining results.

## Render figures

Use fresh output directories. The commands write PNG and PDF files. Font and software versions can affect rendering.

```bash
python -B revision/evaluation/plot.py --output outputs/evaluation
python -B revision/plot_sm3.py --output outputs/sm3
python -B revision/structure/figures.py --output outputs/structure
```

The [index](TABLES_AND_FIGURES.md) identifies the eleven complete figures and one additional panel these scripts cover. The other entries point to available summaries or measurements. The optional RDKit, TreeSHAP and pocket analyses in the module guides have separate prerequisites. They are outside the three check modes.

## Reading the data

- [source_data/](source_data/) preserves 58 CSV files and one gzip-compressed CSV from the accompanying source archive. Some source tables already use publication precision. Empty fields can indicate unavailable or undefined values. Keep them distinct from zeros.
- [display_tables/](display_tables/) contains 28 CSV exports of the other table bodies in the clean manuscript and supplement. These contain displayed values, including rounding, labels and intervals. For split tables the suffixes `a` and `b` identify panels in reading order. S7 joins a wrapped “Balanced-128” label.
- The module directories add per-unit data and portable scripts for checking the analyses. Stable IDs preserve many-to-many relationships. Use the full InChIKey for exact structure matches and the first block only where connectivity is specified.
- The original training pipeline, all fitted intermediate models, raw database snapshots and full simulation inputs are outside the scope of these checks. The module guides identify which results can be recomputed and which are supplied as summaries.
