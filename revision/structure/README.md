# Target evidence, control docking and trajectory diagnostics

The [submitted source tables](../source_data/) are the reference values. The scripts below use paths relative to their own location. Run these examples from the repository root. The first check uses only the Python standard library.

```bash
python -B revision/structure/verify.py
```

For the optional analyses, use NumPy, pandas and SciPy. Plotting also uses Matplotlib. Pocket analysis also uses scikit-learn and threadpoolctl. The analysis environment used for local checks had NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.2, Matplotlib 3.10.9 and scikit-learn 1.7.2. Use a separate environment if these differ from the prediction dependencies.

```bash
python -B revision/structure/diagnostics.py
python -B revision/structure/figures.py --output outputs/structure_figures
```

Both checks are read-only. The plotting script creates a new directory and writes PDF and PNG files for panel 8b and Figures 10, S30–S32 and S35. Panel 8b uses the original single-precision pocket widths. Figure 10 uses successive ten-frame means for each repeat, starting with the 15.1–16.0 ns block. Rendering can vary with the font and library versions.

| Supplement | Data and scope |
| --- | --- |
| [S61](../source_data/Table_S61.csv), [S62](../source_data/Table_S62.csv), [S75](../source_data/Table_S75.csv) | Target selection, evidence and enrichment. The check verifies evidence-field alignment and reconstructs adjusted probabilities and baseline term recovery. |
| [S9](../source_data/Table_S9.csv), [S63](../source_data/Table_S63.csv), Fig. S30 | Representative scores and the control panel. Each S63 path is relative to this directory. |
| [S64](../source_data/Table_S64.csv), Fig. S31 | Production pyrene–heme geometry and one static pose summary. Only the 12 production rows can be regenerated from the frame table. |
| [S65](../source_data/Table_S65.csv), [S66](../source_data/Table_S66.csv), Fig. S32 | Early and production windows, time-series diagnostics and cumulative averages. |
| [S67](../source_data/Table_S67.csv), [S68](../source_data/Table_S68.csv), Fig. S35 | Exploratory pocket classes, contact contrasts and continuous geometry. The contact-results filename in S67 refers to S68. |

## Evidence and networks

Each of the 65 records in S62 refers to one of five targets. Records can share source identifiers or underlying studies. Interpret them together with the target identifier, compound, source gate and evidence interpretation. The table uses `prediction_based_raw` for all 47 SwissTargetPrediction records and `prediction_based` for the 20 that passed the prediction gate. The other 27 provide supporting predictions. Pyrene's AHR prediction ranked 37th and did not qualify. The principal AHR links came from F006, F008 and F014.

S61 gives the symbols for each network at the principal, 0.25, 0.50 and NP1-only settings (62, 16, 8 and 4 targets). The four NP1 targets are ACHE, CYP1A1, CYP1A2 and CYP1B1. The study retained isolated nodes and used STRING 12.0 functional and physical graphs with a minimum combined score of 700. S75 lists all 23,344 tests across scenarios and collections. Benjamini–Hochberg adjustment includes every tested term within each scenario and collection. S61 reports terms with an adjusted P value ≤0.05 and at least three target hits. Recovery is the fraction of terms reported at baseline that also meet both criteria in the comparison scenario. The two graph types share the same term tests. Rebuilding graphs or raw enrichment tests requires the original interaction, annotation and background data, which are outside this package.

## Control poses

The [docking directory](docking/) contains 15 ligand inputs and 90 Vina output files, one for each control, grid and seed. The 90 files contain 1,408 modes in total. For example, [this AHR run](docking/C01/AHR_C01-STATE-01_2026082501.pdbqt) used [the prepared C01 ligand](docking/C01/C01-STATE-01.pdbqt). The check reads each first Vina score and verifies the median across the three seeds in each grid. S63 supplies the PubChem IDs and evidence references.

| System | PDB and chain | Center in Å | Cube side in Å |
| --- | --- | --- | --- |
| AHR | [8QMO](https://www.rcsb.org/structure/8QMO) D | 130.579, 144.977, 138.420 | 24 |
| CYP1A1 | [6DWM](https://www.rcsb.org/structure/6DWM) B, heme retained | 16.297, −61.391, −28.817 | 26 |

The study used AutoDock Vina 1.2.7 with Vina scoring, one CPU per run, exhaustiveness 32, at most 20 modes, 1 Å minimum RMSD, a 4 kcal/mol window and seeds 2026082501–2026082503. Each control had one retained state. Interpret scores within each grid. Caffeine, nicotinamide and urea were inactive in NR-AhR only. The PAH analogues are structural comparisons. Pyrene's reference line in Fig. S30 comes from S9. This package includes the control ligand files, while prepared receptors and the representative docking poses are outside its scope.

## Frame and time-series data

- [frame_geometry.csv.gz](frame_geometry.csv.gz) contains 18,000 rows covering 18 repeats. Each target has three conditions and three repeats per condition. W62 is benzo[a]pyrene and HJJ is bergamottin. CYP1A1 Apo retains heme. Times are in ns. The early window has 50 frames from 0.1–5.0 ns. The production window has 850 from 15.1–100 ns. The intervening adaptation window is excluded from comparisons.
- Columns named `d` plus a residue number give minimum heavy-atom distances in Å. The contact cutoff is 4.5 Å. The HJJ–Asn222 indicator uses a donor–acceptor distance ≤3.5 Å and D–H–A angle ≥135°. The two pyrene–Fe minima refer to the 1/3/6/8 and 4/5/9/10 groups. The single-site trace uses topology atom C2. The tilt is the acute angle in degrees between the pyrene and porphyrin planes. Missing values indicate unavailable measurements.
- [cumulative_traces.csv.gz](cumulative_traces.csv.gz) holds 54 running-mean series. The script recovers the PB and GB endpoint time series by differencing the cumulative sums. Each has 85 observations from 15.1–99.1 ns. These unweighted enthalpic terms omit entropy. The data support within-trajectory descriptions of sampled poses.
- [diagnostics.py](diagnostics.py) checks the production summaries, all 84 early/production comparisons and the 54 RMSD and endpoint diagnostics. It also supplies the geometry and two-channel boost functions for users who have the underlying arrays. Raw coordinates and boost logs are absent. The 54 boost summaries remain available in S66. Exponential weight concentration and serial correlation measure different sampling limitations.

## Optional pocket analysis

[cluster_features.npz](cluster_features.npz) contains two 7,650 × 231 float32 distance matrices in Å. Keys `ca` and `side` represent Cα atoms and side-chain heavy-atom centroids, respectively, using Cα for glycine. Columns follow the upper triangle without the diagonal in S67 CA22 residue order. Rows follow [CYP1A1_production.csv.gz](../source_data/CYP1A1_production.csv.gz) sorted by condition (Apo, HJJ, Pyrene), repeat and time. The Asn222–Leu254 column is checked against `width`.

```bash
python -B revision/structure/pocket.py --output outputs/pocket --grid
```

This optional command performs new local fits and 2,000 circular moving-block draws per contrast. Omit `--grid` to skip the full 60-configuration comparison. Use a fresh output directory. The original per-frame label file is absent. The script reconstructs the two-class reference from CA22 k-means, which had adjusted Rand index 1 against the original labels in S67. It uses the HJJ first-repeat count to orient labels, aligns the reduced solution by maximum overlap and stops if the repeat counts differ from S68. Numerical libraries may change fitted partitions. Count agreement alone cannot establish identical frame assignments. The submitted S67 and S68 remain the reference.

The intervals condition on the observed trajectories and fixed labels. Both classes must occur in each contributing repeat. These exploratory classes summarize geometry. The trajectories do not establish kinetic states, binding affinity or catalytic turnover.
