# Table and figure index

[Run the checks](README.md) · [Data sources](SOURCES.md) · [File manifest](manifest.csv)

## Main tables

| Table | Content | Cross-check |
| --- | --- | --- |
| [1](display_tables/Table_1.csv) | Distinct model-evaluation views | S10 for the original 14-member baseline, S5, S36 and S38 for the selected model |
| [2](display_tables/Table_2.csv) | Comparison with four retrained method families and tuned fingerprint models | S36, equal-weight development fold means and pooled external scores |

## Supplementary tables

Numbers link to the data. **Source** means the original source archive file. **Display** means an export of the table cells at manuscript precision. The word “full” identifies the nine tables also included as full worksheets. The three companion tables retain member lists, mapping IDs and individual matches.

| Table | Topic | Format | Related files |
| --- | --- | --- | --- |
| [S1](display_tables/Table_S1.csv) | Development set composition | Display | [Sensitivity](sensitivity/) |
| [S2](display_tables/Table_S2.csv) | Label sensitivity scenarios | Display | [Sensitivity](sensitivity/) |
| [S3](source_data/Table_S3.csv) | Fourteen candidates and retained members | Source | [Evaluation](evaluation/) |
| [S4](source_data/Table_S4.csv) | Model removal with representation constraints | Source | [Evaluation](evaluation/) |
| [S5](source_data/Table_S5.csv) | Leave-one-member-out diagnostics | Source | [Evaluation](evaluation/) |
| [S6a](display_tables/Table_S6a.csv) | Source-specific diagnostics for binary outcomes | Display | [Sensitivity](sensitivity/) |
| [S6b](display_tables/Table_S6b.csv) | Source-specific diagnostics for single-class strata | Display | [Sensitivity](sensitivity/) |
| [S7](display_tables/Table_S7.csv) | ISSCAN 199 and Balanced-128 at development thresholds | Display | [Evaluation](evaluation/) |
| [S8](display_tables/Table_S8.csv) | Chemical eligibility for screening | Display | [Screening](screening/) |
| [S9](source_data/Table_S9.csv) | Fourteen representatives and rankings for each target | Source | [Structure](structure/) |
| [S10](display_tables/Table_S10.csv) | Label sensitivity of the 14-member baseline | Display | [Sensitivity](sensitivity/) |
| [S11](display_tables/Table_S11.csv) | Examples of evidence provenance | Display | [Sensitivity](sensitivity/) |
| [S12](display_tables/Table_S12.csv) | Redocking of the reference ligands | Display | [Structure](structure/) |
| [S13](display_tables/Table_S13.csv) | AHR clustering across feature scales and initializations | Display | [Structure](structure/) |
| [S14](display_tables/Table_S14.csv) | Architectures and adaptations of four comparator models | Display | [Evaluation](evaluation/) |
| [S15](display_tables/Table_S15.csv) | Scaffold-group probability metrics averaged across five folds | Display | [Evaluation](evaluation/) |
| [S16](display_tables/Table_S16.csv) | Pooled development predictions at model-specific MCC thresholds | Display | [Evaluation](evaluation/) |
| [S17](display_tables/Table_S17.csv) | ISSCAN 199 probability metrics and intervals | Display | [Evaluation](evaluation/) |
| [S18](display_tables/Table_S18.csv) | ISSCAN 199 classification at development thresholds | Display | [Evaluation](evaluation/) |
| [S19](display_tables/Table_S19.csv) | Balanced-128 probability metrics and intervals | Display | [Evaluation](evaluation/) |
| [S20](display_tables/Table_S20.csv) | Balanced-128 classification at development thresholds | Display | [Evaluation](evaluation/) |
| [S21](display_tables/Table_S21.csv) | Intervals for pooled development predictions | Display | [Evaluation](evaluation/) |
| [S22](display_tables/Table_S22.csv) | Comparator training and bootstrap settings | Display | [Evaluation](evaluation/) |
| [S23a](display_tables/Table_S23a.csv) · [S23b](display_tables/Table_S23b.csv) | Nested evaluation of adaptive backward pruning | Display | [Evaluation](evaluation/) |
| [S24](display_tables/Table_S24.csv) | Source mapping review categories | Display | [Screening](screening/) |
| [S25a](display_tables/Table_S25a.csv) · [S25b](display_tables/Table_S25b.csv) | Mapping records, unique pairs and molecular structures | Display | [Screening](screening/) |
| [S26](source_data/Table_S26.csv) | Applicability domain coverage of the screening sets | Source | [Screening](screening/) |
| [S27a](display_tables/Table_S27a.csv) · [S27b](display_tables/Table_S27b.csv) | Reweighting diagnostics for production trajectories | Display | [Structure](structure/) |
| [S28](source_data/Table_S28.csv) | Model selection and first availability of external results | Source | [Evaluation](evaluation/) |
| [S29](source_data/Table_S29.csv) | Overlapping sources and integrated labels | Source | [Sensitivity](sensitivity/) |
| [S30](source_data/Table_S30.csv) | Negative labels and exceptions | Source | [Sensitivity](sensitivity/) |
| [S31](source_data/Table_S31.csv) | Endpoint definitions and sample composition | Source | [Sensitivity](sensitivity/) |
| [S32](source_data/Table_S32.csv) | Restrictions on negative sources and confidence intervals | Source | [Sensitivity](sensitivity/) |
| [S33](source_data/Table_S33.csv) | Development predictions by negative-label source | Source | [Sensitivity](sensitivity/) |
| [S34](source_data/Table_S34.csv) | Comparator implementation and optimization | Source | [Evaluation](evaluation/) |
| [S35](source_data/Table_S35.csv) | Overlap with published compound lists | Source | [Evaluation](evaluation/) |
| [S36](source_data/Table_S36.csv) | Original and recalibrated probabilities | Source | [Evaluation](evaluation/) · [Members](source_data/Table_S36_models.csv) |
| [S37](source_data/Table_S37.csv) | Paired differences for fixed predictions | Source | [Evaluation](evaluation/) |
| [S38](source_data/Table_S38.csv) | External classification at fixed cutoffs | Source | [Evaluation](evaluation/) |
| [S39](source_data/Table_S39.csv) | Nested outer-fold performance and selected members | Source | [Evaluation](evaluation/) |
| [S40](source_data/Table_S40.csv) | Pairwise dependence between ensemble members | Source | [Evaluation](evaluation/) |
| [S41](source_data/Table_S41.csv) | Screening yields across score thresholds | Source | [Screening](screening/) |
| [S42](source_data/Table_S42.csv) | Screening budgets in labeled datasets | Source | [Screening](screening/) |
| [S43](source_data/Table_S43.csv) | Predictive values under alternative prevalence assumptions | Source | [Screening](screening/) |
| [S44](source_data/Table_S44.csv) | Performance by nearest-neighbor similarity | Source | [Screening](screening/) |
| [S45](source_data/Table_S45.csv) | Member disagreement and applicability warnings | Source | [Screening](screening/) |
| [S46](source_data/Table_S46.csv) | Diagnostics for individual priority structures | Source (full) | [Screening](screening/) |
| [S47](source_data/Table_S47.csv) | Global RF–MACCS TreeSHAP importance | Source | [Screening](screening/) |
| [S48](source_data/Table_S48.csv) | Local TreeSHAP contributions by structure | Source (full) | [Screening](screening/) |
| [S49](source_data/Table_S49.csv) | Benigni–Bossa/ISS alert comparisons | Source | [Screening](screening/) |
| [S50](source_data/Table_S50.csv) | Physicochemical property distributions | Source | [Screening](screening/) |
| [S51](source_data/Table_S51.csv) | Similar structures with opposite labels | Source | [Screening](screening/) |
| [S52](source_data/Table_S52.csv) | Family stability across similarity cutoffs | Source | [Screening](screening/) |
| [S53](source_data/Table_S53.csv) | Within-family heterogeneity | Source | [Screening](screening/) |
| [S54](source_data/Table_S54.csv) | Fourteen representatives and all 46 singletons | Source | [Screening](screening/) |
| [S55](source_data/Table_S55.csv) | Overlap with ISSCAN among the 111 priority structures | Source | [Screening](screening/) |
| [S56](source_data/Table_S56.csv) | Analytical evidence for compound–material pairs | Source | [Assays](assays/) · [Pair IDs](source_data/Table_S56_pairs.csv) |
| [S57](source_data/Table_S57.csv) | Measurements and limits of exposure interpretation | Source | [Assays](assays/) |
| [S58](source_data/Table_S58.csv) | Experimental assay results by exclusion and selection rule | Source | [Assays](assays/) · [Matches](source_data/Table_S58_matches.csv) |
| [S59](source_data/Table_S59.csv) | Fused aromatic hydrocarbon neighbors of pyrene | Source | [Screening](screening/) |
| [S60](source_data/Table_S60.csv) | Nearest neighbors of pyrene in the full development set | Source | [Screening](screening/) |
| [S61](source_data/Table_S61.csv) | Target confidence and pathway recovery | Source | [Structure](structure/) |
| [S62](source_data/Table_S62.csv) | Compound-level evidence for four NP1 targets and AHR | Source | [Structure](structure/) |
| [S63](source_data/Table_S63.csv) | Vina control scores for both receptors | Source | [Structure](structure/) · [Pose files](structure/docking/) |
| [S64](source_data/Table_S64.csv) | Pyrene orientation relative to CYP1A1 heme | Source | [Structure](structure/) |
| [S65](source_data/Table_S65.csv) | Initial and production trajectory windows | Source (full) | [Structure](structure/) |
| [S66](source_data/Table_S66.csv) | Boost potential, temporal correlation and sampling | Source (full) | [Structure](structure/) |
| [S67](source_data/Table_S67.csv) | Sixty exploratory CYP1A1 classifications | Source (full) | [Structure](structure/) |
| [S68](source_data/Table_S68.csv) | Contact contrasts with circular moving-block resampling | Source (full) | [Structure](structure/) · [Production frames](source_data/CYP1A1_production.csv.gz) |
| [S69](source_data/Table_S69.csv) | Contrasts between negative sources | Source | [Sensitivity](sensitivity/) |
| [S70](source_data/Table_S70.csv) | Contrasts between high and low strata | Source | [Screening](screening/) |
| [S71](source_data/Table_S71.csv) | Priority and reference distributions | Source | [Screening](screening/) |
| [S72](source_data/Table_S72.csv) | Structural alert panel | Source | [Screening](screening/) · [Ring rules](screening/ring_alerts.py) |
| [S73](source_data/Table_S73.csv) | Experimental endpoint coverage before matching | Source | [Assays](assays/) |
| [S74](source_data/Table_S74.csv) | Training-only calibration of comparator scores | Source (full) | [Evaluation](evaluation/) |
| [S75](source_data/Table_S75.csv) | GO and Reactome enrichment by target set | Source (full) | [Structure](structure/) |
| [S76](source_data/Table_S76.csv) | Overlap of cited toxicology studies across datasets | Source | [Assays](assays/) |
| [S77](source_data/Table_S77.csv) | Study identifiers for ToxRefDB negatives | Source (full) | [Sensitivity](sensitivity/) |

S55 contains 111 overlap checks, including the five matches displayed in the supplement. The S63 pose paths resolve under [structure/](structure/). The results file named in S67 corresponds to [S68](source_data/Table_S68.csv). S72 uses the two [ring translations](screening/ring_alerts.py) in addition to the SMARTS rows.

## Figures

The three plotting scripts below use the [commands in the guide](README.md#render-figures). The remaining rows identify relevant evidence and any limits on reconstructing the artwork.

| Figure | Evidence or rendering code |
| --- | --- |
| 1 | Workflow schematic. Follow the five [analysis modules](README.md#follow-an-analysis). |
| 2, S3 | Candidate pool, removal path and leave-one-member-out summaries in S3–S5. |
| 3, S5 | [Evaluation plots](evaluation/plot.py) for ISSCAN 199 and Balanced-128 using S36 and S38. |
| 4 | S52–S54 with the 111 family assignments in S55. |
| 5, S7 | S61–S62 and S75 give network summaries, selected target evidence and term results. The full interaction graph requires the upstream sources. |
| 6, S8–S10 | S9 and S12 give ranks and redocking diagnostics. The [frame data](structure/frame_geometry.csv.gz) supply selected dynamics measures. The S63 control outputs cover a separate docking panel. Representative pose images require the original complexes. |
| 7, S14–S15 | [Cumulative traces](structure/cumulative_traces.csv.gz) and S66 include PB and GB totals. Full component decompositions require additional files. |
| 8b, 10 | [Structure plots](structure/figures.py) draw the pocket-width panel and the eight repeat-resolved geometry and contact traces from the [production data](source_data/CYP1A1_production.csv.gz). |
| 8a, 9 | S13, S64–S68 and [frame geometry](structure/frame_geometry.csv.gz) cover selected continuous measurements and class summaries. Representative structures and original frame labels are outside the package. |
| S1–S2 | Adjudication and grouped validation schematics. See S1–S2, S10 and S23. |
| S4 | Source-stratified estimates in S6a and S6b. |
| S6 | Eligibility and mapping counts in S8 and S24–S25. |
| S11–S13, S16–S24 | S27, S64–S68 and the [structural data](structure/) cover selected time series and diagnostics. Full coordinate, residue, energy and transition panels require the original run files. |
| S25 | [Development units](../data/training_provenance/) and [screened molecules](screening/mfh_unseen.csv) identify the populations. Projection coordinates are omitted. |
| S26–S29 | [Screening and assay plots](plot_sm3.py) use S41, S44, S47, S49, S52 and S58. |
| S30–S32, S35 | [Structure plots](structure/figures.py) use control docking, heme geometry, sampling diagnostics, cumulative means and continuous CYP1A1 measurements. |
| S33–S34 | S67–S68 give classification and contact summaries. The [optional pocket analysis](structure/#optional-pocket-analysis) reconstructs partitions. Exact frame assignments cannot be verified without the original labels. |
