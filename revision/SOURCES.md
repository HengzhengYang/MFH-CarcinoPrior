# Data sources and third-party notices

## Edition and provenance

The reference edition is the clean manuscript, supplement, workbook and source archive prepared on 18 December 2026. The source archive SHA-256 is `610be0016ecdc88b5d96723032944601cfd51754ceff32eb078fcc744f55d80c`. All 59 data members in [source_data/](source_data/) retain their original bytes. The [revision guide](README.md) and [table index](TABLES_AND_FIGURES.md) describe their interpretation. The nine full workbook tables are S46, S48, S65–S68, S74, S75 and S77. The [display exports](display_tables/) retain the remaining table bodies at publication precision.

The study data files combine prior release inputs, saved study predictions, derived measurements and selected upstream fields. The [manifest](manifest.csv) records their package paths and checksums. Original source fields in S34, S62 and S76 include provenance identifiers and historical file references. These are labels from the source tables. The runnable scripts use repository-relative paths.

## Upstream sources

| Content | Provenance and scope |
| --- | --- |
| Training labels | [Training records](../data/training_provenance/), [S29](source_data/Table_S29.csv), [S30](source_data/Table_S30.csv) and [S77](source_data/Table_S77.csv) distinguish source statements, study identifiers and the resulting model units. Integrated sources overlap. |
| Material associations | [HERB](https://doi.org/10.1093/nar/gkaa1063), PubChem identifiers and manual supplements. Follow the [mapping fields](../docs/DATA_GUIDE.md) or the individual sources in [S56](source_data/Table_S56.csv) and [S57](source_data/Table_S57.csv). |
| External benchmark | The [ISSCAN evaluation](evaluation/external_probabilities.csv) includes curated study IDs, labels, InChIKeys, nested membership and model outputs. [S55](source_data/Table_S55.csv) identifies relevant overlaps. [S76](source_data/Table_S76.csv) records possible shared evidence. Original ISSCAN files are omitted. |
| Published comparisons and assays | [S34](source_data/Table_S34.csv) gives model references. [S35](source_data/Table_S35.csv) provides versioned public-list URLs. See [Ames and Tox21](assays/) for study citations and snapshot locations and [S73](source_data/Table_S73.csv) for SHA-256 values. |
| Compound–target evidence | [S62](source_data/Table_S62.csv) preserves predictions and activity records for five targets. See [target data attribution](#target-data-attribution) for the source and upstream database of each group. |
| Networks and structures | [CTD](https://doi.org/10.1093/nar/gkae883), [STRING](https://doi.org/10.1093/nar/gkac1000), GO and Reactome provide context for [S61](source_data/Table_S61.csv) and [S75](source_data/Table_S75.csv). See the [structure guide](structure/) for PDB entries and [S63](source_data/Table_S63.csv) for control PubChem IDs and evidence references. |

## Benchmark and experimental matches

The [ISSCAN database](https://publications.jrc.ec.europa.eu/repository/handle/JRC43157) was developed by the Istituto Superiore di Sanità. This study reports 199 curated external units. Among the 111 priority structures in [S55](source_data/Table_S55.csv), four match by full InChIKey and one additional structure matches by connectivity alone. See the [evaluation guide](evaluation/) for cohort membership and classification.

[S58 matches](source_data/Table_S58_matches.csv) contains 1,955 structure–endpoint pairs across 558 screened structures. These comprise 286 calls from the [Hansen Ames benchmark](https://doc.ml.tu-berlin.de/toxbenchmark/) and 1,669 from four [Tox21](https://doi.org/10.3389/fenvs.2015.00085) endpoints. We matched by full InChIKey, collapsed concordant duplicate calls and excluded discordant groups. See [S73](source_data/Table_S73.csv) for the input-file digests and endpoint counts. Original assay collections are available separately from the providers.

## Target data attribution

We selected records for the five targets in [S62](source_data/Table_S62.csv), aligned identifiers and added study-specific evidence classifications. The table retains original identifiers and raw fields where available. The `source` and `upstream_source` fields distinguish the route of retrieval from the underlying database.

- The 47 predictions are from [SwissTargetPrediction](https://doi.org/10.1093/nar/gkz382), SIB Swiss Institute of Bioinformatics. The [service terms](https://www.swisstargetprediction.ch/termsofuse.php) identify its Licensed Materials under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Nine records came directly from [ChEMBL 37](https://doi.org/10.1093/nar/gkad1004), EMBL-EBI. All nine records retrieved through [BindingDB](https://doi.org/10.1093/nar/gkae1075) also identify ChEMBL as their upstream source. [ChEMBL](https://www.ebi.ac.uk/chembl/) provides its data under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Source counts can include records from the same experiment.

These notices apply to the respective source materials. Preserve the relevant attribution, provenance and license terms when reusing third-party fields.

## Structural rules and model assets

- [S72](source_data/Table_S72.csv) reports the study's subset of the [Benigni–Bossa rulebase](https://publications.jrc.ec.europa.eu/repository/handle/JRC43157). Its source column links to the corresponding Java classes in the [Toxtree mutant module](https://github.com/ideaconsult/toxtree-mirror/tree/7697436a361f4eb0aa03dcdde22817c06ba61c48/toxtree/toxtree-plugins/toxtree-mutant). The panel includes SMARTS, quinone patterns for SA12 and study-specific RDKit translations of the SA18 and SA19 ring tests in [ring_alerts.py](screening/ring_alerts.py). The Java sources carry notices including Copyright Ideaconsult Ltd. (C) 2005–2007 and GNU Lesser General Public License version 2.1 or later. See [LGPL 2.1](licenses/LGPL-2.1.txt) and the individual source files for their notices.
- The MACCS patterns and definitions used in [S47](source_data/Table_S47.csv) and [S48](source_data/Table_S48.csv) draw on RDKit's [MACCSkeys.py](https://github.com/rdkit/rdkit/blob/Release_2025_03_6/rdkit/Chem/MACCSkeys.py), copyright (C) 2001–2011 Greg Landrum and Rational Discovery LLC. See the [RDKit BSD notice](licenses/RDKit-BSD.txt).
- The original MolFormer assets retain their [Apache 2.0 license](../weights/molformer_backbone/LICENSE-APACHE-2.0.txt). The checks in [check.py](check.py) read no serialized models.
