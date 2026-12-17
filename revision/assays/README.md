# Material provenance and experimental endpoints

```bash
python -B revision/assays/verify.py
python -B revision/plot_sm3.py --output outputs/sm3
```

Run from the repository root with the [analysis requirements](../requirements.txt). The first command joins the stored calls to the 4,840 screened molecules by ID and full InChIKey. It checks material links and reconstructs the 45 comparisons in [S58](../source_data/Table_S58.csv). The plotting command writes Figs. S26–S29 into a new directory.

## From a molecule to a material

1. Take `id` from [mfh_unseen.csv](../screening/mfh_unseen.csv) and look up `structure_id` in [S55](../source_data/Table_S55.csv) for the 111 priorities. Four match ISSCAN by full key and one additional molecule matches by connectivity only.
2. [S56 pairs](../source_data/Table_S56_pairs.csv) maps selected structures to 39 `mapping_pair_id` values. These join to the [source mapping](../../data/source_structure/mapping_pair_provenance_frozen.csv) and [S56 evidence](../source_data/Table_S56.csv). Two pairs have direct analytical support in the specified material (A), ten have indirect or limited support (B), and 27 retain database associations (C).
3. [S57](../source_data/Table_S57.csv) distinguishes seven published observations from 39 monitoring proposals. Two proposals use `Singleton` and analyte ID `MFS-24F54B728B705BE31B55`. [S54](../source_data/Table_S54.csv) resolves this ID to F049, 2-methylbenzofuran, associated with Duzhongye and Rougui. A measurement in one preparation cannot establish concentrations in another.
4. [S76](../source_data/Table_S76.csv) identifies possible reuse of underlying evidence. The endpoint comparisons address experimental activity. These measurements do not establish dietary exposure or human carcinogenicity.

## Rebuild the matches from separately obtained snapshots

[Hansen et al.](https://doi.org/10.1021/ci900161g) supply the Ames endpoint. The [versioned three-column file](https://raw.githubusercontent.com/bowang-lab/CONCERTO/8e1c0990e3e904e2f0859db43110928535cf607c/data/hansen_2009_ames.smi) is also identified in S35. The four [Tox21](https://doi.org/10.3389/fenvs.2015.00085) endpoints use the [DeepChem archive](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz). The raw collections are distributed by their respective providers.

With these two files available locally, pass their paths explicitly. Keep the gzip file compressed. RDKit 2025.03.6 is required for this option.

```bash
python -B revision/assays/verify.py --ames inputs/hansen_2009_ames.smi --tox21 inputs/tox21.csv.gz
```

The script checks both SHA-256 values against [S73](../source_data/Table_S73.csv) before processing. It retains binary calls with valid structures, collapses concordant duplicates by full key and endpoint, and excludes discordant groups. No missing call becomes a negative. [S58 matches](../source_data/Table_S58_matches.csv) contains 1,955 measured structure–endpoint pairs from 558 molecules. Of the 111 priorities, 38 have at least one measurement.

The three pools contain 4,840 unseen structures, 4,823 after further excluding exact ISSCAN matches and 4,819 after excluding connectivity overlap with either labeled collection. Apply the development threshold 0.42534557978312176, score ≥0.75 or the top 5% to the entire eligible pool before restricting to measured records. Top-5% selection rounds up and breaks ties by ID. Two-sided Fisher tests compare activity rates. Enrichment divides the selected rate by the rate in all matched structures. ROC-AUC and two-sided Mann–Whitney tests use continuous scores within the matched population. The five endpoints showed no significant enrichment at 0.75.
