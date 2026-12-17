# Local release checklist

## Check the files

1. Confirm the intended branch, remote and changes using `git status --short --branch`, `git remote -v` and `git diff --check`. Inspect the new files with `git ls-files --others --exclude-standard`.
2. Confirm seven materialized LFS files with `git lfs ls-files`. Run `python -B tools/check_release.py` for the original release assets.
3. Run `python -B revision/check.py` for the revision manifest, tables and joins. Use the [analysis environment](../revision/README.md) and run `python -B revision/check.py --intervals` to check the saved predictions, statistics and specified resampling results.
4. Check an independent checkout after transfer. Preserve the line endings specified by [.gitattributes](../.gitattributes). Keep generated plots, test outputs and any separately obtained datasets outside the versioned inputs.

## Review the scope

- Match the [table and figure index](../revision/TABLES_AND_FIGURES.md) to the intended edition. Check the [evaluation guide](../revision/evaluation/) for the distinction between development, nested and post-selection estimates.
- Review [third-party sources](../revision/SOURCES.md), attribution, applicable redistribution terms and the original MolFormer license. Confirm the preferred study citation when available.
- [FILE_ORIGINS.csv](FILE_ORIGINS.csv), the historical code and the original reference records retain legacy paths or project identifiers. Review these separately from the [revision manifest](../revision/manifest.csv).
- Keep manuscript files, correspondence, internal audits, raw database archives, caches, private configuration and unrelated checkpoints out of the change set. Limit the release to the selected repository files.
