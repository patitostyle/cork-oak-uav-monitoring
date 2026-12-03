# Execution and dependencies

Run all numbered scripts from the repository folder. Each accepts `--help`.
Statistical settings in `configs/analysis.json` document the executed design and are validated;
the numerical kernels retain fixed grid/selection operations from the archive.
Changing those operations defines a different analysis and must be documented.

1. An authorised user prepares English-schema private data and the raster manifest.
   Copy analysis.json to the ignored analysis.local.json and supply its null
   meteorological reference values from the private archive. Use that local config
   for data-dependent commands. The public file contains no weather observations.
   The extraction example has no study observations and is not directly runnable
   until its file paths and metadata are supplied. Do not use DAP as crown diameter.
2. Feature preparation creates thermal contrasts and annual differences. The nested
   source run builds the same features internally; stage02 need not be run twice.
3. Stage03 fits all nested-source configurations once. Stages04/05 are reports
   over saved outputs, not additional fits. Expanded sensitivity can be disabled
   with `cohorts.include_expanded=false`, retaining the primary72 cohort.
4. Copy the private path of `oof_predictions.csv` to `paths.nested_predictions`
   and `legacy_tree_bootstrap_comparisons.csv` to `paths.paired_comparisons`.
   The comparison file supplies only the list of matched comparisons to stage09;
   its legacy interval values are never used as final spatial intervals.
5. Stage06 normally applies original models without refitting. Supply the original
   optical source-model bundles in the documented English package format, or
   explicitly run its `--fit-original-source` option and point the config to that
   output. A private local migration is required for older serialisation keys.
6. Stage07 requires original archived target predictions, source predictors,
   target predictors and target bounding-box centres. It never uses the held-out
   target plot during fitting. It is exploratory following earlier target inspection.
7. Stage09 takes saved predictions and private coordinates. It does not train a
   classifier. Its `--classifier-contrasts` mode uses the distinct archived added
   RF/DT contrast implementation. Outputs are stamped into a new private folder.
8. Configure reporting paths to English-schema archived files. Stage10 recreates
   the recovered main figures2â€“6 and supplementary figuresS1â€“S3, selected numerical
   booktabs fragments, and private supporting value tables. S6 displays seven
   temporal/thermal comparisons across all twelve archived grids; the complete
   sensitivity CSV retains every available source contrast. It generates no
   statistical interval itself.
9. The original geographic map requires private geometries; use the separate
   `12_generate_study_map.py` with the schema in its help. No coordinates or
   map layers are shipped or downloaded. Its scale/layout are set from input bounds.
10. Before staging any Git changes, run `11_audit_public_release.py`. It audits
    allowed text-only paths and known restricted extensions. It cannot certify
    intellectual property or replace an author review. Do not force-add ignored
    files. A clean code-only release must leave data/results documentation-only.

Generated LaTeX fragments require booktabs, longtable and pdflscape. They do not
include copied manuscript text or overwrite manuscripts. Figures use PDF/SVG
vectors and600-dpi PNG. All display inputs are real, privately supplied observations
or archived predictions; the repository contains no sample research rows.
