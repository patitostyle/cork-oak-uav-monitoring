# Private input contracts

This directory is intentionally documentation-only in the public package. No
example row is a real or synthetic observation. The filenames below describe files
that authorised users must supply privately. Units and field names form the
interface; they do not disclose the study's coordinates or individual identifiers.

## General requirements

Use UTF-8 CSV files with a comma delimiter and decimal points, or an XLSX workbook
with the first sheet containing one header row. Preserve the private original row
order and exact identifier strings. Classes are `D`, `C`, `B`, `A` in increasing
visual deterioration order; ordinal codes are 0, 1, 2, 3. A missing class has undefined
recall. No visual class is a laboratory pathogen diagnosis.

## Source predictors and original reference

`source_predictors.xlsx` (or CSV) has one row per source crown, including the 85
source crowns used in the sensitivity analysis:

| Field | Type and meaning | Unit |
|---|---|---|
| `tree_id` | Private unique stable string; never a model predictor | none |
| `plot` | Private plot membership string | none |
| `visual_class_2026` | Current single class or two uncertain classes joined with `-` | none |
| `revised_class` | Optional reviewed assignment; empty leaves the current value | none |
| `{index}_mean_{year}` | Crown mean of pixel-wise index, for each campaign | dimensionless |
| `RGB_R_mean_{year}` | Crown mean red reflectance on common RGB-valid pixels | dimensionless |
| `RGB_GCC_mean_{year}` | Crown mean green chromatic coordinate | dimensionless |
| `RGB_GCC_iqr_{year}` | GCC P75 minus P25 | dimensionless |
| `T_median_{year}` | Crown median raster temperature | degrees Celsius when confirmed |
| `T_p75_{year}` | Crown 75th-percentile raster temperature | degrees Celsius when confirmed |

`year` is 2024, 2025 or 2026. Candidate indices are NDVI, NDRE, NIRv, GNDVI, CIre,
SAVI, EVI2, RVI and GRVI. NDWI/BNDVI may be exported by extraction but are not model
candidates. Original reference file `source_reference.csv` has `tree_id` and
`visual_class_2026` for the same 85 crowns; exactly 72 contain unambiguous original
D/C/B/A assignments. It defines the primary cohort and its reference classes.
The 13 uncertain crowns are sensitivity cases, not independent validation truth.

## Target predictors

`target_predictors.csv` has `tree_id`, `field_plot`, `field_class` and the matching
2026 optical predictor names. Here the year suffix identifies the campaign year,
not an equal acquisition season. The archived target sample comprises 290 crowns
in two plots. All reference classes are D/C/B; A is absent.

Coverage fields `coverage_NDRE_fraction`, `coverage_EVI2_fraction`,
`coverage_RGB_fraction`, `coverage_GCC_fraction` give valid sampled crown area /
polygon area, capped at one. Fixed target evaluation requires at least 0.95.

## Private coordinates and crown polygons

Source coordinates: `tree_id`, `plot`, `x`, `y`. Target coordinates: `tree_id`,
`field_plot`, `x`, `y`. Coordinates are projected metres in the original metric CRS;
use the archived bounding-box centres, not recalculated polygon centroids.
Do not shift coordinates or anonymise identifiers when reproducing exact CIs:
the projected grid and identifier/label CRC signature determine the random stream.

Extraction requires GeoPackage polygons with unique `tree_id` and the source fields
`plot`, `visual_class_2026`, or target fields `field_plot`, `field_class`.
Annual source geometries must correspond to the campaign under analysis.
Unresolvable or occluded crowns must be resolved through the study's private
eligibility record, not silently reassigned or replaced.

## Raster/scene manifest

Use `configs/extraction.example.json` as a schema template, not as study metadata.
Each campaign records `site` (`source`/`target`), `year`, private `crowns` path,
`layer`, `thermal_unit` (`C`/`pending`) and `parts` keyed by mosaic part number.
Each part specifies same-grid single-band `red`, `green`, `blue`, `nir`, `red edge`
rasters, `rgb_vrt`, `thermal`, `date`, `blue_divisor`, `colour_status`, and optional
private `identification_notes` keyed by private tree identifier. All paths are
relative to the repository. Optical products must already represent reflectance;
the code does not perform panel calibration. Thermal extraction honours the
declared scale/offset. No surface-temperature conversion is guessed.

For source 2024 the part is the plot; for 2025 optical and thermal parts are chosen
separately by maximum valid area, including the archived tie order; for 2026 one
shared part is used. Preserve insertion order of private manifest parts.
The archived plot-specific blue divisor must be supplied by the authorised data
owner, with its unresolved processing status retained. No private raster filename
or special-case tree identifier is embedded in the code.

## Saved predictions and comparisons

Nested predictions: `cohort`, `algorithm`, `configuration`, `tree_id`, `plot`,
`observed`, `predicted`, optional `original_72` and `support_D/C/B/A`.
Algorithm values are `RF` and `DT`. Primary cohort is `primary_72`; expanded
cohorts are `expanded_85_case{number}_{class}` without published tree identifiers.

Original target predictions: `training_cohort`, `configuration`, `tree_id`,
`field_plot`, `observed`, `predicted`, optional `block` and support columns.
Configurations are `RF_NDRE_RGB`, `RF_EVI2_RGB`, `RF_NDRE_EVI2_RGB` and
`DT_NDRE_EVI2_RGB`. Supply the archived predictions; do not substitute the later
source-model diagnostic run.

Local/mixed predictions: `configuration`, `scenario`, `tree_id`, `plot`, `block`,
`observed`, `predicted`. Scenarios are `Original_transfer`, `Local_other_plot`,
`Source_plus_other_plot`.

Paired-comparison table: `cohort`, `algorithm`, `base`, `new`, `contrast`.
It defines comparisons, not observations. Predicted class support columns are
uncalibrated model support, not externally calibrated disease probabilities.

## Reporting inputs

`spatial_metrics_30m.csv`: evaluation/cohort/algorithm/configuration; n, correct,
accuracy, macro_recall, quadratic_kappa, ordinal_error and associated
`_ci95_lower`/`_ci95_upper` fields. Final source evaluation is `Source_OOF`;
original target evaluation is `Target_original_transfer`. Metrics are fractions.

`spatial_comparisons_30m.csv` and `spatial_comparisons_all.csv`: evaluation, cohort,
algorithm, base/new, `block_m`, `origin_x_fraction`, `origin_y_fraction`,
`delta_macro_recall_pp`, `ci95_lower_pp`, `ci95_upper_pp`. The full file has all
twelve archived designs per comparison. Differences are percentage points.

`local_metrics.csv`: configuration/scenario and `macro_recall_present_classes`,
accuracy, quadratic_kappa with their saved interval fields.

`archived_rules.txt`: text exports with headings `HELD-OUT PLOT {plot}` followed by
the scikit-learn `export_text` format. Threshold precision stays as archived.
`acquisition_metadata.csv`: author-confirmed aggregate acquisition characteristics
only (site/campaign, sensor, date, reported timing and exported pixel spacing).
Its column names are free English labels used directly in the acquisition table.

No input schema requires credentials, tokens, private server access or cloud APIs.
