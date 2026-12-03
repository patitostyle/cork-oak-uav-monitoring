# Cork-oak UAV monitoring

Analysis code supporting **The value of repeated UAV observations and limits to
cross-site transfer of visual crown-condition classification in cork oak**.
The associated manuscript is unpublished and is being prepared for *European
Journal of Remote Sensing*. No acceptance, DOI or publication status is implied.

## Research overview and objectives

The study examines whether repeated UAV observations and thermal information add
predictive value to optical assessment of visual crown condition in cork oak
(*Quercus suber*), and how the learned classification transfers between stands.
The primary source cohort comprises 72 original reference crowns from three plots;
expanded 85-crown cohorts are label-sensitivity scenarios. The independent original
target evaluation comprises 290 crowns from two plots, without observed class A.
Classification concerns visual crown condition, not pathogen diagnosis.

The objectives are to compare matched information additions, distinguish fixed
exploratory configurations from nested selection, evaluate original source-only
transfer, and describe subsequent exploratory local and mixed training. No dataset,
coordinate, individual tree identifier, prediction or fitted model is distributed.

## Methodological workflow

1. Extract crown-level optical, visible-band and thermal summaries from private
   georeferenced products, retaining the archived masks and pixel-centre sampling.
2. Derive later-minus-earlier historical differences and archived thermal offsets.
3. Evaluate RF and DT configurations using leave-one-source-plot-out validation.
   Select parameters/configurations exclusively within each outer training set.
4. Apply the **original** source-trained optical models to the target, without
   target-label adjustment. These are distinct from the later nested-source run.
5. In a separate exploratory analysis, train on the other target plot, alone or
   with the primary source cohort; reverse the held-out target plot.
6. Quantify conditional uncertainty using paired occupied-block resampling within
   plots, with 15/30/60-m cells and four grid origins. Rebuild displays from saved
   predictions and intervals without selecting new models.

RF uses 300 trees and `class_weight='balanced_subsample'`; DT uses
`class_weight='balanced'`. Outer predictions average aligned support over seeds
42–51. The primary metric is macro recall over reference classes present in the
evaluated sample. See [the methodological protocol](docs/METHODOLOGY.md).

## Repository structure

```text
cork-oak-uav-monitoring/
  crown_monitoring/       # recovered kernels and portable orchestration
  scripts/               # numbered command-line entry points
  configs/               # documented public settings; no observations
  data/README.md         # private input schemas only
  results/README.md      # private output descriptions only
  docs/                  # methods, execution and reproducibility limits
  requirements.txt
  CITATION.cff
  LICENSING.md           # proposed licence; no grant applied
```

## Software requirements and installation

The archived statistical analysis records Python 3.13.9, scikit-learn 1.6.1 and
pandas 2.2.3. The figure-build record additionally verifies NumPy 2.1.3 and
Matplotlib 3.10.0. Extraction records GDAL 3.11.3; spatial preparation used QGIS
3.40.10. Exact historical joblib/openpyxl versions were not recorded and are not
fabricated. GDAL is optional for statistical/reporting stages.

From the repository folder in a terminal:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/03_nested_source_classification.py --help
```

Use the matching QGIS/GDAL Python environment for raster extraction rather than
assuming its compiled GIS libraries can be installed into any environment. No
network service, API key, account or access token is required by these scripts.

## Data requirements

Place authorised private inputs below `data/private/` and use repository-relative
paths in a private `configs/analysis.local.json` copied from `analysis.json`.
Populate its three null thermal reference values from the private archived
meteorological record. No meteorological observations are shipped. Pass the local
configuration with `--config configs/analysis.local.json`. Input fields are in English. See
[data/README.md](data/README.md) for all formats, units and schema requirements.
Original-language archives require a local schema migration; changing identifiers,
row ordering or coordinates can change exact resampling streams. The public
package contains no legacy observations, migration payloads or research metadata.

## Execution instructions

The commands below are instructions for a data-authorised user, not steps already
executed during repository preparation. They can be computationally expensive.

```powershell
python scripts/01_extract_crown_predictors.py --manifest configs/extraction.local.json
python scripts/02_prepare_multitemporal_features.py --config configs/analysis.local.json
python scripts/03_nested_source_classification.py --config configs/analysis.local.json
```

Update private paths to the saved predictions and paired-comparison table before
running uncertainty estimation. Completed runs use separate timestamped folders.

```powershell
python scripts/09_spatial_block_bootstrap.py --config configs/analysis.local.json
python scripts/09_spatial_block_bootstrap.py --config configs/analysis.local.json --classifier-contrasts
```

The original external-transfer models are **not** regenerated by nested source
validation. With authorised, trusted original models present:

```powershell
python scripts/06_original_cross_site_transfer.py --config configs/analysis.local.json
python scripts/07_local_mixed_training.py --config configs/analysis.local.json
```

If the original models need explicit reproduction, use
`06_original_cross_site_transfer.py --fit-original-source`, then set
`paths.original_models` to its newly generated directory before transfer. This
refits the original source specifications and is not a new hyperparameter search.
Never deserialize models from an untrusted source.

Reporting uses supplied archived intervals, not a fresh bootstrap:

```powershell
python scripts/04_temporal_comparison.py --config configs/reporting.json
python scripts/05_thermal_comparison.py --config configs/reporting.json
python scripts/08_reference_label_sensitivity.py --config configs/reporting.json
python scripts/10_generate_figures_tables.py --config configs/reporting.json
python scripts/11_audit_public_release.py
```

Read [execution details](docs/EXECUTION.md) before running these stages. Reporting
exports numerical evidence and the final graphical designs; table fragments use
`booktabs`, `longtable` and `pdflscape`. Full manuscript prose, submission files and
previous generated PDFs are not included in this code-only repository.

## Data availability

The datasets used in this study are not publicly available. Researchers interested
in accessing the data should contact the corresponding author, Tomás Ramón Herrero
Tejedor (tomas.herrero.tejedor@upm.es). Data access requests will be subject to the
applicable permissions and data-sharing restrictions.

This repository contains the analysis code and methodological documentation only.

## Reproducibility limitations

The kernels were recovered from the scripts actually used, translated and checked
against archived outputs without rerunning training or generating synthetic data.
The public package cannot independently reproduce numerical results without private
data. Full refitting, the GIS extraction chain and cross-environment equivalence
have not been certified. See [limitations](docs/REPRODUCIBILITY.md).

Archived thermal runs subtract daily maximum air temperature. Their agreement with
the manuscript's flight-hour air-temperature wording remains an author-side issue;
this repository preserves the executed calculations and does not silently replace
their reference. Source 2024 blue scaling and some thermal units also require the
processing confirmations described in the limitations document.

## Citation and release

Use `CITATION.cff` for the software attribution. The manuscript title and provisional
software version identify this preparation; add the repository URL and a genuine
release/archive DOI only when they exist. Confirm author names/order before release.
BSD 3-Clause is proposed in `LICENSING.md`, but no licence has been applied pending
distribution authorisation. No repository has been published automatically.
