# Reproducibility limitations and unresolved confirmations

The public archive is code-only. Independent reproduction of empirical figures,
thresholds, fitted classifiers or intervals requires authorised private inputs.
No successful end-to-end refit is claimed for this portable preparation. No new
experiments or synthetic datasets were run to create it.

## Confirmations still required

- Author/institutional permission to distribute the recovered code and the final
  software licence. Proposed BSD 3-Clause is not applied.
- Final author names/order, repository URL and eventual genuine release DOI.
- Exact historical joblib/openpyxl versions, complete compiled GDAL/QGIS stack and
  platform lockfile. Recorded versions are distinguished from current audit tools.
- Reconcile flight-hour air-temperature wording with archived calculations using
  daily maxima. Configured offsets reproduce those calculations; no unrecorded
  hourly estimate or CWSI has been introduced.
- Confirm the source2024 plot-specific blue scaling and thermal product units.
  These processing issues predate refactoring; the nine candidate indices do not
  use blue, but some exported visible-band features do.
- Review extraction against the private processing reports and scene manifest.
  Raster alignment, thermal calibration, manual crown delineation and reference
  assignment are external prerequisites, not automated checks proving calibration.

## Scope of verification

Preparation checks Python syntax, imports and help interfaces; translation of
recovered numerical kernels; configurations, metrics, and geometric block
membership on archived real inputs without training; and the absence of restricted
files. A separate local audit reports the actual completed checks. Results of that
audit are not treated as an independent replication or new research evidence.

Original archive field names are migrated locally to the English interface; no
legacy schema map containing private paths/IDs or observations is public. Reusing
fitted Python objects requires the original package format and compatible versions;
untrusted pickle/joblib files must never be loaded. No fitted models are shipped.

Statistical limits remain: three source plots, one external stand/two target plots,
geography confounded with July/November timing, target imbalance and absence of A,
uncertain visually assigned intermediate classes, and index-informed expanded
labels. More seeds do not create independent plots or remove selection optimism.

The code exports uncertainty only where defined by saved comparisons or an explicit
bootstrap run. Missing archived contrasts are not supplied with invented intervals.
Generated table fragments are numerical exports, not a replacement for the main
paper's manually edited layout or a promise of journal acceptance.
