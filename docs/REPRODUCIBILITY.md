# Reproducibility limitations 

The public archive is code-only. Independent reproduction of empirical figures,
thresholds, fitted classifiers or intervals requires authorised private inputs.
No successful end-to-end refit is claimed for this portable preparation. No new
experiments or synthetic datasets were run to create it.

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
