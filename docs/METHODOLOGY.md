# Methodological correspondence

## Source extraction and feature engineering

The extraction kernels preserve pixel-centre polygon rasterisation, original
NoData/mask handling, per-pixel index calculations before crown averaging, linear
quantiles, IQR=P75−P25 and population standard deviation. Source and target colour
validity masks are intentionally retained separately. The public manifest replaces
machine-specific source discovery; it does not recalibrate or resample imagery.

NIRv=NIR·NDVI. NDVI=(NIR−R)/(NIR+R); NDRE=(NIR−RE)/(NIR+RE);
GNDVI=(NIR−G)/(NIR+G); CIre=NIR/RE−1;
SAVI=1.5(NIR−R)/(NIR+R+0.5); EVI2=2.5(NIR−R)/(NIR+2.4R+1);
RVI=NIR/R; GRVI=(G−R)/(G+R). RGB comprises crown mean R, mean
G/(R+G+B) and its IQR, not three unprocessed channel means. The extra extraction
exports NDWI and BNDVI are not candidates in final model selection.

Temporal H1 uses 2026 means of NIRv/CIre/RVI; H2 adds 2026−2025 changes;
H3 adds 2025−2024 changes. Their predictor counts are 3, 6 and 9.
All years of an individual stay in the same outer partition.

## Fixed exploratory configurations and nested source evaluation

The candidate order is RGB; each of the nine index+RGB configurations; joint
NDRE+EVI2+RGB. The final nested run evaluates RF and DT separately. RF depths
are [3,4], DT depths [2,3], minimum leaf sizes [3,5], with depth enumerated first.
RF has 300 trees, square-root feature subsampling and balanced_subsample class
weights. DT uses balanced class weights and default Gini splitting. Imputation is
training-only median imputation in a scikit-learn Pipeline.

Each of the three source plots is held out once. Inner source-plot rotations use
seed 42 and pooled macro recall. Root optical/H1 parameters are reused in thermal
and historical extensions. Parameter ties retain first enumeration within 1e−12;
configuration ties favour fewer predictors and then identifier order. Outer
predictions average aligned support from seeds 42–51 before argmax. A post hoc
best fixed configuration is not the nested-selection estimate.

The original transfer DT implementation uses string class labels and direct
`predict` for its inner selection; the final nested implementation uses integer
ordinal labels and aligned support argmax. These details are preserved rather
than silently harmonised, because tie handling can affect individual predictions.

## Original cross-site transfer

The original source-only RF models use fixed maximum depth 4/minimum leaf size 3.
DT parameters are chosen using plot-based source validation. Complete source
cohorts are used for their final fits; no target label chooses their parameters.
Original transfer predictions are retained separately from later diagnostics.
The portable refit entry point reproduces only the four optical RF/DT model
specifications actually retained in the principal external results, excluding
earlier univariate threshold experiments and unused thermal transfer variants.

## Exploratory local and mixed training

The other target plot supplies local labels; the held-out target plot is excluded
from fitting. Mixed training prepends the same 72 original source trees. Source
and target row order is retained. Fixed RF depth4/leaf3, class weights and seeds
remain unchanged. The entire target sample had already been inspected; these
are exploratory diagnostics, not a fresh independent external test.

## Reference-label sensitivity

The primary 72 original labels are held fixed in the final analysis. Expanded
cohorts enumerate remaining two-class assignments in the private data; public
scenario names use case numbers. The 13 reviewed labels partly used spectral
similarity and are not independent validation truth. Compare training composition
on the same original 72 reference trees as well as within each full cohort.
Changing a displayed scenario name does not change model calculations.

## Uncertainty

Final uncertainty samples occupied blocks with replacement inside each plot,
retaining all crowns and multiplicities. Grid widths are15,30,60m; origin offsets
are(0,0),(.5,0),(0,.5),(.5,.5) times the cell width. The reference is30m/(0,0).
Each final design retains2,000 replicates containing all observed reference
classes. The same multiplicities are used for paired contrasts. The seed sequence
contains20261201, grid width, offsets and CRC32 of the ordered private ID/label
signature. Do not shift coordinates or rename private identifiers for exact CIs.

The original target/local/mixed routine instead attempted2,000 draws using
seed20261129 and omitted invalid replicates without replacement. This historical
distinction is documented and preserved. Final original-transfer intervals use
the later accepted-replicate spatial routine; saved local/mixed intervals retain
their earlier routine. No twelve-grid local/mixed sensitivity is claimed.

Legacy source intervals resampled trees within plot/class strata. Their code is
retained for provenance but their outputs are explicitly labelled as legacy.
All bootstrap intervals are conditional on fixed predictions. No refitting or
selection occurs during spatial resampling; stand-to-stand uncertainty is not
estimated from grid sensitivity. One occupied block contributes no within-plot
block-selection variability for that plot.
