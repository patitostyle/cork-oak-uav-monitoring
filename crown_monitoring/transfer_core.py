"""Original target metrics, aligned support averaging and archived resampling.

The legacy target routine attempts 2,000 draws and discards invalid draws without
replacement. It is intentionally distinct from the final spatial-bootstrap routine,
which retains 2,000 accepted draws. Only trusted, privately held models may be read.
"""
import numpy as np
import pandas as pd
CLASSES = np.array(['D','C','B','A'])
def external_metrics(y, pred):
    yi = np.array([int(np.where(CLASSES == v)[0][0]) for v in y])
    pi = np.array([int(np.where(CLASSES == v)[0][0]) for v in pred])
    cm = np.bincount(yi * 4 + pi, minlength=16).reshape(4, 4)
    support = cm.sum(axis=1)
    present = support > 0
    recalls = np.divide(cm.diagonal(), support, out=np.full(4, np.nan), where=present)
    weights = (np.arange(4)[:, None] - np.arange(4)[None, :]) ** 2 / 9
    expected = np.outer(support, cm.sum(axis=0)) / len(y)
    denominator = (weights * expected).sum()
    output = dict(n=len(y), correct=int(np.trace(cm)), accuracy=float(np.trace(cm) / len(y)), macro_recall_present_classes=float(np.nanmean(recalls)), evaluated_classes=','.join(CLASSES[present]), quadratic_kappa=float(1 - (weights * cm).sum() / denominator) if denominator else np.nan, ordinal_error=float(np.mean(np.abs(yi - pi))), false_A=int(cm[:, 3].sum() - cm[3, 3]), predictions_A=int(cm[:, 3].sum()))
    for i, class_label in enumerate(CLASSES):
        output[f'n_{class_label}'] = int(support[i])
        output[f'correct_{class_label}'] = int(cm[i, i])
        output[f'recall_{class_label}'] = recalls[i]
    return (output, cm)


def archived_block_draws(table, count):
    rng = np.random.default_rng(20261129)
    groups = []
    for _, plot in table.groupby('field_plot', sort=True):
        groups.append([v.index.to_numpy() for _, v in plot.groupby('block', sort=True)])
    draws = []
    for _ in range(count):
        parts = []
        for blocks in groups:
            parts.extend((blocks[j] for j in rng.integers(0, len(blocks), len(blocks))))
        idx = np.concatenate(parts)
        if set(table.field_class.iloc[idx]) == set(table.field_class):
            draws.append(idx)
    return draws


def target_matrix(table, specifications, tmax):
    values = []
    for base, end_year, start_year in specifications:
        if end_year != 2026 or start_year is not None:
            raise ValueError('This configuration requires historical campaigns and cannot be transferred to a single-campaign target.')
        if base in ['TcTmax', 'Tp75Tmax']:
            source = 'T_median_2026' if base == 'TcTmax' else 'T_p75_2026'
            value = pd.to_numeric(table[source], errors='coerce') - tmax
        else:
            value = pd.to_numeric(table[f'{base}_2026'], errors='coerce')
        values.append(value.to_numpy(float))
    x = np.column_stack(values)
    if not np.isfinite(x).all():
        raise ValueError('Review missing or non-finite predictors before external evaluation.')
    return x


def predict_ensemble(package, x):
    result = []
    for model in package['models']:
        probs = np.zeros((len(x), 4))
        raw = model.predict_proba(x)
        for j, class_label in enumerate(model.classes_):
            probs[:, int(np.where(CLASSES == class_label)[0][0])] = raw[:, j]
        result.append(probs)
    mean = np.mean(result, axis=0)
    return (CLASSES[mean.argmax(axis=1)], mean, result)
