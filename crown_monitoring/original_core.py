"""Kernels of the original source-only transfer analysis, not the later nested run.

RF depth/leaf settings are fixed at 4/3. Decision-tree settings are selected on
source plots. Class labels are strings here, unlike the integer-coded nested run;
this distinction also affects tied class-support maxima and is retained.
"""
import itertools
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
CLASSES = ['D','C','B','A']
def feature_specifications(indices=(), extras=(), campaigns=1):
    bases = [f'{i}_mean' for i in indices] + list(extras)
    specifications = [(b, 2026, None) for b in bases]
    if campaigns >= 2:
        specifications += [(b, 2026, 2025) for b in bases]
    if campaigns == 3:
        specifications += [(b, 2025, 2024) for b in bases]
    return specifications


def to_numeric(series):
    return pd.to_numeric(series.astype(str).str.replace(',', '.', regex=False), errors='coerce')


def design_matrix(data, specs):
    vectors, names = ([], [])
    for base, end_year, start_year in specs:
        value = data[f'{base}_{end_year}'].to_numpy(float)
        name = f'{base}_{end_year}'
        if start_year is not None:
            value = value - data[f'{base}_{start_year}'].to_numpy(float)
            name = f'delta_{base}_{start_year}_{end_year}'
        vectors.append(value)
        names.append(name)
    return (np.column_stack(vectors), names)


def model(kind, seed, n_trees, parameters=None):
    if kind == 'rf':
        estimator = RandomForestClassifier(n_estimators=n_trees, max_depth=4, min_samples_leaf=3, max_features='sqrt', class_weight='balanced_subsample', random_state=seed, n_jobs=-1)
    elif kind == 'dummy':
        estimator = DummyClassifier(strategy='prior')
    else:
        options = parameters or {'max_depth': 1, 'min_samples_leaf': 5}
        estimator = DecisionTreeClassifier(class_weight='balanced', random_state=seed, **options)
    return Pipeline([('imputer', SimpleImputer(strategy='median')), ('model', estimator)])


def fit_model(kind, x, y, seed, n_trees, parameters=None):
    if np.isnan(x).all(axis=0).any():
        raise ValueError('A predictor is entirely missing in a training partition.')
    return model(kind, seed, n_trees, parameters).fit(x, y)


def class_probabilities(estimator, x):
    values = np.zeros((len(x), 4))
    for j, class_label in enumerate(estimator.classes_):
        values[:, CLASSES.index(class_label)] = estimator.predict_proba(x)[:, j]
    return values


def classification_metrics(y, pred):
    codes = {c: i for i, c in enumerate(CLASSES)}
    yi = np.array([codes[c] for c in y])
    pi = np.array([codes[c] for c in pred])
    cm = np.bincount(4 * yi + pi, minlength=16).reshape(4, 4)
    support = cm.sum(axis=1)
    present = support > 0
    recall = np.divide(cm.diagonal(), support, out=np.full(4, np.nan), where=present)
    weights = (np.arange(4)[:, None] - np.arange(4)[None, :]) ** 2 / 9
    expected = np.outer(support, cm.sum(axis=0)) / len(y)
    denominator = (weights * expected).sum()
    result = dict(n=len(y), correct=int(np.trace(cm)), accuracy=np.trace(cm) / len(y), macro_recall=np.nanmean(recall), quadratic_kappa=1 - (weights * cm).sum() / denominator if denominator else np.nan, ordinal_error=np.mean(np.abs(yi - pi)))
    for j, class_label in enumerate(CLASSES):
        result[f'recall_{class_label}'] = recall[j]
        result[f'n_{class_label}'] = int(support[j])
        result[f'correct_{class_label}'] = int(cm[j, j])
    result['false_A'] = int(cm[:, 3].sum() - cm[3, 3])
    return result


def select_tree_parameters(x, y, groups, n_trees):
    results = []
    for depth, minimum in itertools.product([2, 3], [3, 5]):
        parameters = dict(max_depth=depth, min_samples_leaf=minimum)
        pred = np.empty(len(y), dtype='<U1')
        for plot in np.unique(groups):
            train, test = (groups != plot, groups == plot)
            est = fit_model('rules', x[train], y[train], 42, n_trees, parameters)
            pred[test] = est.predict(x[test])
        results.append((classification_metrics(y, pred)['macro_recall'], parameters))
    return max(results, key=lambda r: r[0])[1]


def evaluate(data, name, kind, specs, seeds, args, directory):
    x, names = design_matrix(data, specs)
    y = data.label.to_numpy()
    groups = data['plot'].to_numpy()
    probs = np.zeros((len(seeds), len(data), 4))
    rules = []
    for plot in sorted(set(groups)):
        train, test = (groups != plot, groups == plot)
        parameters = select_tree_parameters(x[train], y[train], groups[train], args.n_trees) if kind == 'rules' else None
        for s, seed in enumerate(seeds):
            est = fit_model(kind, x[train], y[train], seed, args.n_trees, parameters)
            probs[s, test] = class_probabilities(est, x[test])
            if s == 0 and kind in ('rules', 'threshold'):
                rules.append(f'HELD-OUT PLOT {plot}\n' + export_text(est[-1], feature_names=names, decimals=5))
        print(f'  {name}: plot {plot} completed', flush=True)
    if rules:
        (directory / f'Rules_OOF_{name}.txt').write_text('\n\n'.join(rules), encoding='utf-8')
    return (probs, names)
