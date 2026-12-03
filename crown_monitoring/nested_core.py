"""Original final-analysis kernels with English names and unchanged operations.

Predictor and parameter enumeration order, imputation, class weights and seed
handling are inherited from the archived implementation. No work occurs on import.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
CLASSES = np.array(['D', 'C', 'B', 'A'])
INDICES = ['NDVI','NDRE','NIRv','GNDVI','CIre','SAVI','EVI2','RVI','GRVI']
RGB = ['RGB_R_mean_2026','RGB_GCC_mean_2026','RGB_GCC_iqr_2026']
def say(message):
    print(message, flush=True)
def write(data, path):
    pd.DataFrame(data).to_csv(path, index=False, encoding='utf-8-sig')
def number(s):
    return pd.to_numeric(s.astype(str).str.replace(',', '.', regex=False), errors='coerce')


def ident(s):
    return s.fillna('').astype(str).str.strip().str.replace('\\.0$', '', regex=True)


def configurations():
    configs = {}
    roots = {}
    pairs = []
    optical = [('RGB', RGB)] + [(i, [i + '_mean_2026'] + RGB) for i in INDICES] + [('NDRE_EVI2', ['NDRE_mean_2026', 'EVI2_mean_2026'] + RGB)]
    for name, cols in optical:
        root = 'OPT_' + name
        roots[root] = cols
        configs[root] = dict(cols=cols, root=root, family='optical', order=1)
        for suffix, thermal in [('TcRef', 'TcRef_2026'), ('T75Ref', 'T75Ref_2026')]:
            key = root + '_' + suffix
            configs[key] = dict(cols=cols + [thermal], root=root, family='optical_thermal', order=1)
            pairs.append((root, key, 'thermal'))
    spectral = [i + '_mean_2026' for i in ['NIRv', 'CIre', 'RVI']]
    root = 'HIST_1'
    roots[root] = spectral
    for n in [1, 2, 3]:
        cols = spectral.copy()
        temp = ['TcRef_2026']
        if n >= 2:
            cols += [f'delta_{i}_mean_2025_2026' for i in ['NIRv', 'CIre', 'RVI']]
            temp += ['delta_TcRef_2025_2026']
        if n >= 3:
            cols += [f'delta_{i}_mean_2024_2025' for i in ['NIRv', 'CIre', 'RVI']]
            temp += ['delta_TcRef_2024_2025']
        configs[f'HIST_{n}'] = dict(cols=cols, root=root, family='history', order=n)
        configs[f'HIST_{n}_THERM'] = dict(cols=cols + temp, root=root, family='history_thermal', order=n)
        pairs.append((f'HIST_{n}', f'HIST_{n}_THERM', 'thermal_history'))
    for suffix in ['', '_THERM']:
        pairs.extend([(f'HIST_1{suffix}', f'HIST_2{suffix}', 'history'), (f'HIST_2{suffix}', f'HIST_3{suffix}', 'history')])
    return (configs, roots, pairs)


def matrix(d, configs, out):
    d = d.copy()
    for base in [i + '_mean' for i in ['NIRv', 'CIre', 'RVI']] + ['TcRef']:
        for y1, y2 in [(2025, 2026), (2024, 2025)]:
            d[f'delta_{base}_{y1}_{y2}'] = number(d[f'{base}_{y2}']) - number(d[f'{base}_{y1}'])
    keys = list(dict.fromkeys((c for cfg in configs.values() for c in cfg['cols'])))
    missing = set(keys) - set(d)
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(sorted(missing)))
    d[keys] = d[keys].apply(number).replace([np.inf, -np.inf], np.nan)
    write([dict(column=c, n_missing=int(d[c].isna().sum())) for c in keys], out / 'Missing_values.csv')
    return d


def proba(model, x):
    p = np.zeros((len(x), 4))
    p[:, model.classes_.astype(int)] = model.predict_proba(x)
    return p


def fit(algo, x, y, param, seed, args):
    if np.isnan(x).all(axis=0).any():
        raise ValueError('A training predictor is entirely missing and cannot be imputed.')
    if algo == 'RF':
        model = RandomForestClassifier(n_estimators=args.n_trees, max_features='sqrt', class_weight='balanced_subsample', random_state=seed, n_jobs=args.jobs, **param)
    else:
        model = DecisionTreeClassifier(class_weight='balanced', random_state=seed, **param)
    return Pipeline([('imputer', SimpleImputer(strategy='median')), ('model', model)]).fit(x, y)


def ensemble(algo, x, y, z, param, args):
    pp = np.zeros((len(z), 4))
    models = []
    for seed in args.seeds:
        model = fit(algo, x, y, param, seed, args)
        pp += proba(model, z)
        models.append(model)
    return (pp / len(args.seeds), models)


def stats(c):
    c = np.asarray(c, float)
    n = c.sum(axis=(-2, -1))
    rows = c.sum(axis=-1)
    cols = c.sum(axis=-2)
    diag = np.diagonal(c, axis1=-2, axis2=-1)
    rec = np.divide(diag, rows, out=np.full_like(rows, np.nan), where=rows > 0)
    w = (np.arange(4)[:, None] - np.arange(4)[None, :]) ** 2 / 9
    expected = rows[..., :, None] * cols[..., None, :] / n[..., None, None]
    den = (expected * w).sum(axis=(-2, -1))
    num = (c * w).sum(axis=(-2, -1))
    kap = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    return {'accuracy': diag.sum(axis=-1) / n, 'macro_recall': np.nanmean(rec, axis=-1), 'quadratic_kappa': 1 - kap, 'ordinal_error': (c * np.abs(np.arange(4)[:, None] - np.arange(4)[None, :])).sum(axis=(-2, -1)) / n}


def cm(y, p):
    return np.bincount(y * 4 + p, minlength=16).reshape(4, 4)


def score(y, p):
    return float(stats(cm(y, p))['macro_recall'])


def inner_predictions(algo, x, y, plots, param, args):
    pp = np.zeros((len(y), 4))
    for plot in sorted(set(plots)):
        train = plots != plot
        test = ~train
        m = fit(algo, x[train], y[train], param, args.seeds[0], args)
        pp[test] = proba(m, x[test])
    return pp


def select_train(d, configs, roots, algo, args):
    y = pd.Categorical(d.label, categories=CLASSES).codes
    plots = d['plot'].to_numpy()
    params = {}
    scores = {}
    records = []
    depths = [3, 4] if algo == 'RF' else [2, 3]
    grid = [dict(max_depth=depth, min_samples_leaf=leaf) for depth in depths for leaf in [3, 5]]
    for pos, (root, cols) in enumerate(roots.items(), 1):
        x = d[cols].to_numpy(float)
        best = None
        for param in grid:
            value = score(y, inner_predictions(algo, x, y, plots, param, args).argmax(axis=1))
            records.append(dict(root=root, config=root, parameters=json.dumps(param), inner_recall=value))
            if best is None or value > best[0] + 1e-12:
                best = (value, param)
        scores[root] = best[0]
        params[root] = best[1]
        if pos % 3 == 0:
            say(f'    Inner selection: {pos}/{len(roots)} families')
    for key, cfg in configs.items():
        if key in scores:
            continue
        param = params[cfg['root']]
        x = d[cfg['cols']].to_numpy(float)
        value = score(y, inner_predictions(algo, x, y, plots, param, args).argmax(axis=1))
        scores[key] = value
        records.append(dict(root=cfg['root'], config=key, parameters=json.dumps(param), inner_recall=value))

    def best(family):
        keys = [k for k, c in configs.items() if c['family'] in family]
        return sorted(keys, key=lambda k: (-scores[k], len(configs[k]['cols']), k))[0]
    opt = best(['optical'])
    selected = {'SEL_OPT': opt, 'SEL_OPT_TcRef': opt + '_TcRef', 'SEL_OPT_T75Ref': opt + '_T75Ref', 'SEL_OPT_THERM': best(['optical_thermal']), 'SEL_HISTORY': best(['history']), 'SEL_HISTORY_THERM': best(['history_thermal']), 'SEL_GLOBAL': best(['optical', 'optical_thermal', 'history', 'history_thermal'])}
    return (params, selected, records)


def boot_source(d, B):
    rng = np.random.default_rng(20261201)
    groups = [np.array(ix) for ix in d.reset_index(drop=True).groupby(['plot', 'label']).indices.values()]
    return np.concatenate([rng.choice(ix, size=(B, len(ix)), replace=True) for ix in groups], axis=1)


def boot_target(d, B, size):
    rng = np.random.default_rng(20261201 + size)
    s = d.copy()
    s['block'] = s['field_plot'] + '_' + np.floor(s.x / size).astype(int).astype(str) + '_' + np.floor(s.y / size).astype(int).astype(str)
    groups = []
    for _, g in s.groupby('field_plot'):
        groups.append([np.asarray(ix) for ix in g.groupby('block').groups.values()])
    required = set(s.ycode)
    draws = []
    tries = 0
    while len(draws) < B and tries < B * 30:
        tries += 1
        ix = np.concatenate([np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]) for blocks in groups])
        if set(s.ycode.iloc[ix]) == required:
            draws.append(ix)
    if len(draws) < B:
        raise ValueError('Insufficient spatial replicates retain all observed classes.')
    return (draws, int(s.block.nunique()), tries - B)


def boot_scores(y, p, draws):
    if isinstance(draws, np.ndarray):
        B = len(draws)
        code = np.arange(B)[:, None] * 16 + y[draws] * 4 + p[draws]
        return stats(np.bincount(code.ravel(), minlength=B * 16).reshape(B, 4, 4))
    return stats(np.stack([cm(y[ix], p[ix]) for ix in draws]))


def metrics(y, p, draws):
    c = cm(y, p)
    s = {k: float(v) for k, v in stats(c).items()}
    boots = boot_scores(y, p, draws)
    for k, v in boots.items():
        s[k + '_ci95_lower'], s[k + '_ci95_upper'] = [float(t) for t in np.nanpercentile(v, [2.5, 97.5])]
    s.update(n=len(y), correct=int(np.trace(c)), false_A=int(c[:3, 3].sum()))
    for j, label in enumerate(CLASSES):
        s['n_' + label] = int(c[j].sum())
        s['correct_' + label] = int(c[j, j])
        s['recall_' + label] = float(c[j, j] / c[j].sum()) if c[j].sum() else np.nan
    return (s, boots)
