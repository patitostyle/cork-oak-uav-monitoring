"""Final occupied-block bootstrap kernels, without model refitting.

Do not anonymise identifiers or translate coordinates before exact reproduction:
identifiers, labels, ordering and the projected grid enter the archived seed design.
"""
import zlib
import numpy as np
import pandas as pd
CLASSES = np.array(['D','C','B','A'])
ENCODE = {label:index for index,label in enumerate(CLASSES)}
def ident(s):
    return s.fillna('').astype(str).str.strip().str.replace('\\.0$', '', regex=True)


def read(p):
    return pd.read_csv(p, encoding='utf-8-sig', dtype={'tree_id': str, 'plot': str, 'field_plot': str})


def normalise(d):
    d = d.rename(columns={'training_cohort': 'cohort', 'field_plot': 'plot'}).copy()
    for c in ['tree_id', 'plot', 'cohort', 'configuration', 'observed', 'predicted']:
        if c not in d:
            raise ValueError('Missing column ' + c)
        d[c] = ident(d[c])
    d['observed'] = d['observed'].str.upper()
    d['predicted'] = d.predicted.str.upper()
    if not d['observed'].isin(CLASSES).all() or not d.predicted.isin(CLASSES).all():
        raise ValueError('Categories must be D, C, B or A.')
    if 'algorithm' not in d:
        d['algorithm'] = np.where(d.configuration.str.startswith('RF'), 'RF', np.where(d.configuration.str.startswith('DT'), 'DT', 'BASELINE'))
    if d.duplicated(['cohort', 'algorithm', 'configuration', 'tree_id']).any():
        raise ValueError('Duplicate predictions for an individual and configuration.')
    return d


def stats(c):
    c = np.asarray(c, float)
    n = c.sum(axis=(-2, -1))
    rows = c.sum(axis=-1)
    cols = c.sum(axis=-2)
    diag = np.diagonal(c, axis1=-2, axis2=-1)
    rec = np.divide(diag, rows, out=np.full_like(rows, np.nan), where=rows > 0)
    distance = np.abs(np.arange(4)[:, None] - np.arange(4)[None, :])
    weights = distance ** 2 / 9
    expected = rows[..., :, None] * cols[..., None, :] / n[..., None, None]
    den = (expected * weights).sum(axis=(-2, -1))
    num = (c * weights).sum(axis=(-2, -1))
    ratio = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    result = {'accuracy': diag.sum(axis=-1) / n, 'macro_recall': np.nanmean(rec, axis=-1), 'quadratic_kappa': 1 - ratio, 'ordinal_error': (c * distance).sum(axis=(-2, -1)) / n}
    for i, cl in enumerate(CLASSES):
        result['recall_' + cl] = rec[..., i]
    return result


def cm(y, p):
    return np.bincount(y * 4 + p, minlength=16).reshape(4, 4)


def population(d, coords):
    if (d.groupby('tree_id')['observed'].nunique() > 1).any() or (d.groupby('tree_id')['plot'].nunique() > 1).any():
        raise ValueError('Reference or plot assignments differ between configurations.')
    ref = d[['tree_id', 'plot', 'observed']].drop_duplicates().sort_values('tree_id').reset_index(drop=True)
    check = coords[['tree_id', 'plot', 'x', 'y']].rename(columns={'plot': 'coordinate_plot'})
    ref = ref.merge(check, on='tree_id', how='left', validate='one_to_one')
    if ref[['x', 'y']].isna().any().any():
        raise ValueError('Missing coordinates for: ' + ', '.join(ref.loc[ref.x.isna(), 'tree_id']))
    if not ref['plot'].eq(ref.coordinate_plot).all():
        raise ValueError('Plot assignments differ between coordinates and predictions.')
    ref['ycode'] = ref['observed'].map(ENCODE).astype(int)
    return ref


def block_design(ref, size, ox, oy):
    bx = np.floor((ref.x - ox * size) / size).astype(int).astype(str)
    by = np.floor((ref.y - oy * size) / size).astype(int).astype(str)
    labels = ref['plot'] + '_' + bx + '_' + by
    codes, names = pd.factorize(labels, sort=True)
    groups = []
    records = []
    for plot, g in ref.assign(block=labels, code=codes).groupby('plot'):
        ids = np.unique(g.code)
        groups.append(ids)
        members = g.groupby('block').size()
        records.append(dict(plot=plot, n_trees=len(g), n_plot_blocks=len(ids), min_trees_per_block=int(members.min()), max_trees_per_block=int(members.max())))
    return (codes, names, groups, records)


def sample_weights(ref, codes, groups, size, ox, oy, args):
    G = int(codes.max() + 1)
    class_counts = np.zeros((G, 4), int)
    np.add.at(class_counts, (codes, ref.ycode.to_numpy()), 1)
    required = class_counts.sum(axis=0) > 0
    signature = '|'.join(ref.tree_id + '=' + ref['observed'])
    seq = np.random.SeedSequence([args.seed, size, round(ox * 100), round(oy * 100), zlib.crc32(signature.encode('utf-8'))])
    rng = np.random.default_rng(seq)
    accepted = []
    total = 0
    good = 0
    while good < args.bootstrap:
        batch = min(max(args.bootstrap - good, 100), args.bootstrap)
        w = np.zeros((batch, G), int)
        for ids in groups:
            w[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=batch)
        counts = w @ class_counts
        valid = (counts[:, required] > 0).all(axis=1)
        accepted.append(w[valid])
        good += int(valid.sum())
        total += batch
        if total > args.bootstrap * 100:
            raise ValueError('Too many replicates lack a reference class; review the blocks and class distribution.')
    weights = np.concatenate(accepted, axis=0)[:args.bootstrap]
    return (weights, dict(valid_replicate_fraction=good / total, generated_replicates=total, generated_valid_replicates=good, used_replicates=args.bootstrap, condition='Each replicate must retain all classes present in the original evaluation sample.'))


def aligned_predictions(d, ref):
    predictions = {}
    for (algo, key), g in d.groupby(['algorithm', 'configuration']):
        if set(g.tree_id) != set(ref.tree_id):
            raise ValueError(f'Configurations use different evaluation samples: {algo}/{key}')
        p = g.set_index('tree_id').reindex(ref.tree_id)
        if not np.array_equal(p['observed'].to_numpy(), ref['observed'].to_numpy()):
            raise ValueError('Reference labels differ after identifier alignment.')
        predictions[algo, key] = p.predicted.map(ENCODE).to_numpy(int)
    return predictions


def point_and_boot(y, p, codes, weights):
    G = weights.shape[1]
    block_cm = np.bincount(codes * 16 + y * 4 + p, minlength=G * 16).reshape(G, 16)
    bootstrap_cm = (weights @ block_cm).reshape(len(weights), 4, 4)
    point = {k: float(v) for k, v in stats(cm(y, p)).items()}
    return (point, stats(bootstrap_cm))


def comparisons(keys, configured):
    pairs = []
    if configured is not None:
        for r in configured.itertuples():
            if (r.algorithm, r.base) in keys and (r.algorithm, r.new) in keys:
                pairs.append((r.algorithm, r.base, r.new, r.contrast))
    return list(dict.fromkeys(pairs))
