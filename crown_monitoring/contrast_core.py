"""Additional paired classifier contrasts with their original seed construction."""
import zlib
import numpy as np
import pandas as pd
CLASSES = ['D','C','B','A']
ENCODE = {label:index for index,label in enumerate(CLASSES)}
def ident(s):
    return s.fillna('').astype(str).str.strip().str.replace('\\.0$', '', regex=True)


def statistics(matrix):
    c = np.asarray(matrix, float)
    n = c.sum(axis=(-2, -1))
    rows = c.sum(axis=-1)
    cols = c.sum(axis=-2)
    diag = np.diagonal(c, axis1=-2, axis2=-1)
    rec = np.divide(diag, rows, out=np.full_like(rows, np.nan), where=rows > 0)
    distance = np.abs(np.arange(4)[:, None] - np.arange(4)[None, :])
    w = distance ** 2 / 9
    expected = rows[..., :, None] * cols[..., None, :] / n[..., None, None]
    den = (expected * w).sum(axis=(-2, -1))
    num = (c * w).sum(axis=(-2, -1))
    ratio = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    return {'macro_recall': np.nanmean(rec, axis=-1), 'accuracy': diag.sum(axis=-1) / n, 'quadratic_kappa': 1 - ratio, 'ordinal_error': (c * distance).sum(axis=(-2, -1)) / n}


def weights_for(ref, size, ox, oy, args):
    labels = ref['plot'] + '_' + np.floor((ref.x - ox * size) / size).astype(int).astype(str) + '_' + np.floor((ref.y - oy * size) / size).astype(int).astype(str)
    codes, names = pd.factorize(labels, sort=True)
    groups = [np.unique(codes[g.index]) for _, g in ref.groupby('plot')]
    class_counts = np.zeros((len(names), 4), int)
    np.add.at(class_counts, (codes, ref['observed'].map(ENCODE).to_numpy()), 1)
    required = class_counts.sum(axis=0) > 0
    signature = '|'.join(ref.tree_id + '=' + ref['observed'])
    seed = np.random.SeedSequence([args.seed, size, round(ox * 100), round(oy * 100), zlib.crc32(signature.encode('utf-8'))])
    rng = np.random.default_rng(seed)
    accepted = []
    good = total = 0
    while good < args.bootstrap:
        batch = min(max(args.bootstrap - good, 100), args.bootstrap)
        w = np.zeros((batch, len(names)), int)
        for g in groups:
            w[:, g] = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=batch)
        valid = ((w @ class_counts)[:, required] > 0).all(axis=1)
        accepted.append(w[valid])
        good += int(valid.sum())
        total += batch
        if total > 100 * args.bootstrap:
            raise ValueError('Too many replicates lacking a reference category.')
    return (codes, np.concatenate(accepted)[:args.bootstrap], dict(n_blocks=len(names), min_plot_blocks=min(map(len, groups)), accepted_fraction=good / total, used_replicates=args.bootstrap))


def population(predictions, coords):
    p = predictions.copy()
    coords = coords.copy()
    p['tree_id'] = ident(p.tree_id)
    p['plot'] = ident(p['plot'])
    coords['tree_id'] = ident(coords.tree_id)
    coords['plot'] = ident(coords['plot'])
    if p.groupby('tree_id')['observed'].nunique().max() != 1 or p.groupby('tree_id')['plot'].nunique().max() != 1:
        raise ValueError('Inconsistent reference or plot assignments.')
    ref = p[['tree_id', 'plot', 'observed']].drop_duplicates().sort_values('tree_id').reset_index(drop=True)
    ref = ref.merge(coords[['tree_id', 'plot', 'x', 'y']].rename(columns={'plot': 'coordinate_plot'}), on='tree_id', how='left', validate='one_to_one')
    if ref[['x', 'y']].isna().any().any() or not ref['plot'].eq(ref.coordinate_plot).all():
        raise ValueError('Missing or inconsistent coordinates.')
    return (p, ref)


def run_population(name, predictions, coords, pairs, args, out):
    predictions, ref = population(predictions, coords)
    y = ref['observed'].map(ENCODE).to_numpy()
    needed = sorted(set((a for _, a, b in pairs)) | set((b for _, a, b in pairs)))
    aligned = {}
    for model in needed:
        g = predictions[predictions.model == model]
        if len(g) != len(ref) or set(g.tree_id) != set(ref.tree_id) or g.tree_id.duplicated().any():
            raise ValueError('Model has a different evaluation sample: ' + model)
        g = g.set_index('tree_id').reindex(ref.tree_id)
        if not np.array_equal(g['observed'], ref['observed']):
            raise ValueError('Reference mismatch.')
        if not g.predicted.isin(CLASSES).all():
            raise ValueError('Unknown predicted category.')
        aligned[model] = g.predicted.map(ENCODE).to_numpy(int)
    results = []
    sampling = []
    for size in args.blocks:
        for ox, oy in [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)]:
            codes, w, info = weights_for(ref, size, ox, oy, args)
            common = dict(evaluation=name, block_m=size, origin_x=ox, origin_y=oy, primary=size == 30 and ox == 0 and (oy == 0), n=len(ref))
            sampling.append(dict(**common, **info))
            cache = {}
            for model, p in aligned.items():
                blocks = np.bincount(codes * 16 + y * 4 + p, minlength=w.shape[1] * 16).reshape(w.shape[1], 16)
                boot = statistics((w @ blocks).reshape(len(w), 4, 4))
                point = statistics(np.bincount(y * 4 + p, minlength=16).reshape(4, 4))
                cache[model] = (point, boot)
            for label, a, b in pairs:
                point_a, boot_a = cache[a]
                point_b, boot_b = cache[b]
                r = dict(**common, contrast=label, model_A=a, model_B=b, definition='B minus A')
                for metric in point_a:
                    delta = boot_b[metric] - boot_a[metric]
                    finite = np.isfinite(delta)
                    r['delta_' + metric] = float(point_b[metric] - point_a[metric])
                    ci = np.percentile(delta[finite], [2.5, 97.5]) if finite.any() else [np.nan, np.nan]
                    r['delta_' + metric + '_ci95_lower'], r['delta_' + metric + '_ci95_upper'] = map(float, ci)
                r.update(delta_macro_recall_pp=100 * r['delta_macro_recall'], ci95_lower_pp=100 * r['delta_macro_recall_ci95_lower'], ci95_upper_pp=100 * r['delta_macro_recall_ci95_upper'])
                results.append(r)
            print(f"{name}: {size} m, origin {ox},{oy}, {info['n_blocks']} blocks", flush=True)
            if info['min_plot_blocks'] < 2:
                print('Warning: at least one plot has only one occupied block.', flush=True)
    return (results, sampling)
