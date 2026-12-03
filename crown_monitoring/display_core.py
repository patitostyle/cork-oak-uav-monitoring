"""Manuscript display functions recovered from the final archived scripts.

Only supplied private predictions and measurements are used. No models are fitted,
no bootstrap draws are generated, and no scientific values are embedded here.
"""
from __future__ import annotations
import hashlib
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from .io import read_table
FEATURES = [('NDRE_mean_2026','NDRE'),('EVI2_mean_2026','EVI2'),
    ('RGB_R_mean_2026','Red reflectance'),('RGB_GCC_mean_2026','GCC'),('RGB_GCC_iqr_2026','GCC IQR')]
INDICES=['NDVI','NDRE','NIRv','GNDVI','CIre','SAVI','EVI2','RVI','GRVI']
YEARS=[2024,2025,2026]
CLASSES=['D','C','B','A']
COLOURS=dict(D='#0072B2',C='#009E73',B='#E69F00',A='#D55E00')
MARKERS=dict(D='o',C='s',B='^',A='D')


def styles():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.linewidth': 0.65, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})

def save(fig, path):
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(path.with_suffix('.' + ext), dpi=600)
    plt.close(fig)

def ci(r, key='macro_recall'):
    return f"{100 * r[key]:.2f} [{100 * r[key + '_ci95_lower']:.2f}, {100 * r[key + '_ci95_upper']:.2f}]"

def optical_table(metrics, out):
    m = metrics[(metrics.evaluation == 'Source_OOF') & (metrics.cohort == 'primary_72')]
    configs = [('OPT_RGB', 'RGB alone')] + [('OPT_' + i, i + ' + RGB') for i in INDICES] + [('OPT_NDRE_EVI2', 'NDRE + EVI2 + RGB')]
    rows = []
    values = []

    def row(config, label):
        pair = []
        for algo in ['RF', 'DT']:
            d = m[(m.algorithm == algo) & (m.configuration == config)]
            if len(d) != 1:
                raise ValueError(f'Expected one result: {algo}/{config}')
            r = d.iloc[0]
            values.append(r.to_dict())
            pair += [f'{int(r.correct)}/{int(r.n)}', ci(r)]
        return label + ' & ' + ' & '.join(pair) + ' \\\\'
    for config, label in configs:
        rows.append(row(config, label))
    head = "\\begin{table}[tbp]\n\\centering\n\\caption{Classification of the 72 Alcu\\'escar crowns with original labels using 2026 optical predictors. RF: random forest; DT: decision tree. Correct predictions and macro recall are pooled across outer reserved plots. Brackets give 95\\% spatial-block bootstrap intervals from the 30-m reference grid. Fixed configurations were examined during the exploratory analysis; their rankings are descriptive. Their hyperparameters were selected within each outer training partition. The nested-selection row additionally selects the optical configuration within training. RGB denotes mean red reflectance, mean green chromatic coordinate and its interquartile range}\n\\label{tab:within_site_optical}\n\\small\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\nOptical inputs & \\shortstack{RF\\\\correct} & \\shortstack{RF macro recall (\\%)\\\\{[95\\% CI]}} & \\shortstack{DT\\\\correct} & \\shortstack{DT macro recall (\\%)\\\\{[95\\% CI]}} \\\\\n\\midrule\n\\multicolumn{5}{l}{\\textit{Fixed optical configurations}} \\\\\n"
    text = head + '\n'.join(rows) + '\n' + '\\midrule' + '\n' + row('SEL_OPT', 'Nested optical selection') + '\n' + row('DUMMY_prior', 'Training-prior baseline') + '\n' + '\\bottomrule\n\\end{tabular}\n\\end{table}\n'
    (out / 'optical_performance.tex').write_text(text, encoding='utf-8')
    pd.DataFrame(values).to_csv(out / 'optical_performance.csv', index=False, encoding='utf-8-sig')

def external_table(metrics, local, out, constant_accuracy, constant_macro):
    source = metrics[(metrics.evaluation == 'Target_original_transfer') & (metrics.cohort == 'primary_72')]
    rows = []
    values = []
    for config, indices in [('RF_NDRE_RGB', 'NDRE'), ('RF_EVI2_RGB', 'EVI2'), ('RF_NDRE_EVI2_RGB', 'NDRE + EVI2'), ('DT_NDRE_EVI2_RGB', 'NDRE + EVI2')]:
        r = source[source.configuration == config].iloc[0]
        model = 'DT' if config.startswith('DT') else 'RF'
        rows.append(f'Source & {model} & {indices} & {100 * r.accuracy:.2f} & {ci(r)} & {r.quadratic_kappa:.3f} ' + '\\\\')
        values.append(dict(stage='original_transfer', **r.to_dict()))
    for scenario, name in [('Local_other_plot', 'Local'), ('Source_plus_other_plot', 'Mixed')]:
        for config, indices in [('RF_NDRE_RGB', 'NDRE'), ('RF_NDRE_EVI2_RGB', 'NDRE + EVI2')]:
            r = local[(local.scenario == scenario) & (local.configuration == config)].iloc[0]
            rows.append(f"{name} & RF & {indices} & {100 * r.accuracy:.2f} & {ci(r, 'macro_recall_present_classes')} & {r.quadratic_kappa:.3f} " + '\\\\')
            values.append(dict(stage='exploratory_local_mixed', **r.to_dict()))
    rows.append('Constant C & -- & -- & ' + f'{100*constant_accuracy:.2f} & {100*constant_macro:.2f} & 0.000 ' + r'\\')
    text = "\\begin{table}[tbp]\n\\centering\n\\caption{Performance on the 290 Target de Oropesa reference crowns. Every RF or DT input set includes RGB in addition to the indices listed. Source denotes original source-only transfer, local denotes exploratory training on the other Target plot, and mixed additionally includes the 72-crown Alcu\\'escar cohort. Macro recall averages D, C and B; A was absent. Brackets give 95\\% intervals from spatial-block bootstrap resampling within plots using 30-m blocks. Source intervals use the updated bootstrap; local and mixed intervals use their saved paired block resampling. Constant C is a descriptive reference}\n\\label{tab:external_evaluation}\n\\small\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lllrrr@{}}\n\\toprule\nScenario & Model & Indices & \\shortstack{Accuracy\\\\(\\%)} & \\shortstack{Macro recall (\\%)\\\\{[95\\% CI]}} & $\\kappa_w$ \\\\\n\\midrule\n" + '\n'.join(rows) + '\n' + '\\bottomrule\n\\end{tabular}\n\\end{table}\n'
    (out / 'external_performance.tex').write_text(text.replace('Target de Oropesa','Calzada de Oropesa'), encoding='utf-8')
    pd.DataFrame(values).to_csv(out / 'external_performance.csv', index=False, encoding='utf-8-sig')

def figure5(local_predictions, original, out):
    panels = []
    for key, label in [('RF_NDRE_EVI2_RGB', '(a) Direct RF'), ('DT_NDRE_EVI2_RGB', '(b) Direct DT')]:
        z = original[(original.training_cohort == 'primary_72') & (original.configuration == key)]
        panels.append((label, z))
    for scenario, label in [('Local_other_plot', '(c) Local RF'), ('Source_plus_other_plot', '(d) Mixed RF')]:
        z = local_predictions[(local_predictions.configuration == 'RF_NDRE_EVI2_RGB') & (local_predictions.scenario == scenario)]
        panels.append((label, z))
    styles()
    fig, axes = plt.subplots(2, 2, figsize=(7.09, 4.75))
    fig.subplots_adjust(left=0.095, right=0.86, bottom=0.12, top=0.9, hspace=0.66, wspace=0.3)
    records = []
    reference = None
    for ax, (label, z) in zip(axes.flat, panels):
        if len(z) != 290 or z.tree_id.nunique() != 290:
            raise ValueError('Expected 290 unique target crowns.')
        truth = z.set_index('tree_id').observed.sort_index()
        if reference is not None and (not truth.equals(reference)):
            raise ValueError('Target labels differ.')
        reference = truth
        matrix = pd.crosstab(z.observed, z.predicted).reindex(index=['D', 'C', 'B'], columns=['D', 'C', 'B', 'A'], fill_value=0)
        counts = matrix.to_numpy()
        pct = counts / counts.sum(axis=1, keepdims=True) * 100
        im = ax.imshow(pct, cmap='Blues', vmin=0, vmax=100)
        for i in range(3):
            for j in range(4):
                ax.text(j, i, f'{pct[i, j]:.1f}\n({counts[i, j]})', ha='center', va='center', fontsize=8, color='white' if pct[i, j] >= 55 else '#222222')
                records.append(dict(panel=label, observed=['D', 'C', 'B'][i], predicted=['D', 'C', 'B', 'A'][j], n=int(counts[i, j]), percentage=float(pct[i, j])))
        ax.set_xticks(range(4), ['D', 'C', 'B', 'A'])
        ax.set_yticks(range(3), ['D', 'C', 'B'])
        ax.set_xlabel('Predicted class', labelpad=4)
        ax.set_ylabel('Observed class', labelpad=4)
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
        ax.grid(which='minor', color='white', lw=0.8)
        ax.tick_params(which='both', length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.text(0, 1.08, label, transform=ax.transAxes, ha='left', va='bottom', fontweight='bold', fontsize=9)
    cax = fig.add_axes([0.895, 0.255, 0.018, 0.5])
    bar = fig.colorbar(im, cax=cax, ticks=[0, 25, 50, 75, 100])
    bar.set_label('Within-class percentage (%)', fontsize=8)
    bar.ax.tick_params(labelsize=8)
    bar.outline.set_linewidth(0.5)
    save(fig, out / 'fig5')
    pd.DataFrame(records).to_csv(out / 'fig5_values.csv', index=False, encoding='utf-8-sig')

def figure6(source, reference, target, out):
    ref = reference[reference.visual_class_2026.isin(['D', 'C', 'B', 'A'])][['tree_id', 'visual_class_2026']].rename(columns={'visual_class_2026': 'reference_class'})
    source = source.drop(columns=['visual_class_2026']).merge(ref, on='tree_id', validate='one_to_one')
    if len(source) != 72:
        raise ValueError('The source comparison must use the 72 original labels.')
    source = source[source.reference_class.isin(['D', 'C', 'B'])].copy()
    source['site'] = 'Source'
    target = target.rename(columns={'field_class': 'reference_class'}).copy()
    target['site'] = 'Target'
    if len(target) != 290 or not target.reference_class.isin(['D', 'C', 'B']).all():
        raise ValueError('Unexpected target sample.')
    d = pd.concat([source, target], ignore_index=True)
    styles()
    fig = plt.figure(figsize=(7.09, 4.75))
    grid = fig.add_gridspec(2, 6, left=0.085, right=0.985, bottom=0.18, top=0.91, hspace=0.69, wspace=1.5)
    spans = [(0, 0, 2), (0, 2, 4), (0, 4, 6), (1, 1, 3), (1, 3, 5)]
    colours = {'Source': '#0072B2', 'Target': '#D55E00'}
    sites = ['Source', 'Target']
    classes = ['D', 'C', 'B']
    rng = np.random.default_rng(20261201)
    summaries = []
    long = []
    for i, ((column, label), (row, start, end)) in enumerate(zip(FEATURES, spans)):
        ax = fig.add_subplot(grid[row, start:end])
        for k, site in enumerate(sites):
            offset = -0.17 if k == 0 else 0.17
            data = []
            for j, cl in enumerate(classes):
                z = d[(d.site == site) & (d.reference_class == cl)]
                values = pd.to_numeric(z[column], errors='coerce')
                if values.isna().any() or not np.isfinite(values).all():
                    raise ValueError('Non-finite figure input: ' + column)
                data.append(values.to_numpy())
                ax.scatter(j + offset + rng.uniform(-0.045, 0.045, len(values)), values, s=3.5, c=colours[site], alpha=0.2, linewidths=0, zorder=1)
                summaries.append(dict(variable=column, site=site, reference_class=cl, n=len(values), median=float(values.median()), p25=float(values.quantile(0.25)), p75=float(values.quantile(0.75))))
                for tree, v in zip(z.tree_id, values):
                    long.append(dict(tree_id=tree, site=site, reference_class=cl, variable=column, value=float(v)))
            boxes = ax.boxplot(data, positions=np.arange(3) + offset, widths=0.25, patch_artist=True, showfliers=False, manage_ticks=False, medianprops={'color': colours[site], 'linewidth': 1.4}, boxprops={'color': colours[site]}, whiskerprops={'color': colours[site], 'linewidth': 0.7}, capprops={'color': colours[site], 'linewidth': 0.7})
            for box in boxes['boxes']:
                box.set_facecolor(colours[site])
                box.set_alpha(0.22)
        ax.set_xticks(range(3), classes)
        ax.set_xlim(-0.5, 2.5)
        ax.set_xlabel('Visual class', labelpad=4)
        ax.set_ylabel(label + ' (−)', labelpad=4)
        ax.text(0, 1.07, f'({chr(97 + i)})', transform=ax.transAxes, fontweight='bold', ha='left', va='bottom')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#e5e5e5', lw=0.45)
        ax.set_axisbelow(True)
    handles = [Patch(facecolor=colours[s], edgecolor=colours[s], alpha=0.6, label='Alcuéscar (July 2026)' if s == 'Source' else 'Target (November 2026)') for s in sites]
    fig.legend(handles=handles, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 0.025), frameon=False, fontsize=8.5)
    save(fig, out / 'fig6')
    pd.DataFrame(summaries).to_csv(out / 'fig6_summary.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(long).to_csv(out / 'fig6_values.csv', index=False, encoding='utf-8-sig')

def identifiers(s):
    return s.fillna('').astype(str).str.strip().str.replace('\\.0$', '', regex=True)

def trajectories(args):
    # This display uses three indices; the model candidate list remains nine.
    indices = ['NDVI', 'NDRE', 'EVI2']
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    data = read_table(args.input)
    reference = pd.read_csv(args.reference, encoding='utf-8-sig', sep=None, engine='python', dtype={'tree_id': str})
    for frame in [data, reference]:
        frame.columns = frame.columns.str.strip()
        frame['tree_id'] = identifiers(frame.tree_id)
        if frame.tree_id.duplicated().any():
            raise ValueError('Duplicate tree identifiers in an input file.')
    reference['reference_class'] = identifiers(reference.visual_class_2026).str.upper()
    reference = reference[reference.reference_class.isin(CLASSES)][['tree_id', 'reference_class']]
    d = reference.merge(data, on='tree_id', how='left', validate='one_to_one', indicator=True)
    if len(d) != 72 or not d['_merge'].eq('both').all():
        raise ValueError('All 72 original reference crowns must be present.')
    counts = d.reference_class.value_counts()
    if counts.to_dict() != {'D': 23, 'C': 21, 'B': 17, 'A': 11}:
        raise ValueError('Unexpected original class counts; review the reference file.')
    long = []
    for index in indices:
        for year in YEARS:
            key = f'{index}_mean_{year}'
            values = pd.to_numeric(d[key].astype(str).str.replace(',', '.', regex=False), errors='coerce')
            if np.isinf(values).any():
                raise ValueError('Infinite values: ' + key)
            for tree, plot, label, value in zip(d.tree_id, d['plot'], d.reference_class, values):
                long.append(dict(tree_id=tree, plot=plot, reference_class=label, index=index, year=year, value=value))
    long = pd.DataFrame(long)
    summary = long.groupby(['index', 'year', 'reference_class'], sort=False).value.agg(n='count', median='median', p25=lambda x: x.quantile(0.25), p75=lambda x: x.quantile(0.75), minimum='min', maximum='max').reset_index()
    long.to_csv(out / 'fig3_values.csv', index=False, encoding='utf-8-sig')
    summary.to_csv(out / 'fig3_summary.csv', index=False, encoding='utf-8-sig')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.linewidth': 0.65, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(1, 3, figsize=(7.09, 3.08))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.32, top=0.94, wspace=0.37)
    for panel, (ax, index) in enumerate(zip(axes, indices)):
        for label in CLASSES:
            values = long[(long['index'] == index) & (long.reference_class == label)]
            matrix = values.pivot(index='tree_id', columns='year', values='value').reindex(columns=YEARS)
            for _, row in matrix.iterrows():
                ax.plot(YEARS, row.to_numpy(float), color=COLOURS[label], alpha=0.16, lw=0.5, zorder=1)
            medians = summary[(summary['index'] == index) & (summary.reference_class == label)].set_index('year').reindex(YEARS)['median']
            ax.plot(YEARS, medians, color=COLOURS[label], marker=MARKERS[label], lw=1.9, ms=4.5, markeredgecolor='white', markeredgewidth=0.35, zorder=3)
        ax.text(0.02, 1.025, f'({chr(97 + panel)})', transform=ax.transAxes, ha='left', va='bottom', fontweight='bold')
        ax.set_ylabel(index + ' (dimensionless)')
        ax.set_xlabel('Campaign year', labelpad=5)
        ax.set_xticks(YEARS)
        ax.set_xlim(2023.85, 2026.15)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.grid(axis='y', color='#dedede', lw=0.5, zorder=0)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(length=3, width=0.6)
    handles = [Line2D([0], [0], color=COLOURS[c], marker=MARKERS[c], lw=1.9, ms=4.5, label=f'{c} (n = {counts[c]})') for c in CLASSES]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.015), ncol=4, frameon=False, title='Visual severity class in 2026', title_fontsize=8.5, fontsize=8.3, handlelength=2.2, columnspacing=1.5)
    for suffix in ['png', 'pdf', 'svg']:
        fig.savefig(out / f'fig3.{suffix}', dpi=600)
    plt.close(fig)
    metadata = {'input_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.input, args.reference]}, 'cohort': '72 crowns with original single-category labels; revised Excel labels not used', 'class_counts': {c: int(counts[c]) for c in CLASSES}, 'years': YEARS, 'indices': indices, 'imputation': False,  'graphic': 'Thin lines: individual crowns; thick lines: class medians. Lines connect July campaign observations; no annual visual labels are inferred.', 'software': {'python_matplotlib': matplotlib.__version__, 'pandas': pd.__version__, 'numpy': np.__version__}}
    (out / 'fig3_provenance.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(summary.to_string(index=False, float_format=lambda x: f'{x:.6f}'))
    print('\nSaved figure and supporting values to:', out)

def information_contrasts(args):
    d = pd.read_csv(args.input, encoding='utf-8-sig')
    d = d[(d.evaluation == 'Source_OOF') & (d.cohort == 'primary_72') & (d.algorithm == 'RF')]
    comparisons = [[('HIST_1', 'HIST_2', 'Add 2025\n(1 to 2 campaigns)'), ('HIST_2', 'HIST_3', 'Add 2024\n(2 to 3 campaigns)')], [('SEL_OPT', 'SEL_OPT_TcRef', 'Add $T_{\\mathrm{c}}-T_{\\mathrm{air}}$'), ('SEL_OPT', 'SEL_OPT_T75Ref', 'Add $T_{75}-T_{\\mathrm{air}}$')]]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.linewidth': 0.65, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.85), sharex=True)
    fig.subplots_adjust(left=0.195, right=0.985, bottom=0.23, top=0.84, wspace=0.89)
    saved = []
    for ax, pairs, heading, colour, marker in zip(axes, comparisons, ['(a) Temporal history', '(b) Thermal additions'], ['#0072B2', '#D55E00'], ['o', 'D']):
        for y, (base, new, label) in zip([1, 0], pairs):
            g = d[(d.base == base) & (d.new == new)]
            if len(g) != 1:
                raise ValueError(f'Expected one contrast: {base}/{new}')
            r = g.iloc[0]
            point, lo, hi = [float(r[c]) for c in ['delta_macro_recall_pp', 'ci95_lower_pp', 'ci95_upper_pp']]
            if not np.isfinite([point, lo, hi]).all() or not lo <= point <= hi:
                raise ValueError('Check the saved contrast and its interval.')
            ax.hlines(y, lo, hi, color=colour, lw=1.6)
            ax.vlines([lo, hi], y - 0.055, y + 0.055, color=colour, lw=1.1)
            ax.plot(point, y, marker=marker, color=colour, ms=5.5, markeredgecolor='white', markeredgewidth=0.4)
            annotation = f'{point:+.2f} [{lo:+.2f}, {hi:+.2f}]'.replace('-', '−')
            ax.text(5, y + 0.22, annotation, ha='center', va='center', fontsize=7.6, color='#222222')
            saved.append(dict(panel=heading, label=label, **r.to_dict()))
        ax.set_yticks([1, 0], [p[2] for p in pairs])
        ax.set_ylim(-0.45, 1.55)
        ax.set_xlim(-8, 18)
        ax.set_xticks([-5, 0, 5, 10, 15])
        ax.axvline(0, color='#666666', ls=(0, (3, 3)), lw=0.9, zorder=0)
        ax.grid(axis='x', color='#e5e5e5', lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[['left', 'right', 'top']].set_visible(False)
        ax.tick_params(axis='y', length=0, pad=6)
        ax.tick_params(axis='x', length=3, width=0.6)
        ax.text(0, 1.11, heading, transform=ax.transAxes, ha='left', va='bottom', fontsize=9, fontweight='bold')
    fig.supxlabel('Change in macro recall (percentage points)', fontsize=9, y=0.06)
    args.output.mkdir(parents=True, exist_ok=True)
    for suffix in ['png', 'pdf', 'svg']:
        fig.savefig(args.output / f'fig4.{suffix}', dpi=600)
    plt.close(fig)
    pd.DataFrame(saved).to_csv(args.output / 'fig4_values.csv', index=False, encoding='utf-8-sig')
    metadata = {'source': str(args.input), 'sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(), 'population': 'primary_72', 'algorithm': 'RF', 'resampling': '2,000 saved spatial-block bootstrap replicates; 30 m; unshifted origin', 'history_predictors': 'NIRv, CIre, RVI; 2026 levels plus 2026-2025 changes and then 2025-2024 changes', 'thermal_control': 'SEL_OPT: optical configuration selected inside each outer training partition', 'air_reference': 'daily maximum air temperature, not observed flight-hour air temperature', 'new_model_training': False, 'new_bootstrap': False}
    (args.output / 'fig4_provenance.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Saved Figure 4 to:', args.output)

def workflow(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set(xlim=(0, 10), ylim=(0, 10))
    ax.axis('off')
    boxes = [(0.2, 7.8, 4.4, 1.3, 'Alcuescar\nPrimary cohort + label sensitivity'), (5.4, 7.8, 4.4, 1.3, 'Calzada de Oropesa\nFixed external reference'), (0.2, 5.5, 4.4, 1.4, 'Optical, thermal and temporal inputs\nMatched information additions'), (0.2, 3.0, 4.4, 1.5, 'Outer: reserve one source plot\nInner: select on training plots only'), (5.4, 3.0, 4.4, 1.5, 'Fit source-selected optical models\nApply without target-label tuning'), (0.2, 0.4, 4.4, 1.4, 'Pooled held-out predictions\nPaired within-plot resampling'), (5.4, 0.4, 4.4, 1.4, 'External class-specific errors\nSpatial-block resampling')]
    for x, y, w, h, t in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.07', facecolor='#eaf2f8' if x < 5 else '#fff0df', edgecolor='#424b55', linewidth=1))
        ax.text(x + w / 2, y + h / 2, t, ha='center', va='center')
    for a, b in [((2.4, 7.8), (2.4, 6.9)), ((2.4, 5.5), (2.4, 4.5)), ((2.4, 3), (2.4, 1.8)), ((7.6, 7.8), (7.6, 4.5)), ((4.6, 3.75), (5.4, 3.75)), ((7.6, 3), (7.6, 1.8))]:
        ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='->', lw=1.2, color='#424b55'))
    fig.tight_layout()
    fig.savefig(out / 'fig2.pdf', bbox_inches='tight')
    fig.savefig(out / 'fig2.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

def matrix(frame):
    counts = np.zeros((4, 4), dtype=int)
    for observed, predicted in zip(frame.observed, frame.predicted):
        counts[CLASSES.index(observed), CLASSES.index(predicted)] += 1
    return counts


def draw_matrix(ax, frame, title, first=False):
    cm = matrix(frame)
    sizes = cm.sum(axis=1)
    values = np.divide(100.0 * cm, sizes[:, None], out=np.full((4, 4), np.nan), where=sizes[:, None] > 0)
    im = ax.imshow(np.ma.masked_invalid(values), cmap='Blues', vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            label = '--' if not sizes[i] else f'{values[i, j]:.1f}\n({cm[i, j]})'
            ax.text(j, i, label, ha='center', va='center', fontsize=7.4, color='white' if sizes[i] and values[i, j] >= 55 else '#222222')
    ax.set_xticks(range(4), CLASSES)
    ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel('Predicted class', fontsize=8)
    if first:
        ax.set_ylabel('Observed class', fontsize=8)
    ax.set_title(title, fontsize=9, loc='left', pad=7)
    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=0.8)
    ax.tick_params(which='both', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im

def save_fig(fig, dest):
    for suffix in ['pdf', 'png', 'svg']:
        fig.savefig(dest.with_suffix('.' + suffix), dpi=600)
    plt.close(fig)

def parse_trees(text):
    parts = re.split('HELD-OUT PLOT (\\S+)\\s*\\n', text)
    result = {}
    for i in range(1, len(parts), 2):
        plot, body = parts[i:i + 2]
        nodes = {}
        path = []
        for line in body.splitlines():
            pos = line.find('|---')
            if pos < 0:
                continue
            depth = pos // 4
            value = line[pos + 4:].strip()
            if value.startswith('class:'):
                nodes[tuple(path[:depth])] = {'class': value.split(':', 1)[1].strip()}
                continue
            match = re.fullmatch('(.+?)\\s+(<=|>)\\s+([-\\d.]+)', value)
            if not match:
                raise ValueError('Unrecognised archived decision rule: ' + value)
            feature, op, threshold = match.groups()
            if depth == 0:
                path = []
            parent = tuple(path[:depth])
            nodes[parent] = {'feature': feature, 'threshold': threshold}
            path = list(parent) + [0 if op == '<=' else 1]
        result[plot] = nodes
    if set(result) != {'1', '2', '3'}:
        raise ValueError('Three archived outer-partition trees were expected.')
    return result

def draw_trees(trees, dest):
    fig, axes = plt.subplots(3, 1, figsize=(7.09, 8.25))
    fig.subplots_adjust(left=0.025, right=0.985, bottom=0.025, top=0.97, hspace=0.23)
    palette = {'D': '#009E73', 'C': '#0072B2', 'B': '#E69F00', 'A': '#CC79A7'}
    for index, plot in enumerate(['1', '2', '3']):
        ax = axes[index]
        nodes = trees[plot]
        leaves = sorted((k for k, v in nodes.items() if 'class' in v))
        xs = {leaf: j for j, leaf in enumerate(leaves)}

        def x_at(key):
            return float(np.mean([x for k, x in xs.items() if k[:len(key)] == key]))
        for key in sorted(nodes, key=len):
            if key:
                parent = key[:-1]
                x0, x1 = (x_at(parent), x_at(key))
                y0, y1 = (-len(parent), -len(key))
                ax.plot([x0, x1], [y0 - 0.18, y1 + 0.18], color='#666666', lw=0.8, zorder=0)
                ax.text(0.5 * (x0 + x1), 0.5 * (y0 + y1), 'Yes' if key[-1] == 0 else 'No', fontsize=7, ha='center', va='center', bbox=dict(facecolor='white', edgecolor='none', pad=0.5))
            node = nodes[key]
            x, y = (x_at(key), -len(key))
            if 'class' in node:
                label, colour = ('Class ' + node['class'], palette[node['class']])
                ax.text(x, y, label, ha='center', va='center', fontsize=8, bbox=dict(boxstyle='round,pad=.32', fc=colour, ec='none'), color='black' if node['class'] in ['B', 'A'] else 'white')
            else:
                feature = node['feature'].replace('_mean_2026', '').replace('RGB_GCC_iqr_2026', 'GCC IQR').replace('RGB_GCC', 'Mean GCC')
                label = feature + '\n≤ ' + node['threshold']
                ax.text(x, y, label, ha='center', va='center', fontsize=8, bbox=dict(boxstyle='round,pad=.3', fc='#F2F4F6', ec='#777777', lw=0.6))
        ax.set_xlim(-0.48, len(leaves) - 0.52)
        ax.set_ylim(-3.45, 0.55)
        ax.axis('off')
        ax.text(0.01, 1.0, f'({chr(97 + index)}) Held-out plot {plot}', transform=ax.transAxes, ha='left', va='bottom', fontsize=9, fontweight='bold')
    save_fig(fig, dest)
