"""Original source-only transfer and subsequent exploratory local/mixed training."""
from __future__ import annotations
import json
from collections import Counter
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from . import original_core as original
from . import transfer_core as target
from .features import target_with_coordinates
from .io import (load_cohorts, read_table, relative_path, model_arguments,
                 output_directory, save_json, save_table, record_environment)

INPUTS = {
    'RF_NDRE_RGB': ['NDRE_mean_2026', 'RGB_R_mean_2026', 'RGB_GCC_mean_2026', 'RGB_GCC_iqr_2026'],
    'RF_EVI2_RGB': ['EVI2_mean_2026', 'RGB_R_mean_2026', 'RGB_GCC_mean_2026', 'RGB_GCC_iqr_2026'],
    'RF_NDRE_EVI2_RGB': ['NDRE_mean_2026', 'EVI2_mean_2026', 'RGB_R_mean_2026', 'RGB_GCC_mean_2026', 'RGB_GCC_iqr_2026'],
    'DT_NDRE_EVI2_RGB': ['NDRE_mean_2026', 'EVI2_mean_2026', 'RGB_R_mean_2026', 'RGB_GCC_mean_2026', 'RGB_GCC_iqr_2026'],
}


def fixed_source_models(config):
    """Explicitly refit the original transfer specifications, without target labels.

    This optional reproduction step is never run by repository preparation or by
    the transfer-evaluation command. Saved model files remain in ignored storage.
    """
    _, cohorts = load_cohorts(config)
    output = output_directory(config, 'original_models')
    args = model_arguments(config)
    records = []
    for cohort, data in cohorts.items():
        directory = output / cohort
        directory.mkdir()
        for key, columns in INPUTS.items():
            kind = 'rules' if key.startswith('DT') else 'rf'
            specs = [(column.removesuffix('_2026'), 2026, None) for column in columns]
            x, names = original.design_matrix(data, specs)
            y = data.label.to_numpy()
            parameters = original.select_tree_parameters(x, y, data['plot'].to_numpy(), args.n_trees) if kind == 'rules' else None
            support, _ = original.evaluate(data, key, kind, specs, args.seeds, args, directory)
            predictions = np.asarray(original.CLASSES)[support.mean(axis=0).argmax(axis=1)]
            records.append(dict(cohort=cohort, configuration=key, **original.classification_metrics(y, predictions)))
            models = [original.fit_model(kind, x, y, seed, args.n_trees, parameters) for seed in args.seeds]
            joblib.dump(dict(models=models, classes=original.CLASSES, variables=names,
                specifications=specs, cohort=cohort, configuration=key), directory / f'{key}.joblib')
    save_json({'cohorts':list(cohorts), 'seeds':args.seeds, 'n_trees':args.n_trees,
               'model_origin':'Original fixed RF and source-selected DT specifications'}, output/'method.json')
    save_table(records, output/'source_oof_metrics.csv')
    record_environment(config, output, 'original_transfer_source_models')
    return output


def add_reference_blocks(data):
    data = data.copy()
    data['block'] = [f'{plot}_{int(np.floor(x/30))}_{int(np.floor(y/30))}'
                     for plot, x, y in zip(data.field_plot, data.x, data.y)]
    return data


def metric_interval(y, predicted, draws):
    metrics, _ = target.external_metrics(y, predicted)
    boot = [target.external_metrics(y[index], predicted[index])[0] for index in draws]
    for key in ['macro_recall_present_classes', 'accuracy', 'quadratic_kappa']:
        metrics[key+'_ci95_lower'], metrics[key+'_ci95_upper'] = np.nanpercentile([r[key] for r in boot], [2.5, 97.5])
    return metrics


def original_transfer(config):
    """Apply trusted private original models; no model fitting or selection."""
    from sklearn.exceptions import InconsistentVersionWarning
    import warnings
    data = add_reference_blocks(target_with_coordinates(config))
    output = output_directory(config, 'original_transfer')
    directory = relative_path(config['paths']['original_models'])
    method = json.loads((directory/'method.json').read_text(encoding='utf-8'))
    draws = target.archived_block_draws(data, config['bootstrap']['replicates'])
    if not draws:
        raise ValueError('No valid legacy target bootstrap draws.')
    rows, predictions, plot_rows = [], [], []
    y = data.field_class.to_numpy()
    for cohort in method['cohorts']:
        for key in INPUTS:
            with warnings.catch_warnings():
                warnings.simplefilter('error', InconsistentVersionWarning)
                package = joblib.load(directory/cohort/f'{key}.joblib')
            x = target.target_matrix(data, package['specifications'], None)
            predicted, support, _ = target.predict_ensemble(package, x)
            rows.append(dict(training_cohort=cohort, configuration=key, **metric_interval(y, predicted, draws)))
            for plot in sorted(data.field_plot.unique()):
                mask = data.field_plot.eq(plot).to_numpy()
                plot_rows.append(dict(training_cohort=cohort, configuration=key, plot=plot,
                    **target.external_metrics(y[mask], predicted[mask])[0]))
            for i, row in data.iterrows():
                predictions.append(dict(training_cohort=cohort, configuration=key, tree_id=row.tree_id,
                    field_plot=row.field_plot, observed=y[i], predicted=predicted[i], block=row.block,
                    **{f'support_{label}': support[i,j] for j,label in enumerate(target.CLASSES)}))
    save_table(rows, output/'external_metrics.csv')
    save_table(predictions, output/'target_predictions.csv')
    save_table(plot_rows, output/'plot_metrics.csv')
    save_table(data[['tree_id','field_plot','field_class','x','y','block']], output/'blocks_and_classes.csv')
    record_environment(config, output, 'original_transfer_without_target_adjustment')
    return output


def local_mixed(config):
    """Leave one target plot out, using the other alone or with the 72 source trees."""
    _, cohorts = load_cohorts(config)
    source = cohorts['primary_72']
    data = add_reference_blocks(target_with_coordinates(config))
    archived = read_table(relative_path(config['paths']['original_predictions']))
    output = output_directory(config, 'exploratory_local_mixed')
    settings = model_arguments(config)
    y = data.field_class.to_numpy()
    groups = data.field_plot.to_numpy()
    if len(set(groups)) != 2:
        raise ValueError('Exploratory local/mixed training requires the two target plots.')
    draws = target.archived_block_draws(data, settings.bootstrap)
    if not draws:
        raise ValueError('No accepted legacy target bootstrap replicates.')
    rows, predictions, compositions, plot_rows, differences = [], [], [], [], []
    for key in ['RF_NDRE_RGB', 'RF_NDRE_EVI2_RGB']:
        columns = INPUTS[key]
        xt = data[columns].apply(pd.to_numeric, errors='coerce').to_numpy(float)
        xs = source[columns].apply(pd.to_numeric, errors='coerce').to_numpy(float)
        if not np.isfinite(xt).all() or not np.isfinite(xs).all():
            raise ValueError('The archived local/mixed procedure requires finite predictors.')
        fixed = archived[(archived.training_cohort=='primary_72') & (archived.configuration==key)]
        if fixed.tree_id.duplicated().any():
            raise ValueError('Duplicate original transfer predictions.')
        fixed = fixed.set_index('tree_id').loc[data.tree_id]
        if not np.array_equal(fixed.observed.to_numpy(), y):
            raise ValueError('Target reference labels changed after original transfer.')
        scenarios = {'Original_transfer': fixed.predicted.to_numpy()}
        for scenario in ['Local_other_plot', 'Source_plus_other_plot']:
            support = np.zeros((len(settings.seeds), len(data), 4))
            for plot in sorted(set(groups)):
                train, test = groups != plot, groups == plot
                xtrain, ytrain = xt[train], y[train]
                if scenario == 'Source_plus_other_plot':
                    xtrain = np.concatenate([xs, xtrain])
                    ytrain = np.concatenate([source.label.to_numpy(), ytrain])
                compositions.append(dict(configuration=key, scenario=scenario, held_out_plot=plot,
                    n_target_training=int(train.sum()), n_source_training=72 if scenario.startswith('Source') else 0,
                    n_test=int(test.sum()), training_classes=json.dumps(dict(Counter(ytrain)))))
                for j, seed in enumerate(settings.seeds):
                    model = RandomForestClassifier(n_estimators=settings.n_trees, max_depth=4,
                        min_samples_leaf=3, max_features='sqrt', class_weight='balanced_subsample',
                        random_state=seed, n_jobs=-1).fit(xtrain,ytrain)
                    raw = model.predict_proba(xt[test])
                    for k, label in enumerate(model.classes_):
                        support[j,test,int(np.where(target.CLASSES==label)[0][0])] = raw[:,k]
            scenarios[scenario] = target.CLASSES[support.mean(axis=0).argmax(axis=1)]
        for scenario, predicted in scenarios.items():
            rows.append(dict(configuration=key, scenario=scenario, **metric_interval(y,predicted,draws)))
            for plot in sorted(set(groups)):
                mask = groups==plot
                plot_rows.append(dict(configuration=key, scenario=scenario, plot=plot,
                    **target.external_metrics(y[mask],predicted[mask])[0]))
            for i,row in data.iterrows():
                predictions.append(dict(configuration=key, scenario=scenario, tree_id=row.tree_id,
                    plot=row.field_plot, block=row.block, observed=y[i], predicted=predicted[i]))
        control = scenarios['Original_transfer']
        metric = 'macro_recall_present_classes'
        for scenario in ['Local_other_plot','Source_plus_other_plot']:
            predicted = scenarios[scenario]
            point = target.external_metrics(y,predicted)[0][metric]-target.external_metrics(y,control)[0][metric]
            delta = [target.external_metrics(y[ix],predicted[ix])[0][metric]-target.external_metrics(y[ix],control[ix])[0][metric] for ix in draws]
            lower,upper = np.nanpercentile(delta,[2.5,97.5])
            differences.append(dict(configuration=key, base='Original_transfer', new=scenario,
                delta_macro_recall_pp=100*point, ci95_lower_pp=100*lower, ci95_upper_pp=100*upper))
    for name,value in [('comparison_metrics',rows),('predictions',predictions),('plot_metrics',plot_rows),
                       ('training_composition',compositions),('paired_differences',differences)]:
        save_table(value,output/f'{name}.csv')
    record_environment(config,output,'exploratory_local_mixed_after_target_inspection')
    return output
