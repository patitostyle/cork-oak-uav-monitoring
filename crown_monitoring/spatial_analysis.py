"""Final paired spatial uncertainty, conditional on saved predictions."""
from __future__ import annotations
from types import SimpleNamespace
import numpy as np
import pandas as pd
from . import spatial_core as core
from . import contrast_core as additional
from .io import (read_table, relative_path, output_directory, save_table,
                 record_environment)


def settings(config):
    return SimpleNamespace(seed=config['bootstrap']['seed'], bootstrap=config['bootstrap']['replicates'])


def run(config):
    output = output_directory(config, 'spatial_bootstrap')
    source = core.normalise(read_table(relative_path(config['paths']['nested_predictions'])))
    source_coords = read_table(relative_path(config['paths']['source_coordinates']))
    datasets = [('Source_OOF', source, source_coords)]
    target_path = relative_path(config['paths']['original_predictions'])
    if target_path.exists():
        coords = read_table(relative_path(config['paths']['target_coordinates'])).rename(columns={'field_plot':'plot'})
        datasets.append(('Target_original_transfer', core.normalise(read_table(target_path)), coords))
    contrasts = read_table(relative_path(config['paths']['paired_comparisons']))
    args = settings(config)
    metric_rows, pair_rows, block_rows, acceptance_rows = [], [], [], []
    for evaluation, predictions, coordinates in datasets:
        for cohort, data in predictions.groupby('cohort'):
            reference = core.population(data, coordinates)
            aligned = core.aligned_predictions(data, reference)
            y = reference.ycode.to_numpy()
            pairs = core.comparisons(set(aligned), contrasts[contrasts.cohort.eq(cohort)] if evaluation=='Source_OOF' else None)
            for size in config['bootstrap']['block_sizes_m']:
                for ox, oy in config['bootstrap']['origin_shifts']:
                    codes, names, groups, records = core.block_design(reference,size,ox,oy)
                    weights, acceptance = core.sample_weights(reference,codes,groups,size,ox,oy,args)
                    common = dict(evaluation=evaluation,cohort=cohort,block_m=size,
                        origin_x_fraction=ox,origin_y_fraction=oy,n_blocks=len(names),
                        primary=size==30 and ox==0 and oy==0)
                    block_rows.extend(dict(**common,**row) for row in records)
                    acceptance_rows.append(dict(**common,**acceptance))
                    cache = {}
                    for (algorithm,key),predicted in aligned.items():
                        point,boot = core.point_and_boot(y,predicted,codes,weights)
                        cache[algorithm,key] = point,boot
                        row=dict(**common,algorithm=algorithm,configuration=key,n=len(y),
                            correct=int((y==predicted).sum()),false_A=int(((y!=3)&(predicted==3)).sum()),**point)
                        for metric,values in boot.items():
                            finite=np.isfinite(values)
                            row[metric+'_ci95_lower'],row[metric+'_ci95_upper'] = (
                                map(float,np.percentile(values[finite],[2.5,97.5])) if finite.any() else (np.nan,np.nan))
                            row[metric+'_estimable_replicates']=int(finite.sum())
                        metric_rows.append(row)
                    for algorithm,control,extension,kind in pairs:
                        a,ba=cache[algorithm,control];b,bb=cache[algorithm,extension]
                        row=dict(**common,algorithm=algorithm,base=control,new=extension,contrast=kind)
                        for metric in ['macro_recall','accuracy','quadratic_kappa','ordinal_error']:
                            delta=bb[metric]-ba[metric];finite=np.isfinite(delta)
                            row['delta_'+metric]=b[metric]-a[metric]
                            row['delta_'+metric+'_ci95_lower'],row['delta_'+metric+'_ci95_upper'] = (
                                map(float,np.percentile(delta[finite],[2.5,97.5])) if finite.any() else (np.nan,np.nan))
                        row.update(delta_macro_recall_pp=100*row['delta_macro_recall'],
                            ci95_lower_pp=100*row['delta_macro_recall_ci95_lower'],
                            ci95_upper_pp=100*row['delta_macro_recall_ci95_upper'])
                        pair_rows.append(row)
                    if min(map(len,groups))<2:
                        print('Warning: at least one plot has only one occupied block.',flush=True)
                    print(f'{evaluation} | {cohort} | {size} m | origin {ox},{oy}',flush=True)
    metrics=pd.DataFrame(metric_rows);pairs=pd.DataFrame(pair_rows)
    save_table(metrics,output/'spatial_metrics.csv')
    save_table(metrics[metrics.primary],output/'metrics_30m.csv')
    save_table(pairs,output/'spatial_comparisons.csv')
    if len(pairs):
        save_table(pairs[pairs.primary],output/'comparisons_30m.csv')
    save_table(block_rows,output/'blocks_by_plot.csv')
    save_table(acceptance_rows,output/'replicate_acceptance.csv')
    summary=[]
    if len(pairs):
        for keys,g in pairs.groupby(['evaluation','cohort','algorithm','base','new']):
            summary.append(dict(zip(['evaluation','cohort','algorithm','base','new'],keys),
                delta_pp=float(g.delta_macro_recall_pp.iloc[0]),n_designs=len(g),
                lower_limit_min=float(g.ci95_lower_pp.min()),lower_limit_max=float(g.ci95_lower_pp.max()),
                upper_limit_min=float(g.ci95_upper_pp.min()),upper_limit_max=float(g.ci95_upper_pp.max()),
                n_intervals_include_zero=int(((g.ci95_lower_pp<=0)&(g.ci95_upper_pp>=0)).sum())))
    save_table(summary,output/'block_size_origin_sensitivity.csv')
    record_environment(config,output,'conditional_spatial_bootstrap_without_refitting')
    return output


def paired_classifier_contrasts(config):
    """Recover the added DT-minus-RF and index-plus-RGB contrast design."""
    output=output_directory(config,'paired_classifier_contrasts')
    args=settings(config)
    args.blocks=config['bootstrap']['block_sizes_m']
    source=read_table(relative_path(config['paths']['nested_predictions']))
    source=source[source.cohort.eq('primary_72')].copy()
    source['model']=source.algorithm+':'+source.configuration
    pairs=[('Focal_fixed_joint_RF_to_DT','RF:OPT_NDRE_EVI2','DT:OPT_NDRE_EVI2'),
           ('Focal_nested_RF_to_DT','RF:SEL_OPT','DT:SEL_OPT')]
    for algorithm in ['RF','DT']:
        for index in ['NDVI','NDRE','NIRv','GNDVI','CIre','SAVI','EVI2','RVI','GRVI','NDRE_EVI2']:
            pairs.append(('Exploratory_'+algorithm+'_RGB_to_'+index,algorithm+':OPT_RGB',algorithm+':OPT_'+index))
    rows,designs=additional.run_population('Source_72',source,
        read_table(relative_path(config['paths']['source_coordinates'])),pairs,args,output)
    target=read_table(relative_path(config['paths']['original_predictions'])).rename(columns={'field_plot':'plot'})
    target=target[target.training_cohort.eq('primary_72')].copy()
    target['model']=target.configuration
    more,other=additional.run_population('Target_original_transfer',target,
        read_table(relative_path(config['paths']['target_coordinates'])).rename(columns={'field_plot':'plot'}),
        [('Focal_fixed_joint_RF_to_DT','RF_NDRE_EVI2_RGB','DT_NDRE_EVI2_RGB')],args,output)
    frame=pd.DataFrame(rows+more)
    save_table(frame,output/'all_designs.csv')
    save_table(frame[frame.primary],output/'reference_30m.csv')
    save_table(designs+other,output/'blocks_and_replicates.csv')
    record_environment(config,output,'additional_paired_fixed_prediction_contrasts')
    return output
