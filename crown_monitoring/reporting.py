"""Rebuild the final displays from supplied private archive files, without fitting."""
from __future__ import annotations
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd
from . import display_core as display
from . import nested_core
from .io import read_table, relative_path, save_table, save_json


def tex(value):
    return str(value).replace('\\',r'\textbackslash{}').replace('_',r'\_\allowbreak{}').replace('%',r'\%').replace('&',r'\&')


def longtable(data, caption, label, destination):
    """Export existing values only; no confidence interval is estimated here."""
    columns=list(data.columns)
    def cell(value):
        if pd.isna(value):
            return '--'
        return tex(f'{value:.6g}' if isinstance(value,(float,np.floating)) else value)
    header=' & '.join(tex(column.replace('_',' ')) for column in columns)+r' \\'
    body='\n'.join(' & '.join(cell(v) for v in row)+r' \\' for row in data.itertuples(index=False,name=None))
    width=(25.5-.22*len(columns))/len(columns)
    source='\n'.join([r'\begin{landscape}',r'\scriptsize',
        r'\begin{longtable}{@{}'+('p{'+f'{width:.2f}cm'+'}')*len(columns)+r'@{}}',
        r'\caption{'+caption+r'}\label{'+label+r'}\\',r'\toprule',header,
        r'\midrule\endfirsthead',r'\toprule',header,r'\midrule\endhead',
        r'\bottomrule\endfoot',body,r'\end{longtable}',r'\normalsize',r'\end{landscape}'])
    destination.write_text(source+'\n',encoding='utf-8')


def supplementary_figures(predictions,rules,output):
    plt=display.plt
    primary=predictions[predictions.cohort.eq('primary_72')]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(7.09,3.32))
    fig.subplots_adjust(left=.08,right=.87,bottom=.15,top=.87,wspace=.28)
    for i,algorithm in enumerate(['RF','DT']):
        subset=primary[(primary.algorithm==algorithm)&(primary.configuration=='SEL_OPT')]
        image=display.draw_matrix(axes[i],subset,f'({chr(97+i)}) Nested optical {algorithm}',i==0)
    axis=fig.add_axes([.91,.21,.018,.57])
    fig.colorbar(image,cax=axis).set_label('Within-class percentage (%)',fontsize=8)
    display.save_fig(fig,output/'figS1')
    display.draw_trees(display.parse_trees(rules),output/'figS2')
    fig,axes=plt.subplots(4,3,figsize=(7.09,8.35))
    fig.subplots_adjust(left=.075,right=.93,bottom=.055,top=.965,hspace=.56,wspace=.29)
    panel=0
    for row,algorithm in enumerate(['RF','DT']):
        for column,configuration in enumerate(['HIST_1','HIST_2','HIST_3']):
            subset=primary[(primary.algorithm==algorithm)&(primary.configuration==configuration)]
            image=display.draw_matrix(axes[row,column],subset,f'({chr(97+panel)}) {algorithm}: H{column+1}',column==0)
            panel+=1
    for row,algorithm in enumerate(['RF','DT'],2):
        for column,(configuration,label) in enumerate([('SEL_OPT_TcRef','median contrast'),('SEL_OPT_T75Ref','P75 contrast')]):
            subset=primary[(primary.algorithm==algorithm)&(primary.configuration==configuration)]
            image=display.draw_matrix(axes[row,column],subset,f'({chr(97+panel)}) {algorithm}: {label}',column==0)
            panel+=1
        axes[row,2].axis('off')
    axis=fig.add_axes([.955,.2,.015,.6])
    fig.colorbar(image,cax=axis).set_label('Within-class percentage (%)',fontsize=8)
    display.save_fig(fig,output/'figS3')


def information_report(config,kind):
    """Select archived temporal or thermal results without selecting a new winner."""
    output=relative_path(config['output'])/kind
    output.mkdir(parents=True,exist_ok=False)
    metrics=read_table(relative_path(config['inputs']['spatial_metrics_30m']))
    comparisons=read_table(relative_path(config['inputs']['spatial_comparisons_all']))
    if kind=='temporal':
        selected=metrics.configuration.isin(['HIST_1','HIST_2','HIST_3','SEL_HISTORY'])
        contrasts=comparisons['base'].str.startswith('HIST_') & ~comparisons['base'].str.contains('THERM') & ~comparisons['new'].str.contains('THERM')
    else:
        selected=metrics.configuration.str.contains('TcRef|T75Ref|THERM',regex=True)
        contrasts=comparisons['new'].str.contains('TcRef|T75Ref|THERM',regex=True)
    save_table(metrics[selected],output/'metrics.csv')
    save_table(comparisons[contrasts],output/'paired_contrasts_all_designs.csv')
    return output


def sensitivity_report(config):
    """Compare saved expanded-cohort predictions on the same 72 reference trees."""
    output=relative_path(config['output'])/'reference_label_sensitivity'
    output.mkdir(parents=True,exist_ok=False)
    predictions=read_table(relative_path(config['inputs']['source_predictions']))
    primary=predictions[predictions.cohort.eq('primary_72')]
    rows=[]
    encode={label:i for i,label in enumerate(nested_core.CLASSES)}
    for (algorithm,configuration),base in primary.groupby(['algorithm','configuration']):
        for cohort,extra in predictions[~predictions.cohort.eq('primary_72')].groupby('cohort'):
            subset=extra[(extra.algorithm==algorithm)&(extra.configuration==configuration)]
            matched=base[['tree_id','observed','predicted']].merge(subset[['tree_id','observed','predicted']],
                on='tree_id',suffixes=('_72','_85'),how='left',validate='one_to_one')
            if len(matched)!=72 or matched.predicted_85.isna().any() or not matched.observed_72.eq(matched.observed_85).all():
                raise ValueError('Reference-label sensitivity does not match the same 72 trees.')
            y=matched.observed_72.map(encode).to_numpy()
            p72=matched.predicted_72.map(encode).to_numpy()
            p85=matched.predicted_85.map(encode).to_numpy()
            a=nested_core.stats(nested_core.cm(y,p72));b=nested_core.stats(nested_core.cm(y,p85))
            rows.append(dict(cohort=cohort,algorithm=algorithm,configuration=configuration,n=72,
                primary_macro_recall=float(a['macro_recall']),expanded_macro_recall=float(b['macro_recall']),
                delta_macro_recall_pp=100*float(b['macro_recall']-a['macro_recall'])))
    save_table(rows,output/'same_reference_72_point_differences.csv')
    # Intervals must be read from saved spatial outputs, never fabricated here.
    return output


def generate(config):
    output=relative_path(config['output'])
    output.mkdir(parents=True,exist_ok=False)
    inputs=config['inputs']
    frames={key:read_table(relative_path(value)) for key,value in inputs.items()
            if Path(value).suffix.lower() in ['.csv','.xlsx']}
    source=frames['source_predictors'];reference=frames['source_reference']
    source_predictions=frames['source_predictions']
    original=frames['original_predictions'];local=frames['local_predictions']
    metrics=frames['spatial_metrics_30m'];local_metrics=frames['local_metrics']
    display.trajectories(SimpleNamespace(input=relative_path(inputs['source_predictors']),
        reference=relative_path(inputs['source_reference']),output=output))
    display.information_contrasts(SimpleNamespace(input=relative_path(inputs['spatial_comparisons_30m']),output=output))
    display.figure5(local,original,output)
    display.figure6(source,reference,frames['target_predictors'],output)
    display.workflow(output)
    rules=relative_path(inputs['archived_rules']).read_text(encoding='utf-8')
    supplementary_figures(source_predictions,rules,output)
    display.optical_table(metrics,output)
    truth=original[(original.training_cohort=='primary_72')&(original.configuration=='RF_NDRE_EVI2_RGB')].observed
    display.external_table(metrics,local_metrics,output,float(truth.eq('C').mean()),1/truth.nunique())
    # Compact supplementary tables select and reshape supplied values. All detailed
    # metrics stay available as private generated CSVs, outside the public package.
    longtable(frames['acquisitions'],'UAV acquisition characteristics. Pixel spacing refers to exported orthomosaics.',
        'tab:S1',output/'tableS1.tex')
    formula_rows=[('NDVI','(NIR-R)/(NIR+R)'),('NDRE','(NIR-RE)/(NIR+RE)'),
        ('NIRv','NIR*NDVI'),('GNDVI','(NIR-G)/(NIR+G)'),('CIre','NIR/RE-1'),
        ('SAVI','1.5*(NIR-R)/(NIR+R+0.5)'),('EVI2','2.5*(NIR-R)/(NIR+2.4*R+1)'),
        ('NDWI','(G-NIR)/(G+NIR)'),('RVI','NIR/R'),('GRVI','(G-R)/(G+R)'),
        ('BNDVI','(NIR-B)/(NIR+B)'),('GCC','G/(R+G+B)')]
    longtable(pd.DataFrame(formula_rows,columns=['index','implemented_expression']),
        'Pixel-wise spectral-index definitions. NIR, RE, R, G and B are band reflectances. NDWI and BNDVI are exports, not modelling candidates.',
        'tab:S2',output/'tableS2.tex')
    configurations,_,_=nested_core.configurations()
    longtable(pd.DataFrame([dict(configuration=key,family=value['family'],n_predictors=len(value['cols']))
        for key,value in configurations.items()]),'Candidate predictor configurations. Hyperparameter settings are specified in the code and configuration documentation.',
        'tab:S3',output/'tableS3.tex')
    source_metrics=metrics[(metrics.evaluation=='Source_OOF')&(metrics.cohort=='primary_72')]
    fields=['algorithm','configuration','correct','n','macro_recall','macro_recall_ci95_lower','macro_recall_ci95_upper','quadratic_kappa']
    longtable(source_metrics[source_metrics.configuration.isin(['HIST_1','HIST_2','HIST_3','SEL_HISTORY'])][fields],
        'Temporal performance with archived reference-grid spatial intervals; recall is a fraction.',
        'tab:S4',output/'tableS4.tex')
    paired=frames['spatial_comparisons_all']
    paired=paired[(paired.evaluation=='Source_OOF')&(paired.cohort=='primary_72')]
    thermal_rows=[]
    for _,result in source_metrics.iterrows():
        key=result.configuration
        if key.endswith('_TcRef'):
            control=key.removesuffix('_TcRef')
        elif key.endswith('_T75Ref'):
            control=key.removesuffix('_T75Ref')
        elif key=='SEL_OPT_THERM':
            control='SEL_OPT'
        elif key in ['HIST_1_THERM','HIST_2_THERM','HIST_3_THERM']:
            control=key.removesuffix('_THERM')
        else:
            continue
        comparison=paired[(paired.algorithm==result.algorithm)&paired['base'].eq(control)&paired['new'].eq(key)]
        reference=comparison[(comparison.block_m==30)&(comparison.origin_x_fraction==0)&(comparison.origin_y_fraction==0)]
        baseline=source_metrics[(source_metrics.algorithm==result.algorithm)&(source_metrics.configuration==control)]
        if len(reference)!=1 or len(baseline)!=1:
            raise ValueError('A matched thermal control or saved paired interval is missing.')
        reference=reference.iloc[0]
        thermal_rows.append(dict(algorithm=result.algorithm,configuration=key,
            control_macro_recall=float(baseline.macro_recall.iloc[0]),thermal_macro_recall=result.macro_recall,
            delta_pp=reference.delta_macro_recall_pp,ci95_lower_pp=reference.ci95_lower_pp,
            ci95_upper_pp=reference.ci95_upper_pp,n_positive_intervals=int((comparison.ci95_lower_pp>0).sum())))
    longtable(pd.DataFrame(thermal_rows),
        'Matched thermal performance and paired reference-grid intervals. Recall is a fraction; differences are percentage points. Positive intervals are counted across twelve designs. Joint optical-thermal selection is a pipeline comparison.',
        'tab:S5',output/'tableS5.tex')
    contrasts=frames['spatial_comparisons_all']
    contrasts=contrasts[(contrasts.evaluation=='Source_OOF')&(contrasts.cohort=='primary_72')]
    focal_pairs=[('RF','HIST_1','HIST_2','RF H2-H1'),('RF','HIST_2','HIST_3','RF H3-H2'),
        ('DT','HIST_2','HIST_3','DT H3-H2'),('RF','SEL_OPT','SEL_OPT_TcRef','RF median'),
        ('RF','SEL_OPT','SEL_OPT_T75Ref','RF P75'),('DT','SEL_OPT','SEL_OPT_TcRef','DT median'),
        ('DT','SEL_OPT','SEL_OPT_T75Ref','DT P75')]
    # Only twelve pre-existing grids; no additional resampling is performed.
    design_rows=[]
    for (size,ox,oy),group in contrasts.groupby(['block_m','origin_x_fraction','origin_y_fraction']):
        row={'grid':f'{size:g} m; ({ox:g},{oy:g})'}
        for algorithm,base,new,label in focal_pairs:
            subset=group[(group.algorithm==algorithm)&group['base'].eq(base)&group['new'].eq(new)]
            if len(subset)!=1:
                raise ValueError('Expected one archived paired interval for each spatial design.')
            result=subset.iloc[0]
            row[label]=f'[{result.ci95_lower_pp:.2f}, {result.ci95_upper_pp:.2f}]'
        design_rows.append(row)
    if len(design_rows)!=12:
        raise ValueError('All twelve archived spatial designs are required.')
    longtable(pd.DataFrame(design_rows),'Sensitivity of temporal and thermal paired intervals across all twelve archived spatial designs; confidence limits are percentage points.',
        'tab:S6',output/'tableS6.tex')
    save_table(contrasts,output/'all_spatial_sensitivity_contrasts.csv')
    plot_rows=[]
    from .transfer_core import external_metrics
    def append_plot_rows(frame,setting,algorithm,configuration):
        for plot,group in frame.groupby('plot'):
            values,_=external_metrics(group.observed.to_numpy(),group.predicted.to_numpy())
            plot_rows.append(dict(setting=setting,algorithm=algorithm,configuration=configuration,plot=plot,**values))
    for (cohort,algorithm,configuration,plot),g in source_predictions.groupby(['cohort','algorithm','configuration','plot']):
        if cohort=='primary_72' and configuration in ['SEL_OPT','OPT_NDRE_EVI2','HIST_1','HIST_2','HIST_3','SEL_OPT_TcRef','SEL_OPT_T75Ref']:
            values,_=external_metrics(g.observed.to_numpy(),g.predicted.to_numpy())
            plot_rows.append(dict(setting='Source',algorithm=algorithm,configuration=configuration,plot=plot,**values))
    for configuration,algorithm in [('RF_NDRE_EVI2_RGB','RF'),('DT_NDRE_EVI2_RGB','DT')]:
        group=original[(original.training_cohort=='primary_72')&(original.configuration==configuration)].rename(columns={'field_plot':'plot'})
        append_plot_rows(group,'Original transfer',algorithm,configuration)
    for scenario,name in [('Local_other_plot','Local'),('Source_plus_other_plot','Mixed')]:
        group=local[(local.scenario==scenario)&(local.configuration=='RF_NDRE_EVI2_RGB')]
        append_plot_rows(group,name,'RF','RF_NDRE_EVI2_RGB')
    plot_metrics=pd.DataFrame(plot_rows)
    longtable(plot_metrics[['setting','algorithm','configuration','plot','correct','n','macro_recall_present_classes','recall_D','recall_C','recall_B','recall_A']],
        'Plot-specific and class-specific source and target performance. Undefined recall denotes a reference category absent from a plot.',
        'tab:S7',output/'tableS7.tex')
    save_table(plot_metrics,output/'source_plot_metrics.csv')
    save_json({'new_fitting':False,'new_bootstrap':False,'inputs':inputs,
        'note':'Generated files contain private research results and must not be committed.'},output/'display_provenance.json')
    return output
