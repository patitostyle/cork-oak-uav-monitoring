"""Private-input handling and portable, relative output paths."""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['D','C','B','A']

def relative_path(value):
    path = Path(value)
    if path.is_absolute():
        raise ValueError('Use a repository-relative private input or output path.')
    return ROOT / path

def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--config', default='configs/analysis.json')
    return parser

def load_config(value):
    config = json.loads(relative_path(value).read_text(encoding='utf-8'))
    if 'models' in config:
        expected = {'n_trees':300, 'outer_seeds':list(range(42,52)),
            'inner_seed':42, 'rf_depths':[3,4], 'dt_depths':[2,3],
            'minimum_leaf_sizes':[3,5]}
        for key, archived in expected.items():
            if config['models'].get(key) != archived:
                raise ValueError(f'The archived implementation requires models.{key}={archived!r}.')
        bootstrap = config['bootstrap']
        if (bootstrap['replicates'] != 2000 or bootstrap['seed'] != 20261201 or
            bootstrap['block_sizes_m'] != [15,30,60] or
            bootstrap['origin_shifts'] != [[0,0],[.5,0],[0,.5],[.5,.5]] or
            bootstrap['reference_block_m'] != 30):
            raise ValueError('This entry point preserves the archived bootstrap design.')
        if config['thermal']['reference_kind'] != 'daily_maximum_air_temperature':
            raise ValueError('Changing the thermal reference defines a different analysis; reconcile it explicitly.')
    return config

def output_directory(config, stage):
    path = relative_path(config['paths']['results']) / stage / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    path.mkdir(parents=True, exist_ok=False)
    return path

def save_json(value, path):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')

def save_table(value, path):
    pd.DataFrame(value).to_csv(path, index=False, encoding='utf-8-sig')

def read_table(path):
    path = Path(path)
    if path.suffix.lower() == '.xlsx':
        data = pd.read_excel(path, engine='openpyxl')
    else:
        data = pd.read_csv(path, encoding='utf-8-sig', dtype={'tree_id':str, 'plot':str, 'field_plot':str})
    data.columns = data.columns.astype(str).str.strip()
    for field in ['tree_id','plot','field_plot']:
        if field in data:
            data[field] = data[field].fillna('').astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
    return data

def model_arguments(config):
    return SimpleNamespace(n_trees=config['models']['n_trees'], jobs=config['models']['n_jobs'],
        seeds=config['models']['outer_seeds'], bootstrap=config['bootstrap']['replicates'])

def load_cohorts(config):
    data = read_table(relative_path(config['paths']['source_predictors']))
    reference = read_table(relative_path(config['paths']['source_reference']))
    for table in [data, reference]:
        if table.tree_id.duplicated().any():
            raise ValueError('Duplicate private tree identifiers.')
        table['visual_class_2026'] = table.visual_class_2026.fillna('').astype(str).str.strip().str.upper()
    if len(data) != 85 or set(data.tree_id) != set(reference.tree_id) or data['plot'].nunique() != 3:
        raise ValueError('The source requires 85 matching crowns and three plots.')
    data['original'] = data.tree_id.map(reference.set_index('tree_id').visual_class_2026)
    data['is_original'] = data.original.isin(CLASSES)
    if data.is_original.sum() != 72:
        raise ValueError('The original reference must identify exactly 72 unambiguous crowns.')
    if 'revised_class' in data:
        revised = data.revised_class.fillna('').astype(str).str.strip().str.upper()
        data.loc[revised.ne(''),'visual_class_2026'] = revised[revised.ne('')]
    # The private input identifies any historical identity flags; no identifier is
    # embedded in this repository. Flagged crowns remain in the analysis.
    primary = data[data.is_original].copy()
    primary['label'] = primary.original
    cohorts = {'primary_72':primary.reset_index(drop=True)}
    if config['cohorts']['include_expanded']:
        expanded=data.copy();expanded['label']=expanded.visual_class_2026
        expanded.loc[expanded.is_original,'label']=expanded.loc[expanded.is_original,'original']
        ambiguous=[]
        for row in expanded[~expanded.label.isin(CLASSES)].itertuples():
            choices=row.label.split('-')
            if len(choices)!=2 or not all(c in CLASSES for c in choices):
                raise ValueError('An uncertain label must contain two valid classes separated by a hyphen.')
            ambiguous.append((row.tree_id,choices))
        if len(ambiguous)>3:
            raise ValueError('Review uncertain assignments before enumerating more than three cases.')
        for choices in itertools.product(*(values for _,values in ambiguous)):
            scenario=expanded.copy();name='expanded_85'
            for index,((tree_id,_),label) in enumerate(zip(ambiguous,choices),1):
                scenario.loc[scenario.tree_id.eq(tree_id),'label']=label
                name+=f'_case{index}_{label}'
            cohorts[name]=scenario.reset_index(drop=True)
    return data, cohorts

def record_environment(config, directory, stage):
    import platform
    import importlib.metadata
    versions={}
    for package in ['numpy','pandas','scikit-learn','matplotlib','joblib','openpyxl']:
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:versions[package]='not installed'
    inputs={}
    for name,value in config['paths'].items():
        path=relative_path(value)
        if name != 'results' and path.is_file():
            inputs[name]={'path':value,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    save_json({'stage':stage,'python':platform.python_version(),'versions':versions,
        'private_inputs':inputs,'configuration':config,
        'warning':'Runtime outputs are private and must not be committed.'},directory/'run_metadata.json')
