"""Archived thermal offsets and multitemporal representations."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .nested_core import configurations, matrix, number


def prepare_features(data, config, output):
    """Apply the documented offsets before later-minus-earlier differences.

    No data-derived standardisation, between-site alignment or CWSI is introduced.
    All values in a given year share the recorded meteorological reference.
    """
    data = data.copy()
    for year in [2024, 2025, 2026]:
        value = config['thermal']['reference_C'][str(year)]
        if value is None or not np.isfinite(float(value)):
            raise ValueError('Supply the archived daily-maximum reference values in a private local configuration.')
        reference = float(value)
        data[f'air_reference_{year}'] = reference
        for statistic, name in [('T_median', 'TcRef'), ('T_p75', 'T75Ref')]:
            data[f'{name}_{year}'] = number(data[f'{statistic}_{year}']) - reference
    candidate_configs, _, _ = configurations()
    return matrix(data, candidate_configs, output)


def target_with_coordinates(config):
    from .io import read_table, relative_path
    data = read_table(relative_path(config['paths']['target_predictors']))
    coordinates = read_table(relative_path(config['paths']['target_coordinates']))
    data = data.merge(coordinates[['tree_id', 'x', 'y']], on='tree_id',
                      how='left', validate='one_to_one').reset_index(drop=True)
    if data[['x', 'y']].isna().any().any():
        raise ValueError('Private target coordinates are incomplete.')
    if not data.field_class.isin(['D', 'C', 'B', 'A']).all():
        raise ValueError('Invalid target reference classes.')
    for field in ['coverage_NDRE_fraction', 'coverage_EVI2_fraction',
                  'coverage_RGB_fraction', 'coverage_GCC_fraction']:
        if field in data and not pd.to_numeric(data[field], errors='coerce').ge(.95).all():
            raise ValueError('The fixed target sample requires at least 95% valid coverage.')
    return data
