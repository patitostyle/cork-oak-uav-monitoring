"""Original single-campaign target extraction and pixel-wise index expressions."""
import numpy as np
def fraction(mask, cell_area, area):
    return min(1.0, float(mask.sum() * cell_area / area))


def indices(arrays, masks):
    r, g, b, nir, re = [arrays[k] for k in ('red', 'green', 'blue', 'nir', 'red edge')]
    with np.errstate(divide='ignore', invalid='ignore'):
        ndvi = (nir - r) / (nir + r)
        expressions = {'NDVI': (ndvi, ['nir', 'red']), 'NDRE': ((nir - re) / (nir + re), ['nir', 'red edge']), 'NIRv': (nir * ndvi, ['nir', 'red']), 'GNDVI': ((nir - g) / (nir + g), ['nir', 'green']), 'CIre': (nir / re - 1, ['nir', 'red edge']), 'SAVI': (1.5 * (nir - r) / (nir + r + 0.5), ['nir', 'red']), 'EVI2': (2.5 * (nir - r) / (nir + 2.4 * r + 1), ['nir', 'red']), 'NDWI': ((g - nir) / (g + nir), ['green', 'nir']), 'RVI': (nir / r, ['nir', 'red']), 'GRVI': ((g - r) / (g + r), ['green', 'red']), 'BNDVI': ((nir - b) / (nir + b), ['nir', 'blue'])}
    return [(name, value, np.logical_and.reduce([masks[k] for k in required]) & np.isfinite(value)) for name, (value, required) in expressions.items()]


def extract_target(f, srs, bands, thermal, util, unit):
    ident = str(f.GetField('tree_id') or '').strip()
    row = dict(tree_id=ident, field_plot=str(f.GetField('field_plot') or ''), field_class=str(f.GetField('field_class') or '').strip().upper(), date='2026-11-19', year=2026, crown_area_m2=None, status='pending', colour_status='pending', thermal_status='pending')
    raw = f.GetGeometryRef()
    if raw is None or raw.IsEmpty():
        row['status'] = 'empty_geometry'
        return row
    if not raw.IsValid():
        row['status'] = 'invalid_geometry_review'
        return row
    geom = raw.Clone()
    row['crown_area_m2'] = geom.Area()
    if geom.Area() <= 0:
        row['status'] = 'zero_area'
        return row
    optgeom = util.transform(geom, srs, bands['red'])
    window_info = util.window(bands['red'], optgeom)
    row['status'] = 'no_optical_coverage'
    if window_info is not None:
        win, inside, cell_area = window_info
        arrays, masks = ({}, {})
        for name, band in bands.items():
            arrays[name], masks[name] = util.pixels(band, win, inside)
        row['coverage_red_fraction'] = fraction(masks['red'], cell_area, optgeom.Area())
        row['status'] = 'ok' if row['coverage_red_fraction'] >= 0.95 else 'review_optical_coverage'
        for name, values, valid in indices(arrays, masks):
            row.update(util.stats(values[valid], name))
            row[f'coverage_{name}_fraction'] = fraction(valid, cell_area, optgeom.Area())
        r, g, b = [arrays[k] for k in ['red', 'green', 'blue']]
        common = masks['red'] & masks['green'] & masks['blue']
        total = r + g + b
        valid_gcc = common & (total > 0) & np.isfinite(total)
        row['coverage_RGB_fraction'] = fraction(common, cell_area, optgeom.Area())
        row['coverage_GCC_fraction'] = fraction(valid_gcc, cell_area, optgeom.Area())
        if common.any() and valid_gcc.any():
            gcc = g[valid_gcc] / total[valid_gcc]
            intensity = total[common] / 3
            row.update(RGB_R_mean=float(r[common].mean()), RGB_G_mean=float(g[common].mean()), RGB_B_mean=float(b[common].mean()), RGB_GCC_mean=float(gcc.mean()), RGB_GCC_iqr=float(np.percentile(gcc, 75) - np.percentile(gcc, 25)), RGB_intensity_iqr=float(np.percentile(intensity, 75) - np.percentile(intensity, 25)))
            row['colour_status'] = 'ok' if min(row['coverage_RGB_fraction'], row['coverage_GCC_fraction']) >= 0.95 else 'review_colour_coverage'
        else:
            row['colour_status'] = 'no_valid_pixels'
    tg = util.transform(geom, srs, thermal)
    thermal_window = util.window(thermal, tg)
    row['thermal_status'] = 'no_thermal_coverage'
    if thermal_window is not None:
        win, inside, cell_area = thermal_window
        ta, valid = util.pixels(thermal, win, inside, scaled=True)
        row.update(util.stats(ta[valid], 'T'))
        row['coverage_thermal_fraction'] = fraction(valid, cell_area, tg.Area())
        if valid.any():
            row['thermal_status'] = 'C_confirmed_user' if unit == 'C' else 'unit_confirmation_pending'
    return row
