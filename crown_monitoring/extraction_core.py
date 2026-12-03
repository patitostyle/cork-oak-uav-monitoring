"""Original crown extraction kernels. Requires GDAL's Python bindings.

Source and target extraction differ slightly in valid-colour masking, as in the
archived scripts. Thermal values retain the raster's declared scale and offset.
"""
import math
import xml.etree.ElementTree as ET
import numpy as np
from osgeo import gdal, ogr, osr
INDICES = ['NDVI', 'NDRE', 'NIRv', 'GNDVI', 'CIre', 'SAVI', 'EVI2', 'NDWI', 'RVI', 'GRVI', 'BNDVI']
COLOR = ['RGB_R_mean', 'RGB_G_mean', 'RGB_B_mean', 'RGB_GCC_mean', 'RGB_GCC_iqr', 'RGB_intensity_iqr']
THERMAL = ['median', 'p25', 'p75', 'p90', 'iqr']
METRICS = [k + '_mean' for k in INDICES] + COLOR + ['T_' + k for k in THERMAL]
STATS = ['count', 'mean', 'median', 'p25', 'p75', 'p90', 'iqr', 'std']
OPTICAL_FIELDS = [k + '_' + s for k in INDICES for s in STATS] + COLOR
T_FIELDS = ['T_' + s for s in STATS]
IDENTITY = ['year', 'tree_id', 'plot', 'visual_class_2026', 'identification_note', 'status', 'colour_status', 'blue_divisor', 'original_blue_median', 'rgb_source', 'thermal_status', 'thermal_sensor', 'date', 'multispectral_source', 'thermal_source', 'crown_area_m2', 'coverage_red_fraction', 'coverage_thermal_fraction']
FORMULAS = {'NDVI': '(NIR-R)/(NIR+R)', 'NDRE': '(NIR-RE)/(NIR+RE)', 'NIRv': 'NIR*NDVI', 'GNDVI': '(NIR-G)/(NIR+G)', 'CIre': 'NIR/RE-1', 'SAVI': '1.5*(NIR-R)/(NIR+R+0.5)', 'EVI2': '2.5*(NIR-R)/(NIR+2.4*R+1)', 'NDWI': '(G-NIR)/(G+NIR)', 'RVI': 'NIR/R', 'GRVI': '(G-R)/(G+R)', 'BNDVI': '(NIR-B)/(NIR+B)', 'GCC': 'G/(R+G+B)', 'intensity': '(R+G+B)/3'}

def polygonal(g):
    out = ogr.Geometry(ogr.wkbMultiPolygon)

    def add(x):
        t = ogr.GT_Flatten(x.GetGeometryType())
        if t == ogr.wkbPolygon:
            out.AddGeometry(x)
        elif t in (ogr.wkbMultiPolygon, ogr.wkbGeometryCollection):
            for child in x:
                add(child)
    add(g)
    return out


def open_raster(path):
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None or ds.RasterCount != 1 or (not ds.GetProjection()):
        raise ValueError('A georeferenced single-band raster is required: ' + str(path))
    if gdal.InvGeoTransform(ds.GetGeoTransform()) is None:
        raise ValueError('Non-invertible raster grid: ' + str(path))
    return ds


def same_grid(a, b):
    sa = osr.SpatialReference(wkt=a.GetProjection())
    sb = osr.SpatialReference(wkt=b.GetProjection())
    sa.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    sb.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return bool(sa.IsSame(sb)) and (a.RasterXSize, a.RasterYSize) == (b.RasterXSize, b.RasterYSize) and np.allclose(a.GetGeoTransform(), b.GetGeoTransform(), rtol=0, atol=1e-10)


def transform(g, source_srs, ds):
    target = osr.SpatialReference(wkt=ds.GetProjection())
    target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    out = g.Clone()
    out.Transform(osr.CoordinateTransformation(source_srs, target))
    return out


def window(ds, g):
    gt = ds.GetGeoTransform()
    inv = gdal.InvGeoTransform(gt)
    xmin, xmax, ymin, ymax = g.GetEnvelope()
    pts = [gdal.ApplyGeoTransform(inv, x, y) for x in [xmin, xmax] for y in [ymin, ymax]]
    x0 = max(0, math.floor(min((p[0] for p in pts))))
    x1 = min(ds.RasterXSize, math.ceil(max((p[0] for p in pts))))
    y0 = max(0, math.floor(min((p[1] for p in pts))))
    y1 = min(ds.RasterYSize, math.ceil(max((p[1] for p in pts))))
    if x1 <= x0 or y1 <= y0:
        return None
    w, h = (x1 - x0, y1 - y0)
    if w * h > 8000000:
        raise ValueError('Excessive crown window: review geometry and alignment before continuing.')
    mask = gdal.GetDriverByName('MEM').Create('', w, h, 1, gdal.GDT_Byte)
    ox, oy = gdal.ApplyGeoTransform(gt, x0, y0)
    mask.SetGeoTransform((ox, gt[1], gt[2], oy, gt[4], gt[5]))
    mask.SetProjection(ds.GetProjection())
    mem = ogr.GetDriverByName('Memory').CreateDataSource('')
    ly = mem.CreateLayer('copa', osr.SpatialReference(wkt=ds.GetProjection()), ogr.wkbUnknown)
    f = ogr.Feature(ly.GetLayerDefn())
    f.SetGeometry(g)
    ly.CreateFeature(f)
    gdal.RasterizeLayer(mask, [1], ly, burn_values=[1])
    return ((x0, y0, w, h), mask.ReadAsArray().astype(bool), abs(gt[1] * gt[5] - gt[2] * gt[4]))


def pixels(ds, win, inside, scaled=False):
    band = ds.GetRasterBand(1)
    a = band.ReadAsArray(*win).astype(float)
    valid = inside & np.isfinite(a) & (band.GetMaskBand().ReadAsArray(*win) != 0)
    nd = band.GetNoDataValue()
    if nd is not None:
        valid &= a != nd
    if scaled:
        a = a * (band.GetScale() if band.GetScale() is not None else 1) + (band.GetOffset() or 0)
    valid &= np.isfinite(a)
    return (a, valid)


def stats(a, prefix):
    if not len(a):
        return {prefix + '_' + k: None for k in STATS}
    q25, q50, q75, q90 = np.percentile(a, [25, 50, 75, 90], method='linear')
    return {prefix + '_' + k: v for k, v in dict(count=int(len(a)), mean=float(a.mean()), median=float(q50), p25=float(q25), p75=float(q75), p90=float(q90), iqr=float(q75 - q25), std=float(a.std())).items()}


def extract(ident, plot, g, srs, source, reference, year):
    row = dict.fromkeys(IDENTITY + OPTICAL_FIELDS + T_FIELDS)
    row.update(year=year, tree_id=ident, plot=plot, visual_class_2026=reference[ident]['visual_class_2026'], status_2024='ok', colour_status=source['colour_state'], thermal_status='no_file', thermal_sensor='Altum-PT' if year == 2024 else 'H30T', date_2024=source['date'], multispectral_source=str(source['paths']['red'].parent), thermal_source=str(source['tpath'] or ''), crown_area_m2=g.Area() if g else None)
    row['identification_note'] = source.get('identification_notes', {}).get(ident, '') if year == 2024 else ''
    row['blue_divisor'] = source['divisor']
    row['rgb_source'] = source['rgb']
    if g is None:
        row.update(status='no_polygon', colour_status='no_measurement', thermal_status='no_measurement')
        return row
    bands = source['bands']
    geom = transform(g, srs, bands['red'])
    info = window(bands['red'], geom)
    if info is None:
        row['status'] = 'no_multispectral_coverage'
    else:
        win, inside, cellarea = info
        arrays = {}
        masks = {}
        for ch in ('nir', 'red edge'):
            arrays[ch], masks[ch] = pixels(bands[ch], win, inside)
        for number, ch in enumerate(('red', 'green', 'blue'), 1):
            arrays[ch], masks[ch] = pixels(VrtBand(source['rgb_ds'], number), win, inside)
        row['coverage_red_fraction'] = min(1, float(masks['red'].sum() * cellarea / geom.Area()))
        if not masks['red'].any():
            row['status'] = 'no_valid_multispectral_pixels'
        elif row['coverage_red_fraction'] < 0.95:
            row['status'] = 'review_coverage_below_95pct'
        r, gr, nir, re = [arrays[c] for c in ['red', 'green', 'nir', 'red edge']]
        with np.errstate(divide='ignore', invalid='ignore'):
            ndvi = (nir - r) / (nir + r)
            formulas = {'NDVI': (ndvi, ['nir', 'red']), 'NDRE': ((nir - re) / (nir + re), ['nir', 'red edge']), 'NIRv': (ndvi * nir, ['nir', 'red']), 'GNDVI': ((nir - gr) / (nir + gr), ['nir', 'green']), 'CIre': (nir / re - 1, ['nir', 'red edge']), 'SAVI': (1.5 * (nir - r) / (nir + r + 0.5), ['nir', 'red']), 'EVI2': (2.5 * (nir - r) / (nir + 2.4 * r + 1), ['nir', 'red'])}
            formulas.update(NDWI=((gr - nir) / (gr + nir), ['green', 'nir']), RVI=(nir / r, ['nir', 'red']), GRVI=((gr - r) / (gr + r), ['green', 'red']))
        for name, (arr, required) in formulas.items():
            valid = np.logical_and.reduce([masks[c] for c in required]) & np.isfinite(arr)
            row.update(stats(arr[valid], name))
        if 'blue' in bands:
            blue = arrays['blue']
            if masks['blue'].any():
                row['original_blue_median'] = float(np.median(blue[masks['blue']]))
            arrays['blue'] = blue / source['divisor']
            b = arrays['blue']
            if masks['blue'].any() and np.median(np.abs(b[masks['blue']])) > 1:
                row['colour_status'] = 'review_blue_scale'
            with np.errstate(divide='ignore', invalid='ignore'):
                bndvi = (nir - b) / (nir + b)
            valid = masks['nir'] & masks['blue'] & np.isfinite(bndvi)
            row.update(stats(bndvi[valid], 'BNDVI'))
            common = masks['red'] & masks['green'] & masks['blue']
            total = r + gr + arrays['blue']
            gccmask = common & (total > 0)
            if common.any() and gccmask.any():
                gcc = gr[gccmask] / total[gccmask]
                intensity = total[common] / 3
                row.update(RGB_R_mean=float(r[common].mean()), RGB_G_mean=float(gr[common].mean()), RGB_B_mean=float(arrays['blue'][common].mean()), RGB_GCC_mean=float(gcc.mean()), RGB_GCC_iqr=float(np.percentile(gcc, 75) - np.percentile(gcc, 25)), RGB_intensity_iqr=float(np.percentile(intensity, 75) - np.percentile(intensity, 25)))
            elif row['colour_status'] == 'ok':
                row['colour_status'] = 'no_valid_colour_pixels'
    if source['thermal'] is not None:
        ds = source['thermal']
        tg = transform(g, srs, ds)
        ti = window(ds, tg)
        row['thermal_status'] = 'no_thermal_coverage'
        if ti is not None:
            tw, inside, cellarea = ti
            ta, valid = pixels(ds, tw, inside, scaled=True)
            row['coverage_thermal_fraction'] = min(1, float(valid.sum() * cellarea / tg.Area()))
            row.update(stats(ta[valid], 'T'))
            if valid.any():
                row['thermal_status'] = '2024_unit_pending' if year == 2024 else 'C_confirmed_H30T'
    return row


class VrtBand:
    """Read an RGB VRT band on its original grid."""

    def __init__(self, dataset, number):
        self.dataset = dataset
        self.number = number

    def GetRasterBand(self, number):
        return self.dataset.GetRasterBand(self.number)


def open_rgb(vrt, paths, bands):
    channels = ('red', 'green', 'blue')
    try:
        xml = ET.parse(vrt).getroot()
        sources = [band.findall('./*/SourceFilename') for band in xml.findall('./VRTRasterBand')]
        actual = [[(vrt.parent / node.text).resolve() for node in group] for group in sources]
        expected = [paths[ch].resolve() for ch in channels]
        if actual == [[path] for path in expected]:
            ds = gdal.Open(str(vrt))
            if ds.RasterCount == 3 and same_grid(ds, bands['red']):
                if all((ds.GetRasterBand(i).GetNoDataValue() == bands[ch].GetRasterBand(1).GetNoDataValue() for i, ch in enumerate(channels, 1))):
                    return (ds, str(vrt))
    except (OSError, ET.ParseError, RuntimeError):
        pass
    ds = gdal.BuildVRT('', [bands[ch] for ch in channels], separate=True)
    if ds is None or ds.RasterCount != 3 or (not same_grid(ds, bands['red'])):
        raise ValueError(f"The reconstructed RGB grid differs from {paths['red']}")
    return (ds, f"In-memory VRT from {paths['red'].parent}")


def best_part(sources, geometry, srs, raster):

    def score(part):
        ds = raster(sources[part])
        geom = transform(geometry, srs, ds)
        info = window(ds, geom)
        if info is None:
            return (0, part)
        win, mask, cellarea = info
        _, valid = pixels(ds, win, mask)
        return (valid.sum() * cellarea, part)
    return max(sources, key=score)
