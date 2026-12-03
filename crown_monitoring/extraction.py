"""Manifest-based access to the original source and target extraction kernels.

Every raster, polygon, label and coordinate remains a private external input.
No raster resampling or reflectance recalibration is silently introduced here.
"""
from __future__ import annotations
import json
import numpy as np
from .io import relative_path, save_table, save_json


def open_scene(specification, core):
    paths={name:relative_path(value) for name,value in specification['bands'].items()}
    bands={name:core.open_raster(path) for name,path in paths.items()}
    for name,dataset in bands.items():
        if not core.same_grid(bands['red'],dataset):
            raise ValueError(f'Optical grids differ: {name}')
        band=dataset.GetRasterBand(1)
        if band.GetScale() not in (None,1) or band.GetOffset() not in (None,0):
            raise ValueError('Review optical scale/offset before extraction.')
    rgb,rgb_source=core.open_rgb(relative_path(specification['rgb_vrt']),paths,bands)
    thermal_path=relative_path(specification['thermal'])
    return dict(bands=bands,paths=paths,rgb_ds=rgb,rgb=rgb_source,
        thermal=core.open_raster(thermal_path),tpath=thermal_path,
        date=specification['date'],divisor=specification['blue_divisor'],
        colour_state=specification.get('colour_status','ok'),
        identification_notes=specification.get('identification_notes',{}))


def run(manifest_path):
    from osgeo import gdal,ogr,osr
    from . import extraction_core as core
    from . import target_extraction_core as target
    manifest=json.loads(relative_path(manifest_path).read_text(encoding='utf-8'))
    gdal.UseExceptions();ogr.UseExceptions()
    gdal.SetConfigOption('GDAL_PAM_ENABLED','NO')
    gdal.SetCacheMax(128*1024*1024)
    output=relative_path(manifest['output'])
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for campaign in manifest['campaigns']:
        year=int(campaign['year'])
        polygons=ogr.Open(str(relative_path(campaign['crowns'])),0)
        if polygons is None:
            raise FileNotFoundError('Private crown polygons are unavailable.')
        layer=polygons.GetLayerByName(campaign['layer'])
        if layer is None:
            raise ValueError('The private crown layer is unavailable.')
        srs=layer.GetSpatialRef().Clone()
        if not srs.IsProjected() or not np.isclose(srs.GetLinearUnits(),1):
            raise ValueError('Projected crown coordinates in metres are required.')
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        scenes={int(part):open_scene(spec,core) for part,spec in campaign['parts'].items()}
        features=[];seen=set();reference={}
        for feature in layer:
            tree_id=str(feature.GetField('tree_id') or '').strip()
            if not tree_id or tree_id in seen:
                raise ValueError('Empty or duplicate private crown identifiers.')
            seen.add(tree_id);feature=feature.Clone();geometry=feature.GetGeometryRef()
            if geometry is None or geometry.IsEmpty():
                raise ValueError('A crown geometry is empty.')
            if campaign['site']=='source':
                # The original source repaired invalid geometries before extraction.
                geometry=core.polygonal(geometry if geometry.IsValid() else geometry.MakeValid())
                if geometry.IsEmpty() or not geometry.IsValid():
                    raise ValueError('A source crown cannot be repaired.')
                feature.SetGeometry(geometry)
                reference[tree_id]={'visual_class_2026':feature.GetField('visual_class_2026')}
            features.append(feature)
        if campaign['site']=='source':
            # The original source extractor iterated in lexicographic identifier order.
            features.sort(key=lambda feature:str(feature.GetField('tree_id')).strip())
        for feature in features:
            tree_id=str(feature.GetField('tree_id')).strip()
            if campaign['site']=='target':
                if len(scenes)!=1:
                    raise ValueError('The archived target campaign uses one shared scene.')
                scene=next(iter(scenes.values()))
                row=target.extract_target(feature,srs,scene['bands'],scene['thermal'],core,campaign['thermal_unit'])
            else:
                geometry=feature.GetGeometryRef()
                plot=int(feature.GetField('plot'))
                if year==2025:
                    optical=core.best_part(scenes,geometry,srs,lambda scene:scene['bands']['red'])
                    thermal=core.best_part(scenes,geometry,srs,lambda scene:scene['thermal'])
                    scene=dict(scenes[optical],thermal=scenes[thermal]['thermal'],tpath=scenes[thermal]['tpath'])
                else:
                    scene=scenes[plot if year==2024 else 1]
                row=core.extract(tree_id,plot,geometry,srs,scene,reference,year)
            rows.append(row)
        print(f"{campaign['site']} {year}: extracted {len(features)} crowns",flush=True)
    save_table(rows,output/'annual_predictors.csv')
    # Wide representations preserve source extraction metric definitions.
    source_rows=[row for row in rows if 'visual_class_2026' in row]
    wide={}
    for row in source_rows:
        record=wide.setdefault(row['tree_id'],{key:row[key] for key in ['tree_id','plot','visual_class_2026']})
        for metric in core.METRICS:
            record[f"{metric}_{row['year']}"]=row.get(metric)
    if wide:
        save_table(list(wide.values()),output/'source_predictors.csv')
    target_rows=[row for row in rows if 'field_class' in row]
    if target_rows:
        target_wide=[]
        for row in target_rows:
            record={key:row[key] for key in ['tree_id','field_plot','field_class']}
            record.update({f'{metric}_2026':row.get(metric) for metric in core.METRICS})
            record.update({key:value for key,value in row.items() if key.startswith('coverage_') or key.endswith('_status') or key=='status'})
            target_wide.append(record)
        save_table(target_wide,output/'target_predictors.csv')
    save_json({'manifest':manifest,'formulas':core.FORMULAS,'gdal':gdal.VersionInfo(),
        'sampling':'Pixel-centre polygon rasterisation; finite values and original masks.',
        'quantiles':'Linear interpolation; IQR = P75 minus P25; population standard deviation.'},output/'extraction_method.json')
    return output
