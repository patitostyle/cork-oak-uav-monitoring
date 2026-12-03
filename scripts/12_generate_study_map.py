"""Render a study-location map using private map inputs only.

This optional display adapter replaces machine-specific map paths. It is not a
statistical analysis. No map data, coordinates or basemaps are distributed.
"""
from __future__ import annotations
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import json
import numpy as np
from crown_monitoring.io import relative_path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True,
        help='Private JSON: output; panels[{label, geopackage, layer, margin_fraction}], all paths relative.')
    args=parser.parse_args()
    from osgeo import ogr
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    manifest=json.loads(relative_path(args.manifest).read_text(encoding='utf-8'))
    output=relative_path(manifest['output'])
    output.mkdir(parents=True,exist_ok=False)
    panels=manifest['panels']
    fig,axes=plt.subplots(1,len(panels),figsize=(7.09,3.8),squeeze=False)
    colours=['#0072B2','#D55E00']
    def polygons(geometry):
        kind=ogr.GT_Flatten(geometry.GetGeometryType())
        if kind==ogr.wkbPolygon:
            yield geometry.GetGeometryRef(0)
        elif kind in [ogr.wkbMultiPolygon,ogr.wkbGeometryCollection]:
            for child in geometry:
                yield from polygons(child)
    for index,(axis,panel) in enumerate(zip(axes.flat,panels)):
        dataset=ogr.Open(str(relative_path(panel['geopackage'])),0)
        layer=dataset.GetLayerByName(panel['layer'])
        srs=layer.GetSpatialRef()
        if not srs.IsProjected() or not np.isclose(srs.GetLinearUnits(),1):
            raise ValueError('Study-map geometries must use projected metres.')
        for feature in layer:
            geometry=feature.GetGeometryRef()
            if geometry:
                for ring in polygons(geometry):
                    vertices=np.array([(ring.GetX(i),ring.GetY(i)) for i in range(ring.GetPointCount())])
                    axis.add_patch(Polygon(vertices,closed=True,facecolor=colours[index%2],edgecolor='white',linewidth=.25,alpha=.85))
        xmin,xmax,ymin,ymax=layer.GetExtent()
        margin=panel.get('margin_fraction',.12)*max(xmax-xmin,ymax-ymin)
        axis.set(xlim=(xmin-margin,xmax+margin),ylim=(ymin-margin,ymax+margin),aspect='equal')
        axis.text(0,1.03,f"({chr(97+index)}) {panel['label']}",transform=axis.transAxes,fontsize=9,fontweight='bold')
        axis.set_xlabel('Easting (m)');axis.set_ylabel('Northing (m)')
        axis.ticklabel_format(style='plain',useOffset=False)
        axis.tick_params(labelsize=7)
        length=10**np.floor(np.log10((xmax-xmin)/3))
        x=xmin;y=ymin-margin/2
        axis.plot([x,x+length],[y,y],color='#222222',linewidth=2)
        axis.text(x+length/2,y+margin/8,f'{length:g} m',ha='center',fontsize=8)
        axis.annotate('N',xy=(.94,.95),xytext=(.94,.79),xycoords='axes fraction',
            ha='center',arrowprops={'arrowstyle':'->','color':'#222222'})
    fig.tight_layout()
    for suffix in ['pdf','svg','png']:
        fig.savefig(output/f'fig1.{suffix}',dpi=600,bbox_inches='tight')
    plt.close(fig)
    print('Saved private-input study map:',output)


if __name__=='__main__':
    main()
