"""Build sparse shell cells, solid bone runs and a matching triangle reference."""
import gzip,json,subprocess,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes
from atlas import assets
from surface_material import SurfaceMaterial,sample,knit
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data'
WORK=Path(sys.argv[1]); DATA.mkdir(exist_ok=True)
subprocess.run(['c++','-O3','-std=c++17',str(ROOT/'build/raster.cpp'),'-o',str(WORK/'raster')],check=True)
pitch={'skin':.45,'strands':.30,'eyes':.28,'lashes':.22,'hairbase':.85,'mechanical':1.15,'jacket':1.20,'pants':1.55,'boots':1.45,'hat':.48,'satchel':1.40,'glove':.85,'sweater':.95,'bone':2.5,'underbody':2.5}
streams={};parts=[]; offsets=defaultdict(int)
def write(key,data):
    if key not in streams:streams[key]=gzip.GzipFile(str(DATA/(key+'.gz')),'wb',compresslevel=5,mtime=0)
    pos=offsets[key];streams[key].write(data);offsets[key]+=len(data)
    return pos
celltype=np.dtype([('p','<i2',3),('c','u1',3),('n','i1',3)])
def raster(tri,p,mapping=False):
    args=[str(WORK/'raster'),str(p)]+([str(WORK/'cell-map.bin')] if mapping else [])
    return np.frombuffer(subprocess.run(args,input=np.ascontiguousarray(tri,'<f4').tobytes(),stdout=subprocess.PIPE,check=True).stdout,celltype)
def store(ident,name,g,cells,record):
    if not len(cells):return
    part=dict(id=ident,name=name,group=g,offset=write(g,cells.tobytes())//12,count=len(cells),**record)
    parts.append(part)
    if g=='bone':
        q=cells['p'].astype('i4');origin=q.min(0)-1
        box=np.zeros((q.max(0)-origin+2)[::-1],bool)
        box[tuple((q-origin).T[::-1])]=True
        solid=binary_fill_holes(box)
        lo=np.argwhere(np.diff(solid.astype('i1'),axis=2)==1);hi=np.argwhere(np.diff(solid.astype('i1'),axis=2)==-1)
        runs=np.column_stack((lo[:,2]+1+origin[0],hi[:,2]-lo[:,2],lo[:,1]+origin[1],lo[:,0]+origin[2])).astype('<i2')
        part.update(runOffset=write('bone-solid',runs.tobytes())//8,runs=len(runs),solid=int(solid.sum()))
def curves(v,off,ident,p):
    i=np.arange(len(v)-1);i=i[~np.isin(i,off[1:-1]-1)]
    a=v[i];d=v[i+1]-a
    steps=np.maximum(1,np.ceil(np.linalg.norm(d,axis=1)/(.55*p)).astype(int))
    k=np.repeat(np.arange(len(i)),steps);t=(np.arange(len(k))-np.repeat(np.cumsum(steps)-steps,steps)+.5)/steps[k]
    xyz=np.floor((a[k]+t[:,None]*d[k])/p).astype('<i2')
    _,idx=np.unique(xyz.view('V6').ravel(),return_index=True)
    cells=np.empty(len(idx),celltype);cells['p']=xyz[idx]
    root=np.searchsorted(off[1:],i[k[idx]])
    tone=((root.astype('int64')*16807)%127)/126.
    # Root-to-tip pigment for the grey groom. Each occupied cell also keeps
    # the local direction of its strand, used for anisotropic shading.
    dark='eyelash' in ident or 'nose' in ident
    scalp='hair' in ident and 'ears' not in ident
    factor=(i[k[idx]]-off[root])/np.maximum(off[root+1]-off[root]-1,1)
    if dark:base=[46,36,31];variation=[38,35,32]
    elif scalp:base=[80,74,65];variation=[93,94,91]
    else:base=[108,98,81];variation=[112,116,120]
    cells['c']=np.clip(np.array(base)+tone[:,None]*variation+(factor[:,None]-.45)*18,0,255)
    tangents=d[k[idx]]
    tangents/=np.maximum(np.linalg.norm(tangents,axis=1,keepdims=True),1.e-8)
    cells['n']=np.rint(tangents*127);return cells

def bake_source():
    bounds=json.loads((ROOT/'materials/bounds.json').read_text())
    relief=json.loads((WORK/'relief.json').read_text())
    for it in json.loads((WORK/'objects.json').read_text()):
        name=it['name'];g=it['group'];d=np.load(WORK/'meshes'/(name+'.npz'));v=d['v']
        if g=='strands':
            if 'eyelash' in name:g='lashes'
            store(name,name,g,curves(v,d['offset'],name,pitch[g]),{'curves':it['curves']});continue
        if name.startswith('GEO-eye'):g='eyes'
        f=d['f'];uv=d['uv'];mat=d['mat']
        if name in ('GEO-einar_hat','GEO-einar_sweater'):
            v,f,uv,mat,shift=knit(ROOT,name,v,f,uv,mat,bounds)
            np.savez(WORK/(name+'-knit.npz'),v=v,f=f)
            relief[name]={'vertices':len(v),'p95Mm':float(np.percentile(abs(shift),95)),'maxMm':float(abs(shift).max())}
        tri=np.empty((len(f),3,6),'f4');tri[:,:,:3]=v[f]
        tri[:,:,3:]=d['colors'][np.minimum(mat,len(d['colors'])-1)][:,None,:]
        material=None
        if name in bounds:
            material=SurfaceMaterial(ROOT,name,uv,v,f,bounds)
            for start in range(0,len(f),60000):
                sub=slice(start,start+60000)
                tri[sub,:,3:]=sample(material.color,material.uv[sub])
        if g=='hairbase':tri[:,:,3:]=[80,69,61]
        if name in ('GEO-eye.L','GEO-eye.R'):
            colors={'eyes.pupil':[29,22,17],'eyes.iris':[104,92,66],'eyes.white':[199,180,163]}
            tri[:,:,3:]=np.asarray([colors[k] for k in it['materials']])[d['mat']][:,None,:]
            # Sample the artist's iris/pupil geometry; preserve the dark limbal ring
            # where sub-millimetre cells straddle adjacent eye materials.
            ring=d['mat']==1
            ixz=tri[ring,:,:3][:,:,[0,2]]
            origin=ixz.mean(axis=(0,1))
            radius=np.linalg.norm(ixz-origin,axis=2)
            strength=np.clip((radius-3.55)/.90,0,1)
            tri[ring,:,3:]*=1-.55*strength[:,:,None]
        # Indexed geometry uses 0.1 mm positions and vertex-averaged source colour.
        col=np.zeros((len(v),3));den=np.maximum(1,np.bincount(f.ravel(),minlength=len(v)))
        np.add.at(col,f.ravel(),tri[:,:,3:].reshape(-1,3))
        raw=np.rint(v*10).astype('<i2').tobytes()+(col/den[:,None]).astype('u1').tobytes()+f.astype('<u4').tobytes()
        ref={'meshOffset':write('mesh',raw),'vertices':len(v),'triangles':len(f)}
        cells=raster(tri,pitch[g],material is not None)
        if material:cells=material.project(cells,WORK/'cell-map.bin')
        store(name,name,g,cells,ref)

    (DATA/'surface-relief.json').write_text(json.dumps(relief))

def bake_atlas():
    for ident,name,g,v,f in assets(WORK):
        tri=np.empty((len(f),3,6),'f4');tri[:,:,:3]=v[f];tri[:,:,3:]=[223,205,165] if g=='bone' else [181,132,111]
        store(ident,name,g,raster(tri,pitch[g]),{})
        if g=='underbody':np.savez(WORK/'underbody.npz',v=v,f=f)

bake_source();bake_atlas()
for stream in streams.values():stream.close()
(DATA/'model.json').write_text(json.dumps(dict(pitch=pitch,parts=parts,bytes=offsets),ensure_ascii=False,separators=(',',':')))
print(len(parts),'parts',sum(x['count'] for x in parts),'cells',flush=True)
