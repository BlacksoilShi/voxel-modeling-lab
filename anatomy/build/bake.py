"""Bake original BodyParts3D RAS-like atlas coordinates (mm) into per-label solid X runs."""
import argparse, gzip, io, json, os, re, struct, subprocess, tempfile, zipfile, zlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = Path(__file__).resolve().parent
META = re.compile(rb'^# ([^:\n]+)\s*:\s*(.+)$', re.M)
BRAIN_CAVITIES = {'Third ventricle','Fourth ventricle','Interventricular foramen','Left lateral ventricle','Right lateral ventricle'}
def layer(label, system):
    if label in BRAIN_CAVITIES: return 'brain'
    if system=='nervous':
        if 'spinal cord' in label.lower() or 'spinal root' in label.lower(): return 'cord'
        if any(word in label.lower() for word in ('nerve','plexus','ganglion','ramus','trunk of','division of')): return 'nerve'
        return 'brain'
    if system=='integumentary': return 'hair' if label in ('Hair of head','Eyebrow','Pubic hair') else 'skin'
    return system

def triangles(raw):
    vertices=np.fromstring(b' '.join(re.findall(rb'^v ([^\n]+)',raw,re.M)),sep=' ',dtype='<f4').reshape(-1,3)
    faces=b' '.join(re.findall(rb'^f ([^\n]+)',raw,re.M))
    indices=np.fromstring(re.sub(rb'/[^\s]*',b'',faces),sep=' ',dtype='<i4').reshape(-1,3)-1
    assert 0<=indices.min() and indices.max()<len(vertices)
    return vertices,indices

def build(args):
    work, meta, raw = args
    fid=meta['id'];path=work/fid
    if (path/'info.json').exists():return
    path.mkdir(exist_ok=True)
    v,f=triangles(raw)
    tags={k.decode().strip():val.decode().strip() for k,val in META.findall(raw) if b'\r' not in k}
    name=tags.get('English name',meta['name'])
    system=meta['system'];group=layer(name,system)
    if meta.get('extra') and system=='nervous' and group not in ('cord','nerve'):group='nerve'
    scale=8 if group in ('arterial','venous','nerve','cord','brain','cardiac','hair','sensory') else 4
    with tempfile.TemporaryDirectory(dir=work) as td:
        src=Path(td)/'mesh';dst=Path(td)/'runs'
        src.write_bytes(struct.pack('<II',len(v),len(f))+v.tobytes()+f.astype('<u4').tobytes())
        subprocess.run([str(work/'voxelize'),str(src),str(dst),str(scale)],check=True)
        rows=np.fromfile(dst,dtype='<i2').reshape(-1,4)
    assert not len(rows) or (rows[:,1]>0).all()
    # Each compressed slab is independently decodable for local voxel queries.
    boundaries=np.r_[0,np.where(np.diff(rows[:,3].astype('i4')//(scale*8)))[0]+1,len(rows)]
    slabs=[]
    with (path/'volume').open('wb') as out:
        for a,b in zip(boundaries,boundaries[1:]):
            if a==b:continue
            r=rows[a:b];packed=zlib.compress(r.tobytes(),3);slabs.append([int(r[0,3])//(scale*8),out.tell(),len(packed)]);out.write(packed)
    # Archive source geometry as rest-pose display proxies. All voxel sections use the RLE solids.
    low=v.min(0);q=np.rint((v-low)*32);assert q.max()<65536
    norm=np.zeros_like(v)
    tri=v[f];fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    for col in f.T:np.add.at(norm,col,fn)
    norm/=np.maximum(1e-15,np.linalg.norm(norm,axis=1,keepdims=True))
    mesh=q.astype('<u2').tobytes()+np.rint(norm*127).astype('i1').tobytes()+f.astype('<u2' if len(v)<65536 else '<u4').tobytes()
    (path/'mesh').write_bytes(gzip.compress(mesh,3,mtime=0))
    info=dict(id=fid,name=name,fma=tags.get('Concept ID',meta.get('conceptId')),group=group,source=meta.get('source','4.3' if meta.get('extra') else '4.0'),
              bounds=[low.tolist(),v.max(0).tolist()],vertices=len(v),faces=len(f),scale=scale,voxels=int(rows[:,1].sum(dtype='i8')),rows=len(rows),slabs=slabs,
              atlasVolumeCm3=float(tags.get('Volume(cm3)','0')))
    (path/'info.json').write_text(json.dumps(info,separators=(',',':')))

def main():
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('work',type=Path);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    work=a.work.resolve();work.mkdir(parents=True,exist_ok=True);subprocess.run(['c++','-O3','-std=c++17',str(HERE/'voxelize.cpp'),'-o',str(work/'voxelize')],check=True)
    parts=json.loads((a.inputs/'atlas.json').read_text())['parts'];known={p['id'] for p in parts}
    z=zipfile.ZipFile(a.inputs/'isa.zip');files={Path(n).stem:n for n in z.namelist() if n.endswith('.obj')}
    def inputs():
        for p in parts:
            yield work,p,z.read(files[p['id']])
        for fp in sorted((a.inputs/'extra').glob('*.obj')):
            if fp.stem not in known:yield work,dict(id=fp.stem,name=fp.stem,system='nervous',extra=True),fp.read_bytes()
    # Cap buffered body meshes regardless of the executor implementation.
    from itertools import islice
    with ThreadPoolExecutor(a.workers) as ex:
        it=inputs();done=0
        while batch:=list(islice(it,9)):
            list(ex.map(build,batch));done+=len(batch)
            if done//150!=(done-len(batch))//150:print(done,flush=True)
if __name__=='__main__':main()
