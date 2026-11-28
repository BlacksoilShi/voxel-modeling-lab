"""Reconstruct two intersecting source labels from their verified solid runs."""
import argparse
import gzip
import json
import zlib
from pathlib import Path

import fast_simplification
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from posed import signed


def reconstruct(folder):
    p=json.loads((folder/'info.json').read_text())
    data=(folder/'volume').read_bytes()
    rows=np.vstack([np.frombuffer(zlib.decompress(data[a:a+b]),'<i2').reshape(-1,4) for _,a,b in p['slabs']]).astype('i4')
    scale=p['scale']
    # Small nerve tubes lose a larger fraction to grid-centre sampling.
    level=.45 if p['id']=='za-right-arm-other' else .5
    vertices=[];faces=[];offset=0;z=rows[:,3];pad=4
    for start in range(int(z.min())-1,int(z.max())+1,16):
        stop=min(start+16,int(z.max())+1)
        r=rows[np.searchsorted(z,start-pad):np.searchsorted(z,stop+pad,side='right')]
        if not len(r):continue
        x0=int(r[:,0].min())-pad;y0=int(r[:,2].min())-pad
        field=np.zeros((stop-start+2*pad+1,r[:,2].max()-y0+pad+1,(r[:,0]+r[:,1]).max()-x0+pad),dtype='f4')
        for x,n,y,h in r:field[h-start+pad,y-y0,x-x0:x+n-x0]=1
        # Halo supplies the same filter and surface on both sides of each join.
        filtered=gaussian_filter(field,.55,mode='constant')[pad:pad+stop-start+1]
        if filtered.max()<=level:continue
        pts,idx,_,_=marching_cubes(filtered,level,allow_degenerate=False)
        pts=(pts[:,::-1]+np.array([x0+.5,y0+.5,start+.5]))/scale
        vertices.append(pts);faces.append(idx[:,::-1]+offset);offset+=len(pts)
    v,inv=np.unique(np.round(np.vstack(vertices),5),axis=0,return_inverse=True)
    f=inv[np.vstack(faces)]
    v,f=fast_simplification.simplify(v,np.ascontiguousarray(f,dtype='i4'),target_count=min(75000,len(f)-1))
    low=v.min(0)
    q=np.rint((v-low)*32).astype('<u2');v=q.astype(float)/32+low
    normals=np.zeros_like(v);t=v[f];fn=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    # Order for outward illumination; signed() reports unsigned volume.
    if np.einsum('ij,ij->',t[:,0]-v.mean(0),fn)<0:
        f=f[:,::-1];fn=-fn
    for c in f.T:np.add.at(normals,c,fn)
    normals/=np.maximum(1e-16,np.linalg.norm(normals,axis=1,keepdims=True))
    volume=int(rows[:,1].sum())/scale**3
    err=abs(signed(v,f)/volume-1)
    print(p['id'],len(f),'triangles; volume difference',round(err*100,3),'%',flush=True)
    if err>.035:raise ValueError('Reconstruction diverges from stored solid')
    raw=q.tobytes()+np.rint(normals*127).astype('i1').tobytes()+f.astype('<u2' if len(v)<65536 else '<u4').tobytes()
    p.update(vertices=len(v),faces=len(f),bounds=[low.tolist(),v.max(0).tolist()],surfaceSource='solid occupancy isosurface')
    (folder/'mesh').write_bytes(gzip.compress(raw,3,mtime=0))
    (folder/'info.json').write_text(json.dumps(p,separators=(',',':')))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('work',type=Path);work=ap.parse_args().work
    for key in ['FJ3398','za-right-arm-other']:reconstruct(work/key)
