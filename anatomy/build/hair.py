"""Generate a separable local hair-shaft experiment anchored to the original scalp."""
from pathlib import Path
import argparse,gzip,json,zipfile
import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes
from bake import triangles
ROOT=Path(__file__).resolve().parents[1];PITCH=.02
def make(zpath):
 z=zipfile.ZipFile(zpath);v,f=triangles(z.read(next(n for n in z.namelist() if n.endswith('/FJ2810.obj'))));tri=v[f]
 base=[5.,-107.];a=np.asarray(base);sel=(tri[:,:,2].max(1)>1570)&(tri[:,:,:2].min(1)<a+12).all(1)&(tri[:,:,:2].max(1)>a-5).all(1);tri=tri[sel];assert len(tri)
 def top(xy):
  u=tri[:,1,:2]-tri[:,0,:2];w=tri[:,2,:2]-tri[:,0,:2];d=xy-tri[:,0,:2];det=u[:,0]*w[:,1]-w[:,0]*u[:,1];det[abs(det)<1e-10]=np.nan
  s=(d[:,0]*w[:,1]-d[:,1]*w[:,0])/det;t=(u[:,0]*d[:,1]-u[:,1]*d[:,0])/det;ok=(s>=0)&(t>=0)&(s+t<=1);return (tri[:,0,2]+s*(tri[:,1,2]-tri[:,0,2])+t*(tri[:,2,2]-tri[:,0,2]))[ok].max()
 rng=np.random.default_rng(628);roots=[];curves=[];radii=[]
 for i in range(11):
  for j in range(11):
   xy=a+(np.array([i,j])+.5+rng.uniform(-.28,.28,2))*8/11;r=top(xy);root=np.r_[xy,r];roots.append(root);rad=rng.uniform(.027,.043);radii.append(rad)
   t=np.linspace(-.22,1,580);drift=rng.uniform(-1.2,1.2);length=rng.uniform(5,8)
   pos=root+np.column_stack([drift*t+.20*np.sin(t*2),t*1.1+np.maximum(t,0)**2*1.65,t*length-.8*np.maximum(t,0)**2]);curves.append(pos)
 low=np.floor((np.vstack(curves).min(0)-.15)/PITCH)*PITCH
 runs=[];verts=[];faces=[];count=0
 for pos,rad in zip(curves,radii):
  center=np.floor((pos-low)/PITCH).astype(int);lo=center.min(0)-4;hi=center.max(0)+5;shape=hi-lo
  # Stamp cell-centre samples within the shaft radius, then merge the separate hairs into one labelled volume.
  cells=[center];offset=np.array(np.meshgrid(np.arange(-3,4),np.arange(-3,4),np.arange(-3,4),indexing='ij')).reshape(3,-1).T
  for off in offset:
   q=center+off;ok=np.sum((low+(q+.5)*PITCH-pos)**2,axis=1)<=rad**2
   if np.any(ok):cells.append(q[ok])
  cells=np.unique(np.vstack(cells),axis=0);vol=np.zeros(shape[::-1],'u1');x,y,z=(cells-lo).T;vol[z,y,x]=1
  zz,yy,xx=np.where(np.diff(vol.astype('i1'),axis=2)==1);ze,ye,xe=np.where(np.diff(vol.astype('i1'),axis=2)==-1);assert np.array_equal(zz,ze) and np.array_equal(yy,ye)
  runs.append(np.column_stack([xx+1+lo[0],xe-xx,yy+lo[1],zz+lo[2]]))
  # Smooth preview of the same occupancy. Retain the independent voxel data and skin anchor list.
  vp,fp,_,_=marching_cubes(vol,.5,step_size=1);vp=(vp[:,::-1]+lo+.5)*PITCH+low;verts.append(vp);faces.append(fp[:,::-1]+count);count+=len(vp)
 import fast_simplification as dec
 v,f=dec.simplify(np.vstack(verts).astype('f8'),np.vstack(faces).astype('i4'),target_count=200000,agg=5);runs=np.vstack(runs);order=np.lexsort((runs[:,0],runs[:,2],runs[:,3]));runs=runs[order].astype('<i2');packed=ROOT/'data'/'hair-micro.gz';packed.write_bytes(gzip.compress(runs.tobytes(),5,mtime=0))
 from struct import pack
 (ROOT/'data/hair-display.gz').write_bytes(gzip.compress(pack('<II',len(v),len(f))+v.astype('<f4').tobytes()+f.astype('<u4').tobytes(),5,mtime=0))
 grid=np.array([[x,y,top(np.array([x,y]))] for y in np.linspace(a[1]-.6,a[1]+10,15) for x in np.linspace(a[0]-.6,a[0]+8.6,15)])
 d=dict(pitch=PITCH,origin=low.tolist(),roots=np.round(roots,4).tolist(),radiiMm=np.round(radii,5).tolist(),scalp=grid.round(4).tolist(),rows=len(runs),shaftSamples=int(runs[:,1].sum()),source='Procedural shafts on FJ2810 outer surface; illustrative density and diameters');(ROOT/'data/hair.json').write_text(json.dumps(d,separators=(',',':')));print(len(roots),d['shaftSamples'],len(f))
if __name__=='__main__':
 import sys
 make(sys.argv[1])
