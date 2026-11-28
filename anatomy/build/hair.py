"""Generate a separable local hair-shaft experiment anchored to the original scalp."""
from pathlib import Path
import argparse,gzip,json,zipfile
import numpy as np
from scipy import ndimage
from struct import pack
from bake import triangles
ROOT=Path(__file__).resolve().parents[1];PITCH=.008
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
 runs=[];verts=[];faces=[];count=0;ranges=[]
 for path,rad in zip(curves,radii):
  # Each z plane intersects a monotone centreline. Test grid centres against
  # the tilted shaft in its local normal plane, including a tapered distal end.
  zi=np.arange(np.ceil((path[0,2]-low[2])/PITCH-.5),np.floor((path[-1,2]-low[2])/PITCH-.5)+1,dtype=int)
  z=low[2]+(zi+.5)*PITCH
  x,y=[np.interp(z,path[:,2],path[:,i]) for i in (0,1)]
  t=(z-z[0])/(z[-1]-z[0]);r=rad*(1-.78*np.clip((t-.76)/.24,0,1)**1.25)
  vx=np.gradient(x,z);vy=np.gradient(y,z);base=np.floor((np.stack((x,y),1)-low[:2])/PITCH).astype(int)
  reach=int(np.ceil(rad*np.sqrt(1+(vx**2+vy**2).max())/PITCH))+3
  offset=np.arange(-reach,reach+1)
  xx=base[:,0,None,None]+offset[None,None,:];yy=base[:,1,None,None]+offset[None,:,None]
  dx=low[0]+(xx+.5)*PITCH-x[:,None,None];dy=low[1]+(yy+.5)*PITCH-y[:,None,None]
  dist=dx*dx+dy*dy-(dx*vx[:,None,None]+dy*vy[:,None,None])**2/(1+vx*vx+vy*vy)[:,None,None]
  mask=dist<=r[:,None,None]**2
  diff=np.diff(mask.astype('i1'),axis=2);zz,j,i=np.where(diff==1);ze,je,end=np.where(diff==-1)
  assert np.array_equal(zz,ze) and np.array_equal(j,je)
  runs.append(np.column_stack((base[zz,0]+offset[i]+1,end-i,base[zz,1]+offset[j],zi[zz])))
  # Extract each cross-section at 50% filtered occupancy. The mesh and
  # the original runs therefore share a boundary down to the sampling pitch.
  rings=np.unique(np.r_[np.arange(0,len(z),5),len(z)-1]);angles=2*np.pi*np.arange(16)/16
  radial=np.arange(0,reach,.08);rx=np.cos(angles)[:,None]*radial;ry=np.sin(angles)[:,None]*radial
  field=ndimage.gaussian_filter(mask[rings].astype('f4'),(0,.65,.65))
  mx=(x[rings]-low[0])/PITCH-.5-base[rings,0]+reach
  my=(y[rings]-low[1])/PITCH-.5-base[rings,1]+reach
  shape=(len(rings),len(angles),len(radial))
  coords=np.broadcast_arrays(np.arange(len(rings))[:,None,None],my[:,None,None]+ry,mx[:,None,None]+rx)
  density=ndimage.map_coordinates(field,coords,order=1,mode='constant').reshape(shape)
  last=(density>.5).sum(2).clip(1,len(radial)-1)
  left=np.take_along_axis(density,(last-1)[:,:,None],2)[:,:,0];right=np.take_along_axis(density,last[:,:,None],2)[:,:,0]
  rr=(radial[last-1]+.08*np.clip((left-.5)/np.maximum(1e-8,left-right),0,1))*PITCH
  xyz=np.stack((x[rings,None]+rr*np.cos(angles),y[rings,None]+rr*np.sin(angles),np.broadcast_to(z[rings,None],rr.shape)),axis=2).reshape(-1,3)
  start=np.arange(len(rings)-1)[:,None]*16+np.arange(16);next_=np.arange(len(rings)-1)[:,None]*16+(np.arange(16)+1)%16
  side=np.stack((start,next_,start+16,next_,next_+16,start+16),axis=2).reshape(-1,3)
  fan=np.arange(1,15);caps=np.column_stack((fan*0,fan+1,fan))
  indices=np.vstack((side,caps,caps[:,::-1]+(len(rings)-1)*16))
  ranges.append([count,len(xyz)]);verts.append(xyz);faces.append(indices+count);count+=len(xyz)
 runs=np.vstack(runs);order=np.lexsort((runs[:,0],runs[:,2],runs[:,3]));runs=runs[order].astype('<i2')
 (ROOT/'data'/'hair-micro.gz').write_bytes(gzip.compress(runs.tobytes(),5,mtime=0))
 v=np.vstack(verts);f=np.vstack(faces)
 (ROOT/'data'/'hair-display.gz').write_bytes(gzip.compress(pack('<II',len(v),len(f))+v.astype('<f4').tobytes()+f.astype('<u4').tobytes(),5,mtime=0))
 grid=np.array([[x,y,top(np.array([x,y]))] for y in np.linspace(a[1]-.6,a[1]+10,15) for x in np.linspace(a[0]-.6,a[0]+8.6,15)])
 d=dict(meshRanges=ranges,pitch=PITCH,origin=low.tolist(),roots=np.round(roots,4).tolist(),radiiMm=np.round(radii,5).tolist(),scalp=grid.round(4).tolist(),rows=len(runs),shaftSamples=int(runs[:,1].sum()),source='Procedural shafts on FJ2810 outer surface; illustrative density and diameters');(ROOT/'data/hair.json').write_text(json.dumps(d,separators=(',',':')));print(len(roots),d['shaftSamples'],len(f))
if __name__=='__main__':
 import sys
 make(sys.argv[1])
