from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import fast_simplification as dec
from concurrent.futures import ProcessPoolExecutor
def bake(path):
 out=Path('bones')/path.parent.name/path.name;out.parent.mkdir(exist_ok=True,parents=True)
 if out.exists():return
 if path.stem.startswith('FJ'):out.symlink_to(path.resolve());return
 f=np.load(path);r=f['r'];verts=[];normals=[];faces=[];count=0
 z0,z1=int(r[:,3].min())-3,int(r[:,3].max())+4
 for lo in range(z0,z1,32):
  hi=min(lo+32,z1);basez=lo-4;length=hi-lo+9
  slab=r[np.searchsorted(r[:,3],basez):np.searchsorted(r[:,3],basez+length)].astype('i4')
  if not len(slab):continue
  x,n,y,z=slab.T;base=np.array([x.min()-5,y.min()-5,basez]);end=np.array([(x+n).max()+6,y.max()+6,basez+length])
  a=np.zeros((end-base)[::-1],dtype='i2');z-=basez;y-=base[1];x-=base[0]
  np.add.at(a,(z,y,x),1);np.add.at(a,(z,y,x+n),-1)
  field=gaussian_filter(np.cumsum(a,axis=2,dtype='i2').astype('f4'),1.05,mode='constant',truncate=3)
  field=field[4:hi-lo+5]
  if field.max()<.5 or field.min()>.5:continue
  v,t,no,_=marching_cubes(field,.5,allow_degenerate=False)
  v=v[:,::-1]+[base[0],base[1],lo];verts.append(v);normals.append(no[:,::-1]);faces.append(t+count);count+=len(v)
 v=np.concatenate(verts);norm=np.concatenate(normals);t=np.concatenate(faces)
 # Adjacent slabs share vertices along their boundary plane.
 _,idx,inv=np.unique(np.round(v*100000).astype('i4'),axis=0,return_index=True,return_inverse=True)
 v=v[idx];norm=norm[idx];t=inv[t].astype('i4')
 v2,t=dec.simplify(v.astype('f8'),t,target_count=min(len(t),max(600,round(len(t)*.095))),agg=6)
 n=norm[cKDTree(v).query(v2)[1]];tri=v2[t]
 if np.sum(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])*n[t[:,0]])<0:t=t[:,[0,2,1]]
 np.savez_compressed(out,p=((v2+.5)*.25).astype('f4'),n=np.rint(n*127).astype('i1'),t=t.astype('u4'),r=r,region=f['region'])
if __name__=='__main__':
 paths=sorted(Path('../pair-hd/bones').glob('*/*.npz'),key=lambda p:p.stat().st_size,reverse=True)
 with ProcessPoolExecutor(3) as ex:
  for i,_ in enumerate(ex.map(bake,paths)):
   if i%50==0:print(i,len(paths),flush=True)
