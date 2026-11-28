import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
def polish(path):
 d=np.load(path);p=d['p'];n=d['n'].astype('f4')/127;region=str(d['region'])
 # Smooth lighting normals across acquisition terraces while keeping opposing surfaces independent.
 radius=1.55 if region.startswith(('UPPER_EXTREMITY','LOWER_EXTREMITY')) or path.stem=='SACRUM' else 1.05 if region in ('THORAX','SPINAL_COLUMN') else .78
 h=radius*.65;ix,inv=np.unique(np.floor(p/h).astype('i4'),axis=0,return_inverse=True)
 size=len(ix);w=np.bincount(inv);c=np.column_stack([np.bincount(inv,weights=v,minlength=size)/w for v in p.T]);vn=np.column_stack([np.bincount(inv,weights=v,minlength=size)/w for v in n.T])
 vn/=np.maximum(1e-5,np.linalg.norm(vn,axis=1,keepdims=True));tree=cKDTree(c);ns=np.empty_like(n)
 for i in range(0,len(p),4096):
  sl=slice(i,i+4096);dd,k=tree.query(p[sl],k=min(72,size));neighbors=vn[k];cos=np.einsum('nkd,nd->nk',neighbors,n[sl])
  weight=np.exp(-.5*(dd/radius)**2)*np.maximum(cos,0.)**3
  smooth=np.einsum('nk,nkd->nd',weight,neighbors);smooth/=np.maximum(1e-8,np.linalg.norm(smooth,axis=1,keepdims=True));ns[sl]=smooth
 out=Path('smoothed')/path.parent.name/path.name;out.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(out,p=p,n=np.rint(127*ns).astype('i1'),r=d['r'],t=d['t'],region=d['region'])
if __name__=='__main__':
 paths=[p for p in Path('bones').glob('*/*.npz') if not p.stem.startswith(('FJ','FITTED','PHALANGE_'))]
 with ProcessPoolExecutor(3) as ex:list(ex.map(polish,paths))
