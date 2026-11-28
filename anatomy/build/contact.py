"""Give the fitted lung labels an explicit contact boundary with bone, heart, liver and diaphragm."""
import gzip,json,subprocess,sys,tempfile,zlib
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
import fast_simplification as dec
HERE=Path(__file__).resolve().parent
def load(path):
 p=json.loads((path/'info.json').read_text());vol=(path/'volume').read_bytes()
 return p,np.vstack([np.frombuffer(zlib.decompress(vol[a:a+b]),'<i2').reshape(-1,4) for _,a,b in p['slabs']])
def run(work):
 tool=work/'contact';subprocess.run(['c++','-O3',str(HERE/'contact.cpp'),'-o',str(tool)],check=True)
 cuts=[];ids=['FMA7333','FMA7383','FMA7337','FMA7370','FMA7371']
 for f in work.glob('*/info.json'):
  p=json.loads(f.read_text());name=p['name'].lower()
  if not((p['group']=='cardiac' or ('papillary muscle' in name and 'ventricle' in name)) and p['bounds'][0][2]<1380 or p['group']=='skeletal' and 'rib' in name or 'hepatovenous segment' in name or name=='caudate lobe of liver' or p['id']=='FJ3131'):continue
  _,r=load(f.parent)
  if p['scale']==8:
   r=r.copy();end=(r[:,0].astype(int)+r[:,1]+1)//2;r[:,0]//=2;r[:,1]=end-r[:,0];r[:,2:]//=2
  cuts.append(r[(r[:,1]>0)&(r[:,3]>4200)&(r[:,3]<5600)])
 cuts=np.vstack(cuts);cuts=cuts[np.lexsort((cuts[:,0],cuts[:,2],cuts[:,3]))]
 with tempfile.TemporaryDirectory(dir=work) as td:
  td=Path(td);cuts.tofile(td/'cut')
  for id in ids:
   path=work/id;p,r=load(path)
   if p.get('contactVersion')==2:continue
   r.tofile(td/'src');subprocess.run([str(tool),str(td/'src'),str(td/'cut'),str(td/'out')],check=True)
   q=np.fromfile(td/'out','<i2').reshape(-1,4);n=int(q[:,1].sum(dtype='i8'));p['contactCutMl']=round(p.get('contactCutMl',0)+(p['voxels']-n)/64000,4);p['contactVersion']=2
   p['voxels']=n;p['rows']=len(q);p['slabs']=[];bounds=np.r_[0,np.where(np.diff(q[:,3]//32))[0]+1,len(q)]
   with (path/'volume').open('wb') as out:
    for a,b in zip(bounds,bounds[1:]):
     buf=zlib.compress(q[a:b].tobytes(),3);p['slabs'].append([int(q[a,3])//32,out.tell(),len(buf)]);out.write(buf)
   # 0.5 mm display reconstruction from corrected 0.25 mm occupancy.
   r=q[(q[:,2]%2==1)&(q[:,3]%2==1)].astype('i4');x=r[:,0]//2;end=(r[:,0]+r[:,1])//2;y=r[:,2]//2;z=r[:,3]//2
   lo=np.array([x.min(),y.min(),z.min()])-2;hi=np.array([end.max(),y.max(),z.max()])+3
   field=np.zeros((hi-lo)[::-1],dtype='i2');np.add.at(field,(z-lo[2],y-lo[1],x-lo[0]),1);np.add.at(field,(z-lo[2],y-lo[1],end-lo[0]),-1)
   v,t,no,_=marching_cubes(gaussian_filter((field.cumsum(axis=2)>0).astype('f4'),.65),.5);v=(v[:,::-1]+lo+.5)*.5
   v,t=dec.simplify(v.astype(float),t.astype('i4'),target_count=min(130000,len(t)),agg=5.5);tri=v[t];fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
   if np.einsum('ij,ij->',fn,tri[:,0]-v.mean(0))<0:t=t[:,[0,2,1]];fn=-fn
   normal=np.zeros_like(v)
   for col in t.T:np.add.at(normal,col,fn)
   normal/=np.maximum(1e-12,np.linalg.norm(normal,axis=1,keepdims=True));low=v.min(0);p.update(bounds=[low.tolist(),v.max(0).tolist()],vertices=len(v),faces=len(t))
   bm=np.rint((v-low)*32).astype('<u2').tobytes()+np.rint(normal*127).astype('i1').tobytes()+t.astype('<u2' if len(v)<65536 else '<u4').tobytes()
   (path/'mesh').write_bytes(gzip.compress(bm,3,mtime=0));(path/'info.json').write_text(json.dumps(p,separators=(',',':')));print(id,p['contactCutMl'],flush=True)
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
