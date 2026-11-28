import json,struct,subprocess
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
atlas=Path('../body2')
parts=[p for p in json.load(open(atlas/'rig.json'))['parts'] if p['joint'] in ('head','jaw') and p['kind'] in ('tooth','bone')]
def lps(v):return v[:,[0,2,1]]*np.array([1,-1,1])
def source(p):
 d=np.load(atlas/'parts'/(p['id']+'.npz'));return lps(d['p']*p['voxelMm']),d['t'].reshape(-1,3),lps(d['n'].astype(float))
rng=np.random.default_rng(541)
def sample(v,f,n):
 a,b,c=v[f].transpose(1,0,2);w=np.linalg.norm(np.cross(b-a,c-a),axis=1).astype(float);i=rng.choice(len(f),size=n,p=w/w.sum())
 q=rng.random((n,2));q[q.sum(1)>1]=1-q[q.sum(1)>1];return a[i]+q[:,:1]*(b[i]-a[i])+q[:,1:]*(c[i]-a[i])
def pooled(parts):
 verts=[];faces=[];off=0
 for p in parts:
  v,t,_=source(p);verts.append(v);faces.append(t+off);off+=len(v)
 return sample(np.concatenate(verts),np.concatenate(faces),14000)
def fit(sub):
 src=[pooled([p for p in parts if p['joint']==j]) for j in ['head','jaw']]
 target=[]
 for name in ['SKULL_CRANIAL_MAXILLA','SKULL_MANDIBLE']:
  d=np.load(f'../pair-game/bones/{sub}/{name}.npz');target.append(sample(d['p'],d['t'],14000))
 srcall=np.vstack(src);targetall=np.vstack(target)
 cen=(srcall.max(0)+srcall.min(0))/2;dst=(targetall.max(0)+targetall.min(0))/2
 src=[a-cen for a in src];target=[a-dst for a in target]
 trees=[cKDTree(t) for t in target]
 def iter_fit(deg):
  scale=np.clip(np.ptp(targetall,axis=0)/np.ptp(srcall,axis=0),.85,1.12)
  A=np.diag(scale)@Rotation.from_euler('x',deg,degrees=True).as_matrix();t=np.zeros(3)
  for i in range(42):
   left=[];right=[]
   for k,s in enumerate(src):
    v=s@A+t;ds,idx=trees[k].query(v);keep=ds<np.percentile(ds,72)
    left.append(s[keep]);right.append(target[k][idx[keep]])
    d,j=cKDTree(v).query(target[k]);keep=d<np.percentile(d,72);left.append(s[j[keep]]);right.append(target[k][keep])
   l=np.vstack(left);r=np.vstack(right);lm=l.mean(0);rm=r.mean(0)
   na=np.linalg.lstsq(l-lm,r-rm,rcond=None)[0];u,w,vt=np.linalg.svd(na);A=u@np.diag(np.clip(w,.83,1.17))@vt;t=rm-lm@A
  score=np.mean([np.mean(np.clip(tree.query(s@A+t)[0],0,10)) for tree,s in zip(trees,src)])
  return score,A,t
 score,A,t=min([iter_fit(a) for a in [-15,2,18]],key=lambda x:x[0]);assert np.linalg.det(A)>0
 return cen,A,t+dst,score
def main():
 lookup={}
 for sub in ['01_Male','02_Female']:
  center,A,off,err=fit(sub);print(sub,err,np.linalg.svd(A)[1],flush=True)
  for p in parts:
   name=p['id']+'_'+p['name'].replace(' ','_').upper();v,t,n=source(p);pos=((v-center)@A+off).astype('f4')
   normals=n@np.linalg.inv(A).T;normals/=np.maximum(1.e-12,np.linalg.norm(normals,axis=1,keepdims=True));tri=t.astype('<u4')
   Path('mesh.bin').write_bytes(struct.pack('<II',len(v),len(t))+pos.tobytes()+tri.tobytes());subprocess.run(['./voxelize','mesh.bin','head.rle'],check=True)
   runs=np.fromfile('head.rle','<i2').reshape(-1,4);assert len(runs) and runs[:,1].min()>0
   np.savez_compressed(Path('bones')/sub/(name+'.npz'),p=pos,n=np.rint(127*normals).astype('i1'),t=tri,r=runs,region='SKULL')
   lookup[name]=dict(atlasId=p['id'],label=p['name'],kind=p['kind'],attachment=p['joint'],originalTriangles=len(t))
 Path('head-parts.json').write_text(json.dumps(lookup,indent=2))
if __name__=='__main__':main()
