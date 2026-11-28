import json,itertools,struct,subprocess
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.ndimage import distance_transform_edt,gaussian_filter1d
from skimage.graph import MCP_Geometric
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from head import source
parts=json.load(open('../body2/rig.json'))['parts']
labels={p['name'].lower():p for p in parts}
lookup={};sub=''
ordinal='first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth'.split()
@lru_cache(128)
def prior(name):return source(labels[name])[0]
@lru_cache(128)
def ct(sub,name):return np.load(f'../pair-game/bones/{sub}/{name}.npz')['p']
def unit(x):return x/max(np.linalg.norm(x),1e-9)
def basis(axis,cross):
 a=unit(axis);b=unit(cross-np.dot(cross,a)*a);return np.stack([a,b,np.cross(a,b)])
def mapped(p,region,center,A,target):
 name=p.get('exportName',p['id']+'_'+p['name'].upper().replace(' ','_'));v,t,n=source(p);v=((v-center)@A+target).astype('<f4');n=n@np.linalg.inv(A).T;n/=np.maximum(1.e-9,np.linalg.norm(n,axis=1,keepdims=True));t=t.astype('<u4')
 assert np.linalg.det(A)>0
 Path('extra.bin').write_bytes(struct.pack('<II',len(v),len(t))+v.tobytes()+t.tobytes())
 subprocess.run(['./voxelize','extra.bin','extra.rle'],check=True);r=np.fromfile('extra.rle','<i2').reshape(-1,4);assert len(r)>0
 np.savez_compressed(Path('bones')/sub/(name+'.npz'),p=v,t=t,n=np.rint(127*n).astype('i1'),r=r,region=region)
 lookup[name]=dict(atlasId=p['id'],label=p.get('displayLabel',p['name']),kind=p['kind'],attachment=p['joint'],originalTriangles=len(t),referenceFit=True)
def chain(name,prox):
 data=np.load(f'../pair/native/{sub}/{name}.npz');mask=data['mask'].astype(bool);space=data['spacing'];origin=data['origin'];ix=np.argwhere(mask);xyz=ix[:,::-1]*space+origin
 dist=cKDTree(prox).query(xyz)[0];depth=distance_transform_edt(np.pad(mask,1),sampling=tuple(space[::-1]))[1:-1,1:-1,1:-1];d=depth[tuple(ix.T)];base=ix[np.argmin(dist-.48*d)];cost=np.where(mask,1+.9/np.maximum(depth,.2),np.inf)
 walker=MCP_Geometric(cost,sampling=tuple(space[::-1]));distance,_=walker.find_costs([tuple(base)]);valid=np.isfinite(distance)
 end=np.unravel_index(np.argmax(np.where(valid,distance,0)),mask.shape);route=np.asarray(walker.traceback(end))[:,::-1]*space+origin
 route=gaussian_filter1d(route,2.,axis=0,mode='nearest');c=np.r_[0,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
 def pos(f):return np.array([np.interp(f*c[-1],c,route[:,i]) for i in range(3)])
 return pos,c[-1],len(ix)*np.prod(space)
def fingers():
 for side in ('left','right'):
  for kind in ['hand','foot']:
   meta='metacarpal' if kind=='hand' else 'metatarsal'
   for digit,suffix in enumerate((['thumb','index finger','middle finger','ring finger','little finger'] if kind=='hand' else ['big toe','second toe','third toe','fourth toe','little toe']),1):
    pset=[labels[n] for rank in ['proximal','middle','distal'] if (n:=f'{rank} phalanx of {side} {suffix}') in labels]
    sideid=side.upper();stem=meta.upper();coarse=f'PHALANGE_{kind.upper()}_{digit}_{sideid}'
    dstbase=ct(sub,f'{stem}_{digit}_{sideid}')
    sbase=prior(f'{side} {ordinal[digit-1]} {meta} bone')
    across=prior(f'{side} fifth {meta} bone').mean(0)-prior(f'{side} first {meta} bone').mean(0)
    tacross=ct(sub,f'{stem}_5_{sideid}').mean(0)-ct(sub,f'{stem}_1_{sideid}').mean(0)
    path,tarLen,tarVol=chain(coarse,dstbase)
    seg=[];last=sbase.mean(0);vol=0
    for p in pset:
     v=prior(p['name'].lower());mid=v.mean(0);ax=np.linalg.svd(v-mid,full_matrices=False)[2][0];ax*=1 if (mid-last)@ax>0 else -1
     dots=(v-mid)@ax;lo,hi=np.percentile(dots,[1,99]);start=v[dots<lo].mean(0);end=v[dots>hi].mean(0);seg.append((p,start,end,np.linalg.norm(end-start)));last=mid;vol+=p['occupied']*(p['voxelMm']**3)
    lengths=np.array([x[-1] for x in seg]);gaps=np.full(len(seg)-1,.85);total=lengths.sum()+gaps.sum()
    # Use atlas joint ends and the subject's curved digit, preserving a small interval at each joint.
    arc=0;scale=np.clip(np.sqrt(tarVol/vol*total/tarLen),.75,1.38)
    for j,(p,start,end,L) in enumerate(seg):
     aa=path(arc/total);bb=path((arc+L)/total);ax=end-start;bx=bb-aa
     A=basis(ax,across).T@np.diag([np.linalg.norm(bx)/L,scale,scale])@basis(bx,tacross)
     mapped(p,f'{kind.upper()}_{sideid}',start,A,aa);arc+=L+(gaps[j] if j<len(gaps) else 0)
def pctbox(v):return np.percentile(v,[1,99],axis=0)
def anchor_on(v,pos,num=18):
 return v[cKDTree(v).query(pos,k=min(len(v),num))[1]].mean(0)
def closest(a,b):
 d,j=cKDTree(b).query(a);sel=d<=np.percentile(d,2.5);return a[sel].mean(0),b[j[sel]].mean(0)
def rib_tip(v,sign):
 front=v[v[:,1]<np.percentile(v[:,1],16)];q=sign*front[:,0];return front[q<=np.percentile(q,9)].mean(0)
def cartilage():
 st=np.concatenate([prior(s) for s in ('manubrium','body of sternum','xiphoid process')]);ts=ct(sub,'STERNUM');sbox=pctbox(st);tbox=pctbox(ts)
 for side,sign in [('left',1),('right',-1)]:
  for i in range(1,8):
   p=labels[f'{side} {ordinal[i-1]} costal cartilage'];v=prior(p['name'].lower());sR,_=closest(v,prior(f'{side} {ordinal[i-1]} rib'));sS,_=closest(v,st)
   tarR=rib_tip(ct(sub,f'RIB_{i}_{side.upper()}'),sign)
   targetAS=tbox[0]+(sS-sbox[0])/(sbox[1]-sbox[0])*(tbox[1]-tbox[0]);tarS=anchor_on(ts,targetAS)
   length=np.linalg.norm(tarS-tarR)/np.linalg.norm(sS-sR);A=basis(sS-sR,[0,0,1]).T@np.diag([length,1.,1.])@basis(tarS-tarR,[0,0,1]);mapped(p,'THORAX',sR,A,tarR)
def vertebra_name(code):
 if code=='S':return 'sacrum'
 n=int(code[1:]);return 'axis' if code=='C2' else ordinal[n-1]+' '+{'C':'cervical','L':'lumbar','T':'thoracic'}[code[0]]+' vertebra'
def anterior_body(v):return v[v[:,1]<=np.percentile(v[:,1],40)]
def endplate(v,upper):
 z=v[:,2];return v[z>=np.percentile(z,83)].mean(0) if upper else v[z<=np.percentile(z,17)].mean(0)
def disks():
 allCodes=[f'C{i}' for i in range(2,8)]+[f'T{i}' for i in range(1,13)]+[f'L{i}' for i in range(1,6)]+['S']
 diskParts={p['joint']:p for p in parts if 'disk' in p['name'].lower()}
 if sub=='02_Female':allCodes.insert(-1,'L6')
 for a,b in zip(allCodes,allCodes[1:]):
  p=diskParts.get(a,diskParts['T11'] if a=='T12' else diskParts['L5']).copy()
  if a not in diskParts:p.update(exportName='FITTED_DISK_'+a,displayLabel='Fitted intervertebral disc '+a)
  dstNext=b
  upper=anterior_body(ct(sub,'VERTEBRA_'+a));lower=anterior_body(ct(sub,'SACRUM' if dstNext=='S' else 'VERTEBRA_'+dstNext))
  u=endplate(upper,False);l=endplate(lower,True);center=(u+l)/2
  refUp=anterior_body(prior(vertebra_name('L5' if a=='L6' else a)));refLo=anterior_body(prior(vertebra_name('L5' if b=='L6' else b)));vec=refUp.mean(0)-refLo.mean(0) if b!='L6' else np.array([0.,-.15,1.]);tar=upper.mean(0)-lower.mean(0)
  v=prior(p['name'].lower());scale=np.clip(np.ptp(upper[:,0])/np.ptp(refUp[:,0]),.79,1.23);A=basis(vec,[1,0,0]).T@np.diag([.94,scale,scale])@basis(tar,[1,0,0]);mapped(p,'SPINAL_COLUMN',v.mean(0),A,center)
if __name__=='__main__':
 for sub in ['01_Male','02_Female']:
  fingers();cartilage();disks();print(sub,len(lookup),flush=True)
 Path('extra-parts.json').write_text(json.dumps(lookup,indent=2))
