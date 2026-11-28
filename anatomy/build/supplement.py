"""Bake lung lobes from the 3.0 atlas and registered complementary Z-Anatomy nerve groups."""
from pathlib import Path
import struct,json,os,argparse,zipfile,numpy as np
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
from bake import build,triangles
ROOT=Path(__file__).resolve().parents[1]
def stl(path):
 raw=np.fromfile(path,offset=84,dtype=[('n','<f4',3),('v','<f4',(3,3)),('a','<u2')]);flat=raw['v'].copy().reshape(-1,3);v,f=np.unique(flat,axis=0,return_inverse=True);return v,f.reshape(-1,3)
def raw_obj(v,f):
 from io import BytesIO
 o=BytesIO();np.savetxt(o,v,fmt='v %.5f %.5f %.5f');np.savetxt(o,f+1,fmt='f %d %d %d');return o.getvalue()
def seal_tube_ends(v,f):
 # Curve-to-mesh export leaves open cut ends. Cap each oriented perimeter before ray-pair filling.
 from collections import defaultdict
 v,inverse=np.unique(np.round(v,5),axis=0,return_inverse=True);f=inverse[f]
 f=f[(f[:,0]!=f[:,1])&(f[:,0]!=f[:,2])&(f[:,1]!=f[:,2])]
 edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);_,order,count=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
 boundary=edges[order[count==1]];adj=defaultdict(set);oriented=set(map(tuple,boundary.tolist()))
 for a,b in boundary:adj[int(a)].add(int(b));adj[int(b)].add(int(a))
 centers=[];caps=[];diameters=[]
 while adj:
  start=next(iter(adj));a=start;loop=[a]
  while True:
   if not adj.get(a):break
   b=min(adj[a],key=lambda x:(x!=start,(a,x) not in oriented,x))
   adj[a].remove(b);adj[b].remove(a)
   if not adj[a]:del adj[a]
   if b in adj and not adj[b]:del adj[b]
   if b==start:break
   loop.append(b);a=b
  if len(loop)<3 or b!=start:continue
  vi=len(v)+len(centers);centers.append(v[loop].mean(0));diameters.append(float(np.linalg.norm(np.ptp(v[loop],axis=0))))
  pairs=list(zip(loop,loop[1:]+loop[:1]))
  forward=sum((a,b) in oriented for a,b in pairs)>=len(pairs)/2
  caps.extend((b,a,vi) if forward else (a,b,vi) for a,b in pairs)
 if caps:v=np.concatenate([v,centers]);f=np.concatenate([f,caps])
 return v,f,diameters
def fit(q,target):
 # The atlas revisions use mm and the same axes. Estimate only global translation on common organs.
 def med(v):return (np.max(v,0)+np.min(v,0))*.5
 t=med(target)-med(q);tree=cKDTree(target)
 for i in range(8):
  d,idx=tree.query(q+t);good=d<np.quantile(d,.7);t+=np.median(target[idx[good]]-q[good]-t,axis=0)
 return t
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('inputs',type=Path);ap.add_argument('work',type=Path);args=ap.parse_args();inp=args.inputs;work=args.work;z=zipfile.ZipFile(inp/'isa.zip')
 def atlas(id):return triangles(z.read(next(s for s in z.namelist() if s.endswith('/'+id+'.obj'))))[0]
 # An abdominal organ, an upper-arm bone and a shoulder muscle bound the thoracic region. Retain individual landmark residuals.
 anchors=[('FMA23131','FJ3262'),('FMA7148','FJ2564'),('FMA13415','FJ1504M')]
 translations=[fit(stl(inp/'lungs'/(a+'.stl'))[0],atlas(b)) for a,b in anchors];tr=np.median(translations,axis=0)
 register={'lungTranslationMm':tr.tolist(),'landmarkTranslationsMm':dict((a,t.tolist()) for (a,_),t in zip(anchors,translations)),'nerveGroups':{}}
 lobes={'FMA7333':'Upper lobe of right lung','FMA7383':'Middle lobe of right lung','FMA7337':'Lower lobe of right lung','FMA7370':'Upper lobe of left lung','FMA7371':'Lower lobe of left lung'}
 for id,name in lobes.items():
  v,f=stl(inp/'lungs'/(id+'.stl'));build((work,dict(id=id,name=name,conceptId=id,source='BodyParts3D 3.0',system='respiratory'),raw_obj(v+tr,f)))
 obj=json.loads((inp/'za/structures.json').read_text());meta=json.loads((inp/'dr-details.json').read_text());origin=np.array(meta['coordinateConversion']['origin']);scale=meta['coordinateConversion']['scale']
 for group in obj:
  id=group['id'].split(':')[1];pack=(inp/'za'/(id+'.bin')).read_bytes();nv,nf=struct.unpack_from('<II',pack)
  coords=np.frombuffer(pack,'<f4',nv*3,8).reshape(-1,3)+np.array(group['original']['position'])
  assert np.max(np.abs(np.ptp(coords,axis=0)-group['size']))<.003,id
  v=coords[:,[0,2,1]]*[1,-1,1]/scale+origin;f=np.frombuffer(pack,'<u4',nf*3,8+nv*12).reshape(-1,3)
  name=group['sourceObjects'][0] if len(group['sourceObjects'])==1 else id.removeprefix('za-').replace('-',' ')+' nerve group'
  v,f,ends=seal_tube_ends(v,f);register.setdefault('nerveEndCaps',{})[id]=dict(count=len(ends),maxDiagonalMm=round(max(ends,default=0),3));register['nerveGroups'][id]=group['sourceObjects'];build((work,dict(id=id,name=name,source='Z-Anatomy',system='nervous',extra=True),raw_obj(v,f)))
 (ROOT/'data/registration.json').write_text(json.dumps(register,indent=2));print(tr,translations,len(register['nerveGroups']))
