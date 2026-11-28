"""Quantify registration overlap on a 1-mm audit lattice over the entire lung envelope."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from serve import parts,plane,ROOT
def main():
 psets={'lung':set(),'heart':set(),'liver':set(),'rib':set(),'bronchi':set(),'diaphragm':set()}
 for i,p in enumerate(parts):
  n=p['name'].lower()
  if p['id'] in ['FMA7333','FMA7383','FMA7337','FMA7370','FMA7371']:psets['lung'].add(i)
  elif p['group']=='cardiac':psets['heart'].add(i)
  elif 'hepatovenous segment' in n or 'caudate lobe of liver'==n:psets['liver'].add(i)
  elif p['group']=='skeletal' and 'rib' in n:psets['rib'].add(i)
  elif p['group']=='respiratory' and 'bronchial tree' in n:psets['bronchi'].add(i)
  elif p['id']=='FJ3131':psets['diaphragm'].add(i)
 masks={};total={key:0 for key in psets};overlap=total.copy()
 for z in range(1070,1390):
  for k,items in psets.items():
   dif=np.zeros((265,331),'i2')
   for i in items:
    p=parts[i];s=p['scale'];r=np.frombuffer(plane(i,z+.5),'<i2').reshape(-1,4).astype(int)
    r=r[r[:,2]%s==s//2];x,n,y,_=r.T
    a=np.clip(np.ceil(x/s-.5).astype(int)+165,0,330);b=np.clip(np.ceil((x+n)/s-.5).astype(int)+165,0,330);y=y//s+235
    use=(y>=0)&(y<265)&(b>a)
    np.add.at(dif,(y[use],a[use]),1);np.add.at(dif,(y[use],b[use]),-1)
   masks[k]=np.cumsum(dif[:,:-1],axis=1)>0;total[k]+=int(masks[k].sum())
  for k in psets:overlap[k]+=int((masks[k]&masks['lung']).sum())
 return dict(latticeMm=1,lungUnionMl=total['lung']/1000,intersectionMl={k:v/1000 for k,v in overlap.items() if k!='lung'},bronchialOccupancyInsideLungPct=round(overlap['bronchi']/max(total['bronchi'],1)*100,2),registration='BodyParts3D 3.0 lung lobes translated into atlas 4.0 frame')
if __name__=='__main__':
 r=main();print(r);(ROOT/'data'/'thorax-validation.json').write_text(json.dumps(r,indent=2))
