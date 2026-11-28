"""Register six superficial cervical and auricular nerve labels under the atlas skin."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, map_coordinates
from posed import mesh

DATA = Path(__file__).resolve().parents[1]/'data'
center = np.array([-1.,-83.])
NERVES = ['FJ3936','FJ3898','FJ3931','FJ3893','FJ4001','FJ3973']

def shell(load):
 v,f=load('FJ2810');v[:,:2]-=center;t=v[f]
 angles=np.arange(360)*np.pi/180;dx,dy=np.cos(angles),np.sin(angles);R=[]
 for z in np.arange(1350,1651)+.031:
  cut=t[(t[:,:,2].min(1)<=z)&(t[:,:,2].max(1)>z)]
  # Collect the two intersections of each triangle with the horizontal plane.
  pts=np.zeros((len(cut),2,2));count=np.zeros(len(cut),int)
  for i,j in [(0,1),(1,2),(2,0)]:
   mask=(cut[:,i,2]>z)!=(cut[:,j,2]>z);pick=np.flatnonzero(mask);d=cut[pick,j]-cut[pick,i]
   pts[pick,count[pick]]=cut[pick,i,:2]+d[:,:2]*((z-cut[pick,i,2])/d[:,2])[:,None];count[pick]+=1
  a=pts[:,0];e=pts[:,1]-a
  det=dx*e[:,1,None]-dy*e[:,0,None];det[abs(det)<1e-8]=np.nan
  line=(a[:,0,None]*dy-a[:,1,None]*dx)/det
  dist=(a[:,0]*e[:,1]-a[:,1]*e[:,0])[:,None]/det
  R.append(np.max(np.where((line>=0)&(line<=1)&(dist>0),dist,0),axis=0,initial=0))
 return np.array(R)

def sample(field,z,theta):
    padded=np.pad(field,((0,0),(1,1)),mode='wrap')
    return map_coordinates(padded,[z-1350.031,theta+1],order=1,mode='nearest')


def main(work):
    parts={p['id']:p for p in json.loads((DATA/'anatomy.json').read_text())['parts']}
    load=lambda id:mesh(parts[id],work)
    skin=shell(load)
    output=dict(center=center.tolist(),offsets={},measurements={})
    # Dilate the required translation along each nerve so the whole local
    # cross-section moves under the skin without flattening its outer side.
    for id in NERVES:
        v,faces=load(id)
        def polar(v):
            d=v[:,:2]-center
            return np.linalg.norm(d,axis=1),np.arctan2(d[:,1],d[:,0])*180/np.pi%360
        def clearance(v):
            r,t=polar(v)
            return sample(skin,v[:,2],t)-r
        def probes(v):
            return np.vstack((v,v[faces].mean(1),(v[faces[:,0]]+v[faces[:,1]])/2,
                              (v[faces[:,1]]+v[faces[:,2]])/2,(v[faces[:,0]]+v[faces[:,2]])/2))
        q=probes(v)
        r,t=polar(q)
        gap=clearance(q)
        demand=np.zeros_like(skin)
        np.maximum.at(demand,(np.clip(np.rint(q[:,2]-1350.031).astype(int),0,len(skin)-1),
                              np.rint(t).astype(int)%360),np.maximum(0,1.0-gap))
        demand=maximum_filter(demand,(9,9),mode=('nearest','wrap'))
        demand=gaussian_filter(demand,1.15,mode=('nearest','wrap'))
        r,t=polar(v)
        shift=sample(demand,v[:,2],t)*np.clip((14-clearance(v))/6,0,1)
        shift=np.round(shift,4)
        moved=v.copy()
        moved[:,:2]-=(v[:,:2]-center)*(shift/np.maximum(.01,r))[:,None]
        fitted=clearance(probes(moved))
        output['offsets'][id]=[[int(i),float(shift[i])] for i in np.flatnonzero(shift)]
        output['measurements'][id]=dict(beforeMm=float(gap.min()),afterMm=float(fitted.min()))
        assert fitted.min()>0,(id,fitted.min())
    (DATA/'neck-surface-fit.json').write_text(json.dumps(output,separators=(',',':')))
    print(output['measurements'])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bake',type=Path)
    main(parser.parse_args().bake)
