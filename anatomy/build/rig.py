"""Fit resting muscle paths and explicitly named attachment supports to the left elbow."""
import argparse,gzip,json,re,zipfile
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from bake import triangles
ROOT=Path(__file__).resolve().parents[1]
MUSCLES={
 'FJ1478M':('FJ3279','supraglenoid tubercle','FJ3277','radial tuberosity'),
 'FJ1512M':('FJ3279','coracoid process','FJ3277','radial tuberosity'),
 'FJ1486M':('FJ3262','anterior distal humerus','FJ3286','ulnar tuberosity and coronoid process'),
 'FJ1487M':('FJ3262','lateral supracondylar ridge','FJ3277','distal lateral radius'),
 'FJ1479M':('FJ3279','infraglenoid tubercle','FJ3286','olecranon'),
 'FJ1477M':('FJ3262','posterior proximal humerus','FJ3286','olecranon'),
 'FJ1480M':('FJ3262','posterior distal humerus','FJ3286','olecranon')}
def center(p):return np.median(p,axis=0)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('isa',type=Path);a=ap.parse_args();z=zipfile.ZipFile(a.isa);lookup={Path(k).stem:k for k in z.namelist() if k.endswith('.obj')}
 def mesh(id):return triangles(z.read(lookup[id]))[0]
 h=mesh('FJ3262');tip=h[h[:,2]<np.min(h[:,2])+24];pivot=center(tip)
 # Transverse axis fitted to medial/lateral distal-humeral bounds; a hinge approximation.
 lo=center(tip[tip[:,0]<np.quantile(tip[:,0],.15)]);hi=center(tip[tip[:,0]>np.quantile(tip[:,0],.85)])
 axis=lo-hi;axis/=np.linalg.norm(axis);rig=dict(pivot=pivot.tolist(),axis=axis.tolist(),muscles={},vessels={},centers={})
 for fid,(o,on,i,ins) in MUSCLES.items():
  v=mesh(fid);a,b=np.quantile(v[:,2],[.025,.975]);zs=np.linspace(b,a,17);step=(b-a)/16
  path=[center(v[np.abs(v[:,2]-x)<=step*.72]) if np.any(np.abs(v[:,2]-x)<=step*.72) else v[np.argmin(np.abs(v[:,2]-x))] for x in zs]
  def anchor(fid,level):
   near=mesh(fid);return near[cKDTree(near).query(level)[1]]
  path[0]=anchor(o,path[0]);path[-1]=anchor(i,path[-1])
  rig['muscles'][fid]=dict(origin=[o,on],insertion=[i,ins],path=np.round(path,3).tolist())
 centers={fid:center(mesh(fid)) for fid in ['FJ2422','FJ2423','FJ2424','FJ2425','FJ2426','FJ2427','FJ2420','FJ2421']}
 rig['centers']={fid:p.tolist() for fid,p in centers.items()}
 wall=mesh('FJ2428');dl=cKDTree(mesh('FJ2422')).query(wall)[0];dr=cKDTree(mesh('FJ2423')).query(wall)[0]
 rig['wallProximity']=np.rint(255*np.clip(1-(np.minimum(dl,dr)-1)/7,0,1)).astype(int).tolist()
 rig['bloodVolumesMl']=[97.0455,116.344,160.4984]
 for fid,ref,start,flow in [('FJ3413','FJ2426',True,5),('FJ2966','FJ2427',True,1),('FJ3645','FJ2424',False,7),('FJ3441','FJ2424',False,7),('FJ2925','FJ2425',False,3),('FJ2955','FJ2425',False,3),('FJ3020','FJ2425',False,3),('FJ3040','FJ2425',False,3)]:
  v=mesh(fid);mean=v.mean(0);axis=np.linalg.svd(v-mean,full_matrices=False)[2][0];proj=(v-mean)@axis;u,w=np.quantile(proj,[.02,.98]);step=(w-u)/17
  points=[];areas=[]
  for s in np.linspace(u,w,18):
   win=v[abs(proj-s)<step];p=win.mean(0) if len(win) else v[np.argmin(abs(proj-s))];points.append(p)
   radial=win-p if len(win) else np.ones((1,3));r=np.median(np.linalg.norm(radial-(radial@axis)[:,None]*axis,axis=1));areas.append(max(8,float(np.pi*r*r)))
  if (np.linalg.norm(points[0]-centers[ref])<np.linalg.norm(points[-1]-centers[ref]))!=start:points.reverse();areas.reverse()
  rig['vessels'][fid]=dict(path=np.round(points,3).tolist(),area=np.round(areas,2).tolist(),flow=flow)
 # Model flow division at parallel inlets by measured mesh cross section, no subject velocities.
 for flow in [3,7]:
  group=[v for v in rig['vessels'].values() if v['flow']==flow]
  total=sum(np.median(v['area']) for v in group)
  for v in group:v['fraction']=float(np.median(v['area'])/total)
 for v in rig['vessels'].values():v.setdefault('fraction',1.)
 axisBone=mesh('FJ3177');rig['neckPivot']=center(axisBone[axisBone[:,2]>np.quantile(axisBone[:,2],.80)]).tolist()
 text=(ROOT/'sources/gait.amc').read_text();rig['headYaw']=[float(row.split()[1]) for row in re.findall(r'^head ([^\n]+)',text,re.M)];angles=[float(x) for x in re.findall(r'^lradius ([-.\d]+)',text,re.M)]
 rig['motion']=dict(angles=angles,hz=120,source='CMU 35_01 / lradius.rx',mode='isolated elbow channel');print('pivot',pivot,'axis',rig['axis'],'capture',len(angles),min(angles),max(angles))
 (ROOT/'data'/'rig.json').write_text(json.dumps(rig,separators=(',',':')))
if __name__=='__main__':main()
