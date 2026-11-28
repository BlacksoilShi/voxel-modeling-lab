"""Audit every stored rest slab, the arm snapshots, and flow balance inside one cardiac period."""
import json,sys,zlib,gzip
from pathlib import Path
from collections import Counter
import numpy as np
from posed import deform,signed
ROOT=Path(__file__).resolve().parents[1];data=ROOT/'data'
def report():
 parts=json.loads((data/'anatomy.json').read_text())['parts'];lookup={p['id']:p for p in parts};rig=json.loads((data/'rig.json').read_text());poses=json.loads((data/'poses.json').read_text());circ=json.loads((data/'circulation.json').read_text())
 counts=Counter();comparisons=[];meshComparisons=[];exceptions=[];total=0;rows=0
 for p in parts:
  n=0;lines=0;shard,off=p['volume'];s=p['scale']
  with (data/f"volume-{p['group']}-{shard}.bin").open('rb') as f:
   for k,a,b in p['slabs']:
    f.seek(off+a);r=np.frombuffer(zlib.decompress(f.read(b)),dtype='<i2').reshape(-1,4)
    assert len(r) and (r[:,1]>0).all() and (r[:,3]//(8*s)==k).all()
    same=(r[1:,2:]==r[:-1,2:]).all(1);assert (r[1:,0][same]>=r[:-1,0][same]+r[:-1,1][same]).all()
    n+=int(r[:,1].sum());lines+=len(r)
  assert n==p['voxels'] and lines==p['rows'] and n>0;pvol=n/s**3/1000;ref=p['atlasVolumeCm3']
  if ref>=.05:comparisons.append(abs(pvol-ref)/ref*100)
  mi,start,length=p['mesh'];key=(p['group'],mi)
  if key!=globals().get('_last_key'):
   globals()['_last_key']=key;globals()['_mesh_data']=gzip.decompress((data/f'mesh-{key[0]}-{key[1]}.gz').read_bytes())
  raw=memoryview(globals()['_mesh_data'])[start:start+length];nv=p['vertices'];v=np.frombuffer(raw,'<u2',nv*3).reshape(-1,3)/32;f=np.frombuffer(raw,'<u2' if nv<65536 else '<u4',offset=nv*9).reshape(-1,3)
  geom=signed(v,f)/1000
  if geom>=.05:
   error=abs(pvol/geom-1)*100;meshComparisons.append(error)
   if error>5:exceptions.append(dict(id=p['id'],name=p['name'],pct=round(error,2)))
  total+=n;rows+=lines;counts[p['group']]+=1
 outcome={}
 for name,m in rig['muscles'].items():
  p=lookup[name];path=np.asarray(m['path']);vp=deform(p,path,np.radians(75),rig,rig['muscleBulk'][name][15]);length=lambda a:np.linalg.norm(np.diff(a,axis=0),axis=1).sum()
  outcome[name]=round(float(length(vp)-length(path)),2)
  assert np.linalg.norm(path[0]-vp[0])<1e-4
  fixed=np.array(rig['pivot']);ax=np.array(rig['axis']);start=path[-1]-fixed;end=vp[-1]-fixed
  assert abs(np.linalg.norm(start)-np.linalg.norm(end))<.02 and abs(start@ax-end@ax)<.02
 for lab,pose in poses['poses'].items():
  with (data/('pose-'+lab+'.bin')).open('rb') as f:
   for fid,p in pose['parts'].items():
    totalPose=0
    for k,a,b in p['slabs']:
     f.seek(p['offset']+a);r=np.frombuffer(zlib.decompress(f.read(b)),'<i2').reshape(-1,4);assert (r[:,1]>0).all();totalPose+=int(r[:,1].sum())
    assert totalPose==p['voxels'] and totalPose>0
 tr=np.asarray(circ['trace']);q=tr[:,17:25];assert np.all(q[:,[0,1,4,5]]>=0) and not ((q[:,4]>.1)&(q[:,5]>.1)).any() and not ((q[:,0]>.1)&(q[:,1]>.1)).any()
 cycle=[round(float(x),3) for x in np.mean(q,axis=0)*circ['period']];assert max(cycle)-min(cycle)<.1
 assert len(rig['headYaw'])==len(rig['motion']['angles']) and len(poses['poses'])==3
 assert all(v<1 for v in poses['muscleVolumeMaxErrorPct'].values())
 assert all(v>0 if 'triceps' in lookup[k]['name'] else v<0 for k,v in outcome.items())
 return dict(parts=len(parts),counts=counts,labelVoxelCount=total,occupancyRuns=rows,meshVolumeComparison=dict(minMeshVolumeCm3=.05,structures=len(meshComparisons),medianAbsolutePercent=round(float(np.median(meshComparisons)),3),p95AbsolutePercent=round(float(np.percentile(meshComparisons,95)),3),overFivePercent=exceptions),sourceVolumeComparison=dict(minSourceVolumeCm3=.05,structures=len(comparisons),medianAbsolutePercent=round(float(np.median(comparisons)),2),p95AbsolutePercent=round(float(np.percentile(comparisons,95)),2)),musclePathLengthChangeAt75Mm=outcome,muscleClosedMeshVolumeMaxErrorPct=poses['muscleVolumeMaxErrorPct'],posedStructureCounts={k:len(v['parts']) for k,v in poses['poses'].items()},cardiacCycleIntegratedFlowMl=cycle,cardiac=circ['stats'])
if __name__=='__main__':
 r=report();(data/'validation.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
