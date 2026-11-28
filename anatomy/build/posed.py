"""Revoxelize selected coupled arm tissues on the fixed lattice; keep a full row index for each snapshot."""
from pathlib import Path
import argparse,base64,gzip,json,struct,sys,tempfile,zlib,zipfile,subprocess
import numpy as np
from scipy.optimize import brentq
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
def smooth(a,b,x):
 t=np.clip((x-a)/(b-a),0,1);return t*t*(3-2*t)
def rotate(v,p,axis,theta):
 d=v-p;th=np.asarray(theta).reshape(-1,1);return p+d*np.cos(th)+np.cross(axis,d)*np.sin(th)+(d@axis)[:,None]*axis*(1-np.cos(th))
def signed(v,t):
 a,b,c=v[t].transpose(1,0,2);return abs(np.einsum('ij,ij->',a-v.mean(0),np.cross(b-a,c-a))/6)
def mesh(part,work):
 r=gzip.decompress((work/part['id']/'mesh').read_bytes());n=part['vertices'];v=np.frombuffer(r,'<u2',3*n).reshape(-1,3)/32+part['bounds'][0];f=np.frombuffer(r,'<u2' if n<65536 else '<u4',offset=9*n).reshape(-1,3);return v,f
def deform(p,v,theta,rig,bulk=None):
 pivot=np.array(rig['pivot']);axis=np.array(rig['axis']);x,y,z=v.T
 if p['id'] in rig['muscles']:
  path=np.array(rig['muscles'][p['id']]['path']);o,e=path[0],path[-1];t=np.clip((o[2]-z)/(o[2]-e[2]),0,1)[:,None]
  delta=rotate(e[None],pivot,axis,theta)[0]-e;direction=(e-o)/np.linalg.norm(e-o);rad=v-(o+t*(e-o));rad-=(rad@direction)[:,None]*direction
  if p['id']=='FJ1487M':
   sleeve=1-smooth(pivot[2]-35,pivot[2]+70,z)
   return rotate(v+rad*bulk*np.sin(np.pi*t),pivot,axis,theta*sleeve)
  return v+delta*t*t+rad*bulk*np.sin(np.pi*t)
 if p['group']=='skeletal':w=float(p['id']!='FJ3262' and p['id']!='FJ3279')
 else:
  lower=np.maximum(0,pivot[2]-z);side=1-smooth(60,112,np.hypot(x-(pivot[0]+lower*.25),(y-(pivot[1]-lower*.22))*.75))
  if p['id']=='FJ2810' and 'skinArmMask' in rig:
   mask=np.unpackbits(np.frombuffer(base64.b64decode(rig['skinArmMask']),'u1'),bitorder='little')[:len(v)]
   side=mask.astype(float)
  elif p['id'] in rig.get('armLabels',[]):side=np.ones_like(z)
  w=side*smooth(425,615,z)*(1-smooth(pivot[2]-50,pivot[2]+75,z))
 out=rotate(v,pivot,axis,theta*w)
 if p['group']=='nerve':out[:,2]+=2*np.sin(theta)*np.sin(np.pi*w)
 return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument('work',type=Path);a=ap.parse_args();work=a.work;data=ROOT/'data';rig=json.loads((data/'rig.json').read_text());parts=json.loads((data/'anatomy.json').read_text())['parts']
 # Isolate left arm by connected skin below the upper arm, where an air gap separates it from the trunk.
 from scipy.sparse import coo_matrix
 from scipy.sparse.csgraph import connected_components
 skin=next(p for p in parts if p['id']=='FJ2810');sv,sf=mesh(skin,work);valid=sv[:,2]<rig['pivot'][2]+78
 faces=sf[valid[sf].all(1)];edge=np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
 graph=coo_matrix((np.ones(len(edge),'u1'),(edge[:,0],edge[:,1])),shape=(len(sv),len(sv))).tocsr()
 _,cc=connected_components(graph,directed=False);filled=np.bincount(cc,weights=valid);xmean=np.bincount(cc,weights=sv[:,0]*valid)/np.maximum(filled,1)
 armIds=(xmean>162)&(filled>=3);mask=valid&armIds[cc]
 rig['skinArmMask']=base64.b64encode(np.packbits(mask,bitorder='little')).decode()
 rig['skinArmVertices']=int(mask.sum());assert mask.sum()>1000
 rig['armLabels']=[p['id'] for p in parts if p['id'] in ['FJ4224','FJ4225','FJ4240','FJ4258','FJ2216','FJ2219','FJ2242','FJ2258'] or p['group'] in ['arterial','venous','muscular','nerve','connective'] and p['bounds'][0][0]>145 and p['bounds'][0][2]>520 and p['bounds'][1][2]<1130]
 curves={};limits={}
 for p in parts:
  if p['id'] not in rig['muscles']:continue
  v,f=mesh(p,work);orig=signed(v,f);vals=[];err=[]
  for angle in range(0,116,5):
   theta=np.radians(angle);func=lambda b:signed(deform(p,v,theta,rig,b),f)/orig-1
   grid=np.linspace(-.65,.85,16);fs=[func(b) for b in grid];options=[brentq(func,x,y) for x,y,fx,fy in zip(grid,grid[1:],fs,fs[1:]) if fx*fy<0]
   best=min(options,key=abs) if options else grid[np.argmin(np.abs(fs))];vals.append(round(float(best),6));err.append(abs(func(best)))
  curves[p['id']]=vals;limits[p['id']]=round(max(err)*100,4)
 rig['muscleBulk']=curves;(data/'rig.json').write_text(json.dumps(rig,separators=(',',':')))
 selected=[p for p in parts if p['id'] in set(curves)|{'FJ4224','FJ4225','FJ4258','FJ4240','FJ2219','FJ2242','FJ2258','FJ2810','FJ3262','FJ3277','FJ3286'} or p['group']=='skeletal' and p['bounds'][0][0]>165 and 525<p['bounds'][0][2] and p['bounds'][1][2]<930]
 ids=[p['id'] for p in selected];movement=rig['motion']['angles'];targets={'capture-min':min(movement),'capture-max':max(movement),'flex75':75};descriptor=dict(poses={},muscleVolumeMaxErrorPct=limits)
 for label,angle in targets.items():
  entries={};payload=bytearray()
  def calc(p):
   v,f=mesh(p,work);theta=np.radians(angle);bulk=np.interp(angle,np.arange(0,116,5),curves[p['id']]) if p['id'] in curves else None;vp=deform(p,v,theta,rig,bulk).astype('<f4');s=p['scale']
   with tempfile.TemporaryDirectory(dir=work) as td:
    src=Path(td)/'mesh';out=Path(td)/'rows';src.write_bytes(struct.pack('<II',len(v),len(f))+vp.tobytes()+f.astype('<u4').tobytes());subprocess.run([str(work/'voxelize'),str(src),str(out),str(s)],check=True);rows=np.fromfile(out,dtype='<i2').reshape(-1,4)
   # For the skin retain only rows around the left shoulder-to-hand region; label as an explicit ROI.
   if p['id']=='FJ2810':rows=rows[(rows[:,3]>490*s)&(rows[:,3]<1400*s)&((rows[:,0]+rows[:,1])>110*s)].copy();end=rows[:,0].astype(int)+rows[:,1];rows[:,0]=np.maximum(rows[:,0],110*s);rows[:,1]=end-rows[:,0]
   boundaries=np.r_[0,np.where(np.diff(rows[:,3].astype('i4')//(s*8)))[0]+1,len(rows)];bin=bytearray();index=[]
   for a,b in zip(boundaries,boundaries[1:]):
    if a==b:continue
    packed=zlib.compress(rows[a:b].tobytes(),4);index.append([int(rows[a,3])//(s*8),len(bin),len(packed)]);bin.extend(packed)
   return p['id'],index,bin,int(rows[:,1].sum(dtype='i8'))
  with ThreadPoolExecutor(3) as ex:
   for id,index,b,n in ex.map(calc,selected):
    start=len(payload);payload.extend(b);entries[id]=dict(slabs=index,offset=start,voxels=n)
  (data/('pose-'+label+'.bin')).write_bytes(payload);descriptor['poses'][label]=dict(angle=angle,frame=movement.index(angle)+1 if label.startswith('capture') else None,parts=entries);print(label,len(ids),len(payload),flush=True)
 (data/'poses.json').write_text(json.dumps(descriptor,separators=(',',':')))
if __name__=='__main__':main()
