"""Register denser BodyParts3D surfaces. Keep the contact atlas and its index space."""
import argparse
import gzip
import hashlib
import json
import re
import struct
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from attachments import closest_point, stl
from posed import mesh

DATA=Path(__file__).resolve().parents[1]/'data'
REV='2c83c698788cff57f6317bddcf712e7acfbea7d8'
BASE=f'https://raw.githubusercontent.com/Kevin-Mattheus-Moerman/BodyParts3D/{REV}/assets/BodyParts3D_data/stl/'
def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)

def normals(v,f):
    tri=v[f]
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    n=np.zeros_like(v,dtype=float)
    for col in f.T:
        np.add.at(n,col,cross)
    return unit(n),np.linalg.norm(cross,axis=1)

def probes(v,f,area,n=1800):
    rng=np.random.default_rng(158)
    tri=v[f[rng.choice(len(f),n,p=area/area.sum())]]
    uv=rng.random((n,2))
    uv[uv.sum(1)>1]=1-uv[uv.sum(1)>1]
    return tri[:,0]+uv[:,0,None]*(tri[:,1]-tri[:,0])+uv[:,1,None]*(tri[:,2]-tri[:,0])

class Surface:
    def __init__(self,v,f):
        self.tri=v[f]
        self.tree=cKDTree(self.tri.mean(1))
    def project(self,p,with_normals=False):
        k=min(12,len(self.tri))
        _,ix=self.tree.query(p,k=k)
        candidates=closest_point(self.tri[ix].reshape(-1,3,3),np.repeat(p,k,axis=0)).reshape(-1,k,3)
        best=np.linalg.norm(candidates-p[:,None],axis=2).argmin(1)
        hit=candidates[np.arange(len(p)),best]
        if not with_normals:return hit
        tri=self.tri[ix[np.arange(len(p)),best]]
        return hit,unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))

def refined_samples(v,f,n):
    # Keep the order in which each undirected edge first appears around a face.
    edges=np.sort(f[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1)
    _,first=np.unique(edges,axis=0,return_index=True)
    edges=edges[np.sort(first)]
    return np.vstack((v,v[edges].mean(1))),np.vstack((n,unit(n[edges].sum(1))))

def quant_normal(n):
    return np.rint(np.clip(n,-1,1)*127).astype('i1').tobytes()

def process(p,record,work,src,cache):
    id=p['id']; fma=record['fma']
    source=src/(fma+'.stl')
    if not source.exists():
        subprocess.run(['curl','-fsSL','--retry','2',BASE+source.name,'-o',str(source)],check=True)
    raw=source.read_bytes()
    assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==record['sha'],source
    v,f=mesh(p,work);q,t=stl(source)
    if len(t)<1.3*len(f):return {'reason':'density'}
    size=np.ptp(v,axis=0)
    mid=(v.max(0)+v.min(0)-q.max(0)-q.min(0))*.5
    if np.linalg.norm(mid)>95 or np.max(np.abs(np.ptp(q,axis=0)-size)/(size+5))>.68:
        return {'reason':'bounds'}
    coarse=Surface(v,f);n,area=normals(v,f);hn,ha=normals(q,t)
    srcProbe=probes(q,t,ha);targetProbe=probes(v,f,area)
    shift=mid.copy();rot=np.eye(3);scale=1.
    for _ in range(10):
        curr=srcProbe+shift
        delta=np.median(coarse.project(curr)-curr,axis=0)
        shift+=delta
        if np.linalg.norm(delta)<.008:break
    dense=Surface(q,t)
    limit=min(3.0,max(.65,.4+.022*max(size)))
    def error():
        a=scale*(srcProbe@rot.T)+shift
        b=(targetProbe-shift)@rot/scale
        ds=np.r_[np.linalg.norm(coarse.project(a)-a,axis=1),scale*np.linalg.norm(dense.project(b)-b,axis=1)]
        return np.percentile(ds,[95,99])
    p95,p99=error()
    if p95>limit or p99>limit*2:
        # A second pass allows rotation and uniform scale. Shape proportions
        # are preserved. Lower-limb pose and body height differ between atlas editions.
        center=srcProbe.mean(0);scale=np.clip(np.linalg.norm(size)/np.linalg.norm(np.ptp(q,axis=0)),.90,1.12)
        anchor=center+mid
        for _ in range(18):
            rel=scale*(srcProbe-center)@rot.T;curr=rel+anchor
            hit,norm=coarse.project(curr,True);res=np.einsum('ij,ij->i',hit-curr,norm)
            good=np.linalg.norm(hit-curr,axis=1)<=np.percentile(np.linalg.norm(hit-curr,axis=1),88)
            jac=np.column_stack((np.cross(rel,norm),norm,np.einsum('ij,ij->i',rel,norm)))
            delta=np.linalg.lstsq(jac[good],res[good],rcond=1e-5)[0]
            rotation=Rotation.from_rotvec(np.clip(delta[:3],-.08,.08)).as_matrix()@rot
            if np.linalg.norm(Rotation.from_matrix(rotation).as_rotvec())>.42:break
            rot=rotation;anchor+=np.clip(delta[3:6],-3,3);scale=np.clip(scale*(1+np.clip(delta[6],-.02,.02)),.90,1.12)
            if np.linalg.norm(delta)<.0004:break
        shift=anchor-scale*(center@rot.T);p95,p99=error()
    if p95>limit or p99>limit*2:
        return {'reason':'surface-distance','p95':round(p95,3)}
    q=scale*q@rot.T+shift;hn=hn@rot.T
    pts,base=refined_samples(v,f,n)
    tree=cKDTree(q);out=np.empty_like(base)
    for j in range(0,len(pts),10000):
        x=pts[j:j+10000];ref=base[j:j+len(x)]
        dist,idx=tree.query(x,k=8)
        dot=np.einsum('nkd,nd->nk',hn[idx],ref)
        w=np.maximum(0,dot)**3/(.035+dist**2)
        avg=unit(np.einsum('nk,nkd->nd',w,hn[idx]))
        strength=np.clip(1-dist[:,0]/(limit*2+.5),0,1)*.88
        out[j:j+len(x)]=unit(ref*(1-strength[:,None])+avg*strength[:,None])
    low=q.min(0);encoded=np.rint((q-low)*32)
    assert encoded.max()<65536
    payload=encoded.astype('<u2').tobytes()+quant_normal(hn)+t.astype('<u2' if len(q)<65536 else '<u4').tobytes()
    (cache/(id+'.mesh')).write_bytes(payload)
    (cache/(id+'.normal')).write_bytes(quant_normal(out))
    return dict(fma=fma,triangles=len(t),vertices=len(q),origin=low.round(5).tolist(),
                normalCount=len(out),scale=round(scale,7),rotation=rot.round(7).tolist(),shiftMm=shift.round(5).tolist(),p95Mm=round(p95,3),sourceBlob=record['sha'])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ['work','stl','cache']:ap.add_argument(arg,type=Path)
    args=ap.parse_args();args.cache.mkdir(exist_ok=True,parents=True);args.stl.mkdir(exist_ok=True,parents=True)
    parts=json.loads((DATA/'anatomy.json').read_text())['parts']
    manifest=json.loads((DATA.parent/'sources/hd-stl.json').read_text());assert manifest['revision']==REV
    stls=manifest['stls'];names=manifest['names']
    byname={v.lower():k for k,v in names.items()}
    candidates=defaultdict(list);rejected={}
    for p in parts:
        id=byname.get(p['name'].lower(),p['fma']);m=stls.get(id)
        if not m or (m['size']-84)/50<=p['faces']*1.3:continue
        side=lambda s:set(re.findall(r'\b(left|right)\b',s.lower()))
        if side(names.get(id,''))!=side(p['name']):
            rejected[p['id']]='laterality';continue
        candidates[id].append(p)
    tasks=[]
    for fma,group in candidates.items():
        exact=[p for p in group if p['name'].lower()==names.get(fma,'').lower()]
        take=exact[0] if len(exact)==1 else group[0] if len(group)==1 else None
        for p in group:
            if p is take:tasks.append((p,dict(fma=fma,sha=stls[fma]['sha'])))
            else:rejected[p['id']]='ambiguous'
    def run(task):
        p,record=task
        return p,process(p,record,args.work,args.stl,args.cache)
    catalog={};buffers={};indices=defaultdict(int);groupCounts=Counter()
    def append(kind,p,binary):
        key=(kind,p['group']);buf=buffers.setdefault(key,bytearray())
        if len(buf)>6*1024**2:
            flush(key);indices[key]+=1
        address=[indices[key],len(buf),len(binary)];buf.extend(binary);return address
    def flush(key):
        k,g=key
        (DATA/f'hd-{k}-{g}-{indices[key]}.gz').write_bytes(gzip.compress(bytes(buffers[key]),6,mtime=0))
        buffers[key].clear()
    with ThreadPoolExecutor(4) as pool:
        for i,(p,record) in enumerate(pool.map(run,tasks),1):
            id=p['id']
            if 'reason' in record:rejected[id]=record['reason']
            else:
                for k in ['mesh','normal']:record[k]=append(k,p,(args.cache/(id+'.'+k)).read_bytes())
                catalog[id]=record;groupCounts[p['group']]+=1
            if i%75==0:print(i,'/',len(tasks),len(catalog),'accepted',flush=True)
    for key in buffers:flush(key)
    result=dict(revision=REV,parts=catalog,rejected=rejected,groupCounts=groupCounts)
    (DATA/'detail.json').write_text(json.dumps(result,separators=(',',':')))
    print('accepted',len(catalog),'of',len(tasks),'compared',dict(groupCounts),flush=True)
if __name__=='__main__':main()
