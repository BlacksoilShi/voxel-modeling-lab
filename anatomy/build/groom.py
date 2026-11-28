"""Trace illustrative head and eyebrow strands over the outside of the atlas hair shells."""
import gzip
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from attachments import closest_point

DATA = Path(__file__).resolve().parents[1] / 'data'


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def trace(part, count, steps, brow):
    shard, offset, length = part['mesh']
    binary = gzip.decompress((DATA / f'mesh-hair-{shard}.gz').read_bytes())[offset:offset + length]
    nv = part['vertices']
    v = np.frombuffer(binary, '<u2', 3*nv).reshape(-1,3)/32 + part['bounds'][0]
    tri = v[np.frombuffer(binary, '<u2' if nv<65536 else '<u4', offset=9*nv).reshape(-1,3)]
    mid = tri.mean(1)
    area = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    n = unit(area)
    center = np.array([0,-70,1538])
    outward = unit(mid-center) if not brow else np.tile([0,-1,0], (len(mid),1))
    if np.sum(area*outward)<0:n=-n
    allowed = (n*outward).sum(1)>.22
    tri=tri[allowed];n=n[allowed];mid=mid[allowed]
    weight=np.linalg.norm(area[allowed],axis=1)
    rng=np.random.default_rng(31415 if not brow else 9265)
    ix=rng.choice(len(tri), count, p=weight/weight.sum());uv=rng.random((count,2))
    uv[uv.sum(1)>1]=1-uv[uv.sum(1)>1]
    a,b,c=tri[ix].transpose(1,0,2)
    pos=a+uv[:,:1]*(b-a)+uv[:,1:]*(c-a);normal=n[ix]
    tree=cKDTree(mid)
    length=rng.uniform(2.4,6.8,count) if brow else rng.uniform(8,26,count)
    radius=rng.uniform(.029,.045,count);lift=rng.uniform(.08,.24,count) if brow else rng.uniform(.15,.58,count)
    sway=rng.uniform(-.24,.24,count);centers=[];colors=rng.integers(0,256,count,dtype='u1')
    for j,t in enumerate(np.linspace(0,1,steps)):
        rise=lift*np.sin(np.pi*t)+.08*t-.018*(1-t)
        centers.append(pos+normal*rise[:,None])
        if j==steps-1:break
        x,y,z=pos.T
        if brow:
            direction=np.column_stack((np.sign(x),sway*.18,.42-.010*np.abs(x)+sway))
        else:
            radial=unit(np.column_stack((x-7,y+62,np.zeros(count))))
            direction=radial + np.column_stack((-.40*radial[:,1]+sway,.40*radial[:,0],-.45-(1650-z)*.017))
        tangent=unit(direction-normal*(direction*normal).sum(1)[:,None])
        wanted=pos+tangent*(length/(steps-1))[:,None]
        _,idx=tree.query(wanted,k=9)
        candidate=closest_point(tri[idx].reshape(-1,3,3),np.repeat(wanted,9,axis=0)).reshape(-1,9,3)
        score=np.linalg.norm(candidate-wanted[:,None],axis=2)+2*np.maximum(0,.5-(n[idx]*normal[:,None]).sum(2))
        pick=score.argmin(1);next_pos=candidate[np.arange(count),pick];next_n=n[idx[np.arange(count),pick]]
        # Stop advancing at an open hairline rather than jumping to another shell.
        good=np.linalg.norm(next_pos-pos,axis=1)<2*length/(steps-1)
        pos=np.where(good[:,None],next_pos,pos);normal=np.where(good[:,None],next_n,normal)
    centers=np.stack(centers,axis=1)
    if brow:
        # The segmented eyebrow is a thick envelope. Seat each generated shaft
        # on the actual anterior skin, preserving its traced direction.
        skin=next(p for p in json.loads((DATA/'anatomy.json').read_text())['parts'] if p['id']=='FJ2810')
        sh,of,ln=skin['mesh'];nv=skin['vertices']
        raw=gzip.decompress((DATA/f'mesh-skin-{sh}.gz').read_bytes())[of:of+ln]
        sv=np.frombuffer(raw,'<u2',3*nv).reshape(-1,3)/32+skin['bounds'][0]
        sf=sv[np.frombuffer(raw,'<u4',offset=9*nv).reshape(-1,3)]
        sm=sf.mean(1);sf=sf[(sm[:,2]>1520)&(sm[:,2]<1560)&(sm[:,1]<-125)]
        normal=unit(np.cross(sf[:,1]-sf[:,0],sf[:,2]-sf[:,0]))
        normal[normal[:,1]>0]*=-1
        samples=centers.reshape(-1,3);tree=cKDTree(sf.mean(1));_,idx=tree.query(samples,k=12)
        candidates=closest_point(sf[idx].reshape(-1,3,3),np.repeat(samples,12,axis=0)).reshape(-1,12,3)
        best=np.linalg.norm(candidates-samples[:,None],axis=2).argmin(1)
        hits=candidates[np.arange(len(samples)),best].reshape(count,steps,3)
        ns=normal[idx[np.arange(len(samples)),best]].reshape(count,steps,3)
        t=np.linspace(0,1,steps)
        centers=hits+ns*(.035+.18*np.sin(np.pi*t)+.09*t)[None,:,None]
    origin=np.floor(centers.min((0,1)));enc=np.rint((centers-origin)*128)
    assert enc.min()>=0 and enc.max()<65536
    binary=struct.pack('<II3f',count,steps,*origin)+enc.astype('<u2').tobytes()+np.rint(radius*4096).astype('u1').tobytes()+colors.tobytes()
    (DATA/('groom-'+part['id']+'.gz')).write_bytes(gzip.compress(binary,6,mtime=0))
    print(part['name'],count,'strands',flush=True)


if __name__=='__main__':
    parts={p['id']:p for p in json.loads((DATA/'anatomy.json').read_text())['parts']}
    trace(parts['FJ2813'],21000,12,False)
    trace(parts['FJ2812'],2400,8,True)
