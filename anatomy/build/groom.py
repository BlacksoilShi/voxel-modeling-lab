"""Trace illustrative head and eyebrow strands over the outside of the atlas hair shells."""
import gzip
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from attachments import closest_point
from portrait_geometry import face_depth

DATA = Path(__file__).resolve().parents[1] / 'data'


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def portrait_brows(part):
    # Sample the atlas brow in coronal columns, then comb toward the temples.
    # Roots and tips follow the recipient skin even near the lateral turn.
    from portrait_geometry import PART, plane
    from scipy.ndimage import gaussian_filter1d, map_coordinates
    rng=np.random.default_rng(9265)
    xs=np.arange(-60,60.01,.25);zs=np.arange(1525,1554.01,.25)
    skin=np.full((len(zs),len(xs)),np.nan);mask=np.zeros_like(skin,bool)
    for k,z in enumerate(zs):
        for dest,key in ((skin,'FJ2810'),(mask,part['id'])):
            i,p=PART[key]
            rows=np.frombuffer(plane(i,z),'i2').reshape(-1,4)/p['scale']
            for x,n,y,_ in rows[rows[:,2]<-132]:
                sel=(xs>=x)&(xs<x+n)
                if key==part['id']:dest[k,sel]=True
                else:dest[k,sel&np.isnan(dest[k])]=y
    skin=np.nan_to_num(skin,nan=-142.)
    curves=[]
    for side in (-1,1):
        idx=np.flatnonzero(mask.any(0)&(xs*side>0))
        lo=np.argmax(mask[:,idx],axis=0)*.25+zs[0]
        hi=zs[-1]-np.argmax(mask[::-1,idx],axis=0)*.25
        xx=side*xs[idx];order=np.argsort(xx);xx=xx[order]
        lo=gaussian_filter1d(lo[order],3);hi=gaussian_filter1d(hi[order],3)
        n=1180;t=np.linspace(0,1,8)
        fraction=rng.beta(1.48,1.76,n)
        x=xx.min()+fraction*np.ptp(xx)+rng.normal(0,.72,n)
        x=np.clip(x,xx.min()-.8,xx.max())
        cross=rng.beta(1.4,1.6,n);z=np.interp(x,xx,lo)*(1-cross)+np.interp(x,xx,hi)*cross
        # A resting brow descends toward its medial end and arches over the outer iris.
        z-=3.75+2.25*(1-fraction)**2-1.1*np.sin(np.pi*fraction)
        z+=.75*side*(1-fraction)+rng.normal(0,.46,n)
        z+=1.1*np.exp(-.5*((fraction-.68)/.17)**2)-1.35*(1-fraction)**3
        # The lower row grows out and up; the upper row overlaps it toward the tail.
        length=rng.uniform(2.8,6.0,n)*(.70+.30*np.sin(np.pi*fraction)**.65)
        rise=(1.36*np.exp(-5*fraction)+.79-.96*fraction-1.12*cross+rng.normal(0,.17,n))
        xt=x[:,None]+length[:,None]*(.25+.98*fraction[:,None]+.25*t)*t
        zt=z[:,None]+length[:,None]*((rise[:,None]+.20)*t-.28*t*t)
        xt*=side
        yt=map_coordinates(skin,[(zt-zs[0])*4,(xt-xs[0])*4],order=1,mode='nearest')
        yt-=face_depth(xt,zt)*np.clip((-143-yt)/12,0,1)
        yt-=.16+.30*np.sin(t*np.pi)+.10*t
        curves.append(np.stack((xt,yt,zt),axis=2))
    centers=np.concatenate(curves)
    origin=np.floor(centers.min((0,1)));n,steps,_=centers.shape
    data=struct.pack('<II3f',n,steps,*origin)+np.rint((centers-origin)*128).astype('<u2').tobytes()
    data+=rng.integers(123,220,n,dtype='u1').tobytes()+rng.integers(20,210,n,dtype='u1').tobytes()
    (DATA/('groom-'+part['id']+'.gz')).write_bytes(gzip.compress(data,6,mtime=0))


def trace(part, count, steps):
    shard, offset, length = part['mesh']
    binary = gzip.decompress((DATA / f'mesh-hair-{shard}.gz').read_bytes())[offset:offset + length]
    nv = part['vertices']
    v = np.frombuffer(binary, '<u2', 3*nv).reshape(-1,3)/32 + part['bounds'][0]
    tri = v[np.frombuffer(binary, '<u2' if nv<65536 else '<u4', offset=9*nv).reshape(-1,3)]
    mid = tri.mean(1)
    area = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    n = unit(area)
    center = np.array([0,-70,1538])
    outward = unit(mid-center)
    if np.sum(area*outward)<0:n=-n
    allowed = (n*outward).sum(1)>.22
    tri=tri[allowed];n=n[allowed];mid=mid[allowed]
    weight=np.linalg.norm(area[allowed],axis=1)
    rng=np.random.default_rng(31415)
    ix=rng.choice(len(tri), count, p=weight/weight.sum());uv=rng.random((count,2))
    uv[uv.sum(1)>1]=1-uv[uv.sum(1)>1]
    a,b,c=tri[ix].transpose(1,0,2)
    pos=a+uv[:,:1]*(b-a)+uv[:,1:]*(c-a);normal=n[ix]
    tree=cKDTree(mid)
    length=rng.uniform(8,26,count)
    radius=rng.uniform(.029,.045,count);lift=rng.uniform(.15,.58,count)
    sway=rng.uniform(-.24,.24,count);centers=[];colors=rng.integers(0,256,count,dtype='u1')
    for j,t in enumerate(np.linspace(0,1,steps)):
        rise=lift*np.sin(np.pi*t)+.08*t-.018*(1-t)
        centers.append(pos+normal*rise[:,None])
        if j==steps-1:break
        x,y,z=pos.T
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
    origin=np.floor(centers.min((0,1)));enc=np.rint((centers-origin)*128)
    assert enc.min()>=0 and enc.max()<65536
    binary=struct.pack('<II3f',count,steps,*origin)+enc.astype('<u2').tobytes()+np.rint(radius*4096).astype('u1').tobytes()+colors.tobytes()
    (DATA/('groom-'+part['id']+'.gz')).write_bytes(gzip.compress(binary,6,mtime=0))
    print(part['name'],count,'strands',flush=True)


if __name__=='__main__':
    parts={p['id']:p for p in json.loads((DATA/'anatomy.json').read_text())['parts']}
    trace(parts['FJ2813'],21000,12)
    portrait_brows(parts['FJ2812'])
