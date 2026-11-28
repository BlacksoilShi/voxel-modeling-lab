"""Create a bounded, interpolated display surface for static exterior close-ups."""
import gzip
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

DATA=Path(__file__).resolve().parents[1]/'data'

def unit(v):
    return v/np.maximum(1e-12,np.linalg.norm(v,axis=1)[:,None])

def refine(part):
    n=part['vertices'];shard,off,length=part['mesh']
    raw=gzip.decompress((DATA/f"mesh-{part['group']}-{shard}.gz").read_bytes())[off:off+length]
    coords=np.frombuffer(raw,'<u2',3*n).reshape(-1,3)
    pos,ids=np.unique(coords,axis=0,return_inverse=True);pos=pos/32+part['bounds'][0]
    faces=ids[np.frombuffer(raw,'<u2' if n<65536 else '<u4',offset=n*9)].reshape(-1,3)
    if part['id']=='FJ2814':
        # Project the labelled vermilion footprint onto the already-closed skin.
        scale=12;mask=Image.new('L',(53*scale,18*scale));draw=ImageDraw.Draw(mask)
        for triangle in pos[faces]:
            draw.polygon([((x+27)*scale,(z-1448)*scale) for x,_,z in triangle],fill=255)
        mask.filter(ImageFilter.GaussianBlur(.50*scale)).save(DATA/'outer-lip-mask.png')
        return
    normal=np.zeros_like(pos);tri=pos[faces];fn=unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))
    for j in range(3):
        a=unit(tri[:,(j+1)%3]-tri[:,j]);b=unit(tri[:,(j+2)%3]-tri[:,j])
        np.add.at(normal,faces[:,j],fn*np.arccos((a*b).sum(1).clip(-1,1))[:,None])
    normal=unit(normal)
    edges=faces[:,[0,1,1,2,2,0]].reshape(-1,2);edges.sort(axis=1)
    edges,inverse,counts=np.unique(edges,axis=0,return_inverse=True,return_counts=True)
    a,b=edges.T;line=pos[b]-pos[a]
    offset=((line*normal[b]).sum(1)[:,None]*normal[b]-(line*normal[a]).sum(1)[:,None]*normal[a])*.125
    cap=.30 if part['group']=='skin' else .18
    offset*=np.minimum(1,cap/np.maximum(1e-12,np.linalg.norm(offset,axis=1)))[:,None]
    offset[counts!=2]=0
    v=np.vstack((pos,(pos[a]+pos[b])*.5+offset))
    normals=np.vstack((normal,unit(normal[a]+normal[b])))
    u,w,y=(inverse.reshape(-1,3)+len(pos)).T;a,b,c=faces.T
    f=np.stack((a,u,y,u,b,w,y,w,c,u,w,y),axis=1).reshape(-1,3)
    lo=np.floor(v.min(0));q=np.rint((v-lo)*32);assert q.max()<65536
    raw=struct.pack('<II3f',len(v),len(f),*lo)+q.astype('<u2').tobytes()+np.rint(normals*127).astype('i1').tobytes()+f.astype('<u4' if len(v)>=65536 else '<u2').tobytes()
    (DATA/f"outer-{part['id']}.gz").write_bytes(gzip.compress(raw,6,mtime=0))
    print(part['id'],len(f),round(np.linalg.norm(offset,axis=1).max(),3),'mm maximum before quantization')

if __name__=='__main__':
    for p in json.loads((DATA/'anatomy.json').read_text())['parts']:
        if p['id'] in ('FJ2810','FJ2813','FJ2814'):refine(p)
