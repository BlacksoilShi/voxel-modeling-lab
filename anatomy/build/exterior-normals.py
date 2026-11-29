"""Filter the native occupancy, retaining local gradients for untextured clay lighting."""
from pathlib import Path
import argparse
import gzip
import struct

import numpy as np
from scipy.ndimage import gaussian_filter

DATA=Path(__file__).resolve().parents[1]/'data'
def generate(key):
    raw=gzip.decompress((DATA/f'exterior-grid-{key}.gz').read_bytes())
    w,h,d,_,_,_,_,n=struct.unpack_from('<4I3iI',raw)
    pages=np.frombuffer(raw,'<u4',w*h*d//512,32).reshape(d//8,h//8,w//8)
    packed=np.frombuffer(raw,'u1',offset=32+pages.nbytes).reshape(-1,256)
    def layer(k):
        page=pages[k];mixed=page>=16
        slab=np.broadcast_to((page!=0)[:,:,None],(*page.shape,512)).copy()
        val=packed[page[mixed]-16];cells=np.empty((len(val),512),bool)
        cells[:,::2]=(val&15)!=0;cells[:,1::2]=(val>>4)!=0;slab[mixed]=cells
        full=slab.reshape(h//8,w//8,8,8,8).transpose(2,0,3,1,4).reshape(8,h,w)
        return full.reshape(4,2,h//2,2,w//2,2).mean(axis=(1,3,5),dtype='f4')
    output=bytearray();cache={}
    for k in range(0,len(pages),6):
        end=min(k+6,len(pages));a=max(0,k-2);b=min(len(pages),end+2)
        for i in range(a,b):
            if i not in cache:cache[i]=layer(i)
        band=gaussian_filter(np.concatenate([cache[i] for i in range(a,b)]),1.16,mode='constant',truncate=3)
        grads=np.gradient(-band)
        g=np.stack([c[(k-a)*4:(end-a)*4] for c in grads[::-1]],axis=-1)
        g=g.reshape(end-k,4,h//8,4,w//8,4,3).transpose(0,2,4,1,3,5,6)[pages[k:end]>=16]
        g/=np.maximum(1e-8,np.abs(g).sum(-1,keepdims=True))
        x,y,z=g.transpose(4,0,1,2,3)
        xy=np.stack((np.where(z<0,(1-np.abs(y))*np.where(x<0,-1,1),x),np.where(z<0,(1-np.abs(x))*np.where(y<0,-1,1),y)),axis=-1)
        code=np.rint(xy*126+127).astype('u1')
        code[np.abs(g).sum(axis=-1)<.01]=0
        output.extend(code.tobytes())
        for i in list(cache):
            if i<end-2:del cache[i]
    assert len(output)==n*128
    with (DATA/f'exterior-normal-{key}.gz').open('wb') as f:
        with gzip.GzipFile(fileobj=f,mode='wb',mtime=0,filename='',compresslevel=5) as gz:gz.write(output)
    print(key,n,'gradient bricks',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('key',choices=['head','reference','body','body-reference']);generate(ap.parse_args().key)
