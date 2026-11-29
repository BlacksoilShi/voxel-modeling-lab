"""Evaluate baked Blender materials at each winning triangle/cell intersection."""
from pathlib import Path
import numpy as np
from PIL import Image

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)

def sample(image,uv):
    h,w=image.shape[:2]
    xy=np.clip(uv,0,1)*[w,h]-.5
    x=np.clip(xy[...,0],0,w-1);y=np.clip(h-1-xy[...,1],0,h-1)
    ix=x.astype(int);iy=y.astype(int);dx=(x-ix)[...,None];dy=(y-iy)[...,None]
    jx=np.minimum(ix+1,w-1);jy=np.minimum(iy+1,h-1)
    return ((1-dx)*(1-dy)*image[iy,ix]+dx*(1-dy)*image[iy,jx]+
            (1-dx)*dy*image[jy,ix]+dx*dy*image[jy,jx])

class SurfaceMaterial:
    def __init__(self,work,name,uv,v,f,bounds):
        lo,span=bounds[name]
        self.uv=((uv-np.array(lo))/span).astype('f4');self.f=f
        self.color=np.asarray(Image.open(work/'materials'/(name+'-color.png')).convert('RGB'))
        self.normal=np.asarray(Image.open(work/'materials'/(name+'-normal.png')).convert('RGB'))
        tri=v[f];a=tri[:,1]-tri[:,0];b=tri[:,2]-tri[:,0];cross=np.cross(a,b)
        n=np.zeros_like(v)
        for j in range(3):np.add.at(n,f[:,j],cross)
        self.vertex_normals=unit(n)
        u=uv[:,1]-uv[:,0];t=uv[:,2]-uv[:,0]
        det=u[:,0]*t[:,1]-u[:,1]*t[:,0]
        self.sign=np.sign(det);self.tangent=unit((a*t[:,1,None]-b*u[:,1,None])*self.sign[:,None])

    def project(self,cells,filename):
        where=np.memmap(filename,mode='r',dtype=[('f','<u4'),('a','<f4'),('b','<f4')])
        assert len(where)==len(cells)
        dst=cells.copy()
        for start in range(0,len(dst),80000):
            end=min(start+80000,len(dst));r=where[start:end];face=r['f']
            w=np.column_stack((1-r['a']-r['b'],r['a'],r['b']))[:,:,None]
            uv=(self.uv[face]*w).sum(1)
            color=sample(self.color,uv)
            dst['c'][start:end]=color.round().astype('u1')
            n=unit((self.vertex_normals[self.f[face]]*w).sum(1))
            tangent=self.tangent[face]
            tangent=unit(tangent-n*np.sum(tangent*n,axis=1,keepdims=True))
            bitangent=np.cross(n,tangent)*self.sign[face,None]
            detail=sample(self.normal,uv)/127.5-1
            normal=unit(tangent*detail[:,0:1]+bitangent*detail[:,1:2]+n*detail[:,2:3])
            dst['n'][start:end]=np.rint(normal*127).astype('i1')
        return dst

def knit(work,name,v,f,uv,mat,bounds):
    """Refine the existing surface and turn the original knit height into real relief."""
    for _ in range(2 if name.endswith('hat') else 3):
        edges=np.stack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]),axis=1)
        edge=np.sort(edges,axis=2)
        packed=edge[:,:,0].astype('i8')*(len(v)+1)+edge[:,:,1]
        key,rev=np.unique(packed,return_inverse=True)
        mid=rev.reshape(-1,3)+len(v)
        v=np.vstack((v,(v[key//(len(v)+1)]+v[key%(len(v)+1)])*.5))
        a,b,c=f.T;ab,bc,ca=mid.T
        f=np.vstack([np.column_stack(t) for t in ((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca))]).astype('i4')
        a,b,c=uv.transpose(1,0,2);ab,bc,ca=(a+b)/2,(b+c)/2,(c+a)/2
        uv=np.concatenate([np.stack(t,axis=1) for t in ((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca))])
        mat=np.tile(mat,4)
    lo,span=bounds[name];height=np.asarray(Image.open(work/'materials'/(name+'-height.png')).convert('L'))[:,:,None]
    h=np.zeros(len(v));n=np.zeros_like(v)
    for start in range(0,len(f),60000):
        fs=f[start:start+60000];tex=sample(height,(uv[start:start+60000]-lo)/span).reshape(-1)
        np.add.at(h,fs.ravel(),tex/255)
        a,b,c=v[fs].transpose(1,0,2);norm=np.cross(b-a,c-a)
        for j in range(3):np.add.at(n,fs[:,j],norm)
    h/=np.maximum(1,np.bincount(f.ravel(),minlength=len(v)))
    shift=(h-.5)*(4 if name.endswith('hat') else 3)
    return v+(unit(n)*shift[:,None]).astype('f4'),f,uv,mat,shift
