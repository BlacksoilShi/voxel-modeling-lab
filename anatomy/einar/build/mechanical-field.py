"""Bake subcell distances and local normal/colour gradients from the shipped arm reference."""
import gzip
import json
from pathlib import Path

import igl
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'
MODEL = json.loads((DATA / 'model.json').read_text())
MESH = gzip.decompress((DATA / 'mesh.gz').read_bytes())
LAYOUT = np.dtype([('xyz','<i2',3), ('appearance','u1',6)])
# x varies fastest, then y, then z. This also matches the two GLSL vec4s.
OFFSETS = np.array([[x,y,z] for z in (0,1) for y in (0,1) for x in (0,1)], dtype='i4')


def unit(v):
    return v / np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-12)


def snorm(x):
    return np.rint(127*np.clip(x,-1,1)).astype('i1')


def face_field(part, positions, pitch, stream):
    nv, start = part['vertices'],part['meshOffset']
    v = np.frombuffer(MESH,'<i2',3*nv,start).reshape(-1,3).astype('f8')/10
    colors = np.frombuffer(MESH,'u1',3*nv,start+6*nv).reshape(-1,3).astype('f8')/255
    f = np.frombuffer(MESH,'<u4',3*part['triangles'],start+9*nv).reshape(-1,3).astype('i8')
    tri = v[f]
    area = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    valid = np.linalg.norm(area,axis=1)>1.e-8
    f,tri,area = np.ascontiguousarray(f[valid]),tri[valid],area[valid]
    if not len(f):
        payload = np.zeros((len(positions),32),'i1')
        payload[:,0]=-128
        stream.write(payload.tobytes())
        return
    # Match the area-weighted indexed normals used by THREE.BufferGeometry.
    vn = np.zeros_like(v)
    for j in range(3):
        np.add.at(vn, f[:, j], area)
    vn = unit(vn)
    fn = unit(area)
    denom = np.sum(area*area,axis=1,keepdims=True)
    grad_u = np.cross(tri[:,2]-tri[:,0],area)/denom
    grad_v = np.cross(area,tri[:,1]-tri[:,0])/denom
    tree = igl.AABB()
    tree.init(v,f)

    def gradients(attr,face,center,anchor):
        attr0,attr1,attr2 = attr[f[face]].transpose(1,0,2)
        jac = (grad_u[face,:,None]*(attr1-attr0)[:,None,:] +
               grad_v[face,:,None]*(attr2-attr0)[:,None,:])
        # Extrapolate from the closest surface only as far as the cell extent.
        base = attr0+np.einsum('ni,nij->nj',anchor-tri[face,0],jac)
        bounded = np.clip(pitch*jac,-1.,1.)
        base += np.einsum('ni,nij->nj',(center-anchor)/pitch,bounded)
        return base,bounded

    for start in range(0,len(positions),32768):
        xyz = positions[start:start+32768].astype('i4')
        centers = (xyz+.5)*pitch
        _,face,nearest = tree.squared_distance(v,f,centers)
        corners = xyz[:,None,:]+OFFSETS
        lo=corners.min(axis=(0,1))
        shape=corners.max(axis=(0,1))-lo+1
        ids=np.ravel_multi_index((corners-lo).transpose(2,0,1),shape)
        unique,index=np.unique(ids,return_inverse=True)
        index=index.reshape(-1,8)
        q=np.ascontiguousarray((np.array(np.unravel_index(unique,shape)).T+lo)*pitch)
        d2,cface,cp=tree.squared_distance(v,f,q)
        signed=np.sqrt(d2)*np.sign(np.sum((q-cp)*fn[cface],axis=1))
        distances=signed[index]/pitch
        aligned=np.einsum('nij,nj->ni',fn[cface[index]],fn[face]).min(axis=1)>.45
        payload=np.empty((len(xyz),32),'i1')
        payload[:,:8]=np.rint(np.clip(distances*64,-127,127))
        payload[~aligned,0]=-128
        normals,nd=gradients(vn,face,centers,nearest)
        colour,cd=gradients(colors,face,centers,nearest)
        payload[:,8:11]=snorm(normals)
        payload[:,11:20]=snorm(nd.reshape(-1,9))
        payload[:,20:23]=np.rint(np.clip(colour,0,1)*255-128).astype('i1')
        payload[:,23:]=snorm(cd.reshape(-1,9))
        stream.write(payload.tobytes())


parts=[p for p in MODEL['parts'] if p['group']=='mechanical']
for suffix,pitch,offset,count in [('',MODEL['pitch']['mechanical'],'offset','count'),
                                   ('-lod',MODEL['lodPitch'],'lodOffset','lodCount')]:
    raw=np.frombuffer(gzip.decompress((DATA/f'mechanical{suffix}.gz').read_bytes()),LAYOUT)
    with gzip.GzipFile(str(DATA/f'mechanical{suffix}-field.gz'),'wb',compresslevel=5,mtime=0) as out:
        for p in parts:
            assert out.tell()==32*p[offset]
            face_field(p,raw['xyz'][p[offset]:p[offset]+p[count]],pitch,out)
        assert out.tell()==32*len(raw)
    print(suffix or 'fine',len(raw),flush=True)
