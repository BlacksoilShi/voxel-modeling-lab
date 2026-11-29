"""Fit twenty nail plates and fine body hairs to the sculpted atlas skin."""
import gzip
import struct
import numpy as np
from scipy.ndimage import gaussian_filter
from body_geometry import DATA,PART,Skin,body_field,mesh,unit


def nails():
    pos=[];faces=[];uv=[]
    # Project onto the final subdivided exterior, including its joint relief.
    raw=gzip.decompress((DATA/'outer-FJ2810.gz').read_bytes())
    nv,nf,*lo=struct.unpack_from('<II3f',raw)
    xyz=np.frombuffer(raw,'<u2',3*nv,20).reshape(-1,3)/32+lo
    tri=np.frombuffer(raw,'<u4',3*nf,20+9*nv).reshape(-1,3)
    extremities=(xyz[:,2]<15)|((abs(xyz[:,0])>200)&(xyz[:,2]<840))
    surface=Skin((xyz,tri[extremities[tri].all(1)]))
    names={p['name'].lower():key for key,(_,p) in PART.items()}
    for side in ['left','right']:
        for digit in ['thumb','index finger','middle finger','ring finger','little finger',
                      'big toe','second toe','third toe','fourth toe','little toe']:
            distal=mesh(names[f'distal phalanx of {side} {digit}'])[0]
            proximal='proximal' if digit in ('thumb','big toe') else 'middle'
            other=mesh(names[f'{proximal} phalanx of {side} {digit}'])[0]
            along=unit(np.mean(distal,0)-np.mean(other,0))
            sign=1 if side=='left' else -1
            if 'toe' in digit: dorsal=np.array([0.,0.,1.])
            elif digit=='thumb': dorsal=np.array([.94*sign,.3,-.1])
            else:dorsal=np.array([.17*sign,1.,-.08])
            dorsal=unit(dorsal-along*(dorsal@along));across=unit(np.cross(along,dorsal))
            center=(distal.min(0)+distal.max(0))/2
            length=np.ptp(distal@along)*.78;width=np.ptp(distal@across)*.89
            ys=np.linspace(-1,1,17);xs=np.linspace(-1,1,13)
            x,y=np.meshgrid(xs,ys)
            # Rounded proximal fold, broader free edge and slight transverse arch.
            xp=.5*width*x*(1-.25*abs(y)**3+.055*y)
            yp=.5*length*y*(1-.24*abs(x)**3)+.9
            seed=center+xp[...,None]*across+yp[...,None]*along
            plate=None
            for scale in (1.,.9,.79,.68):
                rays=center+(seed-center)*scale
                plate=surface.project(rays.reshape(-1,3),dorsal,reach=22,outermost=True)
                if np.isfinite(plate).all():break
            if not np.isfinite(plate).all():raise ValueError(f'Incomplete nail bed: {side} {digit}')
            depth=((plate-center)@dorsal).reshape(x.shape)
            depth=np.maximum(gaussian_filter(depth,.58),depth-.035)
            rise=.20+.39*(1-x*x)*(1-y*y)+.22*np.maximum(y,0)**4
            vertices=rays+(depth+rise)[...,None]*dorsal
            vertices=vertices.reshape(-1,3)
            base=len(pos);pos.extend(vertices);uv.extend(np.stack((x,y),axis=2).reshape(-1,2))
            for row in range(len(ys)-1):
                for col in range(len(xs)-1):
                    a=base+row*len(xs)+col;b=a+len(xs)
                    faces.extend([(a,a+1,b),(a+1,b+1,b)])
    v=np.array(pos);f=np.asarray(faces,'<u2')
    normals=np.zeros_like(v);tri=v[f];fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    for col in f.T:np.add.at(normals,col,fn)
    normals/=np.maximum(1e-7,np.linalg.norm(normals,axis=1)[:,None])
    lo=np.floor(v.min(0))
    data=struct.pack('<II3f',len(v),len(f),*lo)+np.rint((v-lo)*32).astype('<u2').tobytes()
    data+=np.rint(normals*127).astype('i1').tobytes()+f.tobytes()
    data+=np.rint((np.array(uv)+1)*127.5).astype('u1').tobytes()
    (DATA/'outer-nails.gz').write_bytes(gzip.compress(data,6,mtime=0))
    print(len(v),'nail vertices',len(f),'triangles',flush=True)


def body_hair():
    v,f=mesh('FJ2810');tri=v[f];c=tri.mean(1);x,y,z=c.T;ax=abs(x)
    area=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    magnitude=np.linalg.norm(area,axis=1)
    n=area/np.maximum(1e-8,magnitude[:,None])
    arm=(ax>181)&(z>815)&(z<1210)
    leg=(z>72)&(z<735)
    chest=(ax<134)&(z>920)&(z<1280)&(y<-148)
    xc=np.where(arm,np.interp(z,[815,1210],[259,186]),np.where(leg,82,0))*np.sign(x)
    yc=np.where(arm,np.interp(z,[815,1210],[-119,-75]),-83.)
    outward=(x-xc)*n[:,0]+(y-yc)*n[:,1]
    weights=magnitude*(outward>10)*(arm*.91+leg*(.42+.46*(z<425))+chest*.16)
    rng=np.random.default_rng(592)
    idx=rng.choice(len(c),28000,p=weights/weights.sum())
    t=np.linspace(0,1,6);a,b,d=tri[idx].transpose(1,0,2)
    u,w=rng.random((2,len(idx)));fold=u+w>1;u[fold]=1-u[fold];w[fold]=1-w[fold]
    root=a+u[:,None]*(b-a)+w[:,None]*(d-a);normal=n[idx]
    drift=rng.normal(0,.21,len(idx));direction=np.column_stack((.24*np.sign(root[:,0])+drift,.23+drift*.3,-np.ones(len(idx))))
    direction-=normal*(direction*normal).sum(1)[:,None]
    direction/=np.maximum(.01,np.linalg.norm(direction,axis=1)[:,None])
    length=rng.uniform(2.3,7.8,len(idx));lift=rng.uniform(.28,1.12,len(idx))
    paths=root[:,None]+direction[:,None]*(length[:,None]*t)[:,:,None]
    paths+=normal[:,None]*(.08+lift[:,None]*np.sin(t*np.pi*.87))[:,:,None]
    pts=paths.reshape(-1,3);pts+=body_field().sample(pts)
    # The whole body exceeds the portrait strand pack's 1/128 mm uint16 range.
    pitch=32;lo=np.floor(pts.min(0));q=np.rint((pts-lo)*pitch);assert q.max()<65536
    data=struct.pack('<II3f',len(idx),len(t),*lo)+q.astype('<u2').tobytes()
    data+=np.rint(rng.uniform(.027,.048,len(idx))*4096).astype('u1').tobytes()
    data+=rng.integers(42,230,len(idx),dtype='u1').tobytes()
    (DATA/'groom-body-hair.gz').write_bytes(gzip.compress(data,6,mtime=0))

if __name__=='__main__':
    nails();body_hair()
