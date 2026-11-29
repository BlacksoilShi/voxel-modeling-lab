"""Pack the solid head's guide locks for close-up shading, plus eyelashes and loose hairs."""
import gzip
import struct
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
import numpy as np
from portrait_geometry import DATA, PART, hair_locks, lid_margins, drape_lid, face_depth

def unit(v):
    return v/np.maximum(1e-8,np.linalg.norm(v,axis=-1,keepdims=True))

def strands(key,curves,radii,tones):
    paths=np.array(curves)
    n,steps,_=paths.shape
    origin=np.floor(paths.min((0,1)))
    q=np.rint((paths-origin)*128)
    assert q.max()<65536
    data=struct.pack('<II3f',n,steps,*origin)+q.astype('<u2').tobytes()
    data+=np.clip(np.rint(np.array(radii)*4096),0,255).astype('u1').tobytes()+np.array(tones,dtype='u1').tobytes()
    (DATA/f'groom-{key}.gz').write_bytes(gzip.compress(data,6,mtime=0))

def hairline_strands(rng,steps):
    # Trace irregular short tips from the lowest visible hair surface in each meridian
    # onto the actual scalp, including temples and nape.
    from runpy import run_path
    radial=run_path(str(DATA.parent/'build'/'fit-superficial.py'))
    def geometry(key):
        p=PART[key][1];sh,off,size=p['mesh'];n=p['vertices']
        raw=gzip.decompress((DATA/f"mesh-{p['group']}-{sh}.gz").read_bytes())[off:off+size]
        xyz=np.frombuffer(raw,'<u2',3*n).reshape(-1,3)/32+p['bounds'][0]
        faces=np.frombuffer(raw,'<u4' if n>=65536 else '<u2',offset=9*n).reshape(-1,3)
        return xyz,faces
    skin=radial['shell'](lambda _: geometry('FJ2810'));cap=radial['shell'](lambda _: geometry('FJ2813'))
    surface=(cap>skin+.4)&(skin>20)
    edge=1350.031+np.argmax(surface,axis=0)
    edge=gaussian_filter1d(edge,1.1,mode='wrap')
    t=np.linspace(0,1,steps)
    # Tapered transitional hairs start below the continuous cap and comb up
    # into the main style. Vary the boundary by meridian so roots do not form a line.
    for _ in range(8400):
        theta=rng.uniform(0,360);a=np.radians(theta)
        front=max(0.,-np.sin(a))
        inclination=np.cos(a)*.8+.3
        feather=1.8*np.sin(11*a+.4)+.75*np.sin(29*a)
        z0=edge[int(theta)]+feather+rng.triangular(-8.,-1.2,4.0)
        z=z0+t*rng.uniform(4.2,11.)*(.62+.38*front)
        angles=(theta+inclination*t*rng.uniform(1.5,4.1))%360
        base=radial['sample'](skin,z,angles)
        outer=radial['sample'](cap,z,angles)
        radius=np.maximum(base,outer)+.24+.70*np.sin(np.pi*t)
        rad=np.radians(angles)
        yield np.c_[radius*np.cos(rad)-1,radius*np.sin(rad)-83,z]
    # Short overlapping spiral hairs fill the crown between larger guide roots.
    v,_=geometry('FJ2813');v=v[v[:,2]>1631];tree=cKDTree(v[:,:2])
    for _ in range(2100):
        a=rng.uniform(0,2*np.pi);r=.7+18*np.sqrt(rng.random())
        distance=r+t*rng.uniform(8,18)
        angle=a+.82*t/(1+r*.06)
        xy=np.c_[7+distance*np.cos(angle),-62+distance*np.sin(angle)]
        _,i=tree.query(xy,k=6)
        top=gaussian_filter1d(v[i,2].max(1),1.2)
        yield np.c_[xy,top+.4+1.7*np.sin(np.pi*t)]

def main():
    rng=np.random.default_rng(5023)
    paths=[];profiles=[];strays=[];radii=[];tones=[]
    for c,normal,width in hair_locks():
        tangent=unit(np.gradient(c,axis=0))
        across=unit(np.cross(tangent,normal))
        paths.append(c);profiles.append(width)
        t=np.linspace(0,1,len(c))
        for strand in range(3):
            side=rng.uniform(-1,1)
            tip=rng.uniform(1.5,5.5)
            loose=c+across*(side*width+(.55+1.1*side)*t*t)[:,None]
            loose+=normal*(.2+width*(.65-.36*abs(side))+.65*np.sin(2.7*t))[:,None]
            loose+=tangent*(tip*t**2)[:,None]
            strays.append(loose);radii.append(rng.uniform(.034,.06));tones.append(rng.integers(16,190))
    c=np.array(paths);origin=np.floor(c.min((0,1)));n,steps,_=c.shape
    data=struct.pack('<II3f',n,steps,*origin)+np.rint((c-origin)*128).astype('<u2').tobytes()+np.rint(np.array(profiles)*64).astype('u1').tobytes()
    (DATA/'groom-locks.gz').write_bytes(gzip.compress(data,6,mtime=0))
    for path in hairline_strands(rng,steps):
        strays.append(path);radii.append(rng.uniform(.029,.059));tones.append(rng.integers(16,180))
    strands('loose',strays,radii,tones)
    lashes=[];radii=[];tones=[]
    for side,upper,pts in lid_margins():
        pts[:,1]-=face_depth(pts[:,0],pts[:,2])+.95
        pts[:,2]+=drape_lid(side,upper,pts)
        pts=pts[np.argsort(pts[:,0]*side)]
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
        n=84 if upper else 40
        for j in range(n):
            u=(j+rng.uniform(.05,.95))/n
            root=np.array([np.interp(arc[-1]*u,arc,col) for col in pts.T])
            length=(2.2+3.8*np.sin(np.pi*u*.89))*(1 if upper else .43)*rng.uniform(.67,1.12)
            t=np.linspace(0,1,8)
            drift=side*(.12+.64*u+.13*np.sin(u*43)+rng.uniform(-.18,.18))
            curve=root+length*np.column_stack((drift*t,-.79*t+.38*t*t,(1 if upper else -1)*(.09*t+.64*t*t)))
            lashes.append(curve);radii.append(rng.uniform(.034,.054));tones.append(rng.integers(18,105))
    strands('lashes',lashes,radii,tones)
    print(len(paths),'locks,',len(strays),'loose strands,',len(lashes),'lashes')

if __name__=='__main__':
    main()
