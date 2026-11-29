"""Identical articulated surface probes against triangle BVH and a separate distance grid."""
import gzip,json,sys,time
from pathlib import Path
import numpy as np
import igl
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
work=Path(sys.argv[1]);data=Path(__file__).resolve().parents[1]/'data'
rig=json.loads((work/'landmarks.json').read_text())
rng=np.random.default_rng(711)
def get(name):
    return np.load(work/'meshes'/(name+'.npz'))
def crop(d,func):
    v=d['v'];f=d['f'];chosen=f[func(v[f].mean(1))]
    ids,ind=np.unique(chosen,return_inverse=True)
    return v[ids].astype('f8'),ind.reshape(-1,3).astype('i8'),(d['w'][ids] if 'w' in d and len(d['w']) else np.ones(len(ids)))
def sample(v,f,w,n=1600):
    tri=v[f]
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    f=f[rng.choice(len(f),n,p=area/area.sum())]
    a,b=rng.random((2,n,1));a=np.sqrt(a);coef=np.stack([1-a,a*(1-b),a*b],axis=1)
    return (v[f]*coef).sum(1),(w[f]*coef[:,:,0]).sum(1)[:,None]
def joint(name):return np.array(rig[name][0])*1000
def rot(points,pivot,angles):return Rotation.from_euler('xyz',angles,degrees=True).apply(points-pivot)+pivot
all_faces=lambda p:np.ones(len(p),bool)
head=crop(get('GEO-einar_head'),lambda p:(p[:,2]>1540)&(p[:,2]<1640)&(p[:,1]<-52))
collar=crop(get('GEO-einar_jacket_collar1'),all_faces)
sleeve=crop(get('GEO-einar_jacket_main'),lambda p:(p[:,0]<-234)&(p[:,2]>961)&(p[:,2]<1280))
arm=crop(np.load(work/'underbody.npz'),lambda p:(p[:,0]<-265)&(p[:,2]>944)&(p[:,2]<1217))
coat=crop(get('GEO-einar_jacket_main'),lambda p:(p[:,0]>-20)&(p[:,2]>935))
mech=crop(get('GEO-lower_arm_frame'),all_faces)
def move_elbow(p,w,t):
    pivot=joint('Forearm.R');r=Rotation.from_rotvec(np.array([-1,0,.32])/np.sqrt(1+.32**2)*np.deg2rad(98*t))
    # Sleeve's original forearm influence; evaluate in rigid forearm space.
    return r.inv().apply((1-w)*p+w*(r.apply(p-pivot)+pivot)-pivot)+pivot
cases=[('jaw','下颌与衣领',head,collar,lambda p,w,t:rot(p,joint('Head'),[12*t,0,55*t])),
       ('elbow','前臂与袖筒',sleeve,arm,move_elbow),
       ('arm','机械前臂与躯干外套',mech,coat,lambda p,w,t:rot(p,joint('UpperArm.L'),[0,111*t,-9*t]))]
def measure(fn,frames):
    values=[];elapsed=[]
    for q in frames:
        t=time.perf_counter_ns();values.append(fn(q));elapsed.append((time.perf_counter_ns()-t)/1e6)
    return np.stack(values),round(float(np.median(elapsed)),4)
def summary(dist,ms):
    depth=np.maximum(0,3-dist);hits=(depth.max(1)>0)
    return dict(maxDepthMm=round(float(depth.max()),3),contactFrames=int(hits.sum()),medianQueryMs=ms,
                contacts=(depth>0).sum(1).tolist(),maxByFrame=np.round(depth.max(1),3).tolist())
out=[]
for key,title,moving,collider,motion in cases:
    p,w=sample(*moving);v,f,_=collider
    frames=np.stack([motion(p,w,np.sin(np.pi*i/60)**2) for i in range(61)])
    bvh=igl.AABB();bvh.init(v,f)
    def exact(q):return np.sqrt(bvh.squared_distance(v,f,np.ascontiguousarray(q))[0])
    baseline,ms=measure(exact,frames);row=dict(id=key,name=title,samples=len(p),mesh=summary(baseline,ms),vertices=len(v),triangles=len(f),meshInputBytes=v.nbytes+f.nbytes,grid={})
    for step in [4,2]:
        t=time.perf_counter();origin=np.floor((v.min(0)-8)/step)*step
        shape=(np.ceil((v.max(0)+8-origin)/step).astype(int)+1)
        # Build once per local rigid collider. Memory reported is the persisted grid.
        grid=np.empty(shape,'u1')
        for i in range(0,len(grid),8):
            sect=grid[i:i+8];idx=np.indices(sect.shape).reshape(3,-1).T
            idx[:,0]+=i;sect[:]=np.clip(np.rint(exact(origin+idx*step)*16),0,255).reshape(sect.shape).astype('u1')
        setup=time.perf_counter()-t
        def voxel(q):return map_coordinates(grid,((q-origin)/step).T,output=np.float32,order=1,prefilter=False,mode='constant',cval=255)/16
        approx,ms=measure(voxel,frames)
        a=approx<3;b=baseline<3
        with gzip.GzipFile(str(data/f'proxy-{key}-{step}.gz'),'wb',compresslevel=5,mtime=0) as stream:stream.write(grid.tobytes())
        result=summary(approx,ms);result.update(origin=origin.tolist(),shape=shape.tolist(),pitch=step,unitsPerMm=16,bytes=grid.nbytes,buildSeconds=round(setup,3),misses=int((b&~a).sum()),extra=int((a&~b).sum()),referenceHits=int(b.sum()))
        row['grid'][str(step)]=result
    binary=np.rint(v*10).astype('<i2').tobytes()+f.astype('<u4').tobytes()+frames.astype('<f4').tobytes()
    binary+=((baseline<3).astype('u1')+2*(approx<3).astype('u1')).tobytes()
    with gzip.GzipFile(str(data/('motion-'+key+'.gz')),'wb',mtime=0) as stream:stream.write(binary)
    out.append(row);print(key,row['mesh']['maxDepthMm'],row['grid']['2']['misses'],flush=True)
(data/'contacts.json').write_text(json.dumps(dict(frames=61,fps=30,halfShellMm=3,cases=out),separators=(',',':')))
