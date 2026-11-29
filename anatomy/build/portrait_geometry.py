"""Shared millimetre-space shapes for the textured exterior and solid voxel head."""
from functools import lru_cache
import gzip
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from serve import parts,plane

DATA=ROOT/'data'
PART={p['id']:(i,p) for i,p in enumerate(parts)}

def bell(x,mid,width):
    return np.exp(-.5*((x-mid)/width)**2)

@lru_cache(maxsize=1)
def scanned_relief():
    return np.load(DATA/'portrait-face-relief.npy',allow_pickle=False)/512

def scan_depth(x,z):
    field=scanned_relief()
    u=np.clip((x+48)*2,0,field.shape[1]-1.001);v=np.clip((z-1424)*2,0,field.shape[0]-1.001)
    a=u.astype(int);b=v.astype(int);u=u-a;v=v-b
    return (1-v)*((1-u)*field[b,a]+u*field[b,a+1])+v*((1-u)*field[b+1,a]+u*field[b+1,a+1])

@lru_cache(maxsize=1)
def orbital_surface():
    """Anterior atlas skin in the periorbital band, plus its gently faired surface."""
    xs=np.arange(-56,56.01,.25);zs=np.arange(1494,1540.01,.25)
    surface=np.full((len(zs),len(xs)),np.nan)
    i,p=PART['FJ2810']
    for j,z in enumerate(zs):
        rows=np.frombuffer(plane(i,z),'i2').reshape(-1,4)/p['scale']
        for x,n,y,_ in rows[rows[:,2]<-140]:
            mask=(xs>=x)&(xs<x+n)&np.isnan(surface[j])
            surface[j,mask]=y
    valid=np.isfinite(surface)
    nearest=distance_transform_edt(~valid,return_distances=False,return_indices=True)
    filled=surface[tuple(nearest)]
    smooth=gaussian_filter(np.where(valid,surface,0.),8)/np.maximum(.0001,gaussian_filter(valid.astype(float),8))
    smooth=np.where(gaussian_filter(valid.astype(float),8)>.08,smooth,filled)
    return filled,smooth

def orbital_depth(x,z,skin_y=None):
    x,z=np.broadcast_arrays(x,z)
    result=np.zeros(x.shape)
    use=(abs(x)<54)&(z>1495)&(z<1539)
    if not np.any(use):return result
    xx,zz=x[use],z[use]
    atlas,smooth=orbital_surface()
    index=[(zz-1494)*4,(xx+56)*4]
    raw=map_coordinates(atlas,index,order=1,mode='nearest')
    fair=map_coordinates(smooth,index,order=1,mode='nearest')
    # Smooth the recipient surface away from the aperture. At the lid margins
    # seat the skin on the globe, including its anterior corneal bulge.
    signed=np.zeros(len(xx))
    for side,upper,curve in rim_curves():
        cx,_,cz=curve.T
        u=np.clip((xx-cx.min())/np.ptp(cx),0,1)
        taper=np.sin(np.pi*u)**.65
        dz=zz-np.interp(xx,cx,cz)
        r2=(xx-(29.16 if side>0 else -30.47))**2+(zz-1518.07)**2
        globe=-152.-np.sqrt(np.maximum(0,12.8**2-r2))
        r2=(xx-(29.53 if side>0 else -30.84))**2+(zz-1517.91)**2
        cornea=np.where(r2<7.8**2,-157.91-np.sqrt(np.maximum(0,8.15**2-r2)),globe)
        contact=np.maximum(0,fair-np.minimum(globe,cornea)+.55)
        signed+=taper*(np.minimum(contact,5.5)*np.exp(-.5*(dz/2.8)**2)
                       +.35*np.exp(-.5*(dz/1.6)**2))
        if upper:
            # The supratarsal fold follows the individual aperture into its lateral turn.
            signed+=taper*(.75*bell(dz,2.6,1.35)-1.25*bell(dz,5.2+.65*u,1.2))
    fade=np.exp(-.5*((abs(xx+.65)-30.)/15.)**4-.5*((zz-1515)/11.)**4)
    if skin_y is not None:
        # At grazing angles the indexed skin is several voxels behind the
        # first occupied cell. Fair the actual cheek vertices below the lids.
        y=np.broadcast_to(skin_y,x.shape)[use]
        cheek=np.clip((1511.5-zz)/4.,0,1)*np.clip(1.-abs(y-raw)/7.,0,1)
        raw=raw+(y-raw)*cheek
    result[use]=fade*(np.clip(raw-fair,-3.5,3.5)+signed)
    return result

def face_depth(x,z,skin_y=None):
    ax=np.abs(x+.7);delta=np.zeros_like(x)
    mouth=1457.5+.7*np.cos(ax*.18)-.06*ax
    delta+=bell(x,-.7,15)*(2.65*bell(z,mouth-2.45,1.4)-2.1*bell(z,mouth,1.0))
    delta+=2.95*bell(ax,6.3,5.8)*bell(z,mouth+2.7,1.55)
    delta+=1.2*bell(ax,3.6,1.6)*bell(z,1468.5,4.8)
    delta-=1.35*bell(ax,23,2.8)*bell(z,mouth,2.0)
    delta+=3.1*bell(ax,1.,6.1)*bell(z,1487.5,4.1)
    delta+=2.9*bell(ax,12.7,3.3)*bell(z,1483.0,3.6)
    delta-=4.8*bell(ax,8.4,2.4)*bell(z,1481.1+.12*ax,1.7)
    delta-=1.65*bell(ax,16.8,1.45)*bell(z,1486.,4.0)
    delta+=2.25*bell(ax,34,13)*bell(z,1499,9.0)
    delta+=1.45*bell(ax,29,15)*bell(z,1510,3.8)
    delta+=.85*bell(ax,30,12)*bell(z,1535.5,5.6)
    delta+=2.2*bell(ax,30,15)*bell(z,1528.4,3.8)
    delta+=1.55*bell(x,-.7,13)*bell(z,1436,4.1)
    delta-=.9*bell(ax,22.+(1478-z)*.36,1.8)*bell(z,1466,13)
    # Blend the measured lip and alar relief into the existing sculpt.
    transfer=np.maximum(bell(ax,0,20)*bell(z,1457,9),bell(ax,0,15)*bell(z,1485,8))
    relief=delta*(1-.86*transfer)+scan_depth(x,z)*.82
    # Shape the dorsum, paired tip domes and alae as separate volumes.
    ridge=bell(x,-.7,5.7)*bell(z,1504,11)
    wing=bell(ax,13.4,3.3)*bell(z,1484.5+.12*(ax-12),3.5)
    nostril_z=1481.8+.18*(ax-8.5)
    vestibule=bell(ax,8.8,3.1)*bell(z,nostril_z,1.7)
    relief+=1.75*ridge+2.85*wing+1.40*bell(ax,3.6,3.1)*bell(z,1488.4,3.7)
    relief-=6.25*vestibule+1.1*bell(ax,17.4,1.8)*bell(z,1485.2,4.1)
    relief+=1.6*bell(ax,1.0,2.65)*bell(z,1479.6,2.6)
    # Bring the lower vermilion forward with a broad roll and taper both corners.
    closure=1456.8+.8*bell(ax,7.,4.)+.75*bell(ax,21.,5.)
    relief+=1.30*bell(x,-.7,15.)*bell(z,closure-3.5,2.45)
    relief+=.85*bell(ax,7.,7.0)*bell(z,closure+2.8,1.95)
    return relief+orbital_depth(x,z,skin_y)

def drape_lid(side,upper,curve):
    xx=curve[:,0]
    weight=np.sin(np.pi*(xx-xx.min())/np.ptp(xx))**.75
    u=(side*xx-np.min(side*xx))/np.ptp(xx)
    return weight*((-1.65-.65*u+.18*np.sin(np.pi*u)) if upper else -.25)

def lid_margins():
    # Locate the opening between the atlas eyelids in anterior skin, independently
    # on both sides; trace the upper and lower margins as additional solid rims.
    i,p=PART['FJ2810'];s=p['scale']
    xs=np.arange(-46,46,.25)+.125;zs=np.arange(1507,1529,.25)+.125
    surface=np.full((len(zs),len(xs)),np.nan)
    for j,z in enumerate(zs):
        rows=np.frombuffer(plane(i,z),'i2').reshape(-1,4)/s
        for x,length,y,_ in rows[rows[:,2]<-145]:
            use=(xs>=x)&(xs<x+length)&np.isnan(surface[j])
            surface[j,use]=y
    for side in (-1,1):
        for upper in (False,True):
            pts=[]
            for j,x in enumerate(xs):
                if not 15<side*x<45:continue
                gap=np.flatnonzero(np.isnan(surface[:,j]))
                if len(gap)<3 or gap[0]==0 or gap[-1]==len(zs)-1:continue
                k=gap[-1]+1 if upper else gap[0]-1
                pts.append([x,surface[k,j]-.55,zs[k]+(-.20 if upper else .15)])
            pts=gaussian_filter1d(np.asarray(pts),2.2,axis=0)
            yield side,upper,pts

@lru_cache(maxsize=1)
def rim_curves():
    return tuple(lid_margins())

def _unit(v):
    return v/np.maximum(1e-8,np.linalg.norm(v,axis=-1,keepdims=True))


def hair_locks():
    """Comb two sides of an offset part over the atlas cap and down onto the skin."""
    raw=gzip.decompress((DATA/'groom-FJ2813.gz').read_bytes())
    count,steps,*lo=struct.unpack_from('<II3f',raw)
    guides=np.frombuffer(raw,'<u2',count*steps*3,20).reshape(count,steps,3)/128+lo
    center=np.array([-.7,-76.,1552.])
    exterior=guides[:,::3].reshape(-1,3)-center
    radius=np.linalg.norm(exterior,axis=1)
    cap=cKDTree(exterior/radius[:,None])
    p=PART['FJ2810'][1]
    shard,off,size=p['mesh']
    raw=gzip.decompress((DATA/f'mesh-skin-{shard}.gz').read_bytes())[off:off+size]
    skin=np.frombuffer(raw,'<u2',3*p['vertices']).reshape(-1,3)/32+p['bounds'][0]-center
    skin=skin[skin[:,2]>-112]
    skin_r=np.linalg.norm(skin,axis=1)
    skin_tree=cKDTree(skin/skin_r[:,None])

    rng=np.random.default_rng(731)
    roots=guides[rng.permutation(count),0]
    _,chosen=np.unique(np.floor(roots/5),axis=0,return_index=True)
    roots=roots[np.sort(chosen)]
    x,y,z=roots.T
    front=np.clip((-y-48)/92,0,1)
    top=np.clip((z-1537)/88,0,1)
    back=np.clip((y+46)/52,0,1)
    part=-27.+.19*(y+126)
    bank=np.tanh((x-part)/9.)
    band=np.sin(x*.095+y*.045)
    fringe=front*np.clip((1610-z)/34,0,1)
    part_weight=np.clip((-y+10)/95,0,1)
    length=(14+39*top+12*front*top)*(1.-.36*fringe)*rng.uniform(.77,1.18,len(x))
    lift=(1.5+8.4*top+5.8*top*front)*rng.uniform(.77,1.18,len(x))
    width=rng.uniform(.78,1.85,len(x))*(.67+.51*top)
    n=_unit(roots-center)
    curves=[];normals=[];widths=[]
    radius_at_root=np.linalg.norm(roots-center,axis=1)
    for t in np.linspace(0,1,steps):
        # The leading bank rolls away from the part. At the temple and nape
        # the flow turns downward. Sample the real surface throughout the arc.
        az=_unit(np.column_stack((-n[:,1],n[:,0],np.zeros(len(n)))))
        down=_unit(np.cross(az,n))
        sweep=bank*(.88+.26*top)*part_weight-.38*back+.12*band
        drop=.91-.65*top-front*(.79+.48*fringe)+.22*t
        comb=az*sweep[:,None]+down*drop[:,None]
        pole=np.clip((n[:,2]-.82)/.16,0,1)
        crown_flow=np.column_stack((.88*bank+.23,.72+.14*band,np.zeros(len(n))))
        crown_flow-=n*np.sum(crown_flow*n,axis=1)[:,None]
        tangent=_unit(comb*(1-pole[:,None])+crown_flow*pole[:,None])
        d,idx=cap.query(n,k=7)
        weights=1/(.013+d)**2
        cap_r=np.sum(radius[idx]*weights,axis=1)/weights.sum(1)
        sd,si=skin_tree.query(n,k=6)
        sw=1/(.015+sd)**2
        bare_r=np.sum(skin_r[si]*sw,axis=1)/sw.sum(1)
        blend=np.clip((d[:,0]-.025)/.19,0,1)
        shell=cap_r+(bare_r-cap_r)*blend*blend*(3.-2.*blend)
        shell=radius_at_root+(shell-radius_at_root)*np.minimum(1.,t*6)
        rise=lift*np.sin(np.pi*t)**.95+.7*t-.35*(1-t)
        curves.append(center+n*(shell+rise)[:,None])
        normals.append(n.copy())
        widths.append(width*(.055+.945*np.sin(np.pi*(.14+.86*t))**1.02))
        n=_unit(n+tangent*(length/((steps-1)*np.maximum(shell,45)))[:,None])
    yield from zip(np.stack(curves,axis=1),np.stack(normals,axis=1),np.stack(widths,axis=1))
