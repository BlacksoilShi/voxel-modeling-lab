"""Bake the atlas exterior and modelled facial/hair relief into sparse labelled solids."""
from pathlib import Path
import argparse
import gzip
import json
import struct
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from serve import parts,plane

DATA=ROOT/'data'
PART={p['id']:(i,p) for i,p in enumerate(parts)}
LABELS=[('FJ2810',1),('FJ2811',4),('FJ1317',3),('FJ1368',3),('FJ1331',3),('FJ1382',3),
        ('FJ1289',3),('FJ1340',3),('FJ2814',6),('FJ2813',2),('FJ2815',2),('FJ2812',5)]

def baseline(z,origin,shape,scale):
    h,w=shape
    result=np.zeros((h,w),'u1')
    for key,label in LABELS:
        i,p=PART[key]
        if not p['bounds'][0][2]-.2<=z<=p['bounds'][1][2]+.2:continue
        s=p['scale'];ratio=s//scale
        rows=np.frombuffer(plane(i,z),'i2').reshape(-1,4).astype('i4')
        # Align to the source grid cell containing each destination cell centre.
        shift=ratio//2
        rows=rows[(rows[:,2]-shift)%ratio==0]
        if not len(rows):continue
        x,length,y,_=rows.T;y=(y-shift)//ratio-origin[1]*scale
        a=-((shift-x)//ratio)-origin[0]*scale
        b=-((shift-x-length)//ratio)-origin[0]*scale
        ok=(y>=0)&(y<h)&(b>0)&(a<w)
        if not ok.any():continue
        deltas=np.zeros((h,w+1),'i2')
        np.add.at(deltas,(y[ok],a[ok].clip(0,w)),1)
        np.add.at(deltas,(y[ok],b[ok].clip(0,w)),-1)
        mask=np.cumsum(deltas[:,:-1],axis=1,dtype='i2')>0
        result[mask]=label
    return result

def bell(x,mid,width):return np.exp(-.5*((x-mid)/width)**2)
def sculpt_face(vol,z,origin,scale):
    xs=origin[0]+(np.arange(vol.shape[1])+.5)/scale
    # Move the anterior skin/lip columns. Keep the inner and outer walls connected.
    if 1430<z<1547:
        end=int((-143-origin[1])*scale);front=vol[:end]
        x=xs;ax=np.abs(x+.7);delta=np.zeros_like(x)
        mouth=1457.5+.7*np.cos(ax*.18)-.06*ax
        delta+=bell(x,-.7,15)*(2.65*bell(z,mouth-2.45,1.4)-2.1*bell(z,mouth,1.0))
        delta+=2.95*bell(ax,6.3,5.8)*bell(z,mouth+2.7,1.55)
        delta+=1.2*bell(ax,3.6,1.6)*bell(z,1468.5,4.8)
        delta-=1.35*bell(ax,23,2.8)*bell(z,mouth,2.0)
        delta+=3.1*bell(ax,1.,6.1)*bell(z,1487.5,4.1)
        delta+=2.9*bell(ax,12.7,3.3)*bell(z,1483.0,3.6)
        delta-=4.8*bell(ax,8.4,2.4)*bell(z,1481.1+.12*ax,1.7)
        delta-=1.65*bell(ax,16.8,1.45)*bell(z,1486.,4.0)
        delta+=1.65*bell(ax,32,10)*bell(z,1500,5.8)
        delta+=1.8*bell(ax,30,12)*bell(z,1534.9,4.8)
        delta+=1.55*bell(x,-.7,13)*bell(z,1436,4.1)
        # Only shift the local anterior layer. Preserve posterior anatomy.
        for offset in np.unique(np.rint(delta*scale).astype(int)):
            if offset==0:continue
            cols=np.where(np.rint(delta*scale)==offset)[0]
            original=front[:,cols];tissue=(original==1)|(original==6)
            shifted=np.roll(np.where(tissue,original,0),-offset,axis=0)
            if offset>0:shifted[-offset:]=0
            else:shifted[:-offset]=0
            front[:,cols]=np.where(shifted>0,shifted,np.where(tissue,0,original))
    if 1479<z<1538:
        # Model relief on the outer surface of each labelled auricle in its own outline.
        for sign in [-1,1]:
            ear=(vol==4)&((sign*xs)>45)[None,:]
            ys=np.flatnonzero(ear.any(1))
            if len(ys)==0:continue
            y=origin[1]+(ys+.5)/scale
            u=(y+84.7+.16*(z-1507.5))/15.7;v=(z-1508)/25.5
            radius=np.sqrt(u*u+v*v)
            relief=2.65*bell(radius,.86,.095)-2.25*bell(radius,.49,.24)
            relief+=1.9*bell(u,.10+.27*v,.12)*bell(v,-.02,.64)
            relief+=1.15*bell(u,.14-.66*v,.13)*bell(v,.43,.27)
            edge=(vol.shape[1]-1-np.argmax(ear[ys,::-1],axis=1)) if sign>0 else np.argmax(ear[ys],axis=1)
            for j,k,n in zip(ys,edge,np.rint(relief*scale).astype(int)):
                if n>0:vol[j,min(k,k+sign*n):max(k,k+sign*n)+1]=4
                if n<0:
                    lo=min(k,k+sign*n);hi=max(k,k+sign*n)+1
                    line=vol[j,lo:hi];line[line==4]=0

def make_lids(origin,scale,depth):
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
    layers=[[] for _ in range(depth)]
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
            for a,b in zip(pts[::3],pts[3::3]):
                r=1.05 if upper else .82
                for iz in range(int((min(a[2],b[2])-r-origin[2])*scale),int((max(a[2],b[2])+r-origin[2])*scale)+1):
                    layers[iz].append((a,b,np.array([0.,-1.,0.]),r,r))
    return layers

def make_locks(origin,scale,depth):
    raw=gzip.decompress((DATA/'groom-FJ2813.gz').read_bytes());n,steps,*lo=struct.unpack_from('<II3f',raw)
    guides=np.frombuffer(raw,'<u2',n*steps*3,20).reshape(n,steps,3)/128+lo
    rng=np.random.default_rng(731);slices=[[] for _ in range(depth)];used=set();count=0
    for idx in rng.permutation(n):
        g=guides[idx];key=tuple(np.floor(g[0]/5).astype(int))
        if key in used or np.linalg.norm(g[-1]-g[0])<5:continue
        used.add(key);count+=1
        t=np.linspace(0,1,steps);nrm=g-np.array([-.7,-70,1544]);nrm[:,2]*=.82;nrm/=np.linalg.norm(nrm,axis=1)[:,None]
        width=rng.uniform(.85,2.25);lift=rng.uniform(1.3,4.3);tip=rng.uniform(2.2,7.)
        d=g[-1]-g[-4];d/=max(np.linalg.norm(d),.001)
        c=g+nrm*(lift*np.sin(t*np.pi*.85)-.65*(1-t))[:,None]+d*(tip*t**3)[:,None]
        taper=np.maximum(.14,np.sin((.12+t*.88)*np.pi)**.65)
        for k in range(steps-1):
            a,b=c[k],c[k+1];normal=nrm[k];rad=width*taper[k];thick=.53*rad+.14
            zmin=int(np.floor((min(a[2],b[2])-rad-.3-origin[2])*scale));zmax=int(np.ceil((max(a[2],b[2])+rad+.3-origin[2])*scale))
            for iz in range(max(0,zmin),min(depth,zmax+1)):slices[iz].append((a,b,normal,rad,thick))
    return slices,count

def stamp(vol,z,origin,s,segments,label=2):
    for a,b,n,r,h in segments:
        lo=np.floor((np.minimum(a,b)[:2]-r-.4-origin[:2])*s).astype(int)
        hi=np.ceil((np.maximum(a,b)[:2]+r+.4-origin[:2])*s).astype(int)
        lo=np.maximum(lo,0);hi=np.minimum(hi,vol.shape[::-1])
        if (hi<=lo).any():continue
        x=(np.arange(lo[0],hi[0])+.5)/s+origin[0]-a[0]
        y=(np.arange(lo[1],hi[1])+.5)/s+origin[1]-a[1]
        d=b-a;dz=z-a[2];t=np.clip((x[None,:]*d[0]+y[:,None]*d[1]+dz*d[2])/max(d@d,1e-7),0,1)
        dx=x[None,:]-t*d[0];dy=y[:,None]-t*d[1];zz=dz-t*d[2]
        normal=dx*n[0]+dy*n[1]+zz*n[2]
        inside=dx*dx+dy*dy+zz*zz+normal*normal*(r*r/(h*h)-1)<=r*r
        view=vol[lo[1]:hi[1],lo[0]:hi[0]];view[((view==0)|(view==3))&inside]=label

class Pack:
    def __init__(self):self.pages=[];self.blocks=[];self.mixed=0;self.cells=0
    def append(self,slab):
        z,h,w=slab.shape
        blocks=slab.reshape(8,h//8,8,w//8,8).transpose(1,3,0,2,4).reshape(-1,512)
        same=blocks.max(1)==blocks.min(1)
        page=blocks[:,0].astype('<u4');n=(~same).sum()
        page[~same]=16+self.mixed+np.arange(n);self.mixed+=int(n)
        varied=blocks[~same]
        self.blocks.append((varied[:,::2]|(varied[:,1::2]<<4)).tobytes())
        self.pages.append(page.tobytes());self.cells+=int(np.count_nonzero(slab))
    def save(self,key,origin,shape,s):
        header=struct.pack('<4I3iI',*shape,s,*origin,self.mixed)
        with (DATA/f'exterior-grid-{key}.gz').open('wb') as file:
            with gzip.GzipFile(fileobj=file,mode='wb',compresslevel=4,mtime=0,filename='') as gz:
                gz.write(header)
                for p in self.pages+self.blocks:gz.write(p)
        return dict(origin=origin.tolist(),size=shape,scale=s,occupied=self.cells,mixed=self.mixed)

def build(zone):
    if zone=='head':origin=np.array([-96,-216,1412]);shape=[768,1032,992];s=4
    else:origin=np.array([-340,-252,-80]);shape=[1360,608,2984];s=2
    w,h,depth=shape;old=Pack();new=Pack();locks,count=make_locks(origin,s,depth) if zone=='head' else (None,0)
    lids=make_lids(origin,s,depth) if zone=='head' else None
    adds=drops=0;bands={}
    for start in range(0,depth,8):
        slabs=[];original=[]
        for iz in range(start,start+8):
            z=origin[2]+(iz+.5)/s
            a=baseline(z,origin,(h,w),s)
            if zone=='head':
                ref=a.copy();original.append(ref)
                sculpt_face(a,z,origin,s);stamp(a,z,origin,s,lids[iz],1);stamp(a,z,origin,s,locks[iz])
                added=int(np.count_nonzero((a>0)&(ref==0)));removed=int(np.count_nonzero((a==0)&(ref>0)))
                adds+=added;drops+=removed
                if added or removed:
                    band=int(z//8)*8;b=bands.setdefault(band,[0,0]);b[0]+=added;b[1]+=removed
            slabs.append(a)
        new.append(np.stack(slabs))
        if original:old.append(np.stack(original))
        if start%256==0:print(zone,start,'/',depth,flush=True)
    info={zone:new.save(zone,origin,shape,s)}
    if zone=='head':
        info['reference']=old.save('reference',origin,shape,s)
        info.update(added=adds,removed=drops,hairLocks=count,changedByHeight=bands)
    (DATA/f'exterior-{zone}.json').write_text(json.dumps(info,separators=(',',':')))
    print(info if zone=='body' else (zone,count,adds,drops),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('zone',choices=['head','body']);build(ap.parse_args().zone)
