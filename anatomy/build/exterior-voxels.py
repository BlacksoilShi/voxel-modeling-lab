"""Bake the atlas exterior and modelled facial/hair relief into sparse labelled solids."""
from pathlib import Path
import argparse
import gzip
import json
import struct
import sys

import numpy as np
from portrait_geometry import bell, face_depth, lid_margins, drape_lid, hair_locks

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from serve import parts,plane

DATA=ROOT/'data'
PART={p['id']:(i,p) for i,p in enumerate(parts)}
LABELS=[('FJ2810',1),('FJ2811',4),('FJ1317',3),('FJ1368',3),('FJ1331',3),('FJ1382',3),
        ('FJ1289',3),('FJ1340',3),('FJ2814',6),('FJ2813',2),('FJ2815',2),('FJ2812',5)]

def baseline(z,origin,shape,scale,include_brows=True):
    h,w=shape
    result=np.zeros((h,w),'u1')
    for key,label in LABELS:
        if label==5 and not include_brows:continue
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

def sculpt_face(vol,z,origin,scale):
    xs=origin[0]+(np.arange(vol.shape[1])+.5)/scale
    # Move the anterior skin/lip columns. Keep the inner and outer walls connected.
    if 1430<z<1547:
        end=int((-143-origin[1])*scale);front=vol[:end]
        delta=face_depth(xs,z)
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
    layers=[[] for _ in range(depth)]
    for side,upper,pts in lid_margins():
        pts[:,1]-=face_depth(pts[:,0],pts[:,2])
        drift=drape_lid(side,upper,pts)
        for fraction in (0.,.5,1.):
            strip=pts.copy()
            strip[:,2]+=drift*fraction
            for a,b in zip(strip[::3],strip[3::3]):
                r=1.05 if upper else .82
                for iz in range(int((min(a[2],b[2])-r-origin[2])*scale),int((max(a[2],b[2])+r-origin[2])*scale)+1):
                    layers[iz].append((a,b,np.array([0.,-1.,0.]),r,r))
    return layers

def make_brows(origin,scale,depth):
    # Aggregate sub-voxel hairs to cell coverage along the actual portrait guides.
    raw=gzip.decompress((DATA/'groom-FJ2812.gz').read_bytes())
    count,steps,*lo=struct.unpack_from('<II3f',raw)
    curves=np.frombuffer(raw,'<u2',count*steps*3,20).reshape(count,steps,3)/128+lo
    slices=[[] for _ in range(depth)]
    for curve in curves:
        for j,(a,b) in enumerate(zip(curve[:-1],curve[1:])):
            r=(.82-.36*j/(steps-1))/scale
            low=int(np.floor((min(a[2],b[2])-r-origin[2])*scale))
            high=int(np.ceil((max(a[2],b[2])+r-origin[2])*scale))
            for iz in range(max(0,low),min(depth,high+1)):
                slices[iz].append((a,b,np.array([0.,-1.,0.]),r,r))
    return slices

def make_locks(origin,scale,depth):
    slices=[[] for _ in range(depth)]
    count=0
    for c,nrm,widths in hair_locks():
        count+=1
        for k in range(len(c)-1):
            a,b=c[k],c[k+1];normal=nrm[k];rad=widths[k];thick=.53*rad+.14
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

def sculpt_body(origin,shape,s):
    from scipy.ndimage import maximum_filter
    from body_geometry import body_field
    w,h,depth=shape
    reference=Pack()
    for start in range(0,depth,8):
        reference.append(np.stack([baseline(origin[2]+(iz+.5)/s,origin,(h,w),s) for iz in range(start,start+8)]))
    base=reference.save('body-reference',origin,shape,s)
    pages=np.frombuffer(b''.join(reference.pages),'<u4').reshape(depth//8,h//8,w//8)
    cells=np.frombuffer(b''.join(reference.blocks),'u1').reshape(-1,256)
    # Expand the destination band by the actual maximum shift plus half a
    # cell. Thin extremities can move into previously empty neighbouring bricks.
    field=body_field()
    radius=int(np.ceil((np.max(abs(field.values))*s+.5)/8))
    active=maximum_filter(pages!=0,size=2*radius+1)
    def labels(x,y,z):
        ok=(x>=0)&(x<w)&(y>=0)&(y<h)&(z>=0)&(z<depth)
        result=np.zeros(x.shape,'u1')
        x,y,z=x[ok],y[ok],z[ok]
        brick=pages[z//8,y//8,x//8];mixed=brick>=16
        value=brick.astype('u1')
        index=((z[mixed]%8)*8+y[mixed]%8)*8+x[mixed]%8
        byte=cells[brick[mixed]-16,index//2]
        value[mixed]=(byte>>(4*(index%2)))&15
        result[ok]=value
        return result
    changed=0;new=Pack()
    for k,block in enumerate(active):
        y,x=np.nonzero(block.repeat(8,axis=0).repeat(8,axis=1))
        slab=np.zeros((8,h,w),'u1')
        for j in range(8):
            z=np.full_like(x,8*k+j)
            points=origin+(np.column_stack((x,y,z))+.5)/s
            delta=field.sample(points)
            near=np.max(abs(delta),axis=1)>.20
            original=labels(x,y,z);values=original.copy()
            if near.any():
                query=points[near]
                inverse=query-delta[near]
                for _ in range(2):
                    inverse=query-field.sample(inverse)
                coords=np.floor((inverse-origin)*s).astype('i4')
                values[near]=labels(*coords.T)
            changed+=np.count_nonzero(values!=original)
            slab[j,y,x]=values
        new.append(slab)
    info=dict(body=new.save('body',origin,shape,s),reference=base,changed=int(changed))
    (DATA/'exterior-body.json').write_text(json.dumps(info,separators=(',',':')))
    print(info,flush=True)


def build(zone):
    if zone=='body':
        return sculpt_body(np.array([-340,-252,-80]),[1360,608,2984],2)
    origin=np.array([-96,-216,1412]);shape=[768,1032,1048];s=4
    w,h,depth=shape;old=Pack();new=Pack()
    locks,count=make_locks(origin,s,depth)
    lids=make_lids(origin,s,depth)
    brows=make_brows(origin,s,depth)
    adds=drops=0;bands={}
    for start in range(0,depth,8):
        slabs=[];original=[]
        for iz in range(start,start+8):
            z=origin[2]+(iz+.5)/s
            a=baseline(z,origin,(h,w),s)
            ref=a.copy();original.append(ref)
            if np.any(a==5):
                a=baseline(z,origin,(h,w),s,include_brows=False)
            sculpt_face(a,z,origin,s);stamp(a,z,origin,s,lids[iz],1);stamp(a,z,origin,s,locks[iz])
            stamp(a,z,origin,s,brows[iz],5)
            added=int(np.count_nonzero((a>0)&(ref==0)));removed=int(np.count_nonzero((a==0)&(ref>0)))
            adds+=added;drops+=removed
            if added or removed:
                band=int(z//8)*8;b=bands.setdefault(band,[0,0]);b[0]+=added;b[1]+=removed
            slabs.append(a)
        new.append(np.stack(slabs))
        old.append(np.stack(original))
        if start%256==0:print(zone,start,'/',depth,flush=True)
    info={zone:new.save(zone,origin,shape,s)}
    info['reference']=old.save('reference',origin,shape,s)
    info.update(added=adds,removed=drops,hairLocks=count,changedByHeight=bands)
    (DATA/f'exterior-{zone}.json').write_text(json.dumps(info,separators=(',',':')))
    print((zone,count,adds,drops),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('zone',choices=['head','body']);build(ap.parse_args().zone)
