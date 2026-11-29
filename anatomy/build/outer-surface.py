"""Create a bounded, interpolated display surface for static exterior close-ups."""
import gzip
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from body_geometry import body_field
from portrait_geometry import face_depth, lid_margins, drape_lid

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
    if part['id']=='FJ2810':
        body=v[:,2]<1412
        offset_body=body_field().sample(v[body])
        moved=body.copy();moved[body]=np.max(abs(offset_body),axis=1)>.002
        v[body]+=offset_body
        x,y,z=v.T.copy()
        front=np.clip((-143-y)/12,0,1)
        region=(z>1424)&(z<1551)&(front>0)
        v[region,1]-=front[region]*face_depth(x[region],z[region],y[region])
        # Restore modeled lid rolls along the actual aperture, preserving its corners.
        for side,upper,curve in lid_margins():
            xx,yy,zz=curve.T
            sel=(x>=xx.min())&(x<=xx.max())&(abs(z-1518)<20)&(y<-140)
            xc=x[sel];zc=np.interp(xc,xx,zz);yc=np.interp(xc,xx,yy)
            weight=np.exp(-.5*((y[sel]-yc)/4.5)**2)*np.sin(np.pi*(xc-xx.min())/np.ptp(xx))**.7
            dz=z[sel]-zc
            rim=np.exp(-.5*(dz/3.1)**2)*np.exp(-.5*((y[sel]-yc)/5.5)**2)
            v[sel,2]+=rim*np.interp(xc,xx,drape_lid(side,upper,curve))
            v[sel,1]-=weight*(.58*np.exp(-.5*((dz-(1.1 if upper else -.4))/1.8)**2)-.35*np.exp(-.5*((dz-(4.5 if upper else -4.1))/1.45)**2))
        # Recompute local lighting normals from the sculpted face, including shared edges.
        tri=v[f];fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        local=np.zeros_like(v)
        for col in f.T:np.add.at(local,col,fn)
        recalc=region|moved
        normals[recalc]=unit(local[recalc])
    if part['id']=='FJ2811':
        x,y,z=v.T.copy()
        u=(y+84.7+.16*(z-1507.5))/15.7;h=(z-1508)/25.5
        ring=np.hypot(u,h)
        relief=2.65*np.exp(-.5*((ring-.86)/.095)**2)-2.25*np.exp(-.5*((ring-.49)/.24)**2)
        relief+=1.9*np.exp(-.5*((u-.1-.27*h)/.12)**2-.5*((h+.02)/.64)**2)
        outward=np.clip((normals[:,0]*np.sign(x)+.1)/.8,0,1)
        v[:,0]+=.36*np.sign(x)*relief*outward*np.clip(1.6-ring,0,1)
        tri=v[f];fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);local=np.zeros_like(v)
        for col in f.T:np.add.at(local,col,fn)
        normals=unit(local)
    lo=np.floor(v.min(0));q=np.rint((v-lo)*32);assert q.max()<65536
    raw=struct.pack('<II3f',len(v),len(f),*lo)+q.astype('<u2').tobytes()+np.rint(normals*127).astype('i1').tobytes()+f.astype('<u4' if len(v)>=65536 else '<u2').tobytes()
    (DATA/f"outer-{part['id']}.gz").write_bytes(gzip.compress(raw,6,mtime=0))
    print(part['id'],len(f),round(np.linalg.norm(offset,axis=1).max(),3),'mm maximum before quantization')

def lid_margin():
    vertices=[];normals=[];indices=[];contact=[]
    for side,upper,curve in lid_margins():
        x,y,z=curve.T
        u=(side*x-np.min(side*x))/np.ptp(x)
        # Exposed lower meniscus and the small fleshy medial corner follow the
        # recipient's opening. The tissue blends into the rim at either end.
        corner=np.exp(-.5*((u-.054)/.066)**2)
        width=(.115 if upper else .20)+(.14 if upper else .31)*corner
        width*=np.sin(np.pi*u)**.38
        cz=z+drape_lid(side,upper,curve)+( -1 if upper else 1)*width*.68
        cy=y-face_depth(x,z)-.55-.18*corner
        base=len(vertices)
        for j in range(len(x)):
            for k in range(8):
                angle=k*np.pi/4
                vertices.append([x[j],cy[j]+.60*width[j]*np.cos(angle),cz[j]+width[j]*np.sin(angle)])
                normals.append([0,np.cos(angle),.60*np.sin(angle)])
                contact.append([0.,0.])
                if j+1<len(x):
                    a=base+j*8+k;b=base+j*8+(k+1)%8
                    indices.extend([a,b,a+8,b,b+8,a+8])
    # Bridge the gaps at each canthus. The contact patch rolls behind the
    # sclera, so its termination follows the globe from oblique views too.
    curves=list(lid_margins())
    for side in (-1,1):
        lower,upper=[c.copy() for sign,_,c in curves if sign==side]
        for curve,is_upper in ((lower,False),(upper,True)):
            curve[:,1]-=face_depth(curve[:,0],curve[:,2])+.65
            curve[:,2]+=drape_lid(side,is_upper,curve)
        for medial in (True,False):
            sign=side if medial else -side
            x0=lower[:,0].min() if sign>0 else lower[:,0].max()
            base=len(vertices);cols=7
            for j,t in enumerate(np.linspace(0,1,17)):
                for k,w in enumerate(np.linspace(0,1,cols)):
                    span=(3.4 if medial else 2.75)*(.6+.40*np.sin(np.pi*w))
                    x=x0+sign*span*t
                    yl,zl=[np.interp(x,lower[:,0],v) for v in lower.T[1:]]
                    yu,zu=[np.interp(x,upper[:,0],v) for v in upper.T[1:]]
                    z=zl+(zu-zl)*w
                    bulge=np.sin(np.pi*w)
                    globe=-152.-np.sqrt(max(0.,12.8**2-(x-(29.16 if side>0 else -30.47))**2-(z-1518.07)**2))
                    y=yl+(yu-yl)*w-.6*bulge
                    blend=t*t*(3.-2.*t)
                    y+=blend*(globe+.85-y)
                    vertices.append([x,y,z]);normals.append([-.30*sign*t,-1.,(w-.5)*.45])
                    contact.append([1.,t])
                    if k+1<cols and j<16:
                        a=base+j*cols+k
                        indices.extend([a,a+1,a+cols,a+1,a+cols+1,a+cols])
    v=np.asarray(vertices);f=np.array(indices,dtype='<u2').reshape(-1,3)
    # Both nasal corners, as well as left/right cylinder strips, face the camera.
    tri=v[f];geometric=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    flipped=(geometric*np.asarray(normals)[f].mean(1)).sum(1)<0
    f[flipped]=f[flipped,::-1]
    lo=np.floor(v.min(0));q=np.rint((v-lo)*32).astype('<u2')
    data=struct.pack('<II3f',len(v),len(f),*lo)+q.tobytes()+np.rint(unit(np.array(normals))*127).astype('i1').tobytes()+f.tobytes()
    data+=np.rint(np.asarray(contact)*255).astype('u1').tobytes()
    (DATA/'outer-lid-margin.gz').write_bytes(gzip.compress(data,6,mtime=0))

if __name__=='__main__':
    lid_margin()
    for p in json.loads((DATA/'anatomy.json').read_text())['parts']:
        if p['id'] in ('FJ2810','FJ2811','FJ2813','FJ2814'):refine(p)
