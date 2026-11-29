"""Register BodyParts3D 4.0 to the Einar rest pose in millimetres."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.interpolate import RBFInterpolator
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'build'))
from body_geometry import mesh,PART

def make_warp(work):
    rig=json.loads((work/'landmarks.json').read_text())
    src=[];dst=[]
    def add(p,name,end=0):
        src.append(p);dst.append(np.array(rig[name][end])*1000)
    for side,s in [('R',-1),('L',1)]:
        add([s*83,-82,813], 'Thigh.'+side)
        add([s*82,-76,379], 'Thigh.'+side,1)
        add([s*74,-73,3], 'Foot.'+side)
        add([s*78,-211,-61], 'Foot.'+side,1)
        add([s*164,-69,1318], 'Shoulder.'+side,1)
    add([-215,-68,1044],'Forearm.R');add([-252,-130,801],'Wrist.R')
    add([-248,-146,718],'Finger_Middle1.R');add([-252,-159,634],'Finger_Middle3.R',1)
    for p,k in [([0,-78,790],'Spine'),([0,-85,974],'RibCage'),([0,-85,1121],'Chest'),
                ([0,-85,1359],'Neck'),([0,-91,1448],'Head')]:add(p,k)
    for p,q in [([0,-87,1643],[0,-40,1793]),([0,-181,1450],[0,-131,1580]),
                ([0,-15,1552],[0,54,1721]),([0,-209,1165],[0,-132,1280]),([0,12,1165],[0,85,1280]),
                ([0,-193,886],[0,-126,996]),([0,11,886],[0,102,996])]:
        src.append(p);dst.append(q)
    warp=RBFInterpolator(np.array(src),np.array(dst),kernel='thin_plate_spline',smoothing=10)
    # Match individual finger bones. The donor palm and Einar's palm have
    # different axial rotations; wrist and fingertip alone cannot constrain that twist.
    paired=[];targets=[]
    for _,(_,p) in PART.items():
        label=p['name'].lower()
        if p['group']!='skeletal' or 'right' not in label or 'phalanx' not in label:continue
        finger=next((k for k in ['index','middle finger','ring','little','thumb'] if k in label),None)
        if not finger:continue
        finger={'middle finger':'Middle','little':'Pinky'}.get(finger,finger.capitalize())
        segment=1 if 'proximal' in label else 2 if 'middle phalanx' in label else 3
        if finger=='Thumb' and segment==1:segment=2
        name=f'Finger_{finger}{segment}.R'
        paired.append(np.mean(p['bounds'],axis=0));targets.append(np.mean(rig[name],axis=0)*1000)
    paired.extend([[-252,-130,801],[-237,-112,970],[-272,-128,799]])
    targets.extend([np.array(rig['Wrist.R'][0])*1000,[-350,-16,1137],[-433,-66,963]])
    paired=np.array(paired);targets=np.array(targets)
    u,_,vh=np.linalg.svd((paired-paired.mean(0)).T@(targets-targets.mean(0)))
    orient=u@vh
    if np.linalg.det(orient)<0:u[:,-1]*=-1;orient=u@vh
    def affine(v):return (v-paired.mean(0))@orient+targets.mean(0)
    hand=RBFInterpolator(paired,targets-affine(paired),kernel='linear',degree=0,smoothing=1.)
    def transform(v):
        q=np.concatenate([warp(chunk) for chunk in np.array_split(v,max(1,len(v)//18000))])
        wrist=(v[:,0]<-178)&(v[:,2]<938)&(v[:,2]>585)
        w=np.clip((938-v[wrist,2])/120,0,1)[:,None]
        q[wrist]=(1-w)*q[wrist]+w*(affine(v[wrist])+hand(v[wrist]))
        low=v[:,2]<180
        feet=v[low].copy();sign=np.sign(feet[:,0])
        feet[:,0]=132*sign+(feet[:,0]-74*sign)*.96
        feet[:,1]=23+(feet[:,1]+73)*1.12
        feet[:,2]=87+(feet[:,2]-3)*1.06
        w=np.clip((180-v[low,2])/100,0,1)[:,None]
        q[low]=(1-w)*q[low]+w*feet
        return q.astype('f4')
    return transform


def fit_clothes(work, before, atlas, faces):
    """Limit body radii at the first garment crossing along a local cross section."""
    import igl
    rig=json.loads((work/'landmarks.json').read_text())
    p=before.copy();ids=np.unique(faces);rest=atlas[ids];xyz=p[ids]
    torso=rest[:,2]>800
    arm=(rest[:,0]<-166)&(rest[:,2]>610)&(rest[:,2]<1318)
    boots=xyz[:,2]<135
    labels=np.where(arm,'arm',np.where(boots,'boots',np.where(torso,'torso','leg')))
    center=xyz.copy()
    for side,sign in [('R',-1),('L',1)]:
        mask=(rest[:,0]*sign>=0)&np.isin(labels,['boots','leg'])
        joints=np.array([rig['Foot.'+side][0],rig['Thigh.'+side][1],rig['Thigh.'+side][0]])*1000
        for j in (0,1):center[mask,j]=np.interp(xyz[mask,2],joints[:,2],joints[:,j])
        center[mask&boots,1]-=53
    mask=labels=='torso';center[mask,0]=0;center[mask,1]=np.interp(xyz[mask,2],[900,1250,1500],[-11,-19,0])
    joints=np.array([rig['Wrist.R'][0],rig['Forearm.R'][0],rig['UpperArm.R'][0]])*1000
    for j in (0,1):center[arm,j]=np.interp(xyz[arm,2],joints[:,2],joints[:,j])
    delta=xyz-center;radius=np.linalg.norm(delta,axis=1);directions=delta/np.maximum(radius[:,None],.01)
    moved=np.zeros(len(ids))
    specs=[('leg',['GEO-einar_pants_main']),('arm',['GEO-einar_jacket_main','GEO-einar_glove']),
           ('torso',['GEO-einar_sweater','GEO-einar_jacket_main','GEO-einar_pants_main']),
           ('boots',['GEO-einar_boot_main.L','GEO-einar_boot_main.R'])]
    for label,names in specs:
        mask=np.flatnonzero(labels==label);distance=np.full(len(mask),np.inf)
        for name in names:
            d=np.load(work/'meshes'/(name+'.npz'));v=d['v'].astype('f8');f=d['f'].astype('i8')
            tree=igl.AABB();tree.init(v,f)
            hit,t,_=tree.intersect_ray_first(v,f,center[mask].astype('f8'),directions[mask].astype('f8'))
            # Ignore the opposite leg, hems grazing the ray origin, and button holes.
            valid=(hit>=0)&(t>np.maximum(18,radius[mask]*.55))
            distance=np.minimum(distance,np.where(valid,t,np.inf))
        moved[mask]=np.maximum(0,radius[mask]-(distance-3.5))
    p[ids]-=(directions*moved[:,None]).astype('f4')
    (work/'fit.json').write_text(json.dumps(dict(vertices=len(ids),adjusted=int((moved>.01).sum()),maxMoveMm=round(float(moved.max()),2))))
    return p

def assets(work):
    warp=make_warp(work)
    for ident,(_,p) in PART.items():
        if p['group']!='skeletal' or not ident.startswith('FJ') or int(ident[2:].rstrip('M'))<3152:continue
        v,f=mesh(ident); center=v.mean(0)
        if center[0]>175 and 610<center[2]<1340:continue
        yield ident,p['name'],'bone',warp(v),f
    v,f=mesh('FJ2810');cent=v[f].mean(1)
    # Terminate at the original neck, glove and prosthesis sockets.
    keep=(cent[:,2]<1385)&~((cent[:,0]>149)&(cent[:,2]>600)&(cent[:,2]<1335))&~((cent[:,0]<-183)&(cent[:,2]<776)&(cent[:,2]>590))
    p=warp(v)
    yield 'FJ2810','BodyParts3D fitted skin','underbody',fit_clothes(work,p,v,f[keep]),f[keep]
