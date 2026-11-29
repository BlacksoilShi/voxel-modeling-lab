"""Build a shared-pitch solid practice dummy from Einar's voxel layers."""
from pathlib import Path
import gzip
import json
import struct

import numpy as np
from scipy import ndimage as nd

data = Path(__file__).resolve().parents[1] / 'data'
model = json.loads((data/'model.json').read_text())
step = 5  # five 2.5 mm preview cells per damage cell
pitch = model['lodPitch'] * step
layout = [('xyz','<i2',3),('surface','u1',6)]
layers = ['underbody','skin','bone','pants','sweater','jacket','glove','boots','satchel','mechanical','eyes','hat','strands','lashes']
samples = {}
for name in layers:
    raw = np.frombuffer(gzip.decompress((data/(name+'-lod.gz')).read_bytes()),layout)
    samples[name] = np.unique(raw['xyz'].astype('i4')//step,axis=0)
lo = np.min([v.min(axis=0) for v in samples.values()],axis=0)-2
hi = np.max([v.max(axis=0) for v in samples.values()],axis=0)+2
lo[2] = min(0,lo[2])
dims = hi-lo+1
volume = np.zeros(dims,'u1')
cross = nd.generate_binary_structure(3,1)
for n,name in enumerate(layers,1):
    shell = np.zeros_like(volume,bool)
    shell[tuple((samples[name]-lo).T)] = True
    # Close a single sampling gap before filling enclosed mannequin cavities.
    closed = nd.binary_closing(shell,structure=cross) | shell
    solid = nd.binary_fill_holes(closed)
    volume[solid & (volume==0)] = n
    volume[shell] = n
# A jacket, a sleeve and the fitted body can jointly close a cavity that
# remains open in every individual source layer. Fill their sealed union.
sealed=nd.binary_fill_holes(volume>0) & (volume==0)
volume[sealed]=1
print('Filled enclosed cells across layers:', int(sealed.sum()))
# Fasten initially disconnected accessories to the nearest part of the dummy.
labels,count = nd.label(volume,structure=cross)
largest = 1+np.argmax(np.bincount(labels.ravel())[1:])
distance, nearest = nd.distance_transform_edt(labels!=largest,return_indices=True)
for i,box in enumerate(nd.find_objects(labels),1):
    if i == largest: continue
    points = np.argwhere(labels[box]==i) + [a.start for a in box]
    p = points[np.argmin(distance[tuple(points.T)])]
    q = nearest[(slice(None),*p)]
    # Manhattan walk guarantees a face-connected mount, including diagonal gaps.
    p = p.copy()
    while np.any(p!=q):
        a = np.argmax(np.abs(q-p))
        p[a] += np.sign(q[a]-p[a])
        if not volume[tuple(p)]: volume[tuple(p)] = 1
assert nd.label(volume,structure=cross)[1]==1
occupied = np.argwhere(volume)
anchor = occupied[np.argmin(np.linalg.norm((occupied+lo+.5)*pitch-[0,0,1100],axis=1))]
# Region names are for the readout only; connectivity determines the break.
landmarks=json.loads((data/'rig.json').read_text())['landmarks']
segments=[['Spine','RibCage','Chest','Neck','Head']]
for suffix in ['L','R']:
    segments.append([j+'.'+suffix for j in ['UpperArm','Forearm','Wrist']])
for suffix in ['L','R']:
    segments.append([j+'.'+suffix for j in ['Thigh','Knee','Foot','Toes']])
centers=(occupied+lo+.5)*pitch
distances=[]
for region in segments:
    nearest=np.full(len(centers),np.inf)
    for name in region:
        a,b=np.array(landmarks[name])
        delta=b-a
        t=np.clip(((centers-a)@delta)/np.dot(delta,delta),0,1)
        nearest=np.minimum(nearest,((centers-a-t[:,None]*delta)**2).sum(axis=1))
    distances.append(nearest)
zones=np.zeros_like(volume)
zones[tuple(occupied.T)]=np.argmin(distances,axis=0)+1
with gzip.GzipFile(str(data/'range-volume.gz'),'wb',mtime=0) as out:
    out.write(struct.pack('<f9i',pitch,*lo,*dims,*anchor))
    for layer in [volume,zones]:
        out.write(layer.transpose(2,1,0).copy().tobytes())
print(pitch,lo,dims,anchor,len(occupied),'cells, original islands:',count)

# A separate smooth external envelope trims the continuous inner wall at the
# original silhouette. Preserve external openings, including gaps between pipes.
sub=2
shape=tuple(dims*sub)
shell=np.zeros(shape,bool)
for name in layers:
    raw=np.frombuffer(gzip.decompress((data/(name+'-lod.gz')).read_bytes()),layout)
    q=np.floor((raw['xyz'].astype(float)+.5)*sub/step).astype(int)-lo*sub
    shell[tuple(q.T)]=True
shell |= nd.binary_closing(shell,structure=cross)
fine=nd.binary_fill_holes(shell)
inside=nd.distance_transform_edt(fine)
outside=nd.distance_transform_edt(~fine)
sdf=(inside-outside)*pitch/sub
sdf=nd.gaussian_filter(sdf,.55)
with gzip.GzipFile(str(data/'range-envelope.gz'),'wb',mtime=0) as out:
    out.write(np.rint(np.clip(sdf,-127,127)).astype('i1').transpose(2,1,0).copy().tobytes())
