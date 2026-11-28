"""Build the elbow and mitral inspection meshes and their surface-bound connections."""
import argparse
import gzip
import hashlib
import urllib.request
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
def closest_point(tri, targets):
    a,b,c = tri.transpose(1,0,2)
    dot = lambda x,y: np.einsum('ij,ij->i',x,y)
    normal = np.cross(b-a,c-a)
    point = targets - normal*(dot(normal,targets-a)/np.maximum(dot(normal,normal),1e-20))[:,None]
    inside = np.ones(len(tri),dtype=bool)
    candidates = []
    for start,end in [(a,b),(b,c),(c,a)]:
        edge = end-start
        inside &= dot(np.cross(edge,point-start),normal)>=0
        t = np.clip(dot(targets-start,edge)/np.maximum(dot(edge,edge),1e-20),0,1)
        candidates.append(start+edge*t[:,None])
    candidates = np.stack(candidates,axis=1)
    near = np.linalg.norm(candidates-targets[:,None],axis=2).argmin(axis=1)
    return np.where(inside[:,None],point,candidates[np.arange(len(tri)),near])

from posed import mesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
STL_BASE = ('https://raw.githubusercontent.com/Kevin-Mattheus-Moerman/BodyParts3D/'
            '2c83c698788cff57f6317bddcf712e7acfbea7d8/assets/BodyParts3D_data/stl/')
STL_HASHES = {
    '23131': 'a0650a72c481093ee8c3b1fe7cf8ad97b2d63875685e1acf608dec7a5e031748',
    '23465': '1a09c41034b916d138696db3266bf66f159f3770f9446f45a9a198db4486ae07',
    '23468': '1284c72ce602b533b97cfb24fa73a72342cc049ebf6a6f8e709b686cdb828ed6',
    '37685': 'dcffdccfcbde15923e92aca1a56a006f911921f8fe4d66b7dd57408fdb792406',
    '37687': '8a0d8998ec26224e8f3ef63c36190bcf6b187007bd2d4b62c60c898f0ba12c2c',
}


def source_meshes(folder):
    folder.mkdir(parents=True,exist_ok=True)
    meshes = {}
    for key,digest in STL_HASHES.items():
        path = folder/f'FMA{key}.stl'
        if not path.exists():
            with urllib.request.urlopen(STL_BASE+path.name,timeout=60) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest()!=digest:
                raise ValueError(f'Unexpected source checksum for {path.name}')
            path.write_bytes(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Unexpected source checksum for {path.name}')
        meshes[key] = stl(path)
    return meshes


def stl(path):
    raw = np.fromfile(path, offset=84, dtype=[('normal', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')])
    v, f = np.unique(raw['v'].reshape(-1, 3), axis=0, return_inverse=True)
    return v.astype(float), f.reshape(-1, 3)


def surface(v, f, target):
    """Exact nearest point on a triangle plus persistent barycentric coordinates."""
    tri = v[f].astype(float)
    q = closest_point(tri, np.broadcast_to(target, (len(tri), 3)))
    i = np.linalg.norm(q-target, axis=1).argmin()
    a, b, c = tri[i]
    uv = np.linalg.lstsq(np.column_stack((b-a, c-a)), q[i]-a, rcond=None)[0]
    return dict(ids=f[i].tolist(), weights=[1-sum(uv), *uv], xyz=q[i].tolist())


def unit(a):
    return a / np.linalg.norm(a)


def section_center(v, z, width=3):
    row = v[np.abs(v[:, 2]-z) < width]
    return np.median(row, axis=0)


def cut(v, f, z):
    """Clip against z >= cut, welding each edge intersection into the parent mesh."""
    vertices = list(v)
    faces, crossing, edges = [], {}, []
    for face in f:
        poly, seam = [], []
        for i, j in zip(face, np.roll(face, -1)):
            if v[i, 2] >= z:
                poly.append(i)
            if (v[i, 2] >= z) != (v[j, 2] >= z):
                key = tuple(sorted((i, j)))
                if key not in crossing:
                    crossing[key] = len(vertices)
                    vertices.append(v[i]+(v[j]-v[i])*((z-v[i, 2])/(v[j, 2]-v[i, 2])))
                k = crossing[key]
                poly.append(k)
                seam.append(k)
        if seam:
            edges.append(seam)
        for k in range(1, len(poly)-1):
            faces.append([poly[0], poly[k], poly[k+1]])
    adj = {}
    for i, j in edges:
        adj.setdefault(i, []).append(j)
        adj.setdefault(j, []).append(i)
    loops = []
    while adj:
        loop = [next(iter(adj))]
        while True:
            i = loop[-1]
            j = next((p for p in adj.pop(i) if p in adj), None)
            if j is None:
                break
            loop.append(j)
        if len(loop)>2:
            loops.append(loop)
    used, inv = np.unique(faces, return_inverse=True)
    return np.array(vertices)[used], inv.reshape(-1, 3), [np.searchsorted(used, loop) for loop in loops]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bake', type=Path)
    parser.add_argument('stls', type=Path)
    args = parser.parse_args()
    parts = {p['id']:p for p in json.loads((DATA/'anatomy.json').read_text())['parts']}
    old = lambda id: mesh(parts[id], args.bake)
    originals = source_meshes(args.stls)
    geom, payload = {}, bytearray()
    meta = dict(meshes={}, tendons=[], cords=[])
    def store(name, v, f):
        geom[name] = v, f
        meta['meshes'][name] = dict(offset=len(payload), vertices=len(v), triangles=len(f))
        payload.extend(v.astype('<f4').tobytes())
        payload.extend(f.astype('<u4').tobytes())
    # Use one atlas-to-atlas translation for all arm structures, preserving the source joint spacing.
    shift = []
    sources = [('humerus','23131','FJ3262'), ('radius','23465','FJ3277'), ('ulna','23468','FJ3286')]
    for name, fma, id in sources:
        v, f = originals[fma]
        ref = old(id)[0]
        d = (ref.min(0)+ref.max(0)-v.min(0)-v.max(0))/2
        tree = cKDTree(v)
        for _ in range(12):
            _, ix = tree.query(ref-d)
            d = np.median(ref-v[ix], axis=0)
        shift.append(d)
    delta = np.median(shift, axis=0)
    meta['registrationMm'] = delta.tolist()
    for name, fma, _ in sources:
        v,f = originals[fma]
        store(name,v+delta,f)
    rv,rf = geom['radius']
    uv = geom['ulna'][0]
    meta['radialHead'] = section_center(rv,rv[:,2].max()-3).tolist()
    meta['ulnarHead'] = section_center(uv,uv[:,2].min()+5).tolist()
    rig = json.loads((DATA/'rig.json').read_text())
    for k in ['pivot','axis']:
        meta[k] = rig[k]
    origin = np.array(rig['muscles']['FJ1478M']['path'][-1])
    for name,fma,z,offset in [('long','37687',1084,4.7),('short','37685',1090,-4.7)]:
        v,f = originals[fma]
        v,f,loops = cut(v+delta,f,z)
        store(name,v,f)
        for loop in loops:
            ring = v[loop]
            center = ring.mean(0)
            # Parametrise the footprint as a narrow ellipse on the medial radial tuberosity.
            _, _, axes = np.linalg.svd(ring[:,:2]-center[:2],full_matrices=False)
            u,w = ((ring[:,:2]-center[:2])@axes.T).T
            angles = np.arctan2(w/max(abs(w)),u/max(abs(u)))
            contacts = []
            for a in angles:
                target = origin + [-3, (1.35 if name=='long' else -1.35)+2*np.sin(a), offset+5.5*np.cos(a)]
                contacts.append(surface(rv,rf,target))
            meta['tendons'].append(dict(muscle=name, rim=loop.tolist(), contacts=contacts))
    nv,nf = old('FJ4258')
    # Limit the display to the continuous ulnar nerve segment across the elbow.
    mask = (nv[nf,2].min(1)>940)&(nv[nf,2].max(1)<1150)
    used, inv = np.unique(nf[mask],return_inverse=True)
    store('nerve',nv[used],inv.reshape(-1,3))
    nv = nv[used]
    meta['nervePath'] = [section_center(nv,z,5).tolist() for z in np.arange(948,1144,4) if np.any(np.abs(nv[:,2]-z)<5)]
    for name,id in [('anterior','FJ2420'),('posterior','FJ2432'),('papA','FJ2418'),('papP','FJ2429')]:
        store(name,*old(id))
    center = np.mean([geom[n][0].mean(0) for n in ['anterior','posterior']],axis=0)
    muscles = np.mean([geom[n][0].mean(0) for n in ['papA','papP']],axis=0)
    normal = unit(center-muscles)
    between = geom['posterior'][0].mean(0)-geom['anterior'][0].mean(0)
    across = unit(between-normal*np.dot(normal,between))
    span = unit(np.cross(normal,across))
    meta['valve'] = dict(center=center.tolist(), normal=normal.tolist(), across=across.tolist(), span=span.tolist(), bounds={})
    for leaf in ['anterior','posterior']:
        v,f = geom[leaf]
        depth = (v-center)@normal
        # The distributed leaflet meshes already include the branching chordal fans.
        # Bind their ventricular extremities to the closest papillary surface.
        candidates = []
        for i in np.flatnonzero(depth < -13):
            choices = []
            for pm in ['papA','papP']:
                q = surface(*geom[pm],v[i])
                choices.append((np.linalg.norm(v[i]-q['xyz']),pm,q))
            dist,pm,anchor = min(choices,key=lambda x:x[0])
            if dist < 1.1:
                candidates.append((int(i),pm,anchor))
        if not candidates:
            raise ValueError('No native chord ends meet the muscle for '+leaf)
        root_vertices = [item[0] for item in candidates]
        _, nearest = cKDTree(v[root_vertices]).query(v)
        free_vertices = np.where((depth>8)&(depth<12))[0]
        tag = int(free_vertices[np.argmin(abs((v[free_vertices]-center)@span))])
        meta['valve']['bounds'][leaf] = [10,17.5]
        meta['cords'].append(dict(leaf=leaf, roots=candidates, nearest=nearest.tolist(), tag=tag))
    (DATA/'attachments.bin.gz').write_bytes(gzip.compress(bytes(payload),compresslevel=7,mtime=0))
    (DATA/'attachments.json').write_text(json.dumps(meta,separators=(',',':'),allow_nan=False))
    print('faces', {n:s['triangles'] for n,s in meta['meshes'].items()}, 'rim sizes', [len(t['rim']) for t in meta['tendons']])

if __name__ == '__main__':
    main()
