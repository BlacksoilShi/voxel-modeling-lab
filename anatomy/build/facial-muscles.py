"""Register the BodyParts3D v3 facial muscles, then bake matched mesh and voxel labels."""
import argparse
import gzip
import json
import subprocess
import tempfile
from pathlib import Path
from runpy import run_path

import numpy as np
from scipy.ndimage import gaussian_filter, grey_closing, maximum_filter
from scipy.spatial import cKDTree

from bake import build
from supplement import stl, raw_obj

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'
SHELL = run_path(str(ROOT/'build'/'fit-superficial.py'))
ANCHORS = {'FMA52734': 'FJ3200', 'FMA52748': 'FJ3289', 'FMA52892': 'FJ3392'}
HOLDOUT = {'FMA52893': 'FJ3287'}


def geometry(p):
    shard, off, size = p['mesh']
    data = gzip.decompress((DATA/f"mesh-{p['group']}-{shard}.gz").read_bytes())[off:off+size]
    n = p['vertices']
    vertices = np.frombuffer(data, '<u2', n*3).reshape(-1, 3)/32 + p['bounds'][0]
    faces = np.frombuffer(data, '<u2' if n < 65536 else '<u4', offset=9*n).reshape(-1, 3)
    return vertices, faces


def align(folder, parts):
    # Equal sample counts keep the largest bone from dominating the fit.
    sources, targets = [], []
    for src, dest in ANCHORS.items():
        v, _ = stl(folder/(src+'.stl'))
        w, f = geometry(parts[dest])
        sources.append(v[np.linspace(0, len(v)-1, 1800).astype(int)])
        targets.append(cKDTree(np.vstack([w, w[f].mean(1)])))
    x = np.concatenate(sources)
    matrix = np.eye(3)
    offset = np.median([t.data.mean(0)-s.mean(0) for s,t in zip(sources,targets)], axis=0)
    for _ in range(100):
        nearest = []
        keep = []
        for src, tree in zip(sources, targets):
            dist, idx = tree.query(src@matrix+offset)
            nearest.append(tree.data[idx])
            keep.append(dist <= np.quantile(dist, .9))
        mask = np.concatenate(keep)
        a, b = x[mask], np.concatenate(nearest)[mask]
        u, s, vt = np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0)))
        sign = np.sign(np.linalg.det(u@vt))
        rotate = (u*[1,1,sign])@vt
        matrix = rotate * ((s@[1,1,sign])/np.square(a-a.mean(0)).sum())
        offset = b.mean(0)-a.mean(0)@matrix
    held = {}
    for key, dest in HOLDOUT.items():
        v, _ = stl(folder/(key+'.stl'))
        w, f = geometry(parts[dest])
        d = cKDTree(np.vstack([w,w[f].mean(1)])).query(v@matrix+offset)[0]
        held[key] = round(float(np.quantile(d,.95)), 3)
    return matrix, offset, held


def conform(v, faces, skin):
    def polar(points):
        delta = points[:,:2]-SHELL['center']
        return np.linalg.norm(delta,axis=1), np.degrees(np.arctan2(delta[:,1],delta[:,0]))%360
    # Translate local muscle cross-sections together to preserve their thickness.
    probes = np.vstack((v, v[faces].mean(1)))
    r, t = polar(probes)
    gap = SHELL['sample'](skin, probes[:,2], t)-r
    demand = np.zeros_like(skin)
    np.maximum.at(demand,(np.rint(probes[:,2]-1350.031).astype(int),np.rint(t).astype(int)%360),np.maximum(0,1.2-gap))
    demand = gaussian_filter(maximum_filter(demand,(5,5),mode=('nearest','wrap')), .7,mode=('nearest','wrap'))
    r,t = polar(v)
    shift = SHELL['sample'](demand,v[:,2],t)
    fitted = v.copy()
    fitted[:,:2] -= (v[:,:2]-SHELL['center'])*(shift/np.maximum(.01,r))[:,None]
    return fitted, float(shift.max())


def main(folder):
    meta = json.loads((DATA/'anatomy.json').read_text())
    base = [p for p in meta['parts'] if not p['id'].startswith('face-')]
    lookup = {p['id']:p for p in base}
    matrix, offset, held = align(folder, lookup)
    print('held-out bone P95 (mm)', held, flush=True)
    skin = SHELL['shell'](lambda key: geometry(lookup[key]))
    # Include the separately modeled lip in the envelope enclosing orbicularis oris.
    lips = SHELL['shell'](lambda key: geometry(lookup['FJ2814']))
    skin = np.maximum(skin,lips)
    # A radial ray through the open palpebral fissure can miss skin entirely.
    # Interpolate across that opening for registration of the surrounding ring.
    eyelids = (np.arange(len(skin)) + 1350.031 > 1502) & (np.arange(len(skin)) + 1350.031 < 1530)
    bridged = grey_closing(skin, size=(21, 17), mode=('nearest','wrap'))
    sky = skin[eyelids]
    skin[eyelids] = np.where(bridged[eyelids]-sky > 18, bridged[eyelids], sky)
    frontal = SHELL['shell'](lambda key: geometry(lookup['FJ3200']))
    names = json.loads((ROOT/'sources'/'facial-muscles.json').read_text())
    next_shard = lambda key: 1+max(p[key][0] for p in base if p['group']=='muscular')
    ms, vs = next_shard('mesh'), next_shard('volume')
    meshes, volumes, records, reduction = bytearray(), bytearray(), [], {}
    with tempfile.TemporaryDirectory() as td:
        work=Path(td)
        subprocess.run(['c++','-O3','-std=c++17',str(ROOT/'build'/'voxelize.cpp'),'-o',str(work/'voxelize')],check=True)
        for key, nameset in names.items():
            v,f = stl(folder/(key+'.stl'))
            v = v@matrix+offset
            if key in ('FMA46782','FMA46783'):
                # Widen the donor's orbital opening to clear this atlas's lid margins.
                side = 1 if key=='FMA46783' else -1
                eye = np.array([30*side-.65,1518.1])
                v[:,[0,2]] += (v[:,[0,2]]-eye)*[.10,.18]
                corner = np.exp(-((side*(v[:,0]+.65)-45)/4.5)**2-((v[:,2]-1518.5)/4)**2)
                v[:,0] += side*1.8*corner
                v[:,1] += 1.4*corner
            v, shift = conform(v, f, skin)
            if key in ('FMA46759','FMA46760','FMA49007','FMA49008'):
                surface = SHELL['shell'](lambda _: (v.copy(),f))
                # The forehead has as little as 1.3 mm between bone and skin.
                # Lift the locally buried sheet while retaining an exterior margin.
                lift = np.where(surface>0,np.maximum(0,frontal+.55-surface),0)
                lift = gaussian_filter(maximum_filter(lift,3),.55)
                angle = np.degrees(np.arctan2(v[:,1]-SHELL['center'][1],v[:,0]-SHELL['center'][0]))%360
                delta = v[:,:2]-SHELL['center']
                radius = np.linalg.norm(delta,axis=1)
                sample = SHELL['sample']
                amount = np.minimum(sample(lift,v[:,2],angle),np.maximum(0,sample(skin,v[:,2],angle)-radius-.45))
                v[:,:2] += delta*(amount/np.maximum(.01,radius))[:,None]
            if shift > 8:
                raise ValueError(f'{key} requires an unexpected {shift:.2f} mm skin correction')
            reduction[key]=round(shift,2)
            label='face-'+key
            build((work,dict(id=label,name=nameset['en'],conceptId=key,source='BodyParts3D 3.0',system='muscular'),raw_obj(v,f)))
            path=work/label
            p=json.loads((path/'info.json').read_text())
            mesh=gzip.decompress((path/'mesh').read_bytes())
            vol=(path/'volume').read_bytes()
            assert p['voxels']>0
            p.update(mesh=[ms,len(meshes),len(mesh)],volume=[vs,len(volumes)],zh=nameset['zh'])
            meshes.extend(mesh);volumes.extend(vol);records.append(p)
    (DATA/f'mesh-muscular-{ms}.gz').write_bytes(gzip.compress(meshes,5,mtime=0))
    (DATA/f'volume-muscular-{vs}.bin').write_bytes(volumes)
    meta['parts']=base+records
    (DATA/'anatomy.json').write_text(json.dumps(meta,separators=(',',':')))
    report=dict(matrix=matrix.tolist(),offsetMm=offset.tolist(),heldOutBoneP95Mm=held,maxSkinFitMm=reduction,
                parts=len(records),cells=sum(p['voxels'] for p in records),triangles=sum(p['faces'] for p in records))
    (DATA/'facial-registration.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stls',type=Path)
    main(parser.parse_args().stls)
