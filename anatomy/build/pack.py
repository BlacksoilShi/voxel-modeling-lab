import argparse, collections, gzip, json, struct
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('work',type=Path);ap.add_argument('partof',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();out=a.output;out.mkdir(exist_ok=True)
    records=[json.loads(f.read_text()) for f in sorted(a.work.glob('*/info.json'))]; groups=collections.defaultdict(list)
    lookup={p['id']:p for p in records};concepts={}
    for line in a.partof.read_text().splitlines()[1:]:
        concept,label,fid=line.split('\t')
        if fid in lookup:
            concepts[concept]=label;lookup[fid].setdefault('partOf',[]).append(concept)
    for p in records:
        name=p['name'].lower()
        if name.startswith('hepatovenous segment') or name.startswith('hepatic segment'):p['group']='digestive'
        if 'papillary muscle' in name and 'ventricle' in name:p['group']='cardiac'
        groups[p['group']].append(p)
    for group,parts in groups.items():
        meshes=bytearray();volumes=bytearray();mi=vi=0
        for p in parts:
            path=a.work/p['id'];mesh=gzip.decompress((path/'mesh').read_bytes());vol=(path/'volume').read_bytes()
            if meshes and len(meshes)+len(mesh)>28_000_000:
                (out/f'mesh-{group}-{mi}.gz').write_bytes(gzip.compress(meshes,5,mtime=0));meshes=bytearray();mi+=1
            if volumes and len(volumes)+len(vol)>28_000_000:
                (out/f'volume-{group}-{vi}.bin').write_bytes(volumes);volumes=bytearray();vi+=1
            p['mesh']=[mi,len(meshes),len(mesh)];meshes.extend(mesh);p['volume']=[vi,len(volumes)];volumes.extend(vol)
        (out/f'mesh-{group}-{mi}.gz').write_bytes(gzip.compress(meshes,5,mtime=0));(out/f'volume-{group}-{vi}.bin').write_bytes(volumes)
    (out/'anatomy.json').write_text(json.dumps(dict(parts=records,concepts=concepts),separators=(',',':')))
    print(len(records),sum(p['voxels'] for p in records))
if __name__=='__main__':main()
