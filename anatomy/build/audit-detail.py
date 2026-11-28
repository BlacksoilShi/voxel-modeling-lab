"""Validate every atlas and HD mesh, all normal transfers, and both specimen archives."""
import gzip
import json
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data'
def read(name):
    return json.loads((DATA / (name + '.json')).read_text())

@lru_cache(maxsize=4)
def shard(name):
    return gzip.decompress((DATA / (name + '.gz')).read_bytes())

def edge_keys(f,n):
    a=f.ravel().astype('int64'); b=f[:,[1,2,0]].ravel().astype('int64')
    return np.minimum(a,b)*n + np.maximum(a,b)

def main():
    index=read('detail'); donors=read('specimens')['parts']
    sources=json.loads((DATA.parent/'sources/hd-stl.json').read_text())['stls']
    spans=defaultdict(list); counts=Counter(); open_edges={}
    def payload(prefix,location):
        key,offset,length=location;name=f'{prefix}-{key}'
        data=shard(name);assert offset>=0 and length>0 and offset+length<=len(data)
        spans[name].append((offset,offset+length))
        return memoryview(data)[offset:offset+length]
    def mesh(prefix,record,label):
        raw=payload(prefix,record['mesh']);n=record['vertices']
        f=np.frombuffer(raw,'<u2' if n<65536 else '<u4',offset=9*n).reshape(-1,3)
        assert f.max()<n and len(f)==record.get('triangles',record.get('faces'))
        counts[label+'Surfaces']+=1; counts[label+'Triangles']+=len(f)
        return n,f
    for p in read('anatomy')['parts']:
        n,f=mesh('mesh-'+p['group'],p,'base')
        if p['id'] not in index['parts']:continue
        h=index['parts'][p['id']]
        assert sources[h['fma']]['sha']==h['sourceBlob'] and np.isfinite(h['origin']).all()
        vertices,faces=mesh('hd-mesh-'+p['group'],h,'registered')
        _,uses=np.unique(edge_keys(faces,vertices),return_counts=True)
        if np.any(uses!=2):open_edges[p['id']]=int(np.count_nonzero(uses!=2))
        normals=payload('hd-normal-'+p['group'],h['normal'])
        assert len(normals)==3*h['normalCount']==3*(n+len(np.unique(edge_keys(f,n))))
        counts['upgradedBaseTriangles']+=len(f)
    archive=DATA.parents[1]/'paired-skeletons-full-hd/Skeletons-025mm.zip'
    with zipfile.ZipFile(archive) as z:
        for donor in json.loads(z.read('bones.json'))['models']:
            sex=donor['key'];rows=memoryview(gzip.decompress(z.read(sex+'-runs.gz')))
            labels={r['name']:r for r in donor['parts']}
            for pair in donors.values():
                record=pair[sex];mesh('hd-specimen-'+sex,record,sex)
                grid=payload('hd-specimen-grid-'+sex,record['grid'])
                ref=labels[record['name']];start=ref['firstRow']*8
                assert grid==rows[start:start+ref['rows']*8] and record['cells']==ref['cells']
                assert np.isfinite(record['gridOffsetMm']).all()
                counts[sex+'VoxelCells']+=ref['cells']
    for name,ranges in spans.items():
        previous=0
        for start,end in sorted(ranges):
            assert start==previous,name
            previous=end
        assert previous==len(shard(name)),name
    assert {p.stem for p in DATA.glob('hd-*.gz')}=={k for k in spans if k.startswith('hd-')}
    result=dict(counts=counts,registeredMeshesWithIrregularEdges=open_edges,
                baseMeshVolumeComparison=read('validation')['meshVolumeComparison'])
    (DATA/'detail-audit.json').write_text(json.dumps(result,indent=2))
    print(dict(counts),'irregular-edge surfaces',len(open_edges))
if __name__=='__main__':main()
