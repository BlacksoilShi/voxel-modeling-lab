"""Verify the displayed cells against independent samples of the input triangles."""
import gzip,json,sys
from pathlib import Path
import numpy as np
work=Path(sys.argv[1]);data=Path(__file__).resolve().parents[1]/'data'
m=json.loads((data/'model.json').read_text());rng=np.random.default_rng(351)
layout=np.dtype([('p','<i2',3),('c','u1',3),('n','i1',3)])
result={};sampled=0;inside=0;lo=np.full(3,np.inf);hi=-lo
def keys(p):
    q=p.astype('i8')+32768
    return q[:,0]+(q[:,1]<<16)+(q[:,2]<<32)
def assert_valid(part,q):
    assert len(q) and len(np.unique(keys(q)))==len(q),part['id']
for group,pitch in m['pitch'].items():
    raw=np.frombuffer(gzip.decompress((data/(group+'.gz')).read_bytes()),layout)
    n=ok=0
    for p in (x for x in m['parts'] if x['group']==group):
        q=raw['p'][p['offset']:p['offset']+p['count']]
        assert_valid(p,q);center=(q+.5)*pitch
        lo=np.minimum(lo,center.min(0));hi=np.maximum(hi,center.max(0))
        if group=='jacket':assert center[:,2].min()>875,p['id']
        if group=='mechanical':assert center[:,2].min()>1150,p['id']
        if group=='satchel':assert center[:,2].min()>700,p['id']
        if 'meshOffset' not in p:continue
        d=np.load(work/'meshes'/(p['id']+'.npz'))
        if p['id'] in ('GEO-einar_hat','GEO-einar_sweater'):d=np.load(work/(p['id']+'-knit.npz'))
        tri=d['v'][d['f']];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1).astype('f8')
        count=min(2000,max(96,len(tri)//5))
        triangles=tri[rng.choice(len(tri),count,p=area/area.sum())]
        a,b=rng.random((2,count,1));a=np.sqrt(a)
        points=(1-a)*triangles[:,0]+a*(1-b)*triangles[:,1]+a*b*triangles[:,2]
        overlap=np.isin(keys(np.floor(points/pitch)),keys(q))
        n+=count;ok+=int(overlap.sum())
    sampled+=n;inside+=ok
    result[group]=dict(count=len(raw),samples=n,covered=ok)
assert inside/sampled>.998,(inside,sampled)
assert lo[2]>-50 and hi[2]<1900,(lo,hi)
runs=np.frombuffer(gzip.decompress((data/'bone-solid.gz').read_bytes()),'<i2').reshape(-1,4)
for p in (x for x in m['parts'] if x['group']=='bone'):
    rows=runs[p['runOffset']:p['runOffset']+p['runs']]
    assert int(rows[:,1].sum())==p['solid'] and p['solid']>=p['count']
b=json.loads((data/'rig.json').read_text());raw=gzip.decompress((data/'binding.gz').read_bytes());pm={p['id']:p for p in m['parts']}
for p in b['parts']:
    if 'offset' in p:
        a=np.frombuffer(raw,'u1',pm[p['id']]['count']*p['stride'],p['offset']).reshape(-1,p['stride'])
        if p['stride']==8:
            assert (a[:,4:].sum(1)==255).all()
            assert a[:,:4].max()<len(p['joints'])
        else:assert a.max()<len(p['joints'])
report=dict(boundsMm=[lo.round(2).tolist(),hi.round(2).tolist()],samples=sampled,covered=inside,groups=result,
            boneSolid=int(runs[:,1].sum()),garmentFit=json.loads((work/'fit.json').read_text()))
(data/'validation.json').write_text(json.dumps(report,separators=(',',':')))
print(report['boundsMm'],inside,sampled,report['boneSolid'])
