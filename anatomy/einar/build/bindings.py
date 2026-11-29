"""Attach independent occupancy records to the reference armature and cloth carriers."""
import gzip,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
work=Path(sys.argv[1]);data=Path(__file__).resolve().parents[1]/'data'
model=json.loads((data/'model.json').read_text());rig=json.loads((work/'landmarks.json').read_text())
cell=np.dtype([('p','<i2',3),('attr','u1',6)])
def basejoint(p):
    x,y,z=p
    side='L' if x>0 else 'R'
    if z<920 and abs(x)<205:return ('Foot.' if z<100 else 'Knee.' if z<510 else 'Thigh.')+side
    if x<-170 and z>690 and z<1460:
        return 'Wrist.R' if z<965 else 'Forearm.R' if z<1204 else 'UpperArm.R'
    if z>1580:return 'Head'
    if z>1495:return 'Neck'
    return 'Chest' if z>1210 else 'RibCage' if z>1020 else 'Spine'
def bonejoint(name,q):
    text=name.lower();side='L' if 'left' in text else 'R'
    for words,joint in [(('femur',),'Thigh.'+side),(('tibia','fibula','patella'),'Knee.'+side),
                        (('hip bone','sacrum','coccyx'),'Spine'),(('ulna','radius'),'Forearm.'+side),
                        (('humerus',),'UpperArm.'+side),(('clavicle','scapula'),'Shoulder.'+side),
                        (('toe','tarsal','calcaneus','talus'),'Foot.'+side),
                        (('finger','thumb','metacarpal'),'Wrist.'+side),
                        (('mandible',),'DEF-Jaw'),(('rib','sternum','costal'),'Chest')]:
        if any(w in text for w in words):return joint
    return basejoint(q.mean(0))
def mesh(n):return np.load(work/'meshes'/(n+'.npz'))
def writer(q,source):
    top=source['influence'];strength=source['strength']
    idx=cKDTree(source['v']).query(q)[1]
    indices=top[idx];w=strength[idx].copy();w/=np.maximum(w.sum(1,keepdims=True),1e-8)
    weights=np.rint(w*255).astype('i2');weights[:,0]+=255-weights.sum(1)
    return np.column_stack((indices,weights)).astype('u1')
parts=[];offset=0
with gzip.GzipFile(str(data/'binding.gz'),'wb',compresslevel=5,mtime=0) as out:
    for g,pitch in model['pitch'].items():
        raw=np.frombuffer(gzip.decompress((data/(g+'.gz')).read_bytes()),cell)
        for p in (x for x in model['parts'] if x['group']==g):
            q=(raw['p'][p['offset']:p['offset']+p['count']].astype('f4')+.5)*pitch
            info={'id':p['id']};n=p['id'];source=None
            if n.startswith('GEO-') and g not in ('lashes','strands'):
                d=mesh(n)
                if len(d['bones']) and d['strength'].max()>0:
                    info['method']='source deform weights';source=d
                elif len(d['rigid']):
                    info.update(method='source constraint, first target',joint=str(d['rigid'][0]),targets=d['rigid'].tolist())
                elif g in ('pants','jacket','boots'):
                    key={'pants':'GEO-einar_pants_main','jacket':'GEO-einar_jacket_main','boots':'GEO-einar_boot_main.'+n[-1]}[g]
                    info.update(method='nearest garment carrier',carrier=key);source=mesh(key)
                elif g=='satchel':info.update(method='bag carrier approximation',joint='Chest')
                else:info.update(method='regional attachment',joint='Head')
            elif g in ('strands','lashes'):info.update(method='groom scalp/face attachment',joint='Head')
            elif g=='bone':info.update(method='registered anatomical part',joint=bonejoint(p['name'],q))
            else:
                names=[basejoint(x) for x in q]
                lut,idx=np.unique(names,return_inverse=True);info.update(method='regional fitted skin',joints=lut.tolist(),offset=offset,stride=1)
                out.write(idx.astype('u1').tobytes());offset+=len(q)
            if source is not None:
                raw_weights=writer(q,source);out.write(raw_weights.tobytes())
                info.update(offset=offset,stride=8,joints=source['bones'].tolist());offset+=raw_weights.nbytes
            parts.append(info)
# The metarig rest data is stored independently of programmatic CloudRig controls.
(data/'rig.json').write_text(json.dumps(dict(unit='mm',landmarks={k:(np.array(v)*1000).round(3).tolist() for k,v in rig.items()},parts=parts),separators=(',',':')))
print('binding bytes',offset)
