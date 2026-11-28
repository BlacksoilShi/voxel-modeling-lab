"""Pack the existing Visible Human bone reconstructions for in-atlas close comparison."""
import gzip
import json
import re
import struct
import zipfile
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'anatomy/data'
ORD='first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth'.split()
def name_of(key):
    # FJ-labelled teeth, phalanges and cranial elements are fitted atlas templates
    # in the paired skeleton archive; reserve this menu for segmented bone labels.
    if key.startswith('VERTEBRA_'):
        region,n=re.fullmatch(r'VERTEBRA_([CTL])(\d+)',key).groups();n=int(n)
        if region=='C' and n<3:return ['Atlas','Axis'][n-1]
        return f"{ORD[n-1]} "+dict(C='cervical',T='thoracic',L='lumbar')[region]+' vertebra'
    if key=='SACRUM':return 'sacrum'
    m=re.fullmatch(r'(.+)_(LEFT|RIGHT)',key)
    if not m:return ''
    core,side=m.groups()
    number=re.fullmatch(r'(METACARPAL|METATARSAL|RIB)_(\d+)',core)
    if number:
        what,n=number.groups();core=ORD[int(n)-1]+' '+what.lower()+(' bone' if what!='RIB' else '')
    else:core=core.lower().replace('_',' ')
    if core=='hip':core='hip bone'
    return side.lower()+' '+core

def main():
    parts=json.loads((DATA/'anatomy.json').read_text())['parts']
    lookup={p['name'].lower():p for p in parts if p['group']=='skeletal'}
    archive=ROOT/'paired-skeletons-full-hd/Skeletons-025mm.zip'
    records={}
    with zipfile.ZipFile(archive) as z:
        info=json.loads(z.read('bones.json'))
        for donor in info['models']:
            sex=donor['key'];raw=z.read(sex+'.glb');length=struct.unpack_from('<I',raw,12)[0]
            gltf=json.loads(raw[20:20+length]);data=memoryview(raw)[28+length:]
            def access(i):
                a=gltf['accessors'][i];view=gltf['bufferViews'][a['bufferView']]
                dtype={5126:'<f4',5125:'<u4',5123:'<u2'}[a['componentType']];size=3 if a['type']=='VEC3' else 1
                assert 'byteStride' not in view
                return np.frombuffer(data,dtype,int(a['count'])*size,offset=view.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,size)
            grid_data=gzip.decompress(z.read(sex+'-runs.gz'))
            segments={x['name']:x for x in donor['parts']}
            grids=bytearray();grid_shard=0
            def flush_grid():
                (DATA/f'hd-specimen-grid-{sex}-{grid_shard}.gz').write_bytes(gzip.compress(bytes(grids),5,mtime=0));grids.clear()
            buf=bytearray();shard=0
            def flush():
                (DATA/f'hd-specimen-{sex}-{shard}.gz').write_bytes(gzip.compress(bytes(buf),5,mtime=0));buf.clear()
            for m in gltf['meshes']:
                p=lookup.get(name_of(m['name']).lower())
                if p is None:continue
                prim=m['primitives'][0];v=access(prim['attributes']['POSITION'])[:,[0,2,1]]*np.array([1000,-1000,1000])
                n=access(prim['attributes']['NORMAL'])[:,[0,2,1]]*np.array([1,-1,1])
                f=access(prim['indices']).ravel();assert f.max()<len(v) and len(f)%3==0
                # Only translate the specimen for framing. Preserve millimetres and laterality.
                center=np.mean(p['bounds'],axis=0);low=v.min(0);high=v.max(0)
                origin=center-(high-low)/2
                q=np.rint((v-low)*32);assert q.max()<65536
                payload=q.astype('<u2').tobytes()+np.rint(np.clip(n,-1,1)*127).astype('i1').tobytes()+f.astype('<u2' if len(v)<65536 else '<u4').tobytes()
                if len(buf)>6*1024**2:flush();shard+=1
                rec=dict(vertices=len(v),triangles=len(f)//3,origin=origin.round(5).tolist(),mesh=[shard,len(buf),len(payload)],name=m['name'])
                segment=segments[m['name']];start=segment['firstRow']*8
                native=grid_data[start:start+segment['rows']*8]
                runs=np.frombuffer(native,'<i2').reshape(-1,4)
                assert np.all(np.diff(runs[:,3].astype('i4'))>=0) and runs[:,1].sum()==segment['cells']
                offset=center-(low+high)/2-np.array(donor['originLpsMm'])
                grid_min=(runs[:,[0,2,3]].min(0)/4)+offset
                grid_max=np.array([(runs[:,0]+runs[:,1]).max(),runs[:,2].max()+1,runs[:,3].max()+1])/4+offset
                assert max(abs(grid_min-origin).max(),abs(grid_max-origin-high+low).max())<3,(sex,m['name'],grid_min-origin)
                if len(grids)>8*1024**2:flush_grid();grid_shard+=1
                rec.update(grid=[grid_shard,len(grids),len(native)],gridOffsetMm=offset.round(5).tolist(),cells=segment['cells'])
                grids.extend(native)
                records.setdefault(p['id'],{})[sex]=rec;buf.extend(payload)
            if buf:flush()
            if grids:flush_grid()
    (DATA/'specimens.json').write_text(json.dumps(dict(parts=records,spacing={m['key']:m['ctSpacingMm'] for m in info['models']},pitch=.25),separators=(',',':')))
    print(len(records),'matched bones',sum(len(x) for x in records.values()),'specimen surfaces')
if __name__=='__main__':main()
