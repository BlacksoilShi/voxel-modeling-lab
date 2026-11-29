"""A separate 2.5 mm surface preview for distant cameras. Fine cells remain on disk."""
import gzip,json
from pathlib import Path
import numpy as np
data=Path(__file__).resolve().parents[1]/'data'
model=json.loads((data/'model.json').read_text());layout=np.dtype([('p','<i2',3),('color','u1',3),('normal','i1',3)])
for g,pitch in model['pitch'].items():
    src=np.frombuffer(gzip.decompress((data/(g+'.gz')).read_bytes()),layout)
    pos=0
    with gzip.GzipFile(str(data/(g+'-lod.gz')),'wb',compresslevel=5,mtime=0) as out:
        for part in model['parts']:
            if part['group']!=g:continue
            q=src[part['offset']:part['offset']+part['count']]
            centers=(q['p'].astype('f4')+.5)*pitch
            xyz=np.floor(centers/2.5).astype('<i2')
            # Take a representative sample near each coarse cube centre.
            dist=np.square(centers-(xyz+.5)*2.5).sum(1)
            order=np.argsort(dist,kind='stable')
            _,idx=np.unique(xyz[order].view('V6').ravel(),return_index=True)
            idx=np.sort(order[idx]); coarse=q[idx].copy();coarse['p']=xyz[idx]
            part['lodOffset']=pos;part['lodCount']=len(coarse);pos+=len(coarse);out.write(coarse.tobytes())
model['lodPitch']=2.5
(data/'model.json').write_text(json.dumps(model,separators=(',',':')))
