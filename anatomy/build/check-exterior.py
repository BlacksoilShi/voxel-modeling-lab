"""Audit occupied voxels, directional depth changes and gaps beneath lifted posterior locks."""
from pathlib import Path
import gzip
import json
import struct

import numpy as np

DATA=Path(__file__).resolve().parents[1]/'data'
class Grid:
    def __init__(self,name):
        raw=gzip.decompress((DATA/f'exterior-grid-{name}.gz').read_bytes())
        self.w,self.h,self.d,self.scale,*tail=struct.unpack_from('<4I3iI',raw)
        self.origin=tail[:3];n=tail[3]
        count=self.w*self.h*self.d//512
        self.page=np.frombuffer(raw,'<u4',count,32).reshape(self.d//8,self.h//8,self.w//8)
        self.cells=np.frombuffer(raw,'u1',offset=32+4*count).reshape(n,256)
        mixed=self.page[self.page>=16];assert np.array_equal(mixed,np.arange(n)+16)
        gradients=gzip.decompress((DATA/f'exterior-normal-{name}.gz').read_bytes())
        assert len(gradients)==128*n
    def slab(self,k):
        page=self.page[k];mixed=page>=16
        v=np.broadcast_to(page.astype('u1')[:,:,None],(*page.shape,512)).copy()
        raw=self.cells[page[mixed]-16];bits=np.empty((len(raw),512),'u1')
        bits[:,::2]=raw&15;bits[:,1::2]=raw>>4;v[mixed]=bits
        return v.reshape(self.h//8,self.w//8,8,8,8).transpose(2,0,3,1,4).reshape(8,self.h,self.w)

def audit():
    head,ref,body=[Grid(k) for k in ('head','reference','body')]
    meta=json.loads((DATA/'exterior-head.json').read_text())
    assert body.origin[2]+body.d/body.scale==head.origin[2]
    total=0
    for k in range(len(body.page)):
        a=body.slab(k);assert a.max()<=6;total+=np.count_nonzero(a)
        assert not a[:,[0,-1]].any() and not a[:,:,[0,-1]].any()
    assert total==json.loads((DATA/'exterior-body.json').read_text())['body']['occupied']
    added=removed=gaps=old_count=new_count=profile_changed=front_changed=0
    depths={'noseLipsFront':[],'earSide':[],'hairRear':[]}
    for k in range(len(head.page)):
        a=head.slab(k);b=ref.slab(k);s=head.scale
        assert a.max()<=6 and not a[:,[0,-1]].any() and not a[:,:,[0,-1]].any()
        if k==len(head.page)-1:assert not a[-1].any()
        old_count+=np.count_nonzero(b);new_count+=np.count_nonzero(a)
        added+=np.count_nonzero((a>0)&(b==0));removed+=np.count_nonzero((a==0)&(b>0))
        z=head.origin[2]+(8*k+np.arange(8)+.5)/s
        sideA=(a>0).any(2);sideB=(b>0).any(2)
        frontA=(a>0).any(1);frontB=(b>0).any(1)
        profile_changed+=np.count_nonzero(sideA!=sideB);front_changed+=np.count_nonzero(frontA!=frontB)
        rearA=head.h-1-(a>0)[:,::-1].argmax(1);rearB=head.h-1-(b>0)[:,::-1].argmax(1)
        rearLabels=np.take_along_axis(a,rearA[:,None,:],axis=1)[:,0,:]
        hair=(rearLabels==2)&frontB&(rearA>rearB)&(rearB/s+head.origin[1]>-55)
        depths['hairRear'].extend(((rearA-rearB)[hair]/s).tolist())
        yy=np.arange(head.h)[None,:,None]
        air=(a==0)&(yy>rearB[:,None,:])&(yy<rearA[:,None,:]-1)
        gaps+=np.count_nonzero((air[:,1:]&air[:,:-1]).any(1)&hair)
        xs=head.origin[0]+(np.arange(head.w)+.5)/s
        nose=(z[:,None]>=1449)&(z[:,None]<=1503)&(abs(xs)[None,:]<21)&frontA&frontB
        depths['noseLipsFront'].extend((np.abs((a>0).argmax(1)-(b>0).argmax(1))[nose]/s).tolist())
        rightA=head.w-1-(a>0)[:,:,::-1].argmax(2);rightB=head.w-1-(b>0)[:,:,::-1].argmax(2)
        label=np.take_along_axis(a,rightA[:,:,None],axis=2)[:,:,0]
        ear=(label==4)&sideB
        depths['earSide'].extend((abs(rightA-rightB)[ear]/s).tolist())
    assert (old_count,new_count,added,removed)==(meta['reference']['occupied'],meta['head']['occupied'],meta['added'],meta['removed'])
    assert gaps>1000 and profile_changed>0 and front_changed>0
    summary={k:dict(rays=len(v),p95Mm=round(float(np.percentile(v,95)),2),maxMm=max(v)) for k,v in depths.items()}
    return dict(bodyCells=int(total),headCells=int(new_count),added=int(added),removed=int(removed),
                changedProfileSilhouettePixels=int(profile_changed),changedFrontSilhouettePixels=int(front_changed),
                posteriorRaysWithAirGapAtLeastHalfMm=int(gaps),orthographicDepthChanges=summary)
if __name__=='__main__':
    result=audit();(DATA/'exterior-validation.json').write_text(json.dumps(result,indent=2));print(result)
