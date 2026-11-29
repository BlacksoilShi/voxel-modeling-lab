"""Resample the credited Lee Perry-Smith scan onto the atlas head in cylindrical coordinates."""
import argparse
import json
import struct
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.interpolate import RBFInterpolator, LinearNDInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates

DATA=Path(__file__).resolve().parents[1]/'data'

# Paired landmarks: atlas azimuth (degrees), height (mm), scan UV in percent.
# The head projection follows the recipient's eye, alar, vermilion and ear positions.
LANDMARKS=[
    (0,1644,50,3),(0,1580,50,16),(0,1536,50,25),(0,1518,50,29.8),
    (0,1488,50,39.1),(0,1476,50,42.2),(0,1465,50,45.0),
    (0,1457,50,46.65),(0,1449,50,48.6),(0,1425,50,55.2),(0,1393,50,67.5),
    (10,1534,52.7,26),(22,1537,56.5,25.8),(34,1532,61.1,27.1),
    (12.5,1517,53,29.5),(22,1519,56.6,29.9),(31.7,1518,60.3,29.7),
    (23,1507,56.8,32.4),(30,1494,59.8,36.2),(8,1481,52.7,41.4),
    (15.2,1456,55.5,46.8),(17,1440,56.5,51.4),(31,1448,60.1,49.4),
    (45,1480,65.2,41.8),(56,1538,68,25.7),(70,1517,70.8,33),
    (90,1508,76.3,37),(93,1481,76.9,43.4),(90,1537,76.3,30),
    (74,1444,70,52),(53,1417,65,59),(47,1380,63,71),
    (65,1588,69.5,12.5),(110,1588,83,12),(115,1445,84,50),
    (145,1500,89,37.5),(170,1580,95,17),(170,1400,95,67)]
def bake_relief(folder,warp):
    from portrait_geometry import PART, plane
    # Register depth at the same UV landmarks as the pigmentation. Compare only
    # band-limited depth to retain the skull proportions and the atlas silhouette.
    raw=(folder/'LeePerrySmith.glb').read_bytes()
    length=struct.unpack_from('<I',raw,12)[0]
    doc=json.loads(raw[20:20+length]);base=28+length
    def read(attribute,w):
        idx=doc['meshes'][0]['primitives'][0]['attributes'][attribute]
        a=doc['accessors'][idx];v=doc['bufferViews'][a['bufferView']]
        return np.frombuffer(raw,'<f4',a['count']*w,base+v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,w).copy()
    mesh=read('POSITION',3);mesh*=300/np.ptp(mesh[:,1])
    uv=read('TEXCOORD_0',2);uv[:,1]=1-uv[:,1]
    depth=LinearNDInterpolator(uv,mesh[:,2])
    xs=np.arange(-48,48.01,.5);zs=np.arange(1424,1548.01,.5)
    xx,zz=np.meshgrid(xs,zs);atlas=np.full(xx.shape,np.nan)
    i,p=PART['FJ2810'];scale=p['scale']
    for k,z in enumerate(zs):
        rows=np.frombuffer(plane(i,z),'i2').reshape(-1,4)/scale
        for x,n,y,_ in rows[rows[:,2]<-137]:
            use=(xs>=x)&(xs<x+n)&np.isnan(atlas[k]);atlas[k,use]=y
    atlas=np.nan_to_num(atlas,nan=-159)
    a=np.degrees(np.arctan2(xx+.65,-atlas-84))
    mapped=warp(np.c_[a.ravel(),(zz.ravel()-1510)*.68])/100
    donor=depth(mapped).reshape(xx.shape)
    assert np.isfinite(donor).all()
    delta=donor*1.14+atlas
    delta=gaussian_filter(delta,1.1)-gaussian_filter(delta,17.)
    # Limit registration on the open orbit and across the sides of the face.
    weight=np.exp(-.5*(xx/25)**4)*np.exp(-.5*((zz-1470)/29)**6)
    relief=np.clip(delta,-4.8,4.8)*weight
    np.save(DATA/'portrait-face-relief.npy',np.rint(relief*512).astype('<i2'),allow_pickle=False)


def main(folder):
    points=[];uv=[]
    for a,z,u,v in LANDMARKS:
        for k in ([1,-1] if a else [1]):
            points.append([k*a,(z-1510)*.68]);uv.append([50+k*(u-50),v])
    warp=RBFInterpolator(points,uv,smoothing=.2)
    bake_relief(folder,warp)
    width,height=1536,1024
    angles=np.linspace(-180,180,width);zs=np.linspace(1660,1360,height)
    x,z=np.meshgrid(angles,zs)
    sample=np.vstack([warp(q) for q in np.array_split(np.c_[x.ravel(),(z.ravel()-1510)*.68],128)]).reshape(height,width,2)/100
    sample=sample.clip(.001,.999)
    albedo=np.asarray(Image.open(folder/'Map-COL.jpg').convert('RGB'),dtype='f4')
    # This scan has closed lids. Remove its brow/lid pigment before transfer:
    # the atlas supplies an open aperture and separately groomed eyebrows.
    yy,xx=np.indices(albedo.shape[:2])/np.array(albedo.shape[:2])[:,None,None]
    eye=((np.abs(xx-.5)-.073)/.075)**4+((yy-.292)/.069)**4
    mix=np.clip((1.25-eye)/.68,0,1)
    mix=mix**2*(3-2*mix)
    valid=1-mix
    weight=np.maximum(.001,gaussian_filter(valid,28))
    for channel in albedo.transpose(2,0,1):
        healed=gaussian_filter(channel*valid,28)/weight
        forehead=channel[178:216,456:565]
        pores=forehead-gaussian_filter(forehead,2.5)
        grain=np.pad(pores,((0,pores.shape[0]),(0,pores.shape[1])),mode='symmetric')
        iy,ix=np.indices(channel.shape)
        channel[:]=channel*(1-mix)+(healed+.45*grain[iy%grain.shape[0],ix%grain.shape[1]])*mix
    heightmap=np.asarray(Image.open(folder/'Infinite-Level_02_Disp_NoSmoothUV-4096.jpg').convert('L'),dtype='f4')
    # A periodic forehead patch provides body-scale pore relief without facial landmarks.
    def detail_tile(source):
        h,w=source.shape
        crop=source[int(.178*h):int(.207*h),int(.463*w):int(.494*w)]
        crop=np.asarray(Image.fromarray(crop).resize((128,128),Image.Resampling.BICUBIC))
        high=crop-gaussian_filter(crop,6)
        lo,hi=np.percentile(high,[2,98])
        values=np.clip(.5+high/max(1.,hi-lo),0,1)*255
        half=np.concatenate([values,values[:,::-1]],axis=1)
        return np.concatenate([half,half[::-1]],axis=0)
    tile=np.stack((detail_tile(albedo[:,:,0]),detail_tile(heightmap),detail_tile(albedo[:,:,1])),axis=2)
    Image.fromarray(tile.astype('u1')).save(DATA/'portrait-grain.webp',lossless=True)
    def resample(im):
        return map_coordinates(im, [sample[:,:,1]*(im.shape[0]-1),sample[:,:,0]*(im.shape[1]-1)],order=1)
    rgb=np.stack([resample(c) for c in albedo.transpose(2,0,1)],axis=-1)
    relief=resample(heightmap)
    # Remove scan-scale lighting / shape trends and retain skin relief at two scales.
    height_detail=128+(relief-gaussian_filter(relief,6))*2.4+(relief-gaussian_filter(relief,1.4))*1.5
    img=np.dstack((rgb,height_detail.clip(0,255))).astype('u1')
    Image.fromarray(img).save(DATA/'portrait-skin.webp',lossless=True,method=5)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('scan',type=Path)
    main(ap.parse_args().scan)
