"""Rest-space body sculpt shared by the portrait mesh and the 0.5 mm exterior grid."""
import gzip
from functools import lru_cache
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from portrait_geometry import DATA, PART


def unit(v):
    return v/max(np.linalg.norm(v),1e-8)


@lru_cache(maxsize=8)
def mesh(key):
    p=PART[key][1]
    shard,off,size=p['mesh']
    raw=gzip.decompress((DATA/f"mesh-{p['group']}-{shard}.gz").read_bytes())[off:off+size]
    n=p['vertices']
    v=np.frombuffer(raw,'<u2',3*n).reshape(-1,3)/32+p['bounds'][0]
    f=np.frombuffer(raw,'<u2' if n<65536 else '<u4',offset=9*n).reshape(-1,3)
    return v,f


class Skin:
    def __init__(self,geometry=None):
        v,f=geometry if geometry is not None else mesh('FJ2810')
        self.tri=v[f]
        self.tree=cKDTree(self.tri.mean(1))
        self.padding=np.linalg.norm(self.tri-self.tri.mean(1)[:,None],axis=2).max()

    def project(self,points,direction,reach=62,outermost=False):
        """Intersect rays with the atlas triangle skin, taking the local outer wall."""
        points=np.atleast_2d(points)
        center=points.mean(0)
        radius=np.linalg.norm(points-center,axis=1).max()+reach+self.padding
        tri=self.tri[self.tree.query_ball_point(center,radius)]
        a=tri[:,0];e=tri[:,1]-a;f=tri[:,2]-a
        h=np.cross(direction,f);det=np.sum(e*h,axis=1)
        valid=abs(det)>1.e-7
        a,e,f,h,det=[v[valid] for v in (a,e,f,h,det)]
        result=[]
        for p in points:
            s=p-a;u=np.sum(s*h,axis=1)/det;q=np.cross(s,e)
            v=(q@direction)/det;d=np.sum(f*q,axis=1)/det
            hit=d[(u>=-1e-7)&(v>=-1e-7)&(u+v<=1.000001)&(abs(d)<reach)]
            if not len(hit):
                result.append(np.full(3,np.nan));continue
            closest=hit[np.argmin(abs(hit))]
            # The segmented outer skin has both an inner and an outer boundary.
            offset=hit.max() if outermost else hit[hit<=closest+5.].max()
            result.append(p+direction*offset)
        return np.asarray(result)


@lru_cache(maxsize=1)
def skin():
    return Skin()


# Each control follows one palpable landmark or muscle contour on the atlas.
# Widths, blending distances and relief are in millimetres.
SCULPT=[
 ('clavicle',[(16,-149,1316),(61,-142,1328),(112,-99,1342),(142,-75,1343)],(0,-.85,.52),9,3.6),
 ('pectoral',[(23,-210,1215),(69,-214,1202),(108,-198,1206),(146,-160,1220)],(0,-1,0),30,5.8),
 ('lower pectoral border',[(22,-209,1168),(70,-215,1158),(112,-183,1167)],(0,-1,0),7,-2.2),
 ('areola',[(108,-216,1199)],(.35,-.94,0),7.0,1.05),
 ('mammary papilla',[(108,-216,1199)],(.35,-.94,0),2.8,1.60),
 ('posterior axillary fold',[(138,-21,1226),(147,-37,1247),(158,-49,1268)],(.74,.67,0),9,2.7),
 ('deltoid',[(171,-88,1325),(204,-73,1289),(207,-69,1237)],(.83,-.48,.12),25,5.6),
 ('biceps',[(189,-96,1208),(202,-105,1156),(214,-111,1100)],(.36,-.93,0),20,4.4),
 ('triceps',[(185,-28,1220),(206,-25,1158),(213,-44,1094)],(.4,.91,0),21,4.6),
 ('elbow',[(216,-38,1064),(223,-40,1044)],(.15,.98,0),11,3.8),
 ('forearm',[(233,-73,1034),(245,-93,973),(255,-107,904)],(.93,-.35,0),15,4.3),
 ('wrist tendon',[(255,-132,874),(250,-138,830),(248,-143,798)],(.10,-1,0),3.5,1.5),
 ('distal palmar crease',[(232,-151,742),(251,-157,747),(271,-157,746),(286,-153,738)],(-.20,-.97,.04),2.1,-1.05),
 ('proximal palmar crease',[(242,-147,760),(261,-153,758),(281,-150,751)],(-.20,-.97,.04),2.1,-1.15),
 ('thenar border',[(278,-148,774),(288,-150,764),(293,-149,753)],(-.20,-.97,.04),3.5,1.45),
 ('wrist crease',[(239,-138,795),(252,-144,792),(268,-139,795)],(-.20,-.97,.04),2.1,-1.0),
 ('scapular spine',[(64,-3,1301),(99,-7,1311),(143,-31,1327)],(0,1,0),11,3.9),
 ('lower scapula',[(72,2,1271),(78,0,1230),(86,-2,1204)],(0,1,0),18,3.7),
 ('back extensors',[(27,18,1184),(31,13,1098),(32,4,1012),(39,0,954)],(0,1,0),17,4.0),
 ('latissimus',[(140,-12,1194),(119,-2,1137),(89,1,1056)],(.32,.93,0),30,4.7),
 ('obliques',[(135,-133,1105),(126,-145,1056),(111,-157,997)],(.86,-.50,0),19,3.2),
 ('upper abdomen',[(31,-212,1118),(48,-209,1110)],(0,-1,0),20,2.7),
 ('lower abdomen',[(32,-204,1056),(48,-201,1048)],(0,-1,0),23,2.6),
 ('iliac crest',[(113,-145,955),(122,-113,960),(126,-85,945)],(.85,-.50,0),13,2.8),
 ('gluteus',[(64,10,867),(83,12,824),(85,13,773)],(.20,.98,0),35,5.1),
 ('quadriceps',[(107,-136,717),(102,-149,628),(91,-143,511)],(.16,-.98,0),28,5.4),
 ('medial quad',[(70,-130,478),(66,-128,435),(66,-122,412)],(-.48,-.87,0),17,3.9),
 ('lateral thigh',[(144,-89,685),(135,-86,580),(112,-86,462)],(.98,0,0),25,4.3),
 ('hamstrings',[(82,-14,715),(83,-18,616),(86,-26,484)],(.10,1,0),26,4.5),
 ('patella',[(82,-127,393),(82,-128,378),(81,-124,366)],(0,-1,0),14,3.6),
 ('patellar tendon',[(82,-122,357),(81,-121,333)],(0,-1,0),7,1.7),
 ('popliteal fold',[(64,-24,398),(81,-20,394),(97,-24,398)],(0,1,0),4.7,-1.45),
 ('calf medial',[(58,-14,324),(53,-13,283),(55,-23,228)],(-.30,.95,0),19,5.3),
 ('calf lateral',[(94,-24,331),(101,-25,285),(94,-30,224)],(.48,.87,0),17,4.7),
 ('shin',[(85,-132,320),(88,-124,241),(82,-111,139)],(.17,-.98,0),9,2.6),
 ('Achilles',[(71,-23,163),(73,-28,100),(74,-33,34),(74,-33,4)],(0,1,0),7,3.0),
 ('ankle lateral',[(96,-69,27),(96,-67,13)],(1,0,0),9,3.0),
 ('ankle medial',[(59,-86,35),(59,-86,22)],(-1,0,0),8,2.8),
]


class BodyField:
    step=2.
    origin=np.array([0.,-254.,-82.])

    def __init__(self):
        self.values=np.zeros((749,155,171,3),dtype='f4')
        for name,points,n,width,height in SCULPT:
            self.contour(points,n,width,height)
        # Bone centerlines supply each knuckle and the spacing of extensor tendons.
        for key in ['FJ3243','FJ3246','FJ3249','FJ3252','FJ3241','FJ3244','FJ3247','FJ3250','FJ3253']:
            v,_=mesh(key)
            hand=v[:,2].mean()>500
            axis=2 if hand else 1
            a,b=np.quantile(v[:,axis],[.14,.86])
            line=[v[abs(v[:,axis]-z)<4.].mean(0) for z in np.linspace(a,b,4)]
            n=(.16,.98,-.08) if hand else (0,0,1)
            self.contour(line,n,3.2 if hand else 3.7,1.45 if hand else 1.65)
            self.contour([line[0]],n,5.2,1.65)
        names={p['name'].lower():key for key,(_,p) in PART.items()}
        digits=['big toe','second toe','third toe','fourth toe','little toe']
        centers=[]
        for digit in digits:
            v,_=mesh(names['distal phalanx of left '+digit])
            centers.append((v.min(0)+v.max(0))/2)
        for a,b in zip(centers,centers[1:]):
            tip=(a+b)/2
            # Recess the skin bridge between adjacent toe tips toward the heel.
            # Use an anisotropic shear through the thickness of the toes, so
            # the interdigital notch also reads in the toe-end silhouette.
            axis=unit(np.array([.30,-1.,0.]))
            cross=unit(np.array([1.,.30,0.]))
            x=(self.origin[0]+np.arange(self.values.shape[2])*self.step)-tip[0]
            y=(self.origin[1]+np.arange(self.values.shape[1])*self.step)-tip[1]
            xx,yy=np.meshgrid(x,y)
            along=axis[0]*xx+axis[1]*yy
            side=cross[0]*xx+cross[1]*yy
            notch=np.exp(-.5*(side/2.45)**2-.5*((along-6)/12)**2)
            for k,z in enumerate(self.origin[2]+np.arange(26)*self.step):
                strength=6.1*np.exp(-.5*((z-tip[2])/9.5)**2)*notch
                self.values[k,:,:,0]-=axis[0]*strength
                self.values[k,:,:,1]-=axis[1]*strength
            self.contour([tip+[1,-4,7],tip+[0,2,7],tip+[-5,15,9]],(0,0,1),2.3,-2.3)
        for digit in digits+['index finger','middle finger','ring finger','little finger','thumb']:
            v,_=mesh(names['proximal phalanx of left '+digit])
            toe='toe' in digit
            axis=1 if toe else 2
            joint=v[v[:,axis]<np.quantile(v[:,axis],.20)].mean(0)
            n=unit(np.array([0.,0.,1.]) if toe else np.array([.18,1.,-.36]))
            across=unit(np.cross(n,[0.,-1.,0.] if toe else [0.,0.,-1.]))
            self.contour([joint],n,4.5,1.2)
            self.contour([joint+across*j+[0,0,.12*j*j] for j in (-3.1,0,3.1)],n,1.4,-.85)

    def contour(self,points,n,width,height):
        n=unit(np.array(n,float))
        path=skin().project(points,n)
        path=path[np.isfinite(path).all(1)]
        if not len(path):return
        depth=min(20,max(5,width*.85))
        margin=3*max(width,depth)
        lo=np.maximum(0,np.floor((path.min(0)-margin-self.origin)/self.step).astype(int))
        hi=np.minimum(self.values.shape[:3][::-1],np.ceil((path.max(0)+margin-self.origin)/self.step).astype(int)+1)
        ix,iy,iz=[self.origin[j]+np.arange(lo[j],hi[j])*self.step for j in range(3)]
        z,y,x=np.ogrid[:len(iz),:len(iy),:len(ix)]
        best=np.full((len(iz),len(iy),len(ix)),np.inf,'f4')
        for a,b in zip(path,path[1:] if len(path)>1 else path):
            d=b-a
            px=ix[x]-a[0];py=iy[y]-a[1];pz=iz[z]-a[2]
            t=np.clip((px*d[0]+py*d[1]+pz*d[2])/max(.001,d@d),0.,1.)
            dx=px-t*d[0];dy=py-t*d[1];dz=pz-t*d[2]
            h=dx*n[0]+dy*n[1]+dz*n[2]
            q=(dx*dx+dy*dy+dz*dz)/(width*width)+h*h*(1/depth**2-1/width**2)
            np.minimum(best,q,out=best)
        amp=np.maximum(0,np.exp(-.5*best)-.011)*height
        self.values[lo[2]:hi[2],lo[1]:hi[1],lo[0]:hi[0]]+=amp[...,None]*n

    def sample(self,points):
        coords=(points-self.origin)/self.step
        coords[:,0]=abs(points[:,0])/self.step
        index=coords[:,::-1].T
        delta=np.stack([map_coordinates(self.values[:,:,:,i],index,order=1,mode='constant') for i in range(3)],axis=1)
        delta[:,0]*=np.clip(points[:,0]/4.,-1,1)
        return delta


@lru_cache(maxsize=1)
def body_field():
    return BodyField()
