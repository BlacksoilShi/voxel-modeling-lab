// Atlas coordinates in millimetres. The same rest-to-pose field is used by surface and voxel patches.
import * as T from 'three';
export const pose={angle:{value:0},heart:{value:new T.Vector4(1,1,1,1)}, yaw:{value:0},breath:{value:0},outer:{value:1},valves:{value:new T.Vector4()}};
const zero=new T.Vector3();
const smooth=(a,b,t)=>{let x=Math.max(0,Math.min(1,(t-a)/(b-a)));return x*x*(3-2*x)};
export function tissueType(p,rig){
 if(p.id==='FJ1487M')return 6;if(rig.muscles[p.id])return 2;
 if(p.group==='skeletal'&&p.bounds[0][0]>85&&p.bounds[1][2]<1090&&p.bounds[0][2]>500&&p.name!=='Left humerus')return 1;
 if(p.group==='skeletal')return 0;
 if(p.group==='nerve'||p.group==='cord')return 4;
 if(['muscular','arterial','venous','skin','connective','integumentary'].includes(p.group))return 3;
 return 0;
}
export function skinWeight(x,y,z,kind,p,rig){
 if(kind===0)return 0;if(kind===1)return 1;
 const [cx,cy,cz]=rig.pivot;
 if(kind===2||kind===6){const path=rig.muscles[p.id].path;return Math.max(0,Math.min(1,(path[0][2]-z)/(path[0][2]-path.at(-1)[2])));}
 const armX=cx+Math.max(0,cz-z)*.25,armY=cy-Math.max(0,cz-z)*.22;
 const side=1-smooth(60,112,Math.hypot(x-armX,(y-armY)*.75));
 return (rig.armLabelSet.has(p.id)?1:side)*smooth(425,615,z)*(1-smooth(cz-50,cz+75,z));
}
export function bindMaterial(p,rig,xyz,geometry){
 const kind=tissueType(p,rig),mus=rig.muscles[p.id],w=new Float32Array(xyz.length/3);for(let i=0;i<w.length;i++)w[i]=skinWeight(xyz[i*3],xyz[i*3+1],xyz[i*3+2],kind,p,rig);
 if(p.id==='FJ2810'&&rig.skinMaskBytes&&xyz.length/3===p.vertices){for(let i=0;i<w.length;i++){const z=xyz[3*i+2];w[i]=((rig.skinMaskBytes[i>>3]>>(i&7))&1)*smooth(425,615,z)*(1-smooth(rig.pivot[2]-50,rig.pivot[2]+75,z));}}
 geometry.setAttribute('weight',new T.BufferAttribute(w,1));
 let anchors=mus?mus.path:null;let origin=anchors?new T.Vector3(...anchors[0]):zero,end=anchors?new T.Vector3(...anchors.at(-1)):zero;
 let heartType=0;const name=p.name.toLowerCase(),heartGroup=p.group==='cardiac';
 if(heartGroup){heartType= name.includes('right atrium')?4:name.includes('left atrium')?3:name.includes('right ventricle')?2:1;
 if(name.includes('valve')||name.includes('leaflet')||name.includes('cusp'))heartType=0;
 if(p.id==='FJ2428')heartType=5;}
 const centers=rig.centers;const bulkCurve=rig.muscleBulk?.[p.id]||Array(24).fill(0);
 const isSkull=p.group==='skeletal'&&p.bounds[0][2]>rig.neckPivot[2]-12&&p.id!=='FJ3177';
 const headBind=(p.group==='brain'||p.group==='sensory'||p.id==='FJ2813'||p.id==='FJ3176'||isSkull)?2:1;
 let resp=0;if(p.id==='FJ3131')resp=1;else if(p.group==='respiratory'||/pulmonary|bronchial/.test(name))resp=2;
 else if(/hepatovenous segment|liver|hepatic vein|hepatic duct|hepatic artery|portal vein/.test(name))resp=3;
 else if(p.group==='cardiac'||p.id==='FJ3413'||p.id==='FJ2966')resp=4;
 else if(p.id==='FJ2810'||p.group==='skeletal'&&/rib|sternum|costal cartilage/.test(name))resp=5;
 const wall=new Float32Array(w.length);if(p.id==='FJ2428'&&rig.wallProximity.length===wall.length)wall.set(rig.wallProximity.map(v=>v/255));geometry.setAttribute('innerWall',new T.BufferAttribute(wall,1));
 let valve=/tricuspid/.test(name)?1:/pulmonary valve/.test(name)?2:/mitral/.test(name)?3:/aortic valve/.test(name)?4:0;
 const valveCenter=valve?new T.Vector3(...centers[['','FJ2421','FJ2427','FJ2420','FJ2426'][valve]]):zero;
 const mid=p.bounds[0].map((v,i)=>(v+p.bounds[1][i])/2),hinge=new T.Vector3(...mid);
 const outward=hinge.clone().sub(valveCenter);outward.z=0;if(outward.length()<1)outward.set(1,0,0);outward.normalize();hinge.addScaledVector(outward,Math.min(5,Math.max(1,(p.bounds[1][0]-p.bounds[0][0])*.22)));const tangent=new T.Vector3(0,0,1).cross(outward).normalize();

 return mat=>{mat.onBeforeCompile=shader=>{
   Object.assign(shader.uniforms,{ang:pose.angle,heart:pose.heart,bulkCurve:{value:bulkCurve},yaw:pose.yaw,respCycle:pose.breath,outerScale:pose.outer,valveOpen:pose.valves,headBind:{value:headBind},resp:{value:resp},neck:{value:new T.Vector3(...rig.neckPivot)},valve:{value:valve},hinge:{value:hinge},tangent:{value:tangent},kind:{value:kind},ht:{value:heartType},pivot:{value:new T.Vector3(...rig.pivot)},axis:{value:new T.Vector3(...rig.axis)},org:{value:origin},endp:{value:end},lv:{value:new T.Vector3(...centers.FJ2422)},rv:{value:new T.Vector3(...centers.FJ2423)},la:{value:new T.Vector3(...centers.FJ2425)},ra:{value:new T.Vector3(...centers.FJ2424)}});
   shader.vertexShader='attribute float weight,innerWall; uniform float ang,yaw,respCycle,outerScale,bulkCurve[24];uniform vec4 valveOpen; uniform int headBind,resp,valve; uniform vec3 neck,hinge,tangent; uniform vec4 heart; uniform int kind,ht; uniform vec3 pivot,axis,org,endp,lv,rv,la,ra; vec3 rot(vec3 v,float a){return v*cos(a)+cross(axis,v)*sin(a)+axis*dot(axis,v)*(1.-cos(a));}\n'+shader.vertexShader;
   shader.vertexShader=shader.vertexShader.replace('#include <beginnormal_vertex>','#include <beginnormal_vertex>\nobjectNormal=rot(objectNormal,ang*weight);')
    .replace('#include <begin_vertex>',`#include <begin_vertex>
   if(kind==2||kind==6){float t=weight;vec3 d=pivot+rot(endp-pivot,ang)-endp;vec3 line=mix(org,endp,t);vec3 dir=normalize(endp-org);vec3 r=position-line;r-=dot(r,dir)*dir;
     float oldLen=length(endp-org);float newLen=length(endp+d-org);float k=clamp(degrees(ang)/5.,0.,23.);int i=int(floor(k));float bulk=mix(bulkCurve[i],bulkCurve[min(i+1,23)],fract(k));
     if(kind==6){float sleeve=1.-smoothstep(pivot.z-35.,pivot.z+70.,position.z);transformed=pivot+rot(position+r*bulk*sin(3.141593*t)-pivot,ang*sleeve);}else transformed+=d*t*t+r*(bulk*sin(3.141593*t));}
   else if(kind>0){transformed=pivot+rot(position-pivot,ang*weight);if(kind==4)transformed.z+=2.*sin(ang)*sin(3.141593*weight);}
   if(ht>0){vec3 c=lv;float s=heart.x;
    if(ht==2){c=rv;s=heart.y;}if(ht==3){c=la;s=heart.z;}if(ht==4){c=ra;s=heart.w;}
    if(ht==5){float blend=smoothstep(-12.,12.,length(position-rv)-length(position-lv));c=mix(rv,lv,blend);s=mix(heart.y,heart.x,blend);}
    if(ht==5)s=mix(outerScale,s,innerWall);transformed=c+(position-c)*s;}
   if(valve>0){float v=valve==1?valveOpen.x:valve==2?valveOpen.y:valve==3?valveOpen.z:valveOpen.w;vec3 d=transformed-hinge;float a=(valve==1||valve==3?-1.:1.)*.50*v;transformed=hinge+d*cos(a)+cross(tangent,d)*sin(a)+tangent*dot(tangent,d)*(1.-cos(a));}
   float a=yaw*(headBind==2?1.:smoothstep(neck.z-65.,neck.z+15.,position.z));vec2 d=transformed.xy-neck.xy;transformed.xy=neck.xy+mat2(cos(a),sin(a),-sin(a),cos(a))*d;
   float b=respCycle;float basal=1.-smoothstep(1120.,1350.,position.z);
   if(resp==1)transformed.z-=12.*b*(1.-smoothstep(65.,160.,abs(position.x)));
   if(resp==2){transformed.z-=12.*b*basal;transformed.x+=sign(position.x)*2.*b*basal;}
   if(resp==3)transformed.z-=10.*b;if(resp==4)transformed.z-=3.*b;
   if(resp==5){float chest=smoothstep(960.,1130.,position.z)*(1.-smoothstep(1260.,1410.,position.z));transformed.x+=sign(position.x)*2.*chest*b;transformed.y-=2.*chest*b;}
   `);
  };mat.customProgramCacheKey=()=>'tissue-deformation-v1';return mat;};
}
