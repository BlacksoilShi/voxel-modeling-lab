import * as T from 'three';

// Follow the long axis and moving cross-section centre of each muscle belly.
// This is an illustrative fibre field anchored in rest space.
function muscleCoordinates(geometry) {
  if (geometry.hasAttribute('fiberCoord')) return;
  const xyz=geometry.attributes.position, n=xyz.count, mean=new T.Vector3(), point=new T.Vector3();
  for(let i=0;i<n;i++) mean.add(point.fromBufferAttribute(xyz,i));
  mean.divideScalar(n);
  const covariance=new T.Matrix3().set(0,0,0,0,0,0,0,0,0),e=covariance.elements;
  for(let i=0;i<n;i++){
    const {x,y,z}=point.fromBufferAttribute(xyz,i).sub(mean);
    e[0]+=x*x;e[1]+=x*y;e[2]+=x*z;e[4]+=y*y;e[5]+=y*z;e[8]+=z*z;
  }
  e[3]=e[1];e[6]=e[2];e[7]=e[5];
  const axis=new T.Vector3(.31,.52,.79);
  for(let i=0;i<10;i++)axis.applyMatrix3(covariance).normalize();
  const u=new T.Vector3(1,0,0);if(Math.abs(axis.x)>.9)u.set(0,1,0);
  u.cross(axis).normalize();const v=new T.Vector3().crossVectors(axis,u);
  const values=new Float32Array(n*3);let lo=Infinity,hi=-Infinity;
  for(let i=0;i<n;i++){
    point.fromBufferAttribute(xyz,i).sub(mean);
    const t=point.dot(axis);lo=Math.min(t,lo);hi=Math.max(t,hi);
    values.set([point.dot(u),point.dot(v),t],3*i);
  }
  const bins=Array.from({length:14},()=>[0,0,0]);
  const at=t=>Math.max(0,Math.min(13,13*(t-lo)/Math.max(.001,hi-lo)));
  for(let i=0;i<n;i++){
    const bin=bins[Math.round(at(values[i*3+2]))];
    bin[0]+=values[i*3];bin[1]+=values[i*3+1];bin[2]++;
  }
  const centers=bins.map((_,i)=>{
    let x=0,y=0,weight=0;bins.forEach(([sx,sy,k],j)=>{
      const w=Math.exp(-.6*(i-j)**2);x+=w*sx;y+=w*sy;weight+=w*k;
    });return [x/weight,y/weight];
  });
  for(let i=0;i<n;i++){
    const t=at(values[3*i+2]),j=Math.floor(t),k=Math.min(13,j+1);
    for(let c=0;c<2;c++)values[3*i+c]-=T.MathUtils.lerp(centers[j][c],centers[k][c],t-j);
  }
  geometry.setAttribute('fiberCoord',new T.BufferAttribute(values,3));
}

const shared=new Map();
let lipMask,portraitSkin,bodyGrain,lipRequest;
export function loadLipMask(){
  const loader=new T.TextureLoader();
  return lipRequest??=Promise.all(['outer-lip-mask.png','portrait-skin.webp','portrait-grain.webp'].map(name=>loader.loadAsync('../data/'+name))).then(([mask,portrait,grainTile])=>{
    mask.flipY=portrait.flipY=false;portrait.colorSpace=T.SRGBColorSpace;portrait.anisotropy=8;
    grainTile.wrapS=grainTile.wrapT=T.RepeatWrapping;grainTile.anisotropy=4;
    lipMask=mask;portraitSkin=portrait;bodyGrain=grainTile;return mask;
  }).catch(e=>{lipRequest=null;throw e;});
}
const noise=`
float hash2(vec2 p){
  vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33);
  return fract((q.x+q.y)*q.z);
}
float grain(vec2 p){
  vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
  return mix(mix(hash2(i),hash2(i+vec2(1,0)),f.x),
             mix(hash2(i+vec2(0,1)),hash2(i+1.),f.x),f.y);
}
float filteredWave(float phase){
  return cos(phase)*(1.-smoothstep(1.,3.1,fwidth(phase)));
}
float pores(vec2 p){
  vec2 cell=floor(p),uv=fract(p)-.5;
  uv-=(vec2(hash2(cell),hash2(cell+29.7))-.5)*.47;
  float d=dot(uv,uv);
  return exp(-d*48.)*(1.-smoothstep(.22,.85,length(fwidth(p))));
}
`;
const skin=`
vec3 weights=pow(abs(normalize(tissueN)),vec3(4.));weights/=max(.0001,dot(weights,vec3(1)));
vec3 mm=tissueP;
vec2 drift=vec2(grain(mm.xy*.53),grain(mm.yz*.61));
float pore=dot(weights,vec3(pores(mm.yz*3.4+drift),pores(mm.xz*3.4+drift),pores(mm.xy*3.4+drift)));
float tone=grain(mm.xy*.26+mm.z*.11)-.5;
float skinline=filteredWave(mm.x*14.+mm.y*12.+mm.z*7.+drift.x*5.);
detailHeight=-.022*pore+.002*skinline;
diffuseColor.rgb*=vec3(1.+.035*tone,1.+.078*tone,1.+.084*tone)*(1.-.095*pore);
`;
const muscle=`
float angle=atan(tissueF.y,tissueF.x);
float len=tissueF.z,r=length(tissueF.xy);
float sweep=angle+.085*sin(len*.026+angle*2.)+.032*sin(len*.084-angle);
float bundle=filteredWave(24.*sweep+1.8*sin(7.*sweep));
float fine=filteredWave(105.*sweep+2.2*sin(24.*sweep)+.6*sin(len*.19));
float variation=grain(vec2(tissueF.x*.14+tissueF.y*.09,len*.026))-.5;
float ridges=.5+.5*bundle;
diffuseColor.rgb*=.90+.19*ridges+.073*fine+.14*variation;
diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.58,.32,.25),.17*pow(ridges,6.));
detailHeight=min(r*.009,.13)*bundle+min(r*.003,.026)*fine;
`;
function finish(shader,kind){
  const fiber=kind==='muscle';
  shader.vertexShader=(fiber?'attribute vec3 fiberCoord;varying vec3 tissueF;':'')+'varying vec3 tissueP,tissueN;\n'+shader.vertexShader;
  shader.vertexShader=shader.vertexShader.replace('#include <begin_vertex>',
    '#include <begin_vertex>\ntissueP=position;tissueN=normal;'+(fiber?'tissueF=fiberCoord;':''));
  if(kind==='outerSkin'){shader.uniforms.lipMask={value:lipMask};shader.uniforms.portraitSkin={value:portraitSkin};shader.uniforms.bodyGrain={value:bodyGrain};}
  shader.fragmentShader=(kind==='outerSkin'?'uniform sampler2D lipMask,portraitSkin,bodyGrain;':'')+(fiber?'varying vec3 tissueF;':'')+'varying vec3 tissueP,tissueN;\n'+noise+shader.fragmentShader;
  shader.fragmentShader=shader.fragmentShader.replace('#include <color_fragment>','#include <color_fragment>\nfloat detailHeight=0.;'+(fiber?muscle:skin)+(kind==='outerSkin'?`
    float angle=atan(tissueP.x+.65,-tissueP.y-84.);
    vec2 headUV=vec2(.5+angle/6.2831853,(1660.-tissueP.z)/300.);
    vec4 scan=texture2D(portraitSkin,headUV);
    float fade=smoothstep(1388.,1441.,tissueP.z)*(1.-smoothstep(2.02,2.56,abs(angle)));
    float faceX=abs(tissueP.x+.65);
    // Leave the recipient's lid openings, eyebrows and lip boundary in their own positions.
    vec2 orbit=vec2((faceX-30.)/18.,(tissueP.z-1518.)/8.5);
    float front=1.-smoothstep(-151.,-125.,tissueP.y);
    float orbitalBlend=smoothstep(.82,1.75,length(orbit));
    fade*=mix(1.,.76+.24*orbitalBlend,front);
    vec2 lips=vec2((tissueP.x+.65)/28.,(tissueP.z-1457.)/12.);
    fade*=mix(1.,.80+.20*smoothstep(.83,1.2,length(lips)),front);
    vec3 complexion=scan.rgb*vec3(1.05,.99,.96);
    diffuseColor.rgb=mix(diffuseColor.rgb,complexion,fade*.85);
    detailHeight+=fade*(scan.a-.5)*.18*mix(1.,smoothstep(1.15,2.15,length(orbit)),front);
    vec2 nostril=vec2((faceX-8.8)/3.15,(tissueP.z-1481.8-.18*(faceX-8.5))/1.65);
    float cavity=exp(-.57*dot(nostril,nostril))*front;
    diffuseColor.rgb*=1.-.74*cavity;
    float mouthZ=1457.15-.045*faceX+.35*cos(faceX*.21);
    float crease=exp(-.5*pow((tissueP.z-mouthZ)/.73,2.))*(1.-smoothstep(16.,25.,faceX))*front;
    diffuseColor.rgb*=1.-.09*crease;
    // Subtle broken pigmentation and relief on the neck, torso and limbs.
    vec3 texP=tissueP*.053;
    vec2 shift=.11*drift;
    vec3 bodyDetail=texture2D(bodyGrain,texP.yz+shift).rgb*weights.x+
                    texture2D(bodyGrain,texP.xz+shift).rgb*weights.y+
                    texture2D(bodyGrain,texP.xy+shift).rgb*weights.z;
    detailHeight+=(bodyDetail.g-.5)*mix(.11,.022,fade);
    diffuseColor.rgb*=1.+(bodyDetail.rbr-.5)*vec3(.030,.041,.045);
    float mottling=grain(tissueP.xz*.041+grain(tissueP.yz*.063))-.5;
    diffuseColor.rgb*=1.+vec3(.052,.088,.099)*mottling*(1.-fade);
    vec3 bodyP=vec3(abs(tissueP.x),tissueP.yz);
    float toe=1.-smoothstep(-25.,24.,tissueP.z);
    float hand=smoothstep(205.,230.,bodyP.x)*(1.-smoothstep(795.,832.,bodyP.z));
    float digits=max(toe,hand);
    float knee=exp(-dot((bodyP-vec3(83.,-134.,381.))/vec3(40.,40.,31.),(bodyP-vec3(83.,-134.,381.))/vec3(40.,40.,31.)));
    float elbow=exp(-dot((bodyP-vec3(221.,-36.,1052.))/vec3(33.,29.,37.),(bodyP-vec3(221.,-36.,1052.))/vec3(33.,29.,37.)));
    float palm=hand*smoothstep(.30,.92,-tissueN.y);
    float sole=toe*smoothstep(.34,.94,-tissueN.z);
    float glabrous=max(palm,sole);
    vec2 ridgesUV=vec2(bodyP.x*.60+bodyP.z*.38,bodyP.z*.67-bodyP.x*.26+bodyP.y*.34);
    float ridgePhase=12.3*ridgesUV.y+4.*sin(ridgesUV.x*.33)+2.*sin(ridgesUV.y*.16+ridgesUV.x*.13);
    detailHeight+=glabrous*.021*filteredWave(ridgePhase);
    diffuseColor.rgb=mix(diffuseColor.rgb,diffuseColor.rgb*vec3(1.10,1.055,1.015),glabrous);
    float warmth=.18*digits+.32*(knee+elbow);
    float fleck=grain(tissueP.xz*.096+drift*.13)-.5;
    diffuseColor.rgb*=vec3(1.+.12*warmth,1.-.26*warmth,1.-.25*warmth);
    diffuseColor.rgb*=1.+(1.-fade)*vec3(.055,.091,.110)*(mottling+.35*fleck);
    // Center the areola on the measured local projection of the atlas chest.
    vec2 areolarP=vec2((bodyP.x-108.)/11.3,(bodyP.z-1199.)/10.8);
    float areola=(1.-smoothstep(.76,1.18,length(areolarP)+.075*fleck))*smoothstep(170.,202.,-bodyP.y);
    diffuseColor.rgb*=mix(vec3(1.),vec3(.75,.53,.51),areola*(.91+.15*fleck));
    vec2 uvLip=(tissueP.xz-vec2(-27.,1448.))/vec2(53.,18.);
    // Clamp-to-edge sampling repeats tinted border texels beyond the lip rectangle.
    vec2 edgeMm=min(uvLip,1.-uvLip)*vec2(53.,18.);
    float footprint=smoothstep(0.,.5,min(edgeMm.x,edgeMm.y));
    float lip=footprint*(1.-smoothstep(-173.,-166.,tissueP.y))*texture2D(lipMask,uvLip).r;
    diffuseColor.rgb*=mix(vec3(1.),vec3(.96,.82,.84),lip);
    detailHeight+=.004*lip*filteredWave(tissueP.x*12.+tissueP.z*.7);
  `:''));
  if(kind==='outerSkin')shader.fragmentShader=shader.fragmentShader.replace('#include <roughnessmap_fragment>',`#include <roughnessmap_fragment>
    float tZone=exp(-.5*pow((tissueP.x+.65)/23.,2.)-.5*pow((tissueP.z-1510.)/58.,2.))*front;
    roughnessFactor=clamp(.67-.19*tZone-.11*lip+.065*bodyDetail.g,.40,.79);`);
  shader.fragmentShader=shader.fragmentShader.replace('#include <normal_fragment_maps>',`#include <normal_fragment_maps>
    vec3 ax=dFdx(-vViewPosition),ay=dFdy(-vViewPosition);
    vec3 sx=cross(ay,normal),sy=cross(normal,ax);float det=dot(ax,sx);
    normal=normalize(normal-sign(det)*(dFdx(detailHeight)*sx+dFdy(detailHeight)*sy)/max(abs(det),1e-10));`);
}
export function surfaceMaterial(kind,tint,geometry){
  if(kind==='muscle')muscleCoordinates(geometry);
  const key=kind+tint;
  if(!shared.has(key)){
    const m=new T.MeshStandardMaterial({color:tint,side:T.DoubleSide,roughness:kind==='muscle'?.54:.76});
    m.onBeforeCompile=s=>finish(s,kind);m.customProgramCacheKey=()=>kind;
    shared.set(key,m);
  }
  return shared.get(key);
}
export function outerMaterial(p,geometry){
  if(p.id==='FJ2814')return pickOnlyMaterial;
  if(p.group==='skin'||p.id==='FJ2811')return surfaceMaterial('outerSkin','#d2a78a',geometry);
  if(p.id==='FJ2813'){
    if(!shared.has('hairCap'))shared.set('hairCap',new T.MeshStandardMaterial({color:'#352b26',roughness:.68}));
    return shared.get('hairCap');
  }
  if(p.group!=='sensory')return null;
  const name=p.name.toLowerCase();
  if(/tarsal plate|anterior chamber/.test(name))return pickOnlyMaterial;
  if(name.includes('cornea')){
    if(!shared.has('cornea'))shared.set('cornea',new T.ShaderMaterial({
      transparent:true,depthWrite:false,
      vertexShader:`varying vec3 surface,axis;
        void main(){
          vec3 center=vec3(position.x>0.?29.53:-30.84,-157.91,1517.91);
          surface=(modelMatrix*vec4(position,1.)).xyz;
          axis=mat3(modelMatrix)*(position-center);
          gl_Position=projectionMatrix*viewMatrix*vec4(surface,1.);
        }`,
      fragmentShader:`varying vec3 surface,axis;
        void main(){
          vec3 ray=reflect(normalize(surface-cameraPosition),normalize(axis));
          vec3 key=normalize(vec3(-1.25,-2.6,1.4));
          vec3 right=normalize(cross(key,vec3(0.,0.,1.)));
          vec3 up=cross(right,key);
          vec2 panel=abs(vec2(dot(ray,right)/.23,dot(ray,up)/.15));
          float reflection=(1.-smoothstep(.57,1.28,max(panel.x,panel.y)))*max(dot(ray,key),0.);
          float sky=.043*smoothstep(.05,.82,ray.z);
          gl_FragColor=vec4(mix(vec3(.68,.77,.82),vec3(1.,.96,.89),reflection),.74*reflection+sky);
          #include <colorspace_fragment>
        }`
    }));
    return shared.get('cornea');
  }
  let tint='#cf9d87',opacity=1,roughness=.64;
  if(/cornea|anterior chamber|vitreous/.test(name)){tint='#e5edf2';opacity=name.includes('cornea')?.06:.014;roughness=.14;}
  else if(name.includes('sclera'))tint='#e4dbcd';
  else if(name.includes('iris')){tint='#5e4031';roughness=.82;}
  else if(/\b(?:lens|choroid|retina)\b/.test(name)){tint='#0e0d0c';roughness=.94;}
  const key=tint+opacity;
  if(!shared.has(key)){
    const material=new T.MeshStandardMaterial({color:tint,roughness,transparent:opacity<1,opacity,depthWrite:opacity===1});
    if(name.includes('sclera')){
      material.onBeforeCompile=shader=>{
        shader.vertexShader='varying vec3 eyePos;\n'+shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\neyePos=position;');
        shader.fragmentShader='varying vec3 eyePos;\n'+shader.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
          float corner=smoothstep(6.,12.,abs(abs(eyePos.x+.65)-30.35));
          float dx=abs(eyePos.x+.65)-30.35;
          float lidShade=smoothstep(1516.,1522.,eyePos.z+.022*dx*dx);
          float vein=eyePos.z-1518.-.24*sin(dx*1.3)-.53*sin(dx*.58+eyePos.x*.23);
          float trace=exp(-14.*vein*vein)*corner*smoothstep(5.,10.,abs(dx));
          diffuseColor.rgb*=vec3(1.,1.-.12*trace,1.-.11*trace);
          diffuseColor.rgb*=mix(vec3(.98),vec3(.86,.65,.61),corner)*(1.-.32*lidShade);`);
      };material.customProgramCacheKey=()=>'outer-sclera';
    }
    if(name.includes('iris')){
      material.onBeforeCompile=shader=>{
        shader.vertexShader='varying vec3 eyePos;\n'+shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\neyePos=position;');
        shader.fragmentShader='varying vec3 eyePos;\n'+noise+shader.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
          vec2 iris=vec2(abs(eyePos.x+.6)-30.35,eyePos.z-1517.75);
          float r=length(iris),a=atan(iris.y,iris.x);
          float warp=2.1*sin(9.*a+.55*r)+.9*sin(21.*a-r*.8);
          float ray=.18*cos(51.*a+warp+.83*r)+.13*sin(88.*a+warp-.68*r);
          ray*=1.-smoothstep(.7,2.8,fwidth(a)*60.);
          ray+=.17*sin(19.*a+.48*r+sin(7.*a))+.12*cos(12.*a-.81*r);
          float limbus=smoothstep(4.8,6.3,r);
          vec2 radial=iris/max(.01,r);
          float crypt=grain(radial*15.+vec2(r*.31,-r*.23));
          float fiber=grain(radial*56.+vec2(warp*.32,r*.47));
          ray+=(crypt-.5)*.65+(fiber-.5)*.44*(1.-smoothstep(.4,1.3,fwidth(a)*35.));
          float ring=(r-3.35-.29*sin(15.*a)-.20*crypt)/.56;
          float collarette=exp(-.5*ring*ring);
          diffuseColor.rgb*=(1.15+ray-.40*limbus)*mix(vec3(1.),vec3(1.15,1.06,.92),collarette);
          diffuseColor.rgb*=1.-.27*smoothstep(-1.5,4.8,iris.y+.018*iris.x*iris.x);
          diffuseColor.rgb=mix(vec3(.004,.0025,.0018),diffuseColor.rgb,smoothstep(2.15,2.55,r));
        `);
      };material.customProgramCacheKey=()=>'outer-iris';
    }
    shared.set(key,material);
  }
  return shared.get(key);
}

export async function loadNails(){
  const geo=await loadOuterSurface('nails');
  const mat=new T.MeshPhysicalMaterial({color:0xdab0a0,roughness:.44,clearcoat:.35,clearcoatRoughness:.28,side:T.DoubleSide});
  mat.onBeforeCompile=s=>{
    s.vertexShader='attribute vec2 plateUV;varying vec2 nailP;\n'+s.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nnailP=plateUV*2.-1.;');
    s.fragmentShader='varying vec2 nailP;\n'+s.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
      float edge=smoothstep(.78,.95,nailP.y);
      float moon=(1.-smoothstep(.76,1.,length(vec2(nailP.x/.77,(nailP.y+1.12)/.51))))*.34;
      diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.74,.65,.54),.75*edge+moon);
      diffuseColor.rgb*=1.-.12*pow(abs(nailP.x),4.);`);
  };
  return new T.Mesh(geo,mat);
}

export async function loadLidMargin(){
  const geo=await loadOuterSurface('lid-margin');
  const mat=new T.MeshPhysicalMaterial({color:0xc08d83,roughness:.40,clearcoat:.58,clearcoatRoughness:.14,side:T.DoubleSide,transparent:true,depthWrite:false});
  mat.onBeforeCompile=s=>{
    s.vertexShader='attribute vec2 lidContact;varying vec2 rimContact;varying vec3 rimP;\n'+s.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nrimP=position;rimContact=lidContact;');
    s.fragmentShader='varying vec2 rimContact;varying vec3 rimP;\n'+s.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
      float lateral=abs(rimP.x+.65);
      float wet=smoothstep(18.,22.,lateral)*(1.-smoothstep(40.,44.,lateral));
      diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.62,.42,.38),.34*wet);
      float towardGlobe=smoothstep(.04,1.,rimContact.y);
      diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.63,.51,.45),towardGlobe*.70);
      diffuseColor.a=mix(.74,1.-towardGlobe,rimContact.x);`);
  };
  return new T.Mesh(geo,mat);
}

export async function loadOuterSurface(id){
  const r=await fetch('../data/outer-'+id+'.gz');
  if(!r.ok)throw Error('外皮特写加载失败 '+r.status);
  const bytes=await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const [n,f]=new Uint32Array(bytes,0,2),origin=new Float32Array(bytes,8,3),q=new Uint16Array(bytes,20,3*n),pos=new Float32Array(n*3);
  for(let i=0;i<pos.length;i++)pos[i]=q[i]/32+origin[i%3];
  const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(pos,3));
  g.setAttribute('normal',new T.BufferAttribute(new Int8Array(bytes,20+6*n,3*n),3,true));
  const indices=bytes.slice(20+9*n);
  g.setIndex(new T.BufferAttribute(n<65536?new Uint16Array(indices,0,f*3):new Uint32Array(indices,0,f*3),1));
  if(id==='lid-margin'||id==='nails'){
    const tail=20+9*n+3*f*(n<65536?2:4);
    g.setAttribute(id==='nails'?'plateUV':'lidContact',new T.BufferAttribute(new Uint8Array(bytes,tail,2*n),2,true));
  }
  return g;
}
export const pickOnlyMaterial=new T.MeshBasicMaterial({colorWrite:false,depthWrite:false,side:T.DoubleSide});
