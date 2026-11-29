import * as T from 'three';
import {contactDetail,detailNormals,sourceGeometry,voxelPatch,surfacePlane,specimenRows,nativePlane,nativePatch} from './atlas-detail.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {surfaceMaterial,outerMaterial,loadNails,loadLidMargin,loadOuterSurface,loadLipMask,pickOnlyMaterial} from './tissue-appearance.js';
import {loadGroom,loadLocks} from './groom.js';
import {Exterior,solidLabels} from './exterior-grid.js';
import {makeHair} from './hair.js';
import {createLatticeView} from './lattice-material.js';
import {bindPoint,interpolate} from './motion-lattice.js';
import {bindMaterial,pose} from './deform.js';
const $=id=>document.getElementById(id);
const themes={skeletal:['骨','#e4d6b4'],muscular:['肌肉','#ad6358'],connective:['结缔组织','#e6c8a3'],brain:['脑与脑室','#daaba9'],cord:['脊髓','#ddc9a4'],nerve:['周围神经','#e9be65'],arterial:['动脉','#cb625b'],venous:['静脉','#6889aa'],cardiac:['心脏','#b64c53'],respiratory:['呼吸','#dfab9e'],digestive:['消化','#bd9168'],urinary:['泌尿','#a27a87'],endocrine:['内分泌','#d9a565'],reproductive:['生殖','#bd8d8a'],lymphatic:['淋巴','#91a781'],sensory:['感觉器官','#a7c5c4'],skin:['皮肤','#ddb196'],hair:['毛发','#4c413a']};
const presets={body:['全身肌骨',['skeletal','muscular','connective']],solid:['全身体素原形',['skin','hair','sensory']],hairMicro:['发丝微区',[]],outer:['外皮毛发',['skin','hair','sensory']],brain:['颅脑',['brain','cord','nerve','sensory']],organs:['胸腹内脏',['cardiac','respiratory','digestive','urinary','endocrine','reproductive']],nerve:['神经',['brain','nerve','cord']],vessels:['血管',['arterial','venous','cardiac']],arm:['左肘联动',['skeletal','muscular','nerve','arterial']],neck:['头颈联动',['skeletal','brain','cord','nerve','hair']],breath:['呼吸联动',['respiratory','cardiac','digestive','muscular']],heart:['心动循环',['cardiac','arterial','venous']]};
const bookmarks={body:[[0,-85,785],1900,[.20,-1,.02]],outer:[[0,-85,785],1900,[.16,-1,.02]],brain:[[0,-96,1493],285,[.8,-1,.2]],organs:[[0,-105,941],905,[.13,-1,.07]],nerve:[[0,-75,795],1840,[.1,-1,.03]],vessels:[[0,-85,785],1850,[.12,-1,.02]],arm:[[204,-94,1075],625,[.8,-1,.16]],neck:[[0,-90,1457],395,[.7,-1,.15]],breath:[[0,-96,1173],410,[.3,-1,.08]],heart:[[12,-128,1237],215,[.33,-1,.18]]};
const tissueCorrections={FJ1423:'connective',FJ1423M:'connective',FJ1438:'muscular',FJ1438M:'muscular',FJ1471:'connective',FJ1471M:'connective'};
const organNames={'髂胫束':'iliotibial tract','阔筋膜张肌':'tensor fasciae latae','肩胛':'scapula','肱二头肌':'biceps brachii','肱三头肌':'triceps brachii','肱骨':'humerus','桡骨':'radius','尺骨':'ulna','尺神经':'ulnar nerve','正中神经':'median nerve','坐骨神经':'sciatic nerve','头发':'hair of head','皮肤':'skin','小脑':'cerebellum','脊髓':'spinal cord','心室':'ventricle','主动脉':'aorta','肾':'kidney','肝':'hepato','肺':'pulmonary','横膈':'diaphragm'};
const $status=$('loading'),canvas=$('scene'),stage=$('stage'),renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:false});renderer.setClearColor(0x203036);renderer.outputColorSpace=T.SRGBColorSpace;renderer.shadowMap.type=T.PCFSoftShadowMap;renderer.shadowMap.autoUpdate=false;
const scene=new T.Scene(),camera=new T.PerspectiveCamera(30,1,1,9000);camera.up.set(0,0,1);
const ctl=new OrbitControls(camera,canvas);ctl.enableDamping=false;ctl.minDistance=2;ctl.maxDistance=7000;
const skyLight=new T.HemisphereLight(0xfff1dd,0xa5b8c4,1.45);scene.add(skyLight);const studioLights=[];for(const [p,i,col] of [[[-1,-2,3],2.5,0xffeddb],[[2,-1,1],.8,0xd9f2ff],[[1,2,2],1.15,0xffdebc]]){const l=new T.DirectionalLight(col,i);l.position.set(...p);scene.add(l);studioLights.push(l);}
// The portrait key is a broad source. Retain diffuse fill in its contact shadows.
const portraitFill=new T.DirectionalLight(studioLights[0].color,.90);
portraitFill.position.set(-1.25,-2.6,1.4);portraitFill.visible=false;scene.add(portraitFill);
let parts,concepts,rig,pump,relations=new Map(),mode='body',display='surface',active=new Set(),focused=null,selected=null,patch=null,playing=false,beating=false,angle=0,frame=0,loadGen=0,sliceGen=0,patchGen=0;
let dirty=true;const meshes=new Map(),shards=new Map(),parsed=new Map(),materials=new Map(),pick=new T.Raycaster();
ctl.addEventListener('change',()=>dirty=true);
let screenRatio=0;
function resizeStage(){
 const w=stage.clientWidth,h=stage.clientHeight;if(!w||!h)return;
 screenRatio=devicePixelRatio;
 const ratio=Math.min(screenRatio,3,Math.sqrt(10000000/(w*h)),renderer.capabilities.maxTextureSize/Math.max(w,h));
 renderer.setDrawingBufferSize(w,h,ratio);camera.aspect=w/h;camera.updateProjectionMatrix();dirty=true;
}
new ResizeObserver(resizeStage).observe(stage);
const toV=a=>new T.Vector3(...a), cl=(x,a,b)=>Math.max(a,Math.min(b,x));
function cam(center,span,dir){const factor=Math.max(1,1/camera.aspect);ctl.target.copy(toV(center));camera.position.copy(toV(dir).normalize().multiplyScalar(span*1.88*factor).add(ctl.target));camera.near=.25;camera.updateProjectionMatrix();ctl.update();dirty=true}
const solidModel=new Exterior(renderer.capabilities.maxTextureSize);scene.add(solidModel.group);
let solidHit=null,solidSpin=false;
function spinState(value){
 solidSpin=value;$('solidSpin').setAttribute('aria-pressed',String(value));$('solidSpin').textContent=value?'暂停环绕':'播放环绕';
}
function yawTo(rad){
 const delta=camera.position.clone().sub(ctl.target),length=Math.hypot(delta.x,delta.y);
 delta.x=length*Math.sin(rad);delta.y=-length*Math.cos(rad);camera.position.copy(ctl.target).add(delta);ctl.update();dirty=true;
}
ctl.addEventListener('start',()=>spinState(false));
const regionViews={
 solid:{full:['全身',[0,-90,785],1850,[.2,-1,.02]],face:['正面',[0,-91,1530],285,[0,-1,0]],side:['侧面',[0,-91,1530],285,[1,0,0]],back:['背面',[0,-91,1530],285,[0,1,0]],nose:['鼻唇',[0,-184,1475],92,[.7,-1,.04]],ear:['耳廓',[73,-85,1510],86,[1,.22,.02]],locks:['后脑发束',[18,15,1550],94,[.4,1,.18]],chest:['肩胸',[0,-120,1182],522,[.28,-1,.13]],scapula:['肩背',[0,-42,1206],475,[.32,1,.1]],knee:['膝部',[83,-87,365],230,[.48,-1,.09]],foot:['足背',[103,-140,-28],248,[.53,-.65,.78]],hand:['手部',[270,-128,735],185,[.66,.85,.09]]},
 body:{full:['全身',...bookmarks.body],face:['面肌正面',[0,-116,1518],245,[0,-1,0]],faceSide:['面肌侧面',[0,-109,1518],245,[1,-.12,0]],chest:['肩胸',[0,-94,1273],372,[.22,-1,.12]],abdomen:['腹部正中',[0,-164,984],459,[0,-1,0]],arm:['前臂',[211,-84,988],210,[.75,-1,.17]],thigh:['大腿外侧',[-124,-75,638],690,[-1,-.06,.015]],leg:['膝周',[101,-66,401],225,[.45,-1,.06]]},
 outer:{full:['全身',...bookmarks.outer],face:['面部',[0,-120,1529],276,[.24,-1,.06]],side:['侧脸',[0,-90,1530],278,[1,-.045,.015]],back:['后脑',[0,-80,1532],278,[.15,1,.06]],mouth:['鼻唇',[0,-180,1476],94,[.27,-1,-.03]],brow:['眉发际',[22,-160,1553],82,[.23,-1,.16]],chest:['躯干正面',[0,-120,1135],635,[.2,-1,.12]],scapula:['肩背',[0,-42,1206],460,[.32,1,.10]],arm:['肘与前臂',[211,-85,1010],350,[.85,.48,.07]],knee:['膝部',[83,-87,365],230,[.48,-1,.09]],calf:['小腿后侧',[80,-65,209],402,[.53,1,.04]],foot:['足背',[103,-140,-28],248,[.53,-.65,.78]],hand:['手背',[267,-134,739],187,[.27,.94,-.52]]},
 hairMicro:{bundle:['整束'],roots:['发根'],shaft:['单根']}
};
const groomMeshes=new Map(),groomLoads=new Map(),outerSurfaces=new Map(),outerLoads=new Map();
let region=null;
function useRegion(){
 if(mode==='hairMicro'&&micro){
   const [x,y,z]=micro.root;micro.isolate(region==='shaft');renderer.shadowMap.needsUpdate=true;
   const frame=region==='roots'?[[x,y,z+.42],2.9,[.55,-1,.52]]:region==='shaft'?[micro.shaftCenter,.67,[.5,-1,.22]]:[micro.center,13,[.8,-1,.51]];
   cam(...frame);camera.near=.005;camera.updateProjectionMatrix();return;
 }
 if(regionViews[mode]?.[region])cam(...regionViews[mode][region].slice(1));
}
function regionControls(){
 $('scale').hidden=true;const box=$('regions');box.replaceChildren();box.hidden=!!focused||!regionViews[mode]||display!=='surface';
 if(box.hidden)return;
 for(const [id,[name]] of Object.entries(regionViews[mode])){
   const b=document.createElement('button');b.textContent=name;b.dataset.region=id;b.setAttribute('aria-pressed',id===region);
   b.onclick=()=>{spinState(false);region=id;history.replaceState(null,'','#'+mode+'/'+id);useRegion();regionControls();if(mode!=='hairMicro')refresh().catch(fail);};
   box.append(b);
 }
}
function center(p){return p.bounds[0].map((v,i)=>(v+p.bounds[1][i])/2)}
function reset(){
 if(!focused){if(regionViews[mode])useRegion();else cam(...bookmarks[mode]);return;}
 const hi=focused.bounds[1],lo=focused.bounds[0],extents=hi.map((v,i)=>v-lo[i]);
 const hd=focusedHD(focused);
 if(donor&&hd)for(let i=0;i<3;i++)extents[i]=Math.max(extents[i],2*(center(focused)[i]-hd.origin[i]));
 cam(center(focused),Math.max(...extents)*1.43,[.4,-1,.25]);
}
function allowed(p){if(focused)return p.id===focused.id;if(mode==='neck'&&active.has('skeletal')&&nasalIds.has(p.id))return true;if(!active.has(p.group))return false;
 if(mode==='arm'){const [lo,hi]=p.bounds;if(p.id==='FJ2810')return true;if(p.group==='skeletal')return ['FJ3279','FJ3262','FJ3277','FJ3286'].includes(p.id)||lo[0]>165&&lo[2]>520&&hi[2]<930;
 if(p.group==='muscular')return !!rig.muscles[p.id]||lo[0]>145&&hi[2]<1130&&lo[2]>520;
 if(p.group==='nerve')return ['FJ4224','FJ4225','FJ4240','FJ4258'].includes(p.id);return rig.armLabelSet.has(p.id);}
 if(mode==='heart')return p.group==='cardiac'||Object.hasOwn(rig.vessels,p.id)||($('coronary').checked&&coronary(p));
 if(mode==='neck')return p.bounds[1][2]>1350||p.group==='skeletal'&&/first rib|second rib|manubrium|first thoracic vertebra|second thoracic vertebra|first costal cartilage|second costal cartilage/i.test(p.name);
 if(mode==='breath')return p.group==='respiratory'&&p.bounds[0][2]<1380||p.group==='cardiac'||p.id==='FJ3131'||p.name.toLowerCase().includes('hepatovenous segment')||p.name==='Caudate lobe of liver'||p.group==='skeletal'&&/rib|sternum/i.test(p.name)||p.id==='FJ2810';
 if(mode==='brain')return p.bounds[1][2]>1435;
 return true}
function coronary(p){
 // FJ2631–FJ2737 is the atlas coronary-tree sequence; labels comprise arteries and veins.
 const id=Number(p.id.slice(2));
 return (p.group==='arterial'||p.group==='venous')&&id>=2631&&id<=2737;
}
function color(p){let c=themes[p.group][1];if(coronary(p))c=p.group==='arterial'?'#d96d49':'#536f99';if(p.group==='digestive'&&/hepatovenous segment|liver/i.test(p.name))c='#97594f';if(p.group==='brain'&&/white matter|callosum/i.test(p.name))c='#e3d2ba';if(p.group==='cardiac'&&/Cavity/.test(p.name))c=/right/.test(p.name)?'#6786a3':'#dc7d7c';if(p.group==='cardiac'&&/leaflet|cusp/i.test(p.name))c='#dfcda5';return c}
async function loadShard(p){const key=p.storageGroup+'-'+p.mesh[0];if(!shards.has(key))shards.set(key,(async()=>{const r=await fetch('../data/mesh-'+key+'.gz');if(!r.ok)throw Error(r.status);return new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()})());return shards.get(key)}
async function loadPart(p){
 if(meshes.has(p.id))return meshes.get(p.id);
 if(parsed.has(p.id))return parsed.get(p.id);
 const pending=(async()=>{const buffer=await loadShard(p);const b=new Uint8Array(buffer,p.mesh[1],p.mesh[2]),n=p.vertices;
 const raw=new Uint16Array(b.slice(0,n*6).buffer),xyz=new Float32Array(n*3);for(let i=0;i<xyz.length;i++)xyz[i]=raw[i]/32+p.bounds[0][i%3];
 const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(xyz,3));g.setAttribute('normal',new T.BufferAttribute(new Int8Array(b.slice(n*6,n*9).buffer),3,true));
 const index=b.slice(n*9).buffer;g.setIndex(new T.BufferAttribute(n<65536?new Uint16Array(index):new Uint32Array(index),1));
 const tint=color(p),dynamic=p.bounds[1][2]>500;
 let mat=materials.get(tint);if(!mat){mat=new T.MeshStandardMaterial({color:tint,roughness:.83,side:T.DoubleSide});materials.set(tint,mat)}
 if(dynamic)mat=bindMaterial(p,rig,xyz,g)(mat.clone());const m=new T.Mesh(g,mat);m.userData.p=p;m.frustumCulled=false;m.visible=false;scene.add(m);meshes.set(p.id,m);return m})();parsed.set(p.id,pending);return pending;
}
let couplingFrames,noseFit,nerveFit,tipOffsets,detailIndex,specimens,irregularEdges,donor=null;
const varieties=p=>specimens.parts[p.id]||{};
const focusedHD=p=>(donor?varieties(p)[donor]:detailIndex.parts[p.id]);
const hdOn=()=>$('quality').getAttribute('aria-pressed')==='true';
const nasalIds=new Set(['FJ2554','FJ2555','FJ2556','FJ2557','FJ2558']);
const latticeViews={};
function lattice(key){return latticeViews[key]??=createLatticeView(key);}
let bodyFitRequest;
const bodyFit=new Map();
function loadBodyFit(){
 if(!bodyFitRequest)bodyFitRequest=(async()=>{
  const response=await fetch('../data/body-surface-fit.gz');
  if(!response.ok)throw Error('全身体表配准 '+response.status);
  const bytes=await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const view=new DataView(bytes);
  for(let at=0;at<bytes.byteLength;){
   const part=view.getUint32(at,true),count=view.getUint32(at+4,true);
   bodyFit.set(parts[part].id,new DataView(bytes,at+8,count*10));
   at+=8+count*10;
  }
 })().catch(error=>{bodyFitRequest=null;bodyFit.clear();throw error;});
 return bodyFitRequest;
}
function correctedGeometry(state,key){
 if(state.corrected?.[key])return state.corrected[key];
 let g=state.rest.geometry;
 if(key==='body'&&bodyFit.has(state.p.id)){
  g=g.clone();
  const pos=g.attributes.position,records=bodyFit.get(state.p.id);
  for(let at=0;at<records.byteLength;at+=10){
   const i=records.getUint32(at,true);
   pos.setXYZ(i,pos.getX(i)+records.getInt16(at+4,true)/32,
                pos.getY(i)+records.getInt16(at+6,true)/32,
                pos.getZ(i)+records.getInt16(at+8,true)/32);
  }
  g.deleteAttribute('normal');g.computeVertexNormals();
 }
  if((key==='neck'||key==='body')&&(nasalIds.has(state.p.id)||nerveFit.offsets[state.p.id])){
   if(g===state.rest.geometry)g=g.clone();const pos=g.attributes.position;
   if(nasalIds.has(state.p.id)){
    for(let i=0;i<pos.count;i++){const y=pos.getY(i);pos.setY(i,y+noseFit.gain*Math.max(0,noseFit.baseY-y));}
   }else{
    for(const [i,d] of nerveFit.offsets[state.p.id]){
     const x=pos.getX(i),y=pos.getY(i),dx=x-nerveFit.center[0],dy=y-nerveFit.center[1],r=Math.hypot(dx,dy);
     const blend=key==='body'?cl((state.rest.geometry.attributes.position.getZ(i)-1430)/15,0,1):1;
     pos.setXY(i,x-blend*d*dx/r,y-blend*d*dy/r);
    }
   }
   // Rebuild float normals as the atlas stores signed, normalised bytes.
   g.deleteAttribute('normal');g.computeVertexNormals();
  }
  if(key==='heart'&&tipOffsets[state.p.id]){
   g=g.clone();const pos=g.attributes.position;
   for(const [i,x,y,z] of tipOffsets[state.p.id])pos.setXYZ(i,pos.getX(i)+x,pos.getY(i)+y,pos.getZ(i)+z);
   g.deleteAttribute('normal');g.computeVertexNormals();
  }
 (state.corrected??={})[key]=g;return g;
}
// Resting gaze for the portrait. Keep globe layers concentric while aiming at one point.
function portraitGaze(mesh,enabled){
 const state=mesh.userData;
 if(!state.eyeAim&&enabled){
  const name=state.p.name.toLowerCase();
  if(state.p.group!=='sensory'||!/\b(?:cornea|iris|sclera|lens|choroid|retina|eyeball|vitreous|corona ciliaris)\b/.test(name))return;
  const left=name.includes('left');
  const pivot=new T.Vector3(left?29.16:-30.47,-152.,1518.07);
  const iris=new T.Vector3(left?29.76:-31.08,-161.16,1517.74);
  const gaze=new T.Vector3(-.65,-1800,1518.07);
  const rotation=new T.Quaternion().setFromUnitVectors(iris.sub(pivot).normalize(),gaze.sub(pivot).normalize());
  state.eyeAim={rotation,translation:pivot.clone().sub(pivot.clone().applyQuaternion(rotation))};
 }
 if(!state.eyeAim)return;
 if(enabled){mesh.quaternion.copy(state.eyeAim.rotation);mesh.position.copy(state.eyeAim.translation);}
 else{mesh.quaternion.identity();mesh.position.set(0,0,0);}
}
function surfaceFor(mesh,key,level){
 const state=mesh.userData,p=state.p;
 portraitGaze(mesh,!focused&&hdOn()&&key==='outer');
 state.rest??={geometry:mesh.geometry,material:mesh.material};
 const moving=key==='heart'||key==='neck',wall=p.group==='cardiac'&&/wall/i.test(p.name);
 if(focused&&hdOn()&&state.sources?.[donor||'atlas']){
  mesh.geometry=state.sources[donor||'atlas'];mesh.material=state.inspectMaterial??=new T.MeshStandardMaterial({color:color(p),side:T.DoubleSide,roughness:.77});return;
 }
 const fitted=key==='body'&&!focused&&(bodyFit.has(p.id)||nasalIds.has(p.id)||nerveFit.offsets[p.id]);
 const variant=(moving||fitted?key:'atlas')+':'+level;
 if(!state.variants?.[variant]){
  let g=moving||fitted?correctedGeometry(state,key):state.rest.geometry;
  // Corrected rest normals already encode the registered skin and papillary support.
  if(level&&(g===state.rest.geometry||fitted))g=contactDetail(g,state.hdNormals,level===2);
  (state.variants??={})[variant]=moving?lattice(key).mesh(g,state.rest.material,wall):{geometry:g,material:state.rest.material};
 }
 const use=state.variants[variant];mesh.geometry=use.geometry;mesh.material=use.material;
 if(!focused&&hdOn()&&key==='body'&&p.group==='muscular'){
  mesh.material=surfaceMaterial('muscle','#ab6056',mesh.geometry);
 }else if(!focused&&hdOn()&&key==='outer'){
  if(state.useOuter&&state.outerSurface)mesh.geometry=state.outerSurface;
  mesh.material=p.id==='FJ2812'&&groomMeshes.get(p.id)?.visible?pickOnlyMaterial:(outerMaterial(p,mesh.geometry)||mesh.material);
 }
 if(wall){
  const inspect=key==='heart'&&$('wallGlass').checked;
  mesh.material.transparent=inspect;mesh.material.opacity=inspect?.45:1;mesh.material.depthWrite=!inspect;
 }
}
function nearParts(visible){
 const span=camera.position.distanceTo(ctl.target)*2*Math.tan(Math.PI*camera.fov/360);
 return new Set(visible.filter(p=>detailIndex.parts[p.id]).map(p=>{
  const size=Math.hypot(...p.bounds[1].map((v,i)=>v-p.bounds[0][i]));
  const distance=toV(center(p)).distanceTo(ctl.target);
  return [p.id,size/span/(1+distance/span)**2,p.faces];
 }).filter(([,priority,faces])=>priority>.17&&faces<52000).sort((a,b)=>b[1]-a[1]).slice(0,16).map(x=>x[0]));
}
let lastScale=0;const lastTarget=new T.Vector3();
ctl.addEventListener('end',()=>{
 const distance=camera.position.distanceTo(ctl.target);
 if(hdOn()&&!focused&&display==='surface'&&mode!=='solid'&&mode!=='hairMicro'&&lastScale&&(Math.abs(Math.log(distance/lastScale))>.35||ctl.target.distanceTo(lastTarget)>distance*.12))refresh().catch(fail);
});
function explain(p){const specimen=focused&&hdOn()&&donor&&varieties(p)[donor];let text=specimen?themes[p.group][0]+' · '+specimen.cells.toLocaleString()+' 个标本占用格':themes[p.group][0]+' · 图谱基准 '+p.voxels.toLocaleString()+' 个占用格 · '+(1/p.scale)+' mm · '+(p.source.startsWith('4.')?'BodyParts3D ':'')+p.source;
 if(p.id==='FJ1423'||p.id==='FJ1423M')text+='。髂胫束是大腿外侧的筋膜增厚带，从髋旁沿股外侧肌表面向下，附着于胫骨近端外侧。';
 if(rig.muscles[p.id]){const m=rig.muscles[p.id];text+='。起点 '+m.origin[1]+' → 止点 '+m.insertion[1]+'；位置由图谱端部拟合。';}
 else if(p.group==='nerve')text+='。肘区以软组织形变和纵向滑动近似。';
 else if(p.group==='hair')text+='。保存毛发群的外形和体积。';
 const links=(relations.get(p.id)||[]).filter(e=>e.relation!=='part_of');const arrows={principally_innervated_by:'主要运动神经',origin_on:'起点骨',inserts_on:'止点骨',glides_within:'滑动环境',articulates_with:'关节相连',continues_or_branches_to:'血管下游'};if(links.length)text+='　'+links.map(e=>(arrows[e.relation]||e.relation)+' '+(parts.find(q=>q.id===e.target)?.name||e.target)).join('；');const hd=detailIndex.parts[p.id];$('inspect').hidden=(!hd&&!p.zh&&!Object.keys(varieties(p)).length)||!!focused;if(hd&&!donor){text+='。图谱原面 '+p.faces.toLocaleString()+' 面，高清来源 '+hd.triangles.toLocaleString()+' 面。';if(focused)text+='配准双向表面距离 P95 为 '+hd.p95Mm+' mm。';}if(specimen){const s=specimen;text+='。'+(donor==='female'?'女性':'男性')+'标本重建 '+s.triangles.toLocaleString()+' 面，采集间距 '+specimens.spacing[donor].join(' × ')+' mm，重建格距 0.25 mm。';}const names=(p.partOf||[]).map(k=>concepts[k]).filter(s=>s&&s.toLowerCase()!==p.name.toLowerCase());$('selected').textContent=(p.zh||p.name)+' · '+p.id;$('info').textContent=text+(names.length?'　解剖包含关系：'+names.slice(0,4).join(' / '):'');
}
function portraitShadows(enabled){
 const key=studioLights[0];
 portraitFill.visible=enabled;key.intensity=enabled?.82:1.72;
 renderer.shadowMap.enabled=enabled;key.castShadow=enabled;
 if(!enabled)return;
 const head=ctl.target.z>1370;
 const span=camera.position.distanceTo(ctl.target)*Math.tan(camera.fov*Math.PI/360);
 const extent=head?139:Math.max(130,span*1.2);
 if(head)key.target.position.set(0,-88,1530);else key.target.position.copy(ctl.target);key.target.updateMatrixWorld();
 key.position.copy(key.target.position).addScaledVector(toV([-250,-520,280]),Math.max(1,extent/400));
 key.shadow.mapSize.set(2048,2048);
 Object.assign(key.shadow.camera,{left:-extent,right:extent,top:extent,bottom:-extent,near:head?280:2,far:head?980:extent*3+1000});
 key.shadow.camera.updateProjectionMatrix();
 key.shadow.normalBias=Math.max(.15,extent*.0014);key.shadow.bias=-.00018;
 renderer.shadowMap.needsUpdate=true;
}
async function refresh(){
 if(mode==='solid'){
   const gen=++loadGen;solidHit=null;
   for(const m of meshes.values())m.visible=false;
   $status.hidden=false;$status.textContent='读取实体体素…';
   const grids=await solidModel.load($('solidBaseline').checked);if(gen!==loadGen||mode!=='solid')return;
   solidModel.use(grids,active,$('solidFaces').checked);solidModel.group.visible=display!=='slice';
   $status.hidden=true;dirty=true;
   $('legend').textContent=($('solidBaseline').checked?'原始占用':'细化占用')+' · 同色无纹理 · 头部 0.25 mm / 身体 0.5 mm';
   if(display==='slice')await section();return;
 }
 const gen=++loadGen,visible=parts.filter(allowed);
 for(const m of groomMeshes.values())m.visible=false;
 const outerView=mode==='outer'&&!focused&&hdOn()&&display==='surface';
 const exterior=outerView&&camera.position.distanceTo(ctl.target)<1450;
 const headClose=exterior&&ctl.target.z>1370;
 const headShadows=outerView;
 if(mode==='outer')portraitShadows(headShadows);
 const groomParts=outerView&&active.has('hair')?(headClose?['FJ2813','FJ2812','locks','loose','lashes']:['farLocks']):[];
 if(outerView&&active.has('skin')&&!headClose)groomParts.push('nails');
 if(exterior&&!headClose&&active.has('hair'))groomParts.push('body-hair');
 if(headClose&&active.has('sensory')&&active.has('skin'))groomParts.push('lidMargin');
 for(const id of groomParts){
   if(!groomLoads.has(id))groomLoads.set(id,(id==='nails'?loadNails():id==='lidMargin'?loadLidMargin():id==='locks'||id==='farLocks'?loadLocks(id==='farLocks'):loadGroom(id)).then(g=>{g.visible=false;scene.add(g);groomMeshes.set(id,g);
    if(id==='locks')g.children[0].castShadow=true;
    if(id==='FJ2812')g.castShadow=true;}).catch(e=>{groomLoads.delete(id);throw e;}));
 }
 const refine=outerView?visible.filter(p=>p.id==='FJ2810'||(headClose&&['FJ2811','FJ2813'].includes(p.id))):[];
 for(const p of refine){
   if(!outerLoads.has(p.id))outerLoads.set(p.id,loadOuterSurface(p.id).then(g=>outerSurfaces.set(p.id,g)).catch(e=>{outerLoads.delete(p.id);throw e;}));
 }
 await Promise.all([...(mode==='body'&&!focused&&display==='surface'?[loadBodyFit()]:[]),...groomParts.map(id=>groomLoads.get(id)),...refine.map(p=>outerLoads.get(p.id)),...(mode==='outer'&&hdOn()&&(active.has('skin')||active.has('sensory'))?[loadLipMask()]:[])]);
 if(gen!==loadGen)return;
 for(const id of groomParts)groomMeshes.get(id).visible=true;for(const m of meshes.values())m.visible=false;
 $status.hidden=false;$status.textContent='加载 '+visible.length+' 个结构…';const keys=[...new Map(visible.map(p=>[p.storageGroup+p.mesh[0],p])).values()];await Promise.all(keys.map(loadShard));
 if(gen!==loadGen)return;for(let i=0;i<visible.length;i+=60){await Promise.all(visible.slice(i,i+60).map(loadPart));if(gen!==loadGen)return}
 const quality=hdOn()&&display==='surface',near=quality?nearParts(visible):new Set();
 const enriched=quality?visible.filter(p=>focused?focusedHD(p):detailIndex.parts[p.id]):[];
 await Promise.all(enriched.map(async p=>{
  const state=meshes.get(p.id).userData,hd=focused?focusedHD(p):detailIndex.parts[p.id];
  if(focused){state.sources??={};state.sources[donor||'atlas']??=await sourceGeometry(p,hd,donor);}
  else state.hdNormals??=await detailNormals(p,hd);
 }));
 if(gen!==loadGen)return;
 lastScale=camera.position.distanceTo(ctl.target);lastTarget.copy(ctl.target);
 for(const p of visible){const m=meshes.get(p.id);m.visible=display==='surface';if(m.visible){
  m.userData.useOuter=refine.includes(p);
  if(m.userData.useOuter)m.userData.outerSurface=outerSurfaces.get(p.id);
  const level=quality&&m.userData.hdNormals&&!focused?(near.has(p.id)&&mode!=='arm'&&mode!=='breath'?2:1):0;
  surfaceFor(m,mode,level);
  m.receiveShadow=headShadows&&m.material.colorWrite;
  m.castShadow=headShadows&&(p.id==='FJ2810'||p.id==='FJ2813');
 }}$status.hidden=true;dirty=true;
 $('legend').textContent=display==='surface'?'图谱连续表面 · 点击查看结构 · 拖动旋转':display==='slice'?'静止姿势 · 各标签独立实心体素':'局部实心格 · 格心采样';
 if(display==='surface'&&quality&&enriched.length)$('legend').textContent=focused?(donor?(donor==='female'?'女性':'男性')+'标本 · 0.25 mm 重建':'配准高清原面')+' · '+focusedHD(focused).triangles.toLocaleString()+' 个三角面':'接触轮廓保持 · '+enriched.length+' 个部件使用高清表面法线 · 点击结构可近看原面';
 if(!focused&&display==='surface'&&quality){
  if(mode==='body'&&active.has('muscular'))$('legend').textContent='图谱肌骨 · 肌束纹理为程序示意';
  if(mode==='outer')$('legend').textContent=headClose?'扫描皮纹 · 三维发束与睫毛':'外皮 · 肌骨轮廓与分区肤色';
 }
 if(display==='slice')await section();
}
function buttons(){for(const b of $('presets').children)b.setAttribute('aria-pressed',b.dataset.key===mode);for(const el of $('layers').querySelectorAll('input'))el.checked=active.has(el.value);}
let micro=null,microPromise=null;async function preset(k,subject=null,sample=null,framing=null,allLayers=false){donor=sample;spinState(false);solidHit=null;solidModel.group.visible=false;
 region=Object.hasOwn(regionViews[k]||{},framing)?framing:({body:'full',solid:'face',outer:'face',hairMicro:'bundle'}[k]||null);
 for(const m of groomMeshes.values())m.visible=false;
 ctl.zoomToCursor=!subject&&!!regionViews[k];ctl.minDistance=k==='hairMicro'?.16:2;renderer.shadowMap.enabled=k==='hairMicro';
 portraitFill.visible=false;const keyLight=studioLights[0];keyLight.castShadow=k==='hairMicro';
 if(k!=='hairMicro'){if(k==='outer')keyLight.position.set(-1.25,-2.6,1.4);else keyLight.position.set(-1,-2,3);keyLight.target.position.set(0,0,0);keyLight.target.updateMatrixWorld();}
 if(micro)micro.group.visible=false;patchGen++;if(patch){scene.remove(patch);patch.geometry.dispose();patch.material.dispose();patch=null}mode=k;$('snap').value='rest';active=new Set(k==='body'&&allLayers?Object.keys(themes):presets[k][1]);focused=selected=subject;lastHit=null;if(subject)active=new Set([subject.group]);$('inspect').hidden=true;display='surface';playing=beating=driving=false;pose.yaw.value=pose.breath.value=0;setAngle(0);pumpTime=0;pumpBeats=0;if(k==='neck')lattice('neck').update(0);phase(0);buttons();viewControls();if(k==='hairMicro'){++loadGen;for(const m of meshes.values())m.visible=false;$status.hidden=false;$status.textContent='加载头皮微区…';if(!microPromise)microPromise=makeHair();micro=await microPromise;if(mode!==k)return;if(!micro.group.parent)scene.add(micro.group);micro.group.visible=true;useRegion();
 const origin=toV(micro.center);keyLight.position.copy(origin).add(toV([-10,-15,18]));keyLight.target.position.copy(origin);keyLight.target.updateMatrixWorld();
 keyLight.shadow.mapSize.set(2048,2048);Object.assign(keyLight.shadow.camera,{left:-9,right:9,top:9,bottom:-9,near:8,far:45});keyLight.shadow.camera.updateProjectionMatrix();keyLight.shadow.normalBias=.008;keyLight.shadow.bias=-.00007;renderer.shadowMap.needsUpdate=true;
 $status.hidden=true;$('selected').textContent='头顶 8 × 8 mm · 121 根发丝';$('info').textContent='发根位于 FJ2810 的外表面。单根发丝按 0.008 mm 格距建立，数量、直径和走向为程序设定，独立于全头发团图谱。';$('legend').textContent='图谱头皮 · 发丝由 8 微米占用格重建 · 皮纹为程序示意';dirty=true;return}reset();
 $('selected').textContent=presets[k][0];$('info').textContent=k==='arm'?'桡尺骨绕肘轴运动。七条肌肉路径按起止点变形，神经与血管随周围组织移动。':k==='neck'?'颅骨、上下颌、牙列和发根随头部转动，位移向颈根逐渐减小。拖动到 ±45° 可检查下牙与下颌的相对位置。':k==='breath'?'膈顶向足侧下降，肺底随动，肝脏位移单独计算。幅度参考健康志愿者超声；播放节律为示意。':k==='heart'?'心壁、瓣叶、乳头肌及大血管根部共用形变。冠脉分支随心壁运动，可单独开关。勾选透视可看心腔及管内示踪点。':'选中结构可查看原始图谱编号、体素格距和解剖归属。';if(k==='body'&&!subject)$('info').textContent='全身表面按皮肤边界校正。关闭皮肤可查看下方组织，体素横切可对照原始标签。';if(k==='solid')$('info').textContent='拖动可绕全身旋转。切换原始占用可保持机位比较；点击表面后，局部体素会放大命中的 48³ 个格子。';
 if(subject)explain(subject);return refresh().catch(fail)}
let driving=false;function viewControls(){
 regionControls();
 $('solidControls').hidden=mode!=='solid';$('solidYaw').disabled=$('solidSpin').disabled=display!=='surface';if(display!=='surface')spinState(false);$('solidLaunch').hidden=mode!=='outer'||!!focused;
 $('quality').hidden=mode==='solid';
 for(const el of $('layers').querySelectorAll('input'))el.disabled=mode==='solid'&&!['hair','skin','sensory'].includes(el.value);
 const close=(!!focused||['body','outer','hairMicro'].includes(mode))&&display==='surface';
 skyLight.intensity=mode==='outer'?1.08:close?.73:1.45;
 [studioLights[0].intensity,studioLights[1].intensity,studioLights[2].intensity]=mode==='outer'?[portraitFill.visible?.82:1.72,.54,.70]:close?[2,.38,.92]:[2.5,.8,1.15];
 $('donorWrap').hidden=!focused||!Object.keys(varieties(focused)).length||display!=='surface';
 if(focused){for(const o of $('donor').options)o.disabled=o.value!=='atlas'&&!varieties(focused)[o.value];$('donor').value=donor||'atlas';}
 $('quality').disabled=mode==='hairMicro'||display!=='surface';for(const k of ['surface','slice','patch'])$(k).disabled=mode==='hairMicro';const isNeck=mode==='neck';$('neckSource').hidden=!isNeck;$('views').hidden=!['neck','heart'].includes(mode)||display!=='surface';$('coupled').hidden=!['neck','breath'].includes(mode)||display!=='surface';$('drive').textContent=driving?'暂停':isNeck?'播放转头':'播放呼吸';$('driveLabel').textContent=isNeck?'头颈转角':'吸气幅度';$('driveRange').min=isNeck?-45:0;$('driveRange').max=isNeck?45:100;$('driveRange').value=isNeck?pose.yaw.value*180/Math.PI:pose.breath.value*100;$('driveValue').textContent=(+$('driveRange').value).toFixed(1)+(isNeck?'°':'%');for(const k of ['surface','slice','patch'])$(k).setAttribute('aria-pressed',k===display);$('section').hidden=display!=='slice';canvas.hidden=display==='slice';$('motion').hidden=mode!=='arm'||display!=='surface';$('pump').hidden=mode!=='heart'||display!=='surface';$('sectionControls').hidden=display!=='slice';$('play').textContent=playing?'暂停动捕':'播放实测屈肘';$('beat').textContent=beating?'暂停心动':'播放心动';dirty=true}
function fail(e){$status.hidden=false;$status.textContent='加载失败 · '+e.message;console.error(e)}
function setAngle(v){angle=v;pose.angle.value=v*Math.PI/180;$('angle').value=v;$('aval').textContent=v.toFixed(1)+'°';dirty=true}
let pointsGroup=new T.Group();scene.add(pointsGroup);const dots=[];let flowCurves=[];
function buildFlows(){const ball=new T.SphereGeometry(1.45,9,7);for(const [id,v] of Object.entries(rig.vessels)){const curve=new T.CatmullRomCurve3(v.path.map(toV));flowCurves.push(curve);const mat=new T.MeshBasicMaterial({color:v.flow===5||v.flow===3?0xffd778:0x85dfff,depthTest:false});for(let k=0;k<5;k++){const m=new T.Mesh(ball,mat);m.renderOrder=8;pointsGroup.add(m);dots.push({m,curve,v,base:k/5,id})}}}
function phase(i){if(!pump)return;frame=i;const r=pump.trace[i],activeHeart=mode==='heart'&&display==='surface';
 if(mode==='heart')lattice('heart').update(couplingFrames[i]);$('phase').value=i;$('hemo').textContent='左室 '+r[6].toFixed(0)+' mL　主动脉 '+r[15].toFixed(0)+' mmHg　主动脉瓣流量 '+r[22].toFixed(0)+' mL/s';
 for(const d of dots){const u=(d.base+distances[d.id][i]+pumpBeats*(distances[d.id].cycle||0))%1;d.curve.getPointAt(u,d.m.position);
 if(activeHeart){const {domain,data}=lattice('heart').field;const delta=interpolate(bindPoint(domain,...d.m.position.toArray()),data);d.m.position.add(toV(delta));}
 d.m.visible=Math.abs(r[17+d.v.flow])>.5}dirty=true;if(mode==='heart')chart(i)}
let distances={};function chart(i){const c=$('chart');c.width=Math.max(300,c.clientWidth);c.height=60;const g=c.getContext('2d');for(const [ix,col,max] of [[14,'#9a4353',160],[15,'#31576c',160],[22,'#287967',480]]){g.strokeStyle=col;g.beginPath();pump.trace.forEach((r,k)=>{const x=k/(pump.trace.length-1)*c.width,y=57-r[ix]/max*52;k?g.lineTo(x,y):g.moveTo(x,y)});g.stroke()}g.fillStyle='#3c4540';g.fillRect(i/199*c.width,0,1,60)}
async function section(){let gen=++sliceGen;const snap=mode==='arm'?$('snap').value:'rest';$('snap').hidden=mode!=='arm';const height=Number($('height').value);$('zval').textContent=height.toFixed(3).replace(/0+$/,'').replace(/\.$/,'')+' mm';if(!active.size){$('legend').textContent='当前占用横切 · 0 个截面格';$('section').getContext('2d').clearRect(0,0,$('section').width,$('section').height);return}if(mode==='solid'){
 const c=$('section');c.width=stage.clientWidth*1.4;c.height=stage.clientHeight*1.4;
 const total=solidModel.section(c,height);$('legend').textContent='当前占用横切 · '+total.toLocaleString()+' 个截面格';return;
 }const rows=[];let sectionTitle='';
 const hd=focused&&hdOn()&&focusedHD(focused);
 if(hd&&(donor||!irregularEdges[focused.id])){
   let r;
   if(donor){
     const native=await specimenRows(focused,hd,donor);r=nativePlane(native,Math.floor((height-hd.gridOffsetMm[2])*4));
     sectionTitle='标本原始占用横切 · 0.25 mm';
   }else{
     const cached=meshes.get(focused.id)?.userData.sources?.atlas;
     const geom=cached||await sourceGeometry(focused,hd);r=surfacePlane(geom,height);if(!cached)geom.dispose();
     sectionTitle='配准高清表面横切 · 0.125 mm 采样';
   }
   if(gen!==sliceGen||display!=='slice')return;
   if(r.length)rows.push({p:{...focused,scale:donor?4:8},r});
 }else{
   if(hd)sectionTitle='图谱实心格横切 · 高清来源边缘未闭合';
   const r=await fetch('/slice?z='+height+'&pose='+snap+'&groups='+[...new Set(parts.filter(allowed).map(p=>p.storageGroup))].join(','));const buf=await r.arrayBuffer();if(gen!==sliceGen||display!=='slice')return;
 const dv=new DataView(buf);for(let a=0;a<buf.byteLength;){const i=dv.getUint32(a,true),n=dv.getUint32(a+4,true);a+=8;const p=parts[i];if(allowed(p))rows.push({p,r:new Int16Array(buf,a,4*n)});a+=8*n;}
 }
 // Draw broad tissue first; retain independent thin vessel and nerve labels.
 const order=['skin','digestive','respiratory','muscular','skeletal','connective','brain','cord','cardiac','venous','arterial','nerve','hair'];rows.sort((a,b)=>order.indexOf(a.p.group)-order.indexOf(b.p.group));
 const c=$('section'),g=c.getContext('2d'),w=c.width=stage.clientWidth*1.4,h=c.height=stage.clientHeight*1.4;g.fillStyle='#203036';g.fillRect(0,0,w,h);let minX=1e9,maxX=-1e9,minY=1e9,maxY=-1e9;
 for(const {p,r} of rows){const s=p.scale;for(let j=0;j<r.length;j+=4){minX=Math.min(minX,r[j]/s);maxX=Math.max(maxX,(r[j]+r[j+1])/s);minY=Math.min(minY,r[j+2]/s);maxY=Math.max(maxY,(r[j+2]+1)/s)}}
 const f=Math.min(w*.91/Math.max(1,maxX-minX),h*.89/Math.max(1,maxY-minY)),cx=(minX+maxX)/2,cy=(minY+maxY)/2;
 for(const {p,r} of rows){g.fillStyle=color(p);const s=p.scale;for(let j=0;j<r.length;j+=4)g.fillRect(w/2+(r[j]/s-cx)*f,h/2+(r[j+2]/s-cy)*f,Math.max(.55,r[j+1]/s*f),Math.max(.55,f/s+.2))}
 $('legend').textContent=(sectionTitle||((snap==='rest'?'静止姿势':'重建动作帧')+' · 实际占用横切'))+' · '+rows.length+' 个结构';}
let lastHit=null;
function hit(event){const bb=canvas.getBoundingClientRect(),v=new T.Vector2((event.clientX-bb.left)/bb.width*2-1,-(event.clientY-bb.top)/bb.height*2+1);pick.setFromCamera(v,camera);return pick.intersectObjects([...meshes.values()].filter(m=>m.visible),false)[0]}
function cardiacHit(event){
 const bb=canvas.getBoundingClientRect();
 pick.setFromCamera(new T.Vector2(2*(event.clientX-bb.left)/bb.width-1,1-2*(event.clientY-bb.top)/bb.height),camera);
 const {domain,data}=lattice('heart').field,delta=[],temp=new T.Vector3();let nearest=null;
 for(const mesh of meshes.values()){
  if(!mesh.visible)continue;
  const original=mesh.geometry,src=original.attributes.position,xyz=new Float32Array(src.count*3);
  for(let i=0;i<src.count;i++){
   temp.fromBufferAttribute(src,i);interpolate(bindPoint(domain,temp.x,temp.y,temp.z),data,delta);
   xyz[i*3]=temp.x+delta[0];xyz[i*3+1]=temp.y+delta[1];xyz[i*3+2]=temp.z+delta[2];
  }
  const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(xyz,3));g.setIndex(original.index);
  const h=pick.intersectObject(new T.Mesh(g,mesh.material),false)[0];
  if(h&&(!nearest||h.distance<nearest.distance)){
   const ids=[h.face.a,h.face.b,h.face.c],tri=ids.map(i=>new T.Vector3().fromBufferAttribute(g.attributes.position,i));
   const w=T.Triangle.getBarycoord(h.point,...tri,new T.Vector3()).toArray(),rest=new T.Vector3();
   ids.forEach((id,i)=>rest.addScaledVector(temp.fromBufferAttribute(src,id),w[i]));
   nearest={object:mesh,point:rest,distance:h.distance};
  }
  g.dispose();
 }
 return nearest;
}
let start;canvas.addEventListener('pointerdown',e=>start=[e.clientX,e.clientY]);canvas.addEventListener('pointerup',e=>{
 if(mode==='hairMicro'||display!=='surface'||!start||Math.hypot(e.clientX-start[0],e.clientY-start[1])>4)return;
 if(mode==='solid'){
  const r=canvas.getBoundingClientRect();pick.setFromCamera(new T.Vector2((e.clientX-r.left)/r.width*2-1,1-(e.clientY-r.top)/r.height*2),camera);
  solidHit=solidModel.pick(pick.ray);
  if(solidHit){$('selected').textContent=solidLabels[solidHit.label];$('info').textContent='命中格距 '+solidHit.grid.pitch+' mm · 图谱坐标 '+solidHit.point.toArray().map(v=>v.toFixed(2)).join('，')+' mm';}return;
 }
 if(beating){$('info').textContent='暂停心动后可点选当前姿态的结构。';return;}
 if(Math.abs(pose.angle.value)+Math.abs(pose.yaw.value)+Math.abs(pose.breath.value)>.001){$('info').textContent='视角复位后可拾取原始图谱表面。屈肘帧可在体素横切中检查。';return;}
 const h=mode==='heart'?cardiacHit(e):hit(e);
 if(h){selected=h.object.userData.p;lastHit=h.object.userData.eyeAim?h.object.worldToLocal(h.point.clone()):h.point.clone();explain(selected);}
});
async function showPatch(){
 if(mode==='solid'){
   if(!solidHit){pick.setFromCamera(new T.Vector2(0,0),camera);solidHit=solidModel.pick(pick.ray);}
   if(!solidHit){$('info').textContent='请在三维表面点选要放大的位置。';return;}
   solidModel.crop(solidHit);solidModel.group.visible=true;display='patch';viewControls();
   cam(solidHit.point.toArray(),solidHit.grid.pitch*76,camera.position.clone().sub(ctl.target).normalize().toArray());
   $('legend').textContent=solidLabels[solidHit.label]+' · 原占用 48³ 取样窗 · 每格 '+solidHit.grid.pitch+' mm';dirty=true;return;
 }
 const gen=++patchGen;let p=selected||parts.find(p=>p.id===({arm:'FJ1486M',brain:'FJ1781',heart:'FJ2428',vessels:'FJ3413',nerve:'FJ4224',outer:'FJ2810',organs:'FJ3145'}[mode]||'FJ3262'));
 if(!p)return;const m=await loadPart(p);const hd=focused&&hdOn()&&focusedHD(p);
 const source=hd&&(donor||!irregularEdges[p.id])&&m.userData.sources?.[donor||'atlas'];
 const xyz=(source||m.userData.rest?.geometry||m.geometry).attributes.position;
 let pt=selected&&lastHit?lastHit:new T.Vector3().fromBufferAttribute(xyz,Math.floor(xyz.count/3));
 const offset=source&&donor?hd.gridOffsetMm:[0,0,0];let b;
 if(source&&donor)b=nativePatch(await specimenRows(p,hd,donor),pt,offset);
 else if(source)b=voxelPatch(source,pt);
 else{const r=await fetch('/patch?i='+p.i+'&x='+pt.x+'&y='+pt.y+'&z='+pt.z);b=await r.arrayBuffer();}
 if(gen!==patchGen)return;
 const [x,y,z,n,s]=new Int32Array(b,0,5),bits=new Uint8Array(b,20),pos=[],idx=[],norm=[];const dirs=[[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]];
 for(let k=0;k<n;k++)for(let j=0;j<n;j++)for(let i=0;i<n;i++){if(!bits[(k*n+j)*n+i])continue;for(const d of dirs){const a=i+d[0],b=j+d[1],c=k+d[2];if(a>=0&&a<n&&b>=0&&b<n&&c>=0&&c<n&&bits[(c*n+b)*n+a])continue;const dim=d.findIndex(v=>v!==0),u=(dim+1)%3,v=(dim+2)%3,first=pos.length/3;
 for(const q of [[0,0],[1,0],[1,1],[0,1]]){const point=[x+i,y+j,z+k];point[dim]+=d[dim]>0?1:0;point[u]+=q[0];point[v]+=q[1];pos.push(...point.map((t,i)=>t/s+offset[i]));norm.push(...d)}const seq=d[dim]>0?[0,1,2,0,2,3]:[0,2,1,0,3,2];idx.push(...seq.map(t=>first+t));}}
 if(!pos.length){$('info').textContent='这个取样窗没有占用格，请在静止姿势点击结构表面后重试。';return}
 if(patch){scene.remove(patch);patch.geometry.dispose();patch.material.dispose()}const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(pos,3));g.setAttribute('normal',new T.Float32BufferAttribute(norm,3));g.setIndex(idx);
 patch=new T.Mesh(g,bindMaterial(p,rig,pos,g)(new T.MeshStandardMaterial({color:color(p),roughness:.9})));patch.frustumCulled=false;scene.add(patch);for(const m of meshes.values())m.visible=false;display='patch';playing=beating=driving=false;setAngle(0);phase(0);viewControls();cam(pt.toArray(),n/s*1.7,[.6,-1,.5]);explain(p);$('legend').textContent=(source?(donor?'标本原始实心格 · ':'高清表面实体采样 · '):hd?'图谱实心格（高清来源边缘未闭合） · ':'图谱实心格 · ')+n+'³ 取样窗 · 每格 '+1/s+' mm · '+p.name;dirty=true;}
function failSafe(fn){return (...a)=>Promise.resolve(fn(...a)).catch(fail)}
function openSubject(p,sample){
 if(sample===undefined)sample=detailIndex.parts[p.id]?null:Object.keys(varieties(p))[0]||null;
 history.replaceState(null,'','#part/'+encodeURIComponent(p.id)+(sample?'/'+sample:''));return preset('body',p,sample);

}
function route(){
 const hash=decodeURIComponent(location.hash.slice(1)),[,id,sample]=hash.startsWith('part/')?hash.split('/'):[];
 const p=id&&parts.find(p=>p.id===id);
 const [view,framing,layerChoice]=hash.split('/');return p?preset('body',p,varieties(p)[sample]?sample:null):preset(Object.hasOwn(presets,view)?view:'body',null,null,framing,layerChoice==='all');
}
function wire(){
 $('solidSpin').onclick=()=>spinState(!solidSpin);
 $('solidYaw').oninput=()=>{spinState(false);yawTo(Number($('solidYaw').value)*Math.PI/180);};
 for(const id of ['solidBaseline','solidFaces'])$(id).onchange=()=>{if(display==='patch'){display='surface';reset();viewControls();}refresh().catch(fail);};

 $('donor').onchange=()=>{if(focused){$('quality').setAttribute('aria-pressed','true');openSubject(focused,$('donor').value==='atlas'?null:$('donor').value);}};
 $('quality').onclick=()=>{$('quality').setAttribute('aria-pressed',String(!hdOn()));lastHit=null;if(focused)explain(focused);refresh().catch(fail);};
 $('inspect').onclick=()=>{if(selected)openSubject(selected);};
 $('coronary').onchange=()=>refresh().catch(fail);
 const choices=$('hdJump'),labels={FJ3289:'下颌骨',FJ3176:'寰椎',FJ3177:'枢椎',FJ3279:'左肩胛骨',FJ3262:'左肱骨',FJ3278:'左手舟骨',FJ3393:'骶骨',FJ3259:'左股骨',FJ3288:'左髋骨',FJ3275:'左髌骨',FJ3280:'左距骨',FJ3256:'左跟骨',FJ1754:'左尾状核',FJ2419:'右心室前乳头肌'};
 function option(parent,p,name){const o=document.createElement('option');o.value=p.id;o.textContent=name;parent.append(o);}
 const common=document.createElement('optgroup');common.label='常用近看';choices.append(common);
 for(const [id,name] of Object.entries(labels)){if(detailIndex.parts[id]||specimens.parts[id])option(common,{id},name);}
 for(const [group,[name]] of Object.entries(themes)){
  const values=parts.filter(p=>p.group===group&&(detailIndex.parts[p.id]||specimens.parts[p.id]));if(!values.length)continue;
  const g=document.createElement('optgroup');g.label=name+' · '+values.length;choices.append(g);
  for(const p of values)option(g,p,(p.zh||p.name)+' · '+p.id);
 }
 choices.onchange=()=>{const p=parts.find(x=>x.id===choices.value);if(p){$('quality').setAttribute('aria-pressed','true');openSubject(p);}choices.selectedIndex=0;};

 for(const b of $('views').querySelectorAll('button'))b.onclick=()=>{
  const dir={front:[0,-1,0],side:[1,0,0],back:[0,1,0]}[b.dataset.view],distance=camera.position.distanceTo(ctl.target);
  camera.position.copy(ctl.target).addScaledVector(toV(dir),distance);ctl.update();dirty=true;
 };
 $('wallGlass').onchange=()=>refresh().catch(fail);for(const [key,t] of Object.entries(presets)){let e=document.createElement('button');e.textContent=t[0];e.dataset.key=key;e.onclick=()=>{history.replaceState(null,'','#'+key);preset(key);};$('presets').append(e)}
 for(const [k,[label,col]] of Object.entries(themes)){const e=document.createElement('label');e.innerHTML='<input type="checkbox" value="'+k+'"><i style="background:'+col+'"></i>'+label;e.firstChild.onchange=()=>{if(mode==='hairMicro'){preset('outer');return}focused=selected=donor=lastHit=null;viewControls();if(active.has(k))active.delete(k);else active.add(k);refresh().catch(fail)};$('layers').append(e)}
 $('search').oninput=()=>{const s=$('search').value.toLowerCase().trim(),q=organNames[s]||s;const box=$('matches');box.replaceChildren();if(!q)return;for(const p of parts.filter(p=>p.name.toLowerCase().includes(q)||p.zh?.includes(q)||p.fma?.toLowerCase()===q||p.id.toLowerCase()===q).slice(0,20)){const b=document.createElement('button');b.textContent=(p.zh||p.name)+' · '+p.id;b.onclick=()=>openSubject(p);box.append(b)}};
 $('home').onclick=()=>preset(mode,focused,donor);$('surface').onclick=()=>{patchGen++;if(patch)patch.visible=false;display='surface';viewControls();reset();refresh().catch(fail)};$('slice').onclick=()=>{patchGen++;if(patch)patch.visible=false;display='slice';playing=beating=driving=false;setAngle(0);phase(0);$('height').value=focused?center(focused)[2]:mode==='solid'||(mode==='body'&&['face','faceSide'].includes(region))?ctl.target.z:bookmarks[mode][0][2];viewControls();refresh().catch(fail)};$('patch').onclick=failSafe(showPatch);$('snap').onchange=failSafe(section);$('height').oninput=failSafe(section);$('play').onclick=()=>{playing=!playing;viewControls()};$('beat').onclick=()=>{beating=!beating;viewControls()};$('angle').oninput=()=>{playing=false;setAngle(+$('angle').value);viewControls()};$('phase').oninput=()=>{beating=false;pumpTime=+$('phase').value*pump.period/pump.trace.length;phase(+$('phase').value);viewControls()};
}
let pumpBeats=0,coupledTime=0;function setCoupled(v){if(mode==='neck'){pose.yaw.value=v*Math.PI/180;lattice('neck').update(pose.yaw.value);}else pose.breath.value=v/100;$('driveRange').value=v;$('driveValue').textContent=v.toFixed(1)+(mode==='neck'?'°':'%');dirty=true}
let elapsed=0,pumpTime=0,previous=0;function tick(now){requestAnimationFrame(tick);if(devicePixelRatio!==screenRatio)resizeStage();const dt=Math.min(.15,(now-previous)/1000);previous=now;
 if(mode==='solid'&&display==='surface'&&solidSpin){
  const x=camera.position.x-ctl.target.x,y=camera.position.y-ctl.target.y;
  yawTo(Math.atan2(x,-y)+dt*.52);
 }
 if(mode==='solid'&&dirty)$('solidYaw').value=(Math.round(Math.atan2(camera.position.x-ctl.target.x,ctl.target.y-camera.position.y)*180/Math.PI)+360)%360;
 if(driving){coupledTime+=dt;let v;if(mode==='neck'){if($('neckSource').value==='sweep')v=45*Math.sin(coupledTime*Math.PI/4);else{const j=coupledTime*rig.motion.hz%rig.headYaw.length,i=Math.floor(j);v=rig.headYaw[i]+(rig.headYaw[(i+1)%rig.headYaw.length]-rig.headYaw[i])*(j-i);}}else v=(1-Math.cos(coupledTime*2*Math.PI/4.5))*50;setCoupled(v)}
 if(playing){elapsed=(elapsed+dt)%(rig.motion.angles.length/rig.motion.hz);const x=elapsed*rig.motion.hz;const i=Math.floor(x),a=rig.motion.angles;setAngle(a[i]+(a[Math.min(i+1,a.length-1)]-a[i])*(x-i))}
 if(beating){if(pumpTime+dt>=pump.period)pumpBeats++;pumpTime=(pumpTime+dt)%pump.period;phase(Math.floor(pumpTime/pump.period*200))}pointsGroup.visible=mode==='heart'&&display==='surface'&&!focused&&$('wallGlass').checked;
 if(dirty&&display!=='slice'){
  const scale=$('scale'),show=regionViews[mode]&&display==='surface'&&!focused;
  scale.hidden=!show;
  if(show){
   const mmPerPx=2*camera.position.distanceTo(ctl.target)*Math.tan(camera.fov*Math.PI/360)/stage.clientHeight;
   const length=[.02,.05,.1,.2,.5,1,2,5,10,20,50,100,200,500,1000].filter(n=>n<=mmPerPx*85).at(-1)||.01;
   scale.style.width=Math.round(length/mmPerPx)+'px';scale.textContent=length<1?Math.round(length*1000)+' µm':length+' mm';
  }
  if((mode==='body'||mode==='outer')&&!focused&&display==='surface'){
   // Keep millimetre-scale contacts distinguishable even in full-body framing.
   const near=Math.max(.05,camera.position.distanceTo(ctl.target)*.012);
   if(near!==camera.near){camera.near=near;camera.updateProjectionMatrix();}
  }
  renderer.render(scene,camera);dirty=false}}
async function boot(){const [meta,r,h,edges,coupling,superficial,hd,spec,audit]=await Promise.all(['anatomy','rig','circulation','relations','coupling','neck-surface-fit','detail','specimens','detail-audit'].map(n=>fetch('../data/'+n+'.json').then(x=>x.json())));for(const e of edges){if(!relations.has(e.source))relations.set(e.source,[]);relations.get(e.source).push(e)}parts=meta.parts;concepts=meta.concepts;parts.forEach((p,i)=>{p.i=i;p.storageGroup=p.group;p.group=tissueCorrections[p.id]||p.group;});rig=r;rig.armLabelSet=new Set(rig.armLabels||[]);rig.skinMaskBytes=rig.skinArmMask?Uint8Array.from(atob(rig.skinArmMask),c=>c.charCodeAt(0)):null;pump=h;detailIndex=hd;specimens=spec;irregularEdges=audit.registeredMeshesWithIrregularEdges;couplingFrames=coupling.frames;noseFit=coupling.nose;nerveFit=superficial;tipOffsets=coupling.tipOffsets;
 buildFlows();for(const [id,v] of Object.entries(rig.vessels)){const len=new T.CatmullRomCurve3(v.path.map(toV)).getLength(),a=v.area.reduce((s,x)=>s+x,0)/v.area.length;let s=0;distances[id]=pump.trace.map(row=>{let t=s;s+=v.fraction*row[17+v.flow]*1000/a*pump.period/200/len;return t});distances[id].cycle=s}
 const count=parts.reduce((s,p)=>s+p.voxels,0);$('density').textContent=parts.length.toLocaleString()+' 个图谱部件 · '+(count/1e8).toFixed(2)+' 亿标签体素';
 $('neckSource').onchange=()=>{driving=false;coupledTime=0;setCoupled($('neckSource').value==='capture'?rig.headYaw[0]:0);viewControls();};$('drive').onclick=()=>{if(!driving&&mode==='neck'&&$('neckSource').value==='sweep')coupledTime=Math.asin(cl(pose.yaw.value/(Math.PI/4),-1,1))*4/Math.PI;driving=!driving;viewControls()};$('driveRange').oninput=()=>{driving=false;setCoupled(+$('driveRange').value);viewControls()};wire();route();window.addEventListener('hashchange',route);requestAnimationFrame(tick);window.atlasReady=true;}
boot().catch(fail);
