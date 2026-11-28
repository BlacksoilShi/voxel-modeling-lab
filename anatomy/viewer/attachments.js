import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {createModel} from './attachment-motion.js';
import {section} from './attachment-slice.js';

const $=id=>document.getElementById(id);
const vec=(x,y,z)=>new T.Vector3(x,y,z);
const groups={
  bone:['骨面','#ddcfab'], long:['长头','#a64e42'], short:['短头','#c26954'],
  tendon:['肌腱','#c3d5c8'], nerve:['尺神经','#efbc54'],
  anterior:['前瓣叶','#dd9e7c'], posterior:['后瓣叶','#ab727e'],
  pap:['乳头肌','#b25b50'], cord:['腱索','#ede0bd'],
};
function group(name) {
  if(['humerus','radius','ulna'].includes(name))return 'bone';
  return name.replace(/[0-9_]+$/,'').replace(/^pap[AP]$/,'pap');
}
function material(key) {
  const m=new T.MeshStandardMaterial({color:groups[key][1],roughness:.69,side:T.DoubleSide});
  const mode=['short','long','pap'].includes(key)?1:key==='bone'?2:key==='nerve'?3:0;
  // Material-space relief cues follow the tissue at its rest coordinates.
  m.onBeforeCompile=shader=>{
    shader.vertexShader='attribute vec3 restPosition; varying vec3 pos0;\n'+shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\n pos0=restPosition;');
    shader.fragmentShader='varying vec3 pos0;\n'+shader.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
      float band=sin(4.5*pos0.x+1.7*pos0.y+.46*pos0.z+1.6*sin(pos0.z*.065)+.7*sin(pos0.x*.65+pos0.z*.11));
      float grain=sin(dot(pos0,vec3(2.63,4.12,3.62)))*sin(dot(pos0,vec3(4.28,1.66,2.13)));
      float detail=1.;
      ${mode===1?'detail=.96+.058*band+.037*grain;':mode===2?'detail=.985+.021*grain+.015*sin(.51*pos0.x+.39*pos0.z);':mode===3?'detail=.87+.13*smoothstep(-.3,.3,sin(pos0.z*.85));':''}
      diffuseColor.rgb*=detail;
      ${key==='long'||key==='short'?`float collagen=1.-smoothstep(${key==='long'?'1084.':'1090.'},${key==='long'?'1101.':'1107.'},pos0.z+3.5*band);diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.53,.66,.59),collagen*.97);`:''}`);
  };
  m.customProgramCacheKey=()=>key;
  return m;
}
async function get(url,type) {
  const response=await fetch(url);
  if(!response.ok)throw Error(url+' '+response.status);
  if(type==='gzip')return new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  return response.json();
}
async function start() {
  const [meta,bytes,circ,coupling]=await Promise.all([get('../data/attachments.json'),get('../data/attachments.bin.gz','gzip'),get('../data/circulation.json'),get('../data/coupling.json')]);
  const model=createModel(meta,bytes,coupling.frames), scene=new T.Scene(), objects={}, mats={};
  const canvas=$('scene'),renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:true});
  renderer.setPixelRatio(Math.min(2,devicePixelRatio));
  renderer.toneMapping=T.ACESFilmicToneMapping;renderer.toneMappingExposure=1.18;
  const cam=new T.PerspectiveCamera(30,1,.25,3500);
  cam.up.set(0,0,1);
  const orbit=new OrbitControls(cam,canvas);
  orbit.minDistance=12;orbit.maxDistance=690;orbit.enableDamping=false;
  scene.add(new T.HemisphereLight(0xfff3dd,0x79786c,1.75));
  const keyLight=new T.DirectionalLight(0xffefda,2.8),rim=new T.DirectionalLight(0xd5ebed,2);
  scene.add(keyLight,keyLight.target,rim,rim.target);
  for(const [name,s] of Object.entries(model.items)){
    const key=group(name);
    mats[key]??=material(key);
    const leaflet=['anterior','posterior'].includes(name);
    if(leaflet)mats.cord??=material('cord');
    objects[name]=new T.Mesh(s.geometry,leaflet?[mats[key],mats.cord]:mats[key]);scene.add(objects[name]);
  }
  const dotGeo=new T.BufferGeometry(), dots=new T.Points(dotGeo,new T.PointsMaterial({size:4,color:0x54f7c3,sizeAttenuation:false,depthTest:false}));
  dots.renderOrder=3;scene.add(dots);
  let arm=true,focus=false,whole=false,playing=false,showMarks=false,dirty=true,sliceDirty=true,clock=0,prev=0,tagDefs=[],lastSlice=-1000;
  const visible=new Set();
  const active=name=>arm?!/^(pap|cord|anterior|posterior)/.test(name):/^(pap|cord|anterior|posterior)/.test(name);
  function look(close){
    focus=close;whole=false;
    const aim=arm?(close?model.labels.radial:vec(214,-82,1050)):(close?model.labels.cord:vec(43,-123,1215));
    const dist=arm?(close?104:320):(close?54:134);
    const offset=arm?vec(-.60,-1,.16):vec(.77,-.62,.19);
    orbit.target.copy(aim);cam.position.copy(aim).addScaledVector(offset.normalize(),dist);orbit.update();
  }
  function refreshVisibility(){
    for(const [key,mat] of Object.entries(mats))mat.visible=visible.has(key);
    for(const [name,obj] of Object.entries(objects))obj.visible=active(name)&&(visible.has(group(name))||(Array.isArray(obj.material)&&visible.has('cord')));
    dots.visible=showMarks;
    dirty=true;sliceDirty=true;
  }
  function legends(){
    $('legend').replaceChildren();visible.clear();
    const keys=arm?['bone','long','short','tendon','nerve']:['anterior','posterior','pap','cord'];
    for(const key of keys){
      visible.add(key);
      const label=document.createElement('label'),check=document.createElement('input');
      label.style.setProperty('--tint',groups[key][1]);check.type='checkbox';check.checked=true;
      check.onchange=()=>{check.checked?visible.add(key):visible.delete(key);refreshVisibility();};
      label.append(check,groups[key][0]);$('legend').append(label);
    }
    tagDefs=(arm?[['radial','桡骨止点','tendon',false],['nerve','尺神经','nerve',true]]:[['cord','瓣叶附着点','cord',true],['pap','乳头肌起点','pap',false]]).map(([key,text,g,left])=>{
      const el=document.createElement('span');el.className='tag'+(left?' left':'');
      el.innerHTML='<i></i><b></b>';el.lastChild.textContent=text;
      return {el,key,g,left};
    });
    $('tags').replaceChildren(...tagDefs.map(x=>x.el));
  }
  function pose(){
    if(arm){
      model.arm(+$('first').value,+$('second').value);
      $('firstValue').value=$('first').value+'°';$('secondValue').value=$('second').value+'°';
      $('metric').textContent='尺神经局部滑移 '+model.metrics.glide.toFixed(1)+' mm · 肌腱两端接缝误差 '+model.metrics.residual.toFixed(3)+' mm';
    }else{
      const row=circ.trace[+$('first').value];model.heart(row);
      $('firstValue').value=Math.round(row[0]*100)+'%';
      $('metric').textContent='左室减左房压 '+model.metrics.pressure.toFixed(1)+' mmHg · 两处瓣缘平均跨度变化 '+model.metrics.excursion.toFixed(1)+' mm';
    }
    dotGeo.setAttribute('position',new T.Float32BufferAttribute(model.anchors.flatMap(p=>p.toArray()),3));dotGeo.computeBoundingSphere();
    if(focus||whole){
      const aim=whole?model.labels.forearm:arm?model.labels.radial:model.labels.cord;
      cam.position.add(aim.clone().sub(orbit.target));orbit.target.copy(aim);orbit.update();
    }
    sliceDirty=true;dirty=true;
  }
  function stop(){
    playing=false;$('play').textContent='慢放动作';$('play').setAttribute('aria-pressed','false');
  }
  function route(){
    stop();arm=location.hash!=='#mitral';focus=whole=false;showMarks=false;$('whole').hidden=!arm;
    $('marks').setAttribute('aria-pressed','false');$('marks').textContent='显示固定点';
    for(const [id,on] of [['elbowTab',arm],['heartTab',!arm]]) on?$(id).setAttribute('aria-current','page'):$(id).removeAttribute('aria-current');
    $('viewTitle').textContent=arm?'左肘 · 肱二头肌止点':'二尖瓣 · 瓣下结构';
    $('subject').textContent=arm?'肱二头肌与桡骨':'乳头肌、腱索与瓣叶';
    $('description').textContent=arm?'单独拖动旋前，观察两束肌腱的止点随桡骨转动。再屈肘，看内侧的尺神经沿自身走向滑动。':'拖动心动周期，看两片瓣叶随压差开合。隐藏瓣叶后，可以沿原图谱中的腱索分支一直追到乳头肌。';
    $('firstLabel').textContent=arm?'屈肘角度':'心动周期';$('first').max=arm?95:circ.trace.length-1;
    $('first').value=arm?22:44;$('second').value=12;$('offset').value=0;$('secondary').hidden=!arm;
    legends();refreshVisibility();pose();look(false);
  }
  function drawSlice(){
    const isOn=$('sliceOn').checked;$('slicePanel').hidden=$('sliceShift').hidden=!isOn;
    if(!isOn)return;
    const center=arm?model.labels.radial:model.labels.cord;
    const names=arm?['radius','tendon0','tendon1']:['anterior','posterior',...Object.keys(objects).filter(n=>n.startsWith('cord'))];
    const layers=names.filter(n=>objects[n].visible).map(n=>{
      const rgb=key=>[1,3,5].map(i=>parseInt(groups[key][1].substr(i,2),16));
      const data={s:model.items[n],rgb:rgb(group(n))};
      if(['anterior','posterior'].includes(n)){
        const base=new T.Vector3(...meta.valve.center), normal=new T.Vector3(...meta.valve.normal), edge=meta.valve.bounds[n][0];
        const pigment={cord:visible.has('cord')?rgb('cord'):null,leaf:visible.has(n)?rgb(n):null};
        data.at=(x,y,z)=>((x-base.x)*normal.x+(y-base.y)*normal.y+(z-base.z)*normal.z<edge)?pigment.cord:pigment.leaf;
      }
      return data;
    });
    const offset=+$('offset').value, cells=section($('slice'),center,layers,offset);
    $('offsetValue').value=offset+' mm';$('cells').value=cells+' 个占用格';
  }
  function render(){
    const {width,height}=canvas.getBoundingClientRect(), ratio=renderer.getPixelRatio();
    if(canvas.width!==Math.round(width*ratio)||canvas.height!==Math.round(height*ratio)){
      renderer.setSize(width,height,false);cam.aspect=width/height;cam.updateProjectionMatrix();
    }
    const dir=cam.position.clone().sub(orbit.target).normalize(),right=dir.clone().cross(cam.up).normalize();
    keyLight.position.copy(orbit.target).addScaledVector(dir,120).addScaledVector(right,90).z+=90;
    rim.position.copy(orbit.target).addScaledVector(dir,-80).addScaledVector(right,-90).z+=40;
    keyLight.target.position.copy(orbit.target);rim.target.position.copy(orbit.target);
    renderer.render(scene,cam);
    for(const {el,key,g,left} of tagDefs){
      const p=model.labels[key].clone().project(cam), x=(p.x*.5+.5)*width,y=(.5-p.y*.5)*height;
      el.hidden=!visible.has(g)||Math.abs(p.x)>.91||Math.abs(p.y)>.91;
      el.style.transform='translate('+Math.round(x-(left?el.offsetWidth:0))+'px,'+Math.round(y-10)+'px)';
    }
  }
  function frame(time){
    if(playing && time-prev>52){
      clock+=(time-prev)*.001;prev=time;
      if(arm){
        $('first').value=Math.round(8+72*(1-Math.cos(clock*.85))/2);
        $('second').value=Math.round(70*(1-Math.cos(clock*1.25))/2);
      }else $('first').value=Math.floor(clock*circ.trace.length/5)%circ.trace.length;
      pose();
    }
    if(dirty){render();dirty=false;}
    if(sliceDirty&&(!playing||time-lastSlice>150)){drawSlice();sliceDirty=false;lastSlice=time;}
    requestAnimationFrame(frame);
  }
  window.addEventListener('hashchange',route);
  for(const id of ['first','second'])$(id).oninput=()=>{stop();pose();};
  $('play').onclick=()=>{
    if(playing){stop();sliceDirty=true;return;}
    playing=true;prev=performance.now();
    clock=arm?Math.acos(T.MathUtils.clamp(1-2*(+$('first').value-8)/72,-1,1))/.85:+$('first').value*5/circ.trace.length;
    $('play').textContent='暂停';$('play').setAttribute('aria-pressed','true');
  };
  $('marks').onclick=()=>{showMarks=!showMarks;$('marks').setAttribute('aria-pressed',String(showMarks));$('marks').textContent=showMarks?'隐藏固定点':'显示固定点';refreshVisibility();};
  $('region').onclick=()=>look(false);$('focus').onclick=()=>look(true);
  $('whole').onclick=()=>{
    focus=false;whole=true;const aim=model.labels.forearm;
    orbit.target.copy(aim);cam.position.copy(aim).addScaledVector(vec(-.4,-1,.06).normalize(),675);orbit.update();
  };
  $('reverse').onclick=()=>{cam.position.sub(orbit.target).applyAxisAngle(cam.up,Math.PI).add(orbit.target);orbit.update();};
  $('sliceOn').onchange=$('offset').oninput=()=>{sliceDirty=true;};
  orbit.addEventListener('change',()=>{dirty=true;});
  new ResizeObserver(()=>{dirty=true;}).observe(canvas.parentElement);
  route();$('status').hidden=true;frame(0);
}
start().catch(e=>{$('status').textContent='读取失败 · '+e.message;console.error(e);});
