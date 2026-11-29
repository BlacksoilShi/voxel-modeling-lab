import * as T from 'three';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';
import {loadTargets} from './range-assets.js';

const $=s=>document.querySelector(s), canvas=$('#game'), stage=$('#stage');
const renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:false});

renderer.setClearColor(0x28363a);
const scene=new T.Scene();
scene.fog=new T.FogExp2(0x29383b,.000125);
const camera=new T.OrthographicCamera(-1,1,1,-1,10,22000);
camera.up.set(0,0,1);
const controls=new OrbitControls(camera,canvas);
controls.zoomToCursor=true;controls.zoomSpeed=2.8;controls.minZoom=.62;controls.maxZoom=8;
controls.maxPolarAngle=Math.PI*.52;controls.minPolarAngle=.35;
const view={camera,rotation:new T.Matrix3(),pixels:new T.Vector2()};
const roots=[-1150,780], accents=[0x79d6c2,0xe3af70];
const raycaster=new T.Raycaster();
const effects=[],marks=[];
let assets,dirty=true,pair=true,brush='small',last=null,shots=0,hits=0,until=0,finished=false,lastClock=-1;
let voxelReport='等待命中',meshReport='等待命中';
const regions=['','躯干／头部','机械左臂','右臂','左腿','右腿'];
const sizes={small:[35,96],wide:[85,235]};
const sky=new T.HemisphereLight(0xf1fff7,0x4b5b60,1.65);scene.add(sky);
const key=new T.DirectionalLight(0xffe3ac,2.4);key.position.set(-2000,-3000,4800);scene.add(key);
const fill=new T.DirectionalLight(0x9edbdf,1.4);fill.position.set(2600,500,3600);scene.add(fill);
function simple(color){return new T.MeshStandardMaterial({color,roughness:.83});}
function slab(x,y,z,w,d,h,mat){
  const o=new T.Mesh(new T.BoxGeometry(w,d,h),mat);o.position.set(x,y,z);scene.add(o);return o;
}
const floorMat=simple(0x324346), steel=simple(0x35464a), rail=simple(0x263438);
slab(0,0,-135,17000,14000,100,floorMat);
const grid=new T.GridHelper(16000,80,0x506467,0x46585a);grid.rotation.x=Math.PI/2;grid.position.z=-82;scene.add(grid);
slab(0,2300,1670,14000,100,3600,simple(0x415153));
for(let x=-6800;x<=6800;x+=640){
  slab(x,2226,1600,10,10,3420,rail);
  slab(x+24,2213,820,3,7,1500,steel);
}
for(const z of [180,910,1640,2370,3100])slab(0,2220,z,14000,12,7,rail);
// Backlit measurement plates give the two targets a common height reference.
function measurementPlate(x,accent){
  const surface=document.createElement('canvas');surface.width=768;surface.height=960;
  const g=surface.getContext('2d');
  const field=g.createRadialGradient(385,440,10,385,440,690);
  field.addColorStop(0,'#45575a');field.addColorStop(.7,'#334448');field.addColorStop(1,'#29393c');
  g.fillStyle=field;g.fillRect(0,0,768,960);
  g.strokeStyle='#536165';g.lineWidth=2;g.strokeRect(14,14,740,932);
  for(let j=0;j<=20;j++){
    const y=890-j*40;
    g.fillStyle=j%5===0?accent:'#687a7c';
    g.fillRect(28,y,j%5===0?33:12,2);
    g.fillRect(740-(j%5===0?33:12),y,j%5===0?33:12,2);
    if(j%5===0){g.font='14px monospace';g.fillText((j/10).toFixed(1)+' m',71,y+4);}
  }
  for(const corner of [25,710]){
    g.fillStyle=accent;g.fillRect(corner,28,32,3);g.fillRect(corner,929,32,3);
  }
  const map=new T.CanvasTexture(surface);map.colorSpace=T.SRGBColorSpace;map.anisotropy=4;
  const plate=new T.Mesh(new T.PlaneGeometry(1810,2400),new T.MeshBasicMaterial({map,fog:false}));
  plate.position.set(x,2190,987.5);plate.rotation.x=Math.PI/2;scene.add(plate);
}
const floorZ=-37.5;
for(let n=0;n<2;n++){
  const x=roots[n]+240;
  measurementPlate(x,n===0?'#8bb8ac':'#cfad7e');
  const pad=new T.Mesh(new T.CylinderGeometry(840,861,44,80),simple(0x283639));pad.rotation.x=Math.PI/2;pad.scale.z=.70;pad.position.set(x,0,floorZ-23);scene.add(pad);
  const ring=new T.Mesh(new T.RingGeometry(815,822,100),new T.MeshBasicMaterial({color:accents[n],side:T.DoubleSide}));
  ring.scale.y=.70;ring.position.set(x,0,floorZ+.1);scene.add(ring);
  for(let k=-4;k<=4;k++)slab(x+k*88,-529,floorZ+1,3,16+(k%2===0?10:0),1,steel);
  slab(x,2199,2170,920,7,13,new T.MeshBasicMaterial({color:accents[n]}));
}
function home(){
  controls.target.set(100,0,920);camera.position.copy(controls.target).add(new T.Vector3(65,-6200,440));camera.zoom=1;
  camera.updateProjectionMatrix();controls.update();dirty=true;
}
function resize(){
  const w=stage.clientWidth,h=stage.clientHeight;
  const span=Math.max(2470,3900*h/w);
  camera.top=span/2;camera.bottom=-span/2;camera.right=span*w/h/2;camera.left=-camera.right;
  camera.updateProjectionMatrix();
  renderer.setPixelRatio(Math.min(2.5,2*devicePixelRatio,Math.sqrt(4800000/(w*h))));
  renderer.setSize(w,h,false);renderer.getDrawingBufferSize(view.pixels);dirty=true;
}
new ResizeObserver(resize).observe(stage);controls.addEventListener('change',()=>{dirty=true;});
home();resize();

function makeShot(origin,dir){return {origin,dir};}
function traceLocal(shot,side){
  if(side===0)return assets.sim.trace(shot.origin.toArray(),shot.dir.toArray());
  raycaster.set(shot.origin.clone().add(new T.Vector3(roots[1],0,0)),shot.dir);
  const hit=raycaster.intersectObjects(assets.colliders,false)[0];
  if(!hit)return null;
  return {distance:hit.distance,point:hit.point.clone().sub(assets.mesh.position).toArray(),normal:hit.face.normal.clone()};
}
function localShot(world,side){
  return makeShot(world.origin.clone().sub(new T.Vector3(roots[side],0,0)),world.direction.clone());
}
function localBox(shot){
  const sim=assets.sim;
  const lo=sim.lo.map(v=>v*sim.pitch),hi=sim.lo.map((v,k)=>(v+sim.size[k])*sim.pitch);
  return new T.Ray(shot.origin,shot.dir).intersectBox(new T.Box3(new T.Vector3(...lo),new T.Vector3(...hi)),new T.Vector3());
}
function aim(x,y){
  if(!assets||finished)return;
  const rect=canvas.getBoundingClientRect();
  raycaster.setFromCamera(new T.Vector2((x-rect.left)*2/rect.width-1,1-(y-rect.top)*2/rect.height),camera);
  const ray=raycaster.ray.clone(), candidates=[0,1].map(i=>localShot(ray,i));
  const traces=candidates.map((s,i)=>traceLocal(s,i));
  let side;
  if(traces[0]||traces[1])side=(traces[0]?.distance??Infinity)<=(traces[1]?.distance??Infinity)?0:1;
  else{
    const points=candidates.map(s=>localBox(s));
    if(!points[0]&&!points[1]){
      last=null;$('#repeat').disabled=$('#probe').disabled=true;
      shots++;updateScore();$('#flash').textContent='脱靶';return;
    }
    side=(points[0]?.distanceTo(candidates[0].origin)??Infinity)<=(points[1]?.distanceTo(candidates[1].origin)??Infinity)?0:1;
  }
  last={shot:candidates[side],side};$('#repeat').disabled=false;$('#probe').disabled=false;
  fire();
}
const bead=new T.BoxGeometry(1,1,1);
const sparkMaterials=[0xffda8b,0x75ddcc,0xc7d5c6].map(color=>new T.MeshBasicMaterial({color}));
function pulse(hit,dir,side){
  const p=new T.Vector3(...hit.point);p.x+=roots[side];
  const line=new T.Line(new T.BufferGeometry().setFromPoints([p.clone().addScaledVector(dir,-450),p]),new T.LineBasicMaterial({color:accents[side],transparent:true}));
  scene.add(line);effects.push({o:line,ttl:.13,life:.13,line:true});
  for(let i=0;i<15;i++){
    const cube=new T.Mesh(bead,sparkMaterials[i%3]);cube.scale.setScalar(3+Math.random()*8);cube.position.copy(p);scene.add(cube);
    const v=new T.Vector3(Math.random()-.5,Math.random()-.5,Math.random()*.85).multiplyScalar(580).addScaledVector(dir,-200);
    effects.push({o:cube,v,ttl:.28+Math.random()*.27});
  }
}
const markMaterial=new T.MeshBasicMaterial({color:0x302d29,side:T.DoubleSide,polygonOffset:true,polygonOffsetFactor:-3,polygonOffsetUnits:-3});
const markGeo=new T.CircleGeometry(1,16);
function decal(hit,dir){
  const normal=hit.normal.clone().normalize();if(normal.dot(dir)>0)normal.negate();
  const mark=new T.Mesh(markGeo,markMaterial);
  mark.position.set(...hit.point).addScaledVector(normal,.9);mark.scale.setScalar(brush==='wide'?23:13);
  mark.quaternion.setFromUnitVectors(new T.Vector3(0,0,1),normal);assets.mesh.add(mark);marks.push(mark);
  if(marks.length>160)assets.mesh.remove(marks.shift());
}
function readouts(){
  const b=[...assets.sim.bodies.values()].filter(body=>body.id!==1);
  $('#voxelRead').textContent=voxelReport+' · 累计缺失 '+assets.sim.removed+' 格 · 游离块 '+b.length;
  $('#meshRead').textContent=meshReport+' · 表面完整 · 弹痕 '+marks.length;
}
function showProbe(shot,side,hit){
  const bounds=assets.sim;
  const mid=new T.Vector3(...bounds.size.map((n,k)=>(bounds.lo[k]+n*.5)*bounds.pitch));
  const reach=bounds.size.reduce((sum,n,k)=>sum+Math.abs(shot.dir.getComponent(k))*n*bounds.pitch*.5,0);
  const t=mid.sub(shot.origin).dot(shot.dir);
  const origin=shot.origin.clone();origin.x+=roots[side];
  const start=origin.clone().addScaledVector(shot.dir,t-reach-100);
  const end=origin.clone().addScaledVector(shot.dir,hit?.distance??(t+reach+100));
  const color=hit?0xeeb16c:0x79e2c6;
  const line=new T.Line(new T.BufferGeometry().setFromPoints([start,end]),new T.LineBasicMaterial({color,transparent:true}));
  const ring=new T.Mesh(new T.RingGeometry(16,21,24),new T.MeshBasicMaterial({color,side:T.DoubleSide,transparent:true,depthTest:false}));
  ring.position.copy(end);ring.quaternion.copy(camera.quaternion);ring.renderOrder=2;
  for(const o of [line,ring]){scene.add(o);effects.push({o,line:true,ttl:.8,life:.8});}
}
function runShot(probe){
  if(!last||(!probe&&finished))return;
  const {shot,side}=last;
  let contact=false,newlyFree='';
  const notes=[];
  for(const i of pair?[0,1]:[side]){
    const h=traceLocal(shot,i);
    let note;
    if(probe){
      showProbe(shot,i,h);
      note=h?'仍阻挡'+(i===0&&h.body!==1?' · 命中游离块':''):'弹道畅通';
    }else if(h){
      contact=true;
      if(i===0){
        const [r,d]=sizes[brush],result=assets.sim.strike(h,shot.dir.toArray(),r,d);
        assets.rebuildCuts();assets.sync();if(result.detached)newlyFree=result.detachedRegions.map(i=>regions[i]).join('、')+'局部脱落 '+result.detached+' 块';
        const after=traceLocal(shot,0);
        note='本发 −'+result.removed.length+' 格 · '+(after?'后方仍阻挡':'已打通');
      }else{decal(h,shot.dir);note='命中 · 碰撞仍阻挡';}
      pulse(h,shot.dir,i);
    }else note='弹道畅通';
    if(i===0)voxelReport=note;else meshReport=note;
    notes.push((i===0?'A ':'B ')+note);
  }
  if(!probe){shots++;if(contact)hits++;updateScore();}
  $('#flash').textContent=(probe?'探测　':'')+notes.join('　／　')+(newlyFree?'　'+newlyFree:'');
  readouts();dirty=true;
}
function fire(){runShot(false);}
function updateScore(){
  $('#score').textContent=shots+' 发 · '+hits+' 命中'+(shots?' · '+Math.round(100*hits/shots)+'%':'');
}
function reset(){
  if(!assets)return;
  until=0;finished=false;lastClock=-1;$('#challenge').textContent='▷ 30 秒计分';
  assets.sim.reset();assets.rebuildCuts();assets.sync();
  for(const m of marks)assets.mesh.remove(m);marks.length=0;
  for(const e of effects){scene.remove(e.o);if(e.line){e.o.geometry.dispose();e.o.material.dispose();}}effects.length=0;
  last=null;shots=hits=0;voxelReport=meshReport='等待命中';$('#repeat').disabled=$('#probe').disabled=true;
  $('#flash').textContent='靶场就绪';readouts();updateScore();home();
}
$('#reset').onclick=reset;$('#repeat').onclick=fire;$('#probe').onclick=()=>runShot(true);
$('#challenge').onclick=()=>{
  if(!assets)return;
  if(until){until=0;finished=false;$('#challenge').textContent='▷ 30 秒计分';$('#flash').textContent='已返回自由练习';return;}
  reset();until=performance.now()+30000;$('#flash').textContent='计分开始';
};
function select(group,button){for(const el of group.querySelectorAll('button'))el.setAttribute('aria-pressed',String(el===button));}
$('#firemode').onclick=e=>{if(e.target.dataset.pair!==undefined){pair=e.target.dataset.pair==='1';select(e.currentTarget,e.target);}};
$('#brush').onclick=e=>{if(e.target.dataset.size){brush=e.target.dataset.size;select(e.currentTarget,e.target);}};
let down=null;
canvas.addEventListener('pointerdown',e=>{if(e.button!==0||!e.isPrimary){down=null;return;}down={x:e.clientX,y:e.clientY};});
canvas.addEventListener('pointermove',e=>{if(down&&Math.hypot(e.clientX-down.x,e.clientY-down.y)>5)down=null;});
canvas.addEventListener('pointercancel',()=>{down=null;});
canvas.addEventListener('pointerup',e=>{if(down&&e.button===0&&e.isPrimary)aim(e.clientX,e.clientY);down=null;});
function labels(){
  [$('#tag-v'),$('#tag-m')].forEach((el,i)=>{
    const p=new T.Vector3(roots[i]+160,0,1935).project(camera);
    el.style.left=(p.x*.5+.5)*100+'%';el.style.top=(-p.y*.5+.5)*100+'%';
    el.hidden=Math.abs(p.x)>.96||Math.abs(p.y)>.95;
  });
}
let previous=performance.now();
function tick(now){
  requestAnimationFrame(tick);const dt=Math.min(.05,(now-previous)/1000);previous=now;
  if(assets&&assets.sim.advance(dt)){assets.sync();dirty=true;}
  for(let i=effects.length-1;i>=0;i--){
    const e=effects[i];e.ttl-=dt;dirty=true;
    if(e.ttl<=0){scene.remove(e.o);effects.splice(i,1);if(e.line){e.o.geometry.dispose();e.o.material.dispose();}continue;}
    if(e.line)e.o.material.opacity=e.ttl/e.life;
    else{e.v.z-=1000*dt;e.o.position.addScaledVector(e.v,dt);}
  }
  if(until){
    const sec=Math.max(0,Math.ceil((until-now)/1000));if(sec!==lastClock){lastClock=sec;$('#challenge').textContent=sec+' s · 结束';}
    if(!sec){until=0;finished=true;$('#challenge').textContent='▷ 再来一轮';$('#flash').textContent='计分结束 · '+hits+' / '+shots+' 命中';}
  }
  if(dirty){camera.updateMatrixWorld();view.rotation.setFromMatrix4(camera.matrixWorld);renderer.render(scene,camera);labels();dirty=false;}
}
requestAnimationFrame(tick);
let loaded=0;
loadTargets(view,()=>{$('#flash').textContent='装载角色层 '+(++loaded)+' / 12';}).then(result=>{
  assets=result;assets.voxel.position.x=roots[0];assets.mesh.position.x=roots[1];
  scene.add(assets.voxel,assets.mesh);scene.updateMatrixWorld(true);reset();stage.dataset.ready='1';
}).catch(e=>{$('#flash').textContent='装载失败 · '+e.message;console.error(e);});
