import * as T from 'three';
import {vertex, fragment, lighting, resolveFragment} from './voxel-surface.js';
import { updateCloseView } from './close-voxels.js';
import { mechanicalEdges } from './mechanical-edges.js';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';
const $=s=>document.querySelector(s),stage=$('#stage'),canvas=$('canvas'),status=$('#status');
const labels={skin:'原作皮肤与口腔',eyes:'眼球与眼角',strands:'头发眉毛胡须',lashes:'睫毛',hat:'帽子',jacket:'外套与护肩',sweater:'毛衣',pants:'裤子与护膝',boots:'靴子',glove:'手套',satchel:'挎包与工具',mechanical:'机械左臂',underbody:'衣下补建皮肤',bone:'配准骨架',hairbase:'毛发预览壳'};
const defaults=Object.keys(labels).filter(k=>!['bone','underbody','hairbase'].includes(k));
const selected=new Set(defaults),cache=new Map(),buffers=new Map();
const renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:true});renderer.setPixelRatio(Math.min(devicePixelRatio,2));
const camera=new T.OrthographicCamera(-1,1,1,-1,1,15000);camera.up.set(0,0,1);
const scene=new T.Scene(),control=new OrbitControls(camera,canvas);control.zoomToCursor=true;
const nearestSpan=2, farthestSpan=8000;
const spanLabel=document.querySelector('#span');
const wheelBefore=new T.Vector3(),wheelAfter=new T.Vector3();
// Normalise line-wheel, pixel-trackpad and browser pinch deltas in CSS pixels.
canvas.addEventListener('wheel',event=>{
 if(!control.enabled || !control.enableZoom || !event.deltaY)return;
 event.preventDefault();event.stopImmediatePropagation();
 const rect=canvas.getBoundingClientRect();
 const unit=event.deltaMode===1?16:event.deltaMode===2?rect.height:1;
 const delta=T.MathUtils.clamp(event.deltaY*unit*(event.ctrlKey?4:1),-640,640);
 const zoom=T.MathUtils.clamp(camera.zoom*Math.exp(-delta*.0024),control.minZoom,control.maxZoom);
 if(zoom===camera.zoom)return;
 const x=2*(event.clientX-rect.left)/rect.width-1,y=1-2*(event.clientY-rect.top)/rect.height;
 wheelBefore.set(x,y,0).unproject(camera);
 camera.zoom=zoom;camera.updateProjectionMatrix();
 wheelAfter.set(x,y,0).unproject(camera);
 wheelBefore.sub(wheelAfter);
 camera.position.add(wheelBefore);control.target.add(wheelBefore);control.update();render();
 if(model&&!motion&&!$('#test').value&&lastLod!==lod())refresh();
},{capture:true,passive:false});
scene.add(new T.HemisphereLight(0xfff5e8,0xb6c4d4,1.8));
const sun=new T.DirectionalLight(0xffe9cb,2);sun.position.set(-1100,-1800,2400);scene.add(sun);
const rim=new T.DirectionalLight(0xc9e8ff,1);rim.position.set(800,900,1200);scene.add(rim);
let model,tests,mode='voxel',base=2000,serial=0,motion,playing=false,frame=0,scheduled=false,lastLod='',testSerial=0;
const viewport=new T.Vector2(),camRot=new T.Matrix3();
// A depth-only contact shadow makes the shirt collar, beard and overlapping
// hardware read at game scale. The neighbouring depths are in millimetres.
const surfaceTarget=new T.WebGLRenderTarget(1,1,{depthBuffer:true,minFilter:T.NearestFilter,magFilter:T.NearestFilter});
surfaceTarget.depthTexture=new T.DepthTexture(1,1,T.UnsignedIntType);
const screen=new T.Scene(),screenCamera=new T.Camera();
const post=new T.ShaderMaterial({depthTest:false,depthWrite:false,transparent:true,
 uniforms:{frame:{value:surfaceTarget.texture},depth:{value:surfaceTarget.depthTexture},viewport:{value:viewport},mmPerPixel:{value:1},aaMode:{value:0}},
 vertexShader:`varying vec2 tc;void main(){tc=uv;gl_Position=vec4(position.xy,0.,1.);}`,
 fragmentShader:resolveFragment});
screen.add(new T.Mesh(new T.PlaneGeometry(2,2),post));
// Read one depth sample only on a deliberate focus gesture, including the true
// voxel intersection depth. Move the orbit pivot onto the clicked surface.
const pickTarget=new T.WebGLRenderTarget(1,1,{depthBuffer:false});
const pickScene=new T.Scene(),pickPixel=new Uint8Array(4);
const pickDepth=new T.ShaderMaterial({
 depthTest:false,depthWrite:false,
 uniforms:{depth:{value:surfaceTarget.depthTexture},point:{value:new T.Vector2()}},
 vertexShader:'void main(){gl_Position=vec4(position.xy,0.,1.);}',
 fragmentShader:`uniform sampler2D depth;uniform vec2 point;void main(){
   float q=min(16777215.,floor(texture2D(depth,point).r*16777215.+.5));
   gl_FragColor=vec4(floor(q/65536.),mod(floor(q/256.),256.),mod(q,256.),255.)/255.;
 }`
});
pickScene.add(new T.Mesh(screen.children[0].geometry,pickDepth));
canvas.addEventListener('dblclick',e=>{
 if(motion || scheduled || !model)return;
 const rect=canvas.getBoundingClientRect();
 const uv=pickDepth.uniforms.point.value.set((e.clientX-rect.left)/rect.width,1-(e.clientY-rect.top)/rect.height);
 renderer.setRenderTarget(pickTarget);renderer.render(pickScene,screenCamera);
 renderer.readRenderTargetPixels(pickTarget,0,0,1,1,pickPixel);renderer.setRenderTarget(null);
 const depth=(65536*pickPixel[0]+256*pickPixel[1]+pickPixel[2])/16777215;
 if(depth>=1)return;
 const hit=new T.Vector3(2*uv.x-1,2*uv.y-1,2*depth-1).unproject(camera);
 const offset=camera.position.clone().sub(control.target);
 control.target.copy(hit);camera.position.copy(hit).add(offset);control.update();render();
});
function render(){if(scheduled)return;scheduled=true;requestAnimationFrame(()=>{
 scheduled=false;camera.updateMatrixWorld();
 const span=base/camera.zoom;
 spanLabel.textContent='视野高度 '+(span<10?span.toFixed(1):Math.round(span))+' mm';camRot.setFromMatrix4(camera.matrixWorld);
 if(motion){renderer.setRenderTarget(null);renderer.render(scene,camera);return;}
 for(const obj of scene.children)if(obj.visible&&obj.isPoints)updateCloseView(obj,camera,viewport,maxPointSize);
 post.uniforms.mmPerPixel.value=base/(camera.zoom*viewport.y);
 renderer.setRenderTarget(surfaceTarget);renderer.render(scene,camera);renderer.setRenderTarget(null);renderer.render(screen,screenCamera);
});}
const displaySize=new T.Vector2();
const gl=renderer.getContext();
const maxPointSize=gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE)[1];
const targetLimit=Math.min(renderer.capabilities.maxTextureSize,gl.getParameter(gl.MAX_RENDERBUFFER_SIZE));
function size(){
 const w=stage.clientWidth,h=stage.clientHeight;
 if(!w||!h)return;
 renderer.setSize(w,h,false);
 renderer.getDrawingBufferSize(displaySize);
 const enabled=$('#aa').checked;
 const fourSamples=enabled && 4*displaySize.width*displaySize.height<=12000000 &&
                   2*Math.max(displaySize.width,displaySize.height)<=targetLimit;
 viewport.copy(displaySize).multiplyScalar(fourSamples?2:1);
 surfaceTarget.setSize(viewport.x,viewport.y);
 post.uniforms.aaMode.value=fourSamples?2:enabled?1:0;
 camera.left=-base*w/h/2;camera.right=-camera.left;camera.top=base/2;camera.bottom=-base/2;
 camera.updateProjectionMatrix();render();
}
function cameraAt(center,span,direction){base=span;control.minZoom=span/farthestSpan;control.maxZoom=span/nearestSpan;camera.zoom=1;control.target.fromArray(center);camera.position.copy(control.target).add(new T.Vector3(...direction).normalize().multiplyScalar(4300));size();control.update();}
function setView(v){const presets={body:[[180,0,920],2020,[.18,-1,.10]],face:[[0,-45,1660],370,[.32,-1,.08]],profile:[[0,-42,1660],370,[1,.06,.03]],nape:[[0,-40,1650],390,[.32,1,.1]],back:[[180,0,920],2020,[-.24,1,.13]],hydraulics:[[510,-15,1497],177,[-.08,-1,.38]],hand:[[820,-5,1490],420,[.45,-1,.53]]};cameraAt(...presets[v]);}
function lod(){return !$('#fine').checked && base/camera.zoom>690?'lod':'fine';}
control.addEventListener('change',()=>{render();if(model&&!motion&&!$('#test').value&&lastLod!==lod())refresh();});
new ResizeObserver(size).observe(stage);
async function json(name){const r=await fetch('data/'+name+'.json');if(!r.ok)throw Error(name+' '+r.status);return r.json();}
function bytes(key){if(!buffers.has(key))buffers.set(key,(async()=>{const r=await fetch('data/'+key+'.gz');if(!r.ok)throw Error(key+' '+r.status);return new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();})());return buffers.get(key);}
function geom(v,c){const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(v,3));g.setAttribute('color',new T.BufferAttribute(c,3,true));return g;}
async function object(group,level,source){
 const key=(source?'mesh':level)+group;if(cache.has(key))return cache.get(key);
 const promise=(async()=>{const parts=model.parts.filter(p=>p.group===group);let obj;
 if(!source){
 const coarse=level==='lod',pitch=coarse?model.lodPitch:model.pitch[group],buf=await bytes(group+(coarse?'-lod':'')),dv=new DataView(buf),n=buf.byteLength/12;
 const v=new Int16Array(n*3),c=new Uint8Array(n*3),norm=new Int8Array(n*3);
 for(let i=0;i<n;i++)for(let j=0;j<3;j++){v[3*i+j]=dv.getInt16(12*i+2*j,true);c[3*i+j]=dv.getUint8(12*i+6+j);norm[3*i+j]=dv.getInt8(12*i+9+j);}
 const geo=new T.BufferGeometry();geo.setAttribute('position',new T.BufferAttribute(v,3));geo.setAttribute('ink',new T.BufferAttribute(c,3,true));geo.setAttribute('surface',new T.BufferAttribute(norm,3,true));
 const hasPlane=parts.every(p=>'meshOffset' in p);
 if(hasPlane){
   const codes=new Int8Array(await bytes(group+(coarse?'-lod':'')+'-planes'));
   if(codes.length!==3*n)throw Error('表面数据与体素数量不符 '+group);
   geo.setAttribute('planeCode',new T.BufferAttribute(codes,3));
 }
 const defines=hasPlane?{LOCAL_PLANE:1}:{};
 if(group==='mechanical'){
   const fields=new Int8Array(await bytes('mechanical'+(coarse?'-lod':'')+'-field'));
   if(fields.length!==32*n)throw Error('机械表面数据与体素数量不符');
   const packed=new T.InterleavedBuffer(fields,32);
   const styles=[['distanceLower',4,0],['distanceUpper',4,4],['normalA',4,8],['normalB',4,12],
                 ['normalC',4,16],['colourA',4,20],['colourB',4,24],['colourC',4,28]];
   for(const [name,width,offset] of styles)geo.setAttribute(name,new T.InterleavedBufferAttribute(packed,width,offset,false));
   defines.MECHANICAL_FIELD=1;
   if(!coarse)defines.BOUNDED_EDGES=1;
 }
 const mat=new T.ShaderMaterial({defines,vertexShader:vertex,fragmentShader:fragment,uniforms:{reconstruct:{value:$('#aa').checked},pitch:{value:pitch},camRot:{value:camRot},viewport:{value:viewport},proj:{value:camera.projectionMatrix},block:{value:.025},fiber:{value:['strands','lashes'].includes(group)?1:0},gloss:{value:group==='eyes'?.80:group==='mechanical'?.21:.025}}});
 obj=new T.Points(geo,mat);
 if(defines.BOUNDED_EDGES){
   obj.userData.edges=mechanicalEdges(await bytes('mechanical-edges'),v,parts,pitch,camRot);
   obj.add(obj.userData.edges);
   buffers.delete('mechanical-edges');
 }
 obj.userData.ranges=Object.fromEntries(parts.map(p=>[p.id,[coarse?p.lodOffset:p.offset,coarse?p.lodCount:p.count]]));
 }else{
 const buf=await bytes('mesh'),dv=new DataView(buf),nv=parts.reduce((n,p)=>n+p.vertices,0),nf=parts.reduce((n,p)=>n+p.triangles,0);
 const v=new Float32Array(nv*3),c=new Uint8Array(nv*3),ix=new Uint32Array(nf*3);let vi=0,fi=0;const ranges={};
 for(const p of parts){const o=p.meshOffset,n=p.vertices;for(let j=0;j<3*n;j++){v[vi*3+j]=dv.getInt16(o+2*j,true)/10;c[vi*3+j]=dv.getUint8(o+6*n+j);}
 for(let j=0;j<3*p.triangles;j++)ix[fi+j]=vi+dv.getUint32(o+9*n+4*j,true);
 ranges[p.id]=[fi,3*p.triangles];vi+=n;fi+=3*p.triangles;}
 const geo=geom(v,c);geo.setIndex(new T.BufferAttribute(ix,1));geo.computeVertexNormals();
 const material=new T.ShaderMaterial({side:T.DoubleSide,vertexColors:true,
  uniforms:{camRot:{value:camRot},gloss:{value:group==='eyes'?.80:group==='mechanical'?.21:.025}},
  vertexShader:`varying vec3 rgb;varying vec3 norm;void main(){rgb=color;norm=mat3(modelMatrix)*normal;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
  fragmentShader:`uniform mat3 camRot;uniform float gloss;varying vec3 rgb;varying vec3 norm;void main(){vec3 n=normalize(norm);vec3 albedo=rgb;${lighting}}`});
 obj=new T.Mesh(geo,material);obj.userData.ranges=ranges;
 }
 obj.visible=false;obj.frustumCulled=false;obj.userData.group=group;scene.add(obj);return obj;})();cache.set(key,promise);return promise;
}
async function refresh(){
 if(!model||$('#test').value)return;const ticket=++serial,level=lod();lastLod=level;status.textContent='载入几何…';
 try{const id=$('#part').value,part=model.parts.find(p=>p.id===id),groups=part?[part.group]:Array.from(selected);
 const objs=await Promise.all(groups.map(g=>object(g,level,mode==='mesh'&&!['strands','lashes','bone','underbody'].includes(g))));
 if(ticket!==serial)return;for(const o of scene.children)if(o.userData.group)o.visible=false;
 let count=0;for(const o of objs){o.visible=true;const range=id?o.userData.ranges[id]:[0,Infinity];o.geometry.setDrawRange(...range);if(o.material.uniforms?.block){o.material.uniforms.block.value=$('#block').checked?1:.025;o.material.uniforms.reconstruct.value=$('#aa').checked;}
 const edges=o.userData.edges;
 if(edges){edges.visible=$('#aa').checked&&!$('#block').checked;edges.geometry.setDrawRange(...(id?edges.userData.ranges[id]:[0,Infinity]));}
 if(o.isPoints)count+=id?range[1]:o.geometry.attributes.position.count;}
 status.textContent=(mode==='mesh'?'源网格 · 毛发曲线与图谱层沿用体素':(level==='lod'?'全身体素 · 2.5 mm 预览':'精细体素 · 按部位 0.22–2.5 mm'))+'　'+(count?(count/10000).toFixed(1)+' 万格　':'')+'拖动旋转 · 指向细节滚轮缩放 · 双击设旋转中心';render();}catch(e){status.textContent='载入失败 '+e.message;console.error(e);}
}
function checkLayers(){for(const b of document.querySelectorAll('#layers input'))b.checked=selected.has(b.value);}
function setMode(m){mode=m;document.querySelectorAll('[data-mode]').forEach(b=>b.classList.toggle('on',b.dataset.mode===m));refresh();}
function leave(){if($('#test').value){$('#test').value='';switchTest();}}
function reset(){leave();selected.clear();defaults.forEach(k=>selected.add(k));checkLayers();$('#part').value='';setView('body');refresh();}
async function switchTest(){
 const token=++testSerial;playing=false;$('#play').textContent='播放';const key=$('#test').value;$('#testPanel').hidden=!key;++serial;
 if(motion){scene.remove(motion.root);motion.root.traverse(o=>{o.geometry?.dispose();o.material?.dispose();});motion=null;}
 if(!key){setView('body');refresh();return;}
 for(const o of scene.children)if(o.userData.group)o.visible=false;
 const r=tests.cases.find(c=>c.id===key);status.textContent='载入碰撞回放…';
 const buf=await bytes('motion-'+key);if(token!==testSerial)return;
 const dv=new DataView(buf);let off=0;function coords(n){let v=new Float32Array(n*3);for(let i=0;i<v.length;i++,off+=2)v[i]=dv.getInt16(off,true)/10;return v;}
 const pos=coords(r.vertices),ix=new Uint32Array(3*r.triangles);for(let i=0;i<ix.length;i++,off+=4)ix[i]=dv.getUint32(off,true);
 const target=new T.BufferGeometry();target.setAttribute('position',new T.BufferAttribute(pos,3));target.setIndex(new T.BufferAttribute(ix,1));target.computeVertexNormals();
 const root=new T.Group();root.add(new T.Mesh(target,new T.MeshStandardMaterial({color:0x69747b,side:T.DoubleSide,transparent:true,opacity:.48,depthWrite:false})));
 const all=new Float32Array(61*r.samples*3);for(let i=0;i<all.length;i++,off+=4)all[i]=dv.getFloat32(off,true);
 const hits=new Uint8Array(buf,off);const proxies=await Promise.all([2,4].map(async step=>new Uint8Array(await bytes('proxy-'+key+'-'+step))));
 if(token!==testSerial)return;
 const points=geom(new Float32Array(r.samples*3),new Uint8Array(r.samples*3));
 const cloud=new T.Points(points,new T.PointsMaterial({size:4,vertexColors:true,sizeAttenuation:false}));cloud.frustumCulled=false;root.add(cloud);scene.add(root);
 motion={root,r,points,all,hits,proxies};cameraAt(...({jaw:[[0,-35,1580],330,[.66,-1,.3]],elbow:[[-323,-10,1120],520,[.8,-1,.42]],arm:[[240,0,1230],1200,[.14,-1,.13]]}[key]));
 drawFrame(0);
}
function drawFrame(f){if(!motion)return;frame=f;$('#frame').value=f;const {r,points,all,hits}=motion,n=r.samples;
 points.attributes.position.array.set(all.subarray(f*n*3,(f+1)*n*3));const colors=[[106,212,208],[255,77,71],[200,108,237],[255,189,74]];
 const step=+$('#grid').value,grid=r.grid[step],field=motion.proxies[step===2?0:1];let detected=0;
 for(let i=0;i<n;i++){
   const j=(f*n+i)*3,v=[0,1,2].map(k=>(all[j+k]-grid.origin[k])/step),ix=v.map(Math.floor);
   let d=255;
   if(ix.every((a,k)=>a>=0&&a+1<grid.shape[k])){
     d=0;const t=v.map((a,k)=>a-ix[k]);
     for(let x=0;x<2;x++)for(let y=0;y<2;y++)for(let z=0;z<2;z++){
       const index=((ix[0]+x)*grid.shape[1]+ix[1]+y)*grid.shape[2]+ix[2]+z;
       d+=field[index]*(x?t[0]:1-t[0])*(y?t[1]:1-t[1])*(z?t[2]:1-t[2]);
     }
   }
   const contact=d<3*grid.unitsPerMm;detected+=Number(contact);
   points.attributes.color.array.set(colors[(hits[f*n+i]&1)+2*Number(contact)],i*3);
 }
 points.attributes.position.needsUpdate=points.attributes.color.needsUpdate=true;
 $('#stat').textContent='第 '+(f+1)+' / 61 帧　网格 '+r.mesh.contacts[f]+' 点 · '+step+' mm 体素 '+detected+' 点';
 status.textContent=r.name+' · 3 mm 接触壳　'+(f/30).toFixed(2)+' s';render();
}
$('#play').onclick=()=>{playing=!playing;$('#play').textContent=playing?'暂停':'播放';if(playing){let prev=performance.now();function tick(now){if(!playing)return;if(now-prev>=1000/30){drawFrame((frame+1)%61);prev=now;}requestAnimationFrame(tick);}requestAnimationFrame(tick);}};
$('#grid').onchange=()=>drawFrame(frame);$('#frame').oninput=e=>drawFrame(+e.target.value);$('#test').onchange=switchTest;
$('#views').onclick=e=>{if(e.target.dataset.view){leave();setView(e.target.dataset.view);refresh();}};
$('#mode').onclick=e=>{if(e.target.dataset.mode){leave();setMode(e.target.dataset.mode);}};
$('#aa').onchange=()=>{size();refresh();};$('#fine').onchange=refresh;$('#block').onchange=refresh;$('#part').onchange=()=>{leave();refresh();};$('#reset').onclick=reset;
$('#bones').onclick=()=>{leave();selected.clear();selected.add('bone');checkLayers();$('#part').value='';setView('body');refresh();};
async function init(){[model,tests]=await Promise.all([json('model'),json('contacts')]);for(const [g,label] of Object.entries(labels)){
 const l=document.createElement('label'),b=document.createElement('input');b.type='checkbox';b.value=g;b.checked=selected.has(g);b.onchange=()=>{leave();b.checked?selected.add(g):selected.delete(g);$('#part').value='';refresh();};l.append(b,label);$('#layers').append(l);
 const opt=document.createElement('optgroup');opt.label=label;for(const p of model.parts.filter(p=>p.group===g)){opt.append(new Option(p.name.replace(/^GEO-(einar_)?/,''),p.id));}$('#part').append(opt);}
 for(const c of tests.cases)$('#test').add(new Option(c.name,c.id));
 const q=new URLSearchParams(location.search);setView(['face','profile','nape','back','hand','hydraulics'].includes(q.get('view'))?q.get('view'):'body');setMode('voxel');
 if(q.get('view')==='bones')$('#bones').click();if(tests.cases.some(c=>c.id===q.get('test'))){$('#test').value=q.get('test');await switchTest();}
}
init().catch(e=>{status.textContent='无法载入 '+e.message;console.error(e);});
