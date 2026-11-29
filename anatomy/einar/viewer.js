import * as T from 'three';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';
const $=s=>document.querySelector(s),stage=$('#stage'),canvas=$('canvas'),status=$('#status');
const labels={skin:'原作皮肤与口腔',eyes:'眼球与眼角',strands:'头发眉毛胡须',lashes:'睫毛',hat:'帽子',jacket:'外套与护肩',sweater:'毛衣',pants:'裤子与护膝',boots:'靴子',glove:'手套',satchel:'挎包与工具',mechanical:'机械左臂',underbody:'衣下补建皮肤',bone:'配准骨架',hairbase:'毛发预览壳'};
const defaults=Object.keys(labels).filter(k=>!['bone','underbody','hairbase'].includes(k));
const selected=new Set(defaults),cache=new Map(),buffers=new Map();
const renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:true});renderer.setPixelRatio(Math.min(devicePixelRatio,2));
const camera=new T.OrthographicCamera(-1,1,1,-1,1,15000);camera.up.set(0,0,1);
const scene=new T.Scene(),control=new OrbitControls(camera,canvas);control.minZoom=.35;control.maxZoom=35;
scene.add(new T.HemisphereLight(0xfff5e8,0xb6c4d4,1.8));
const sun=new T.DirectionalLight(0xffe9cb,2);sun.position.set(-1100,-1800,2400);scene.add(sun);
const rim=new T.DirectionalLight(0xc9e8ff,1);rim.position.set(800,900,1200);scene.add(rim);
let model,tests,mode='voxel',base=2000,serial=0,motion,playing=false,frame=0,scheduled=false,lastLod='',testSerial=0;
const viewport=new T.Vector2(),camRot=new T.Matrix3();
const vertex=`uniform float pitch;uniform vec2 viewport;attribute vec3 ink;attribute vec3 surface;varying vec3 rgb;varying vec3 normalW;varying vec3 centerView;varying vec2 pixelCenter;
void main(){centerView=(viewMatrix*vec4((position+.5)*pitch,1.)).xyz; gl_Position=projectionMatrix*vec4(centerView,1.);pixelCenter=(.5*gl_Position.xy+.5)*viewport;gl_PointSize=max(2.,ceil(1.733*pitch*projectionMatrix[1][1]*viewport.y*.5)+2.);rgb=ink;normalW=surface;}`;
const lighting=`vec3 key=normalize(vec3(-.52,-.78,.85));float k=max(0.,dot(n,key));float sky=.22*(n.z*.5+.5);float rim=.32*max(0.,dot(n,normalize(vec3(.6,.8,.55))));vec3 halfDir=normalize(key+camRot[2]);float spec=pow(max(0.,dot(n,halfDir)),44.);gl_FragColor=vec4(rgb*pow(vec3(.31+sky+.98*k+rim),vec3(.45))+gloss*spec,1.);`;
const fragment=`uniform float pitch;uniform float block;uniform float fiber;uniform float gloss;uniform vec2 viewport;uniform mat3 camRot;uniform mat4 proj;varying vec3 rgb;varying vec3 normalW;varying vec3 centerView;varying vec2 pixelCenter;
void main(){vec2 scale=2./(vec2(proj[0][0],proj[1][1])*viewport);vec3 origin=camRot*vec3((gl_FragCoord.xy-pixelCenter)*scale,0.);vec3 ray=-camRot[2];vec3 inv=1./(ray+vec3(1.e-8));vec3 a=(-vec3(pitch*.5)-origin)*inv,b=(vec3(pitch*.5)-origin)*inv;vec3 lo=min(a,b),hi=max(a,b);float t=max(lo.x,max(lo.y,lo.z));if(t>min(hi.x,min(hi.y,hi.z)))discard;vec4 clip=proj*vec4(centerView.xy,centerView.z-t,1.);gl_FragDepth=.5*clip.z+.5;
vec3 cube=lo.x>max(lo.y,lo.z)?vec3(-sign(ray.x),0,0):(lo.y>lo.z?vec3(0,-sign(ray.y),0):vec3(0,0,-sign(ray.z)));vec3 strand=normalize(normalW+vec3(.0001));vec3 n=normalize(mix(strand,cube,block));
if(fiber>.5 && block<.99){
 vec3 v=camRot[2];vec3 radial=normalize(v-strand*dot(strand,v)+vec3(.0001));
 vec3 keyDir=normalize(vec3(-.52,-.78,.85));float highlights=pow(max(0.,1.-abs(dot(strand,normalize(keyDir+v)))),10.);
 gl_FragColor=vec4(rgb*(.66+.42*max(0.,dot(radial,keyDir)))+vec3(.085)*highlights,1.);return;
}${lighting}}`;
// A depth-only contact shadow makes the shirt collar, beard and overlapping
// hardware read at game scale. The neighbouring depths are in millimetres.
const surfaceTarget=new T.WebGLRenderTarget(1,1,{depthBuffer:true});
surfaceTarget.depthTexture=new T.DepthTexture(1,1,T.UnsignedIntType);
const screen=new T.Scene(),screenCamera=new T.Camera();
const post=new T.ShaderMaterial({depthTest:false,depthWrite:false,transparent:true,
 uniforms:{frame:{value:surfaceTarget.texture},depth:{value:surfaceTarget.depthTexture},viewport:{value:viewport},mmPerPixel:{value:1}},
 vertexShader:`varying vec2 tc;void main(){tc=uv;gl_Position=vec4(position.xy,0.,1.);}`,
 fragmentShader:`uniform sampler2D frame;uniform sampler2D depth;uniform vec2 viewport;uniform float mmPerPixel;varying vec2 tc;
 void main(){vec4 c=texture2D(frame,tc);if(c.a<.01){gl_FragColor=c;return;}float z=texture2D(depth,tc).r;float occ=0.;
 for(int i=0;i<8;i++){float angle=(float(i)+.25)*.785398;vec2 dir=vec2(cos(angle),sin(angle));
 for(int j=0;j<3;j++){float radius=3.*pow(2.7,float(j));vec2 offset=dir*max(1.,radius/mmPerPixel)/viewport;
 float a=(z-texture2D(depth,tc+offset).r)*14999.;float b=(z-texture2D(depth,tc-offset).r)*14999.;
 float horizon=max(a,0.)-max(-b,0.);
 occ+=smoothstep(radius*.08,radius*.9,horizon)*(1.-smoothstep(radius*2.,radius*6.,a));}}
 gl_FragColor=vec4(c.rgb*(1.-.68*occ/24.),c.a);}`});
screen.add(new T.Mesh(new T.PlaneGeometry(2,2),post));
function render(){if(scheduled)return;scheduled=true;requestAnimationFrame(()=>{
 scheduled=false;camera.updateMatrixWorld();camRot.setFromMatrix4(camera.matrixWorld);
 if(motion){renderer.setRenderTarget(null);renderer.render(scene,camera);return;}
 post.uniforms.mmPerPixel.value=base/(camera.zoom*viewport.y);
 renderer.setRenderTarget(surfaceTarget);renderer.render(scene,camera);renderer.setRenderTarget(null);renderer.render(screen,screenCamera);
});}
function size(){let w=stage.clientWidth,h=stage.clientHeight;renderer.setSize(w,h,false);renderer.getDrawingBufferSize(viewport);surfaceTarget.setSize(viewport.x,viewport.y);camera.left=-base*w/h/2;camera.right=-camera.left;camera.top=base/2;camera.bottom=-base/2;camera.updateProjectionMatrix();render();}
function cameraAt(center,span,direction){base=span;camera.zoom=1;control.target.fromArray(center);camera.position.copy(control.target).add(new T.Vector3(...direction).normalize().multiplyScalar(4300));size();control.update();}
function setView(v){const presets={body:[[180,0,920],2020,[.18,-1,.10]],face:[[0,-45,1660],370,[.32,-1,.08]],profile:[[0,-42,1660],370,[1,.06,.03]],nape:[[0,-40,1650],390,[.32,1,.1]],back:[[180,0,920],2020,[-.24,1,.13]],hand:[[820,-5,1490],420,[.45,-1,.53]]};cameraAt(...presets[v]);}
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
 const mat=new T.ShaderMaterial({vertexShader:vertex,fragmentShader:fragment,uniforms:{pitch:{value:pitch},camRot:{value:camRot},viewport:{value:viewport},proj:{value:camera.projectionMatrix},block:{value:.025},fiber:{value:['strands','lashes'].includes(group)?1:0},gloss:{value:group==='eyes'?.80:group==='mechanical'?.21:.025}}});
 obj=new T.Points(geo,mat);obj.userData.ranges=Object.fromEntries(parts.map(p=>[p.id,[coarse?p.lodOffset:p.offset,coarse?p.lodCount:p.count]]));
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
  fragmentShader:`uniform mat3 camRot;uniform float gloss;varying vec3 rgb;varying vec3 norm;void main(){vec3 n=normalize(norm);${lighting}}`});
 obj=new T.Mesh(geo,material);obj.userData.ranges=ranges;
 }
 obj.visible=false;obj.frustumCulled=false;obj.userData.group=group;scene.add(obj);return obj;})();cache.set(key,promise);return promise;
}
async function refresh(){
 if(!model||$('#test').value)return;const ticket=++serial,level=lod();lastLod=level;status.textContent='载入几何…';
 try{const id=$('#part').value,part=model.parts.find(p=>p.id===id),groups=part?[part.group]:Array.from(selected);
 const objs=await Promise.all(groups.map(g=>object(g,level,mode==='mesh'&&!['strands','lashes','bone','underbody'].includes(g))));
 if(ticket!==serial)return;for(const o of scene.children)if(o.userData.group)o.visible=false;
 let count=0;for(const o of objs){o.visible=true;const range=id?o.userData.ranges[id]:[0,Infinity];o.geometry.setDrawRange(...range);if(o.material.uniforms?.block)o.material.uniforms.block.value=$('#block').checked?1:.025;
 if(o.isPoints)count+=id?range[1]:o.geometry.attributes.position.count;}
 status.textContent=(mode==='mesh'?'源网格 · 毛发曲线与图谱层沿用体素':(level==='lod'?'全身体素 · 2.5 mm 预览':'精细体素 · 按部位 0.22–2.5 mm'))+'　'+(count?(count/10000).toFixed(1)+' 万格　':'')+'拖动旋转 · 滚轮缩放';render();}catch(e){status.textContent='载入失败 '+e.message;console.error(e);}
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
$('#fine').onchange=refresh;$('#block').onchange=refresh;$('#part').onchange=()=>{leave();refresh();};$('#reset').onclick=reset;
$('#bones').onclick=()=>{leave();selected.clear();selected.add('bone');checkLayers();$('#part').value='';setView('body');refresh();};
async function init(){[model,tests]=await Promise.all([json('model'),json('contacts')]);for(const [g,label] of Object.entries(labels)){
 const l=document.createElement('label'),b=document.createElement('input');b.type='checkbox';b.value=g;b.checked=selected.has(g);b.onchange=()=>{leave();b.checked?selected.add(g):selected.delete(g);$('#part').value='';refresh();};l.append(b,label);$('#layers').append(l);
 const opt=document.createElement('optgroup');opt.label=label;for(const p of model.parts.filter(p=>p.group===g)){opt.append(new Option(p.name.replace(/^GEO-(einar_)?/,''),p.id));}$('#part').append(opt);}
 for(const c of tests.cases)$('#test').add(new Option(c.name,c.id));
 const q=new URLSearchParams(location.search);setView(['face','profile','nape','back','hand'].includes(q.get('view'))?q.get('view'):'body');setMode('voxel');
 if(q.get('view')==='bones')$('#bones').click();if(tests.cases.some(c=>c.id===q.get('test'))){$('#test').value=q.get('test');await switchTest();}
}
init().catch(e=>{status.textContent='无法载入 '+e.message;console.error(e);});
