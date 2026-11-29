import * as T from 'three';

// Each 8³ brick is either a single label or 512 four-bit labels.
// The CPU picker, axial plane and GPU traversal address the same array.
const vertex=`
out vec3 worldPoint;
void main(){
 vec4 world=modelMatrix*vec4(position,1.);
 worldPoint=world.xyz;
 gl_Position=projectionMatrix*viewMatrix*world;
}`;
const fragment=`
precision highp float;
precision highp int;
precision highp usampler2D;
uniform usampler2D pages,cells,gradients;
uniform int pageWidth,cellWidth,gradientWidth,labelMask;
uniform ivec3 dims;
uniform vec3 base,clipLo,clipHi;
uniform float spacing,facet;
uniform mat4 projectionMatrix;
in vec3 worldPoint;
out vec4 pixel;
uint wordAt(usampler2D tex,int i,int w){return texelFetch(tex,ivec2(i%w,i/w),0).r;}
uint brick(ivec3 c){
 ivec3 b=c/8,d=dims/8;
 return wordAt(pages,(b.z*d.y+b.y)*d.x+b.x,pageWidth);
}
int labelAt(ivec3 c,uint b){
 if(b<16u)return int(b);
 ivec3 k=c&7;uint word=wordAt(cells,(int(b)-16)*64+k.z*8+k.y,cellWidth);
 return int((word>>uint(k.x*4))&15u);
}
float solid(ivec3 p){
 if(any(lessThan(p,ivec3(0)))||any(greaterThanEqual(p,dims)))return 0.;
 int id=labelAt(p,brick(p));return ((labelMask>>id)&1)==1?1.:0.;
}
vec3 gradSample(ivec3 halfCell){
 ivec3 cell=halfCell*2;
 if(any(lessThan(cell,ivec3(0)))||any(greaterThanEqual(cell,dims)))return vec3(0);
 uint b=brick(cell);if(b<16u)return vec3(0);
 ivec3 local=halfCell&3;int index=local.x+local.y*4+local.z*16;
 uint word=wordAt(gradients,(int(b)-16)*32+index/2,gradientWidth);
 uint code=(word>>uint((index&1)*16))&65535u;
 if(code==0u)return vec3(0);
 vec2 xy=(vec2(float(code&255u),float(code>>8u))-127.)/126.;
 vec3 v=vec3(xy,1.-abs(xy.x)-abs(xy.y));
 if(v.z<0.)v.xy=(1.-abs(v.yx))*mix(vec2(-1),vec2(1),greaterThanEqual(v.xy,vec2(0)));
 return normalize(v);
}
vec3 localGradient(vec3 point){
 vec3 q=point*.5-.5,f=fract(q);ivec3 o=ivec3(floor(q));vec3 sum=vec3(0);
 for(int z=0;z<2;z++)for(int y=0;y<2;y++)for(int x=0;x<2;x++){
   ivec3 delta=ivec3(x,y,z);vec3 weight=mix(1.-f,f,vec3(delta));
   sum+=gradSample(o+delta)*weight.x*weight.y*weight.z;
 }
 return sum;
}
vec3 axisNormal(vec3 times,vec3 dir,bool largest){
 vec3 a=largest?-times:times;
 if(a.x<=a.y&&a.x<=a.z)return vec3(-sign(dir.x),0,0);
 if(a.y<=a.z)return vec3(0,-sign(dir.y),0);
 return vec3(0,0,-sign(dir.z));
}
void main(){
 vec3 origin=(cameraPosition-base)/spacing;
 vec3 dir=normalize(worldPoint-cameraPosition);
 vec3 inv=1./mix(dir,vec3(1e-8),lessThan(abs(dir),vec3(1e-8)));
 vec3 begin=(clipLo-origin)*inv,end=(clipHi-origin)*inv;
 vec3 nearVec=min(begin,end),farVec=max(begin,end);
 float t=max(0.,max(nearVec.x,max(nearVec.y,nearVec.z)));
 float limit=min(farVec.x,min(farVec.y,farVec.z));
 vec3 face=axisNormal(nearVec,dir,true);
 ivec3 cell=ivec3(clamp(floor(origin+(t+.001)*dir),clipLo,clipHi-1.));
 for(int j=0;j<1800;j++){
   if(t+.0005>=limit)break;
   if(any(lessThan(cell,ivec3(0)))||any(greaterThanEqual(cell,dims)))break;
   uint b=brick(cell);int id=labelAt(cell,b);
   if(((labelMask>>id)&1)==1){
     vec3 grad=localGradient(origin+t*dir);
     vec3 n=normalize(mix(normalize(grad+face*.016),face,facet)+face*.0001);
     vec3 key=normalize(vec3(-.55,.70,.66)*mat3(viewMatrix)),fill=normalize(vec3(.72,.14,.44)*mat3(viewMatrix));
     float ao=0.;
     for(int k=1;k<=5;k++)ao+=solid(cell+ivec3(round(key*float(k*3)+n*1.4)))*.040;
     float light=(.38+.68*max(0.,dot(n,key))+.16*max(0.,dot(n,fill))+.15*max(0.,dot(n,normalize(vec3(.32,.75,-.66)*mat3(viewMatrix)))))*(1.-ao);
     vec3 albedo=vec3(.66,.62,.55);
     vec3 hit=base+(origin+t*dir)*spacing;
     vec4 clip=projectionMatrix*viewMatrix*vec4(hit,1.);
     gl_FragDepth=clip.z/clip.w*.5+.5;
     pixel=linearToOutputTexel(vec4(albedo*light,1.));
     return;
   }
   int stepSize=b<16u?8:1;
   vec3 low=vec3((cell/stepSize)*stepSize);
   vec3 boundary=low+step(vec3(0),dir)*float(stepSize);
   vec3 steps=mix((boundary-origin)*inv,vec3(1e28),lessThan(abs(dir),vec3(1e-6)));
   face=axisNormal(steps,dir,false);
   float nextT=min(steps.x,min(steps.y,steps.z));
   ivec3 dest=ivec3(floor(origin+nextT*dir));
   ivec3 crossed=ivec3(boundary)-ivec3(lessThan(dir,vec3(0)));
   bvec3 edge=lessThanEqual(steps,vec3(nextT+max(.00003,abs(nextT)*.00000012)));
   cell=ivec3(edge.x?crossed.x:dest.x,edge.y?crossed.y:dest.y,edge.z?crossed.z:dest.z);
   t=max(t,nextT);
 }
 discard;
}`;
function texture(words,limit){
  const width=Math.min(limit,Math.max(2048,256*Math.ceil(words.length/(limit*256)))),height=Math.ceil(words.length/width);
  if(height>limit)throw Error('设备纹理尺寸不足以显示体素表');
  const padded=words.length===width*height?words:new Uint32Array(width*height);if(padded!==words)padded.set(words);
  const tex=new T.DataTexture(padded,width,height,T.RedIntegerFormat,T.UnsignedIntType);
  tex.internalFormat='R32UI';tex.needsUpdate=true;
  return [tex,width];
}
class Grid {
  constructor(buffer,normalBuffer,limit){
    const header=new Int32Array(buffer,0,8);
    this.dims=Array.from(header.slice(0,3));this.scale=header[3];this.origin=Array.from(header.slice(4,7));this.pitch=1/this.scale;
    const [w,h,d]=this.dims,n=w*h*d/512;
    this.pages=new Uint32Array(buffer,32,n);this.cells=new Uint32Array(buffer,32+n*4);
    if(this.cells.length!==header[7]*64)throw Error('体素砖校验失败');
    const [pages,pageWidth]=texture(this.pages,limit),[cells,cellWidth]=texture(this.cells,limit);
    this.pages=pages.image.data.subarray(0,n);this.cells=cells.image.data.subarray(0,header[7]*64);
    if(normalBuffer.byteLength!==header[7]*128)throw Error('体素梯度尺寸不一致');
    const [gradients,gradientWidth]=texture(new Uint32Array(normalBuffer),limit);
    const uniforms={gradients:{value:gradients},gradientWidth:{value:gradientWidth},pages:{value:pages},cells:{value:cells},pageWidth:{value:pageWidth},cellWidth:{value:cellWidth},
      base:{value:new T.Vector3(...this.origin)},dims:{value:new T.Vector3(...this.dims)},spacing:{value:this.pitch},
      clipLo:{value:new T.Vector3()},clipHi:{value:new T.Vector3(...this.dims)},labelMask:{value:126},facet:{value:.1}};
    const mat=new T.ShaderMaterial({uniforms,glslVersion:T.GLSL3,vertexShader:vertex,fragmentShader:fragment,side:T.BackSide});
    this.mesh=new T.Mesh(new T.BoxGeometry(w*this.pitch,h*this.pitch,d*this.pitch),mat);
    this.mesh.position.set(...this.origin).addScaledVector(new T.Vector3(w,h,d),this.pitch/2);
  }
  at(x,y,z){
    const [w,h,d]=this.dims;if(x<0||y<0||z<0||x>=w||y>=h||z>=d)return 0;
    const b=this.pages[((z>>3)*(h>>3)+(y>>3))*(w>>3)+(x>>3)];
    if(b<16)return b;
    return (this.cells[(b-16)*64+(z&7)*8+(y&7)]>>>((x&7)*4))&15;
  }
  intersect(ray,mask){
    const p=ray.origin.toArray().map((v,i)=>(v-this.origin[i])*this.scale),dir=ray.direction.toArray();
    const parallel=dir.map(v=>Math.abs(v)<1e-8);
    if(parallel.some((axis,i)=>axis&&(p[i]<0||p[i]>=this.dims[i])))return null;
    const inv=dir.map((v,i)=>parallel[i]?0:1/v);
    const lo=p.map((v,i)=>parallel[i]?-Infinity:-v*inv[i]),hi=p.map((v,i)=>parallel[i]?Infinity:(this.dims[i]-v)*inv[i]);
    let t=Math.max(0,...lo.map((v,i)=>Math.min(v,hi[i])));const end=Math.min(...lo.map((v,i)=>Math.max(v,hi[i])));
    while(t+.0005<end){
      const q=p.map((v,i)=>Math.floor(v+dir[i]*(t+.001))),id=this.at(...q);
      if(mask&(1<<id))return {label:id,point:ray.at(t/this.scale,new T.Vector3()),distance:t/this.scale,grid:this};
      const dt=q.map((v,i)=>parallel[i]?Infinity:(v+(dir[i]>0?1:0)-p[i])*inv[i]);t=Math.max(t+.001,Math.min(...dt));
    }
    return null;
  }
}
const urls=new Map();
function get(key,limit){
  if(!urls.has(key))urls.set(key,(async()=>{
    const [grid,normal]=await Promise.all(['grid','normal'].map(async kind=>{
      const r=await fetch('../data/exterior-'+kind+'-'+key+'.gz');if(!r.ok)throw Error('体素资源 '+r.status);
      return new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    }));
    return new Grid(grid,normal,limit);
  })().catch(e=>{urls.delete(key);throw e;}));
  return urls.get(key);
}
export const solidLabels=['空气','皮肤','头发或体毛','眼球','外耳','眉毛','嘴唇'];
export class Exterior {
  constructor(limit){this.limit=limit;this.group=new T.Group();this.grids=[];this.mask=126;}
  async load(ref){
    const grids=await Promise.all([get(ref?'body-reference':'body',this.limit),get(ref?'reference':'head',this.limit)]);
    return grids;
  }
  use(grids,active,facets){
    this.group.clear();this.grids=grids;
    this.mask=(active.has('skin')?66:0)|(active.has('hair')?36:0)|(active.has('sensory')?24:0);
    for(const g of grids){
      this.group.add(g.mesh);g.mesh.visible=true;
      const u=g.mesh.material.uniforms;u.labelMask.value=this.mask;u.facet.value=facets?.96:.025;u.clipLo.value.set(0,0,0);u.clipHi.value.set(...g.dims);
    }
  }
  pick(ray){return this.grids.map(g=>g.intersect(ray,this.mask)).filter(Boolean).sort((a,b)=>a.distance-b.distance)[0];}
  section(canvas,z){
    const g=this.grids.find(v=>z>=v.origin[2]&&z<v.origin[2]+v.dims[2]*v.pitch);
    const ctx=canvas.getContext('2d');ctx.fillStyle='#203036';ctx.fillRect(0,0,canvas.width,canvas.height);if(!g)return 0;
    const [w,h]=g.dims,iz=Math.floor((z-g.origin[2])*g.scale),layer=document.createElement('canvas');layer.width=w;layer.height=h;
    const lc=layer.getContext('2d'),image=lc.createImageData(w,h);
    const colors=[0,0xffb6cce1,0xff6f6260,0xffc3d7d9,0xffb3badc,0xff676368,0xff8d9dc5],pixels=new Uint32Array(image.data.buffer);
    let count=0,minX=w,maxX=0,minY=h,maxY=0;
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){const id=g.at(x,y,iz);if(this.mask&(1<<id)){pixels[y*w+x]=colors[id];count++;minX=Math.min(minX,x);maxX=Math.max(maxX,x);minY=Math.min(minY,y);maxY=Math.max(maxY,y);}}
    if(count){lc.putImageData(image,0,0);const sw=maxX-minX+1,sh=maxY-minY+1,k=.9*Math.min(canvas.width/sw,canvas.height/sh);
      ctx.imageSmoothingEnabled=false;ctx.drawImage(layer,minX,minY,sw,sh,(canvas.width-k*sw)/2,(canvas.height-k*sh)/2,k*sw,k*sh);}
    return count;
  }
  crop(hit){
    const g=hit.grid,center=hit.point.toArray().map((v,i)=>Math.floor((v-g.origin[i])*g.scale));
    for(const v of this.grids)v.mesh.visible=v===g;
    const u=g.mesh.material.uniforms;
    u.clipLo.value.set(...center.map((v,i)=>Math.max(0,v-24)));
    u.clipHi.value.set(...center.map((v,i)=>Math.min(g.dims[i],v+24)));
    u.facet.value=.9;
  }
}
