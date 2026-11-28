import fs from 'node:fs';
import {gunzipSync} from 'node:zlib';
import * as T from 'three';
export function openAtlas(root){
  const parts=JSON.parse(fs.readFileSync(root+'/anatomy.json')).parts,cache=new Map();
  return id=>{
    const p=parts.find(p=>p.id===id),key=p.group+'-'+p.mesh[0];
    if(!cache.has(key))cache.set(key,gunzipSync(fs.readFileSync(root+'/mesh-'+key+'.gz')));
    const b=cache.get(key).subarray(p.mesh[1],p.mesh[1]+p.mesh[2]),n=p.vertices;
    const pos=Float32Array.from({length:3*n},(_,i)=>b.readUInt16LE(i*2)/32+p.bounds[0][i%3]);
    const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(pos,3));
    const size=n<65536?2:4;g.setIndex(Array.from({length:(b.length-9*n)/size},(_,i)=>b.readUIntLE(9*n+i*size,size)));g.computeVertexNormals();
    return g;
  };
}
export const nasalIds=['FJ2554','FJ2555','FJ2556','FJ2557','FJ2558'];
// Compare the outer anterior skin with dense barycentric samples of the five
// cartilages in the same sagittal ray. Preserve their common posterior attachment.
export function fitNose(load){
  const skin=load('FJ2810'),r=skin.attributes.position.array,ix=skin.index.array,front=[];
  for(let j=0;j<ix.length;j+=3){
    const a=ix[j]*3,b=ix[j+1]*3,c=ix[j+2]*3;
    const xmin=Math.min(r[a],r[b],r[c]),xmax=Math.max(r[a],r[b],r[c]),zmin=Math.min(r[a+2],r[b+2],r[c+2]),zmax=Math.max(r[a+2],r[b+2],r[c+2]);
    if(xmin>30||xmax< -30||zmin>1550||zmax<1450||Math.min(r[a+1],r[b+1],r[c+1])> -150)continue;
    const ex=r[b]-r[a],ez=r[b+2]-r[a+2],gx=r[c]-r[a],gz=r[c+2]-r[a+2],det=ex*gz-ez*gx;
    if(Math.abs(det)>1e-8)front.push({a,b,c,ex,ez,gx,gz,det,xmin,xmax,zmin,zmax});
  }
  const samples=[];
  for(const id of nasalIds){
    const g=load(id),v=g.attributes.position.array,ix=g.index.array;
    for(let i=0;i<ix.length;i+=3)for(let u=0;u<=5;u++)for(let w=0;w<=5-u;w++){
      const xyz=[0,1,2].map(k=>((5-u-w)*v[3*ix[i]+k]+u*v[3*ix[i+1]+k]+w*v[3*ix[i+2]+k])/5);
      const [x,y,z]=xyz;if(y>=-162)continue;
      let skinY=Infinity;
      for(const t of front){
        if(x<t.xmin||x>t.xmax||z<t.zmin||z>t.zmax)continue;
        const dx=x-r[t.a],dz=z-r[t.a+2],a=(dx*t.gz-dz*t.gx)/t.det,b=(dz*t.ex-dx*t.ez)/t.det;
        if(a>=0&&b>=0&&a+b<=1)skinY=Math.min(skinY,r[t.a+1]+a*(r[t.b+1]-r[t.a+1])+b*(r[t.c+1]-r[t.a+1]));
      }
      if(Number.isFinite(skinY))samples.push([skinY-y,-162-y]);
    }
  }
  const gain=samples.reduce((max,[d,w])=>Math.max(max,(d+.7)/w),0);
  const penetration=(alpha)=>samples.reduce((max,[d,w])=>Math.max(max,d-w*alpha),-Infinity);
  return {baseY:-162,gain,samples:samples.length,originalProtrusionMm:penetration(0),registeredClearanceMm:-penetration(gain)};
}
