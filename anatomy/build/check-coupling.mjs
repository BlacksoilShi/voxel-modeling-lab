import assert from 'node:assert/strict';
import fs from 'node:fs';
import {makeField} from '../viewer/motion-lattice.js';
const data=process.argv[2]||'anatomy/data';
const {frames,tipOffsets}=JSON.parse(fs.readFileSync(data+'/coupling.json'));
function minDet(field){
  const {size:[nx,ny,nz],step:h}=field.domain,s=[4,4*nx,4*nx*ny],v=field.data;
  let min=Infinity;
  for(const [a,b,c] of [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]]){
    const sign=(b-a+3)%3===1?1:-1;
    for(let z=0;z<nz-1;z++)for(let y=0;y<ny-1;y++)for(let x=0;x<nx-1;x++){
      const i=((z*ny+y)*nx+x)*4,j=i+s[a],k=j+s[b],l=k+s[c];
      const ax=v[j]-v[i]+(a===0?h:0),ay=v[j+1]-v[i+1]+(a===1?h:0),az=v[j+2]-v[i+2]+(a===2?h:0);
      const bx=v[k]-v[j]+(b===0?h:0),by=v[k+1]-v[j+1]+(b===1?h:0),bz=v[k+2]-v[j+2]+(b===2?h:0);
      const cx=v[l]-v[k]+(c===0?h:0),cy=v[l+1]-v[k+1]+(c===1?h:0),cz=v[l+2]-v[k+2]+(c===2?h:0);
      min=Math.min(min,sign*(ax*(by*cz-bz*cy)+ay*(bz*cx-bx*cz)+az*(bx*cy-by*cx))/(h*h*h));
    }
  }
  return min;
}
for(const key of ['neck','heart']){
 const field=makeField(key),poses=key==='neck'?Array.from({length:181},(_,i)=>(i/2-45)*Math.PI/180):frames;
 let min=Infinity;
 for(const p of poses){field.update(p);min=Math.min(min,minDet(field));}
 console.log(key,poses.length,'poses, minimum signed volume ratio',min);assert(min>0);
}

// Check containment on actual retessellated cavity surfaces as well as grid orientation.
import {openAtlas} from './coupling-atlas.mjs';
import {conform} from '../viewer/conforming-mesh.js';
import {bindPoint,interpolate} from '../viewer/motion-lattice.js';
const load=openAtlas(data),heart=makeField('heart'),neck=makeField('neck');
function pointsOf(g){const v=g.attributes.position;return Array.from({length:v.count},(_,i)=>[v.getX(i),v.getY(i),v.getZ(i)]);}
function move(p,field,binding=bindPoint(field.domain,...p)){
 const delta=interpolate(binding,field.data);return p.map((x,i)=>x+delta[i]);
}
function inside(p,v,tri){
 let hits=0;
 for(let i=0;i<tri.length;i+=3){
  const a=v[tri[i]],b=v[tri[i+1]],c=v[tri[i+2]];
  if(p[1]<Math.min(a[1],b[1],c[1])||p[1]>Math.max(a[1],b[1],c[1])||p[2]<Math.min(a[2],b[2],c[2])||p[2]>Math.max(a[2],b[2],c[2]))continue;
  const by=b[1]-a[1],bz=b[2]-a[2],cy=c[1]-a[1],cz=c[2]-a[2],det=by*cz-bz*cy;
  if(Math.abs(det)<1e-10)continue;
  const y=p[1]-a[1],z=p[2]-a[2],u=(y*cz-z*cy)/det,w=(by*z-bz*y)/det;
  if(u>=0&&w>=0&&u+w<=1&&a[0]+u*(b[0]-a[0])+w*(c[0]-a[0])>p[0])hits++;
 }
 return hits%2;
}
let changed=0,probes=0,insideRest=0;
for(const [cavity,adjacent] of [['FJ2422',['FJ2428','FJ2420','FJ2429','FJ3413','FJ2631','FJ2655','FJ2723']],['FJ2423',['FJ2428','FJ2421','FJ2419','FJ2966','FJ2631','FJ2655','FJ2723']]]){
 const surface=conform(load(cavity),heart.domain,'heart'),tri=surface.index.array,rest=pointsOf(surface),bindings=rest.map(p=>bindPoint(heart.domain,...p)),tests=[];
 for(const id of adjacent){
  const pts=pointsOf(load(id));
  for(const [i,x,y,z] of tipOffsets[id]||[])pts[i]=[pts[i][0]+x,pts[i][1]+y,pts[i][2]+z];
  for(let k=0;k<36;k++){
   const p=pts[Math.floor((k+.35)*pts.length/36)],state=inside(p,rest,tri);
   // Exclude rest positions whose classification changes within a 0.2 mm probe.
   if([0,1,2].some(axis=>[-.2,.2].some(d=>inside(p.map((v,i)=>v+(i===axis?d:0)),rest,tri)!==state)))continue;
   tests.push({p,state});insideRest+=state;
  }
 }
 probes+=tests.length;
 for(const frame of [0,23,48,64,96,138,175,199]){
  heart.update(frames[frame]);
  const posed=rest.map((p,i)=>move(p,heart,bindings[i]));
  for(const {p,state} of tests)if(inside(move(p,heart),posed,tri)!==state)changed++;
 }
}
console.log({probes,insideRest,classificationChanges:changed});assert(probes>200&&insideRest>10&&changed===0);

let jawError=0;
for(const deg of [-45,-20,20,45]){
 const a=deg*Math.PI/180;neck.update(a);
 for(const id of ['FJ3289',...Array.from({length:28},(_,i)=>'FJ'+(1254+i))]){
  for(const p of pointsOf(load(id))){
   const x=p[0]+1.291465,y=p[1]+75.379257;
   const exact=[p[0]+(Math.cos(a)-1)*x-Math.sin(a)*y,p[1]+Math.sin(a)*x+(Math.cos(a)-1)*y,p[2]];
   const q=move(p,neck);jawError=Math.max(jawError,Math.hypot(...q.map((v,i)=>v-exact[i])));
  }
 }
}
console.log({jawAndTeethMaxRigidErrorMm:jawError});assert(jawError<.01);
