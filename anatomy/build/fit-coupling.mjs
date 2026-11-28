// Fit four chamber gains against the volume of the actual conforming surfaces.
import fs from 'node:fs';
import {openAtlas,fitNose} from './coupling-atlas.mjs';
import {bindPoint,makeField,valveDrive} from '../viewer/motion-lattice.js';
import {conform} from '../viewer/conforming-mesh.js';
const root=process.argv[2]||'anatomy/data';
const json=n=>JSON.parse(fs.readFileSync(root+'/'+n+'.json'));
const load=openAtlas(root),trace=json('circulation').trace;
const field=makeField('heart');
const shapes=['FJ2422','FJ2423','FJ2425','FJ2424'].map(id=>{
  const g=load(id);g.computeBoundingBox();const origin=g.boundingBox.min.toArray();
  const mesh=conform(g,field.domain,'heart'),xyz=mesh.attributes.position.array,faces=mesh.index.array;
  const basis=new Float64Array(xyz.length*8),rest=Float64Array.from(xyz),posed=new Float64Array(xyz.length);
  for(let i=0;i<xyz.length;i+=3){
    const s=bindPoint(field.domain,xyz[i],xyz[i+1],xyz[i+2]);
    for(let j=0;j<4;j++)for(let t=0;t<8;t++)for(let k=0;k<3;k++)
      basis[(i+k)*8+t]+=s.weights[j]*field.terms[s.indices[j]*24+t*3+k];
    for(let k=0;k<3;k++)rest[i+k]-=origin[k];
  }
  function volume(param){
    for(let i=0;i<rest.length;i++){let v=rest[i];for(let t=0;t<8;t++)v+=basis[i*8+t]*param[t];posed[i]=v;}
    let v=0;
    for(let j=0;j<faces.length;j+=3){
      const a=faces[j]*3,b=faces[j+1]*3,c=faces[j+2]*3;
      v+=posed[a]*(posed[b+1]*posed[c+2]-posed[b+2]*posed[c+1])+posed[a+1]*(posed[b+2]*posed[c]-posed[b]*posed[c+2])+posed[a+2]*(posed[b]*posed[c+1]-posed[b+1]*posed[c]);
    }
    return v/6;
  }
  const base=volume(Array(8).fill(0));return param=>volume(param)/base;
});
function solve(matrix){
  for(let i=0;i<4;i++){
    for(let j=i+1;j<4;j++)if(Math.abs(matrix[j][i])>Math.abs(matrix[i][i]))[matrix[i],matrix[j]]=[matrix[j],matrix[i]];
    const d=matrix[i][i];for(let k=i;k<5;k++)matrix[i][k]/=d;
    for(let j=0;j<4;j++)if(j!==i){const a=matrix[j][i];for(let k=i;k<5;k++)matrix[j][k]-=a*matrix[i][k];}
  }
  return matrix.map(r=>r[4]);
}
const columns=[6,2,5,1],max=columns.map(i=>Math.max(...trace.map(r=>r[i])));
let gains=[0,0,0,0],worst=0;
const frames=trace.map(row=>{
  const valves=valveDrive(row),target=columns.map((c,i)=>row[c]/max[i]);
  for(let it=0;it<7;it++){
    const params=[...gains,...valves];
    const matrix=shapes.map((volume,i)=>{
      const base=volume(params),grad=gains.map((_,k)=>{const p=params.slice();p[k]+=.001;return (volume(p)-base)*1000;});
      return [...grad,target[i]-base];
    });
    const delta=solve(matrix);
    gains=gains.map((v,i)=>Math.max(-.65,Math.min(.48,v+delta[i])));
    if(Math.max(...delta.map(Math.abs))<.0001)break;
  }
  const params=[...gains,...valves].map(v=>+v.toFixed(7));
  worst=Math.max(worst,...shapes.map((volume,i)=>Math.abs(volume(params)-target[i])));
  return params;
});
const tipOffsets={};
const cardiacIDs={anterior:'FJ2420',posterior:'FJ2432',papA:'FJ2418',papP:'FJ2429'};
for(const c of json('attachments').cords){
  const pos=load(cardiacIDs[c.leaf]).attributes.position.array;
  const supports=Object.fromEntries(['papA','papP'].map(k=>[k,load(cardiacIDs[k]).attributes.position.array]));
  const translated=c.roots.map(([vertex,pm,anchor])=>{
    const origin=Array.from(pos.subarray(3*vertex,3*vertex+3));
    const delta=origin.map((v,k)=>anchor.ids.reduce((sum,index,i)=>sum+anchor.weights[i]*supports[pm][3*index+k],-v));
    return {origin,delta};
  });
  tipOffsets[cardiacIDs[c.leaf]]=[];
  c.nearest.forEach((index,i)=>{
    const {origin,delta}=translated[index],dist=Math.hypot(...origin.map((v,k)=>v-pos[i*3+k]));
    if(dist<4){
      const t=dist/4,w=1-t*t*(3-2*t);
      tipOffsets[cardiacIDs[c.leaf]].push([i,...delta.map(d=>+(d*w).toFixed(6))]);
    }
  });
}
fs.writeFileSync(root+'/coupling.json',JSON.stringify({frames,tipOffsets,nose:fitNose(load),maxRelativeVolumeFractionError:worst}));
console.log('Worst chamber volume error as fraction of reference volume',worst);
