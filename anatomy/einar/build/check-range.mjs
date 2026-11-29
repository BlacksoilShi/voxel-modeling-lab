import assert from 'node:assert/strict';
import fs from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {RangeVolume,brushDistance,cutRadius} from '../range-volume.js';
import {worldPoint,localPoint} from '../range-rigid.js';

const packed=gunzipSync(fs.readFileSync(new URL('../data/range-volume.gz',import.meta.url)));
const sim=new RangeVolume(packed.buffer.slice(packed.byteOffset,packed.byteOffset+packed.byteLength));
const ray=[0,1,0],initial=sim.members.length;
function verify(){
  let living=0;
  const claims=new Set();
  for(const body of sim.bodies.values())for(const i of body.cells){
    assert(!claims.has(i),'cell owned twice');claims.add(i);
    assert.equal(sim.owner[i],body.id);living++;
  }
  assert.equal(living+sim.removed,initial);
  assert.equal(sim.owner.reduce((sum,n)=>sum+Number(n!==0),0),living);
}
// Check representative mannequin cross sections for gaps between source layers.
for(const [x,z] of [[0,1200],[125,325]]){
  const column=[];
  for(let y=0;y<sim.size[1];y++)column.push(sim.material[Math.floor(x/sim.pitch)-sim.lo[0]+y*sim.size[0]+(Math.floor(z/sim.pitch)-sim.lo[2])*sim.xy]);
  const start=column.findIndex(Boolean),end=column.findLastIndex(Boolean);
  assert(start>=0 && end>start && column.slice(start,end+1).every(Boolean));
}
for(const [x,z,region] of [[430,1470,2],[-360,1110,3],[125,325,4],[-120,485,5]]){
  sim.reset();assert(sim.bodies.get(1).standing);
  const origin=[x,-2200,z],h=sim.trace(origin,ray);assert(h);
  const changed=sim.strike(h,ray,85,235);
  assert(changed.detachedRegions.includes(region));assert.equal(sim.trace(origin,ray),null);verify();
  const main=sim.bodies.get(1);
  assert.equal(main.standing,region<=3);
  for(let i=0;i<300;i++)sim.advance(1/60);
  verify();
  const head=worldPoint(main,[0,0,1600]);
  if(region<=3)assert(Math.abs(head[2]-1600)<.01);
  else{
    assert(head[2]<600,'body must settle towards the floor after losing its supporting leg');
    assert((region===4?1:-1)*head[0]>500,'fall direction follows remaining support');
  }
  if(region===2||region===4){
    const body=region===4?main:[...sim.bodies.values()].find(b=>b.id!==1&&b.cells.length>100);
    let movedHit;
    for(let k=0;k<body.cells.length;k+=17){
      const orig=sim.center(body.cells[k]),p=worldPoint(body,orig);
      assert(localPoint(body,p).every((v,i)=>Math.abs(v-orig[i])<1e-5));
      const shot=sim.trace([p[0],-3200,p[2]],ray);
      if(shot?.body===body.id){movedHit=shot;break;}
    }
    assert(movedHit);assert(sim.strike(movedHit,ray,35,96).removed.length>0);verify();
  }
}
sim.reset();
const origin=[0,-2200,1200],h=sim.trace(origin,ray);
const {cut}=sim.strike(h,ray,35,50),n=[1,0,0],t=25;
const edge=cut.p.map((v,i)=>v+t*cut.d[i]+n[i]*cutRadius(cut,...n,t));
assert(Math.abs(brushDistance(edge,cut))<1e-7);
const next=sim.trace(origin,ray);
assert(next&&next.distance>h.distance);
sim.reset();assert.equal(sim.trace(origin,ray).distance,h.distance);verify();
console.log('Passed sealed cores, continuous brush, four limbs, left/right falls, moving colliders and reset.');
