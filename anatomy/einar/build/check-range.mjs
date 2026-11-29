import assert from 'node:assert/strict';
import fs from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {RangeVolume} from '../range-volume.js';

const packed=gunzipSync(fs.readFileSync(new URL('../data/range-volume.gz',import.meta.url)));
const sim=new RangeVolume(packed.buffer.slice(packed.byteOffset,packed.byteOffset+packed.byteLength));
const ray=[0,1,0];
const initial=sim.members.length;
function verify(){
  let living=0;
  const claims=new Set();
  for(const body of sim.bodies.values())for(const i of body.cells){
    const w=i-body.offset*sim.xy;
    assert(!claims.has(w),'overlapping colliders');claims.add(w);
    assert.equal(sim.world[w],i+1);assert.equal(sim.owner[i],body.id);assert.equal(sim.drop[i],body.offset);
    living++;
  }
  assert.equal(living+sim.removed,initial);
  assert.equal(sim.world.reduce((sum,n)=>sum+Number(n!==0),0),living);
}
for(const [x,z,region] of [[430,1470,2],[-360,1110,3],[125,325,4],[-120,485,5]]){
  sim.reset();
  const origin=[x,-2200,z],h=sim.trace(origin,ray);assert(h);
  const changed=sim.strike(h,ray,85,235);
  assert(changed.detachedRegions.includes(region));assert([...sim.bodies.values()].some(b=>b.id!==1&&b.cells.length>100));assert.equal(sim.trace(origin,ray),null);verify();
  for(let i=0;i<180;i++)sim.advance(1/60);
  verify();assert([...sim.bodies.values()].every(b=>b.rest));
  if(region===2){
    const chunk=[...sim.bodies.values()].find(b=>b.offset>0&&b.cells.length>100);
    assert(chunk);
    let fallenHit=null;
    for(const i of chunk.cells){
      const p=sim.center(i);
      const shot=sim.trace([p[0],-2200,p[2]-chunk.offset*sim.pitch],ray);
      if(shot?.body===chunk.id){fallenHit=shot;break;}
    }
    assert(fallenHit);assert(sim.strike(fallenHit,ray,35,96).removed.length>0);verify();
  }
}
sim.reset();
const origin=[0,-2200,1200],h=sim.trace(origin,ray);
sim.strike(h,ray,35,50);
const next=sim.trace(origin,ray);
assert(next && next.distance>h.distance,'partial crater must leave a deeper collider');
sim.reset();assert.equal(sim.trace(origin,ray).distance,h.distance);verify();
console.log('Passed local craters, four limb regions, moving collisions, floor support, occupancy conservation and reset.');
