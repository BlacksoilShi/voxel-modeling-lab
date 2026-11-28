import assert from 'node:assert/strict';
import fs from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {createModel} from '../viewer/attachment-motion.js';
import {section} from '../viewer/attachment-slice.js';

const data=process.argv[2]||'anatomy/data';
const readJson=name=>JSON.parse(fs.readFileSync(data+'/'+name+'.json'));
const meta=readJson('attachments');
const packed=gunzipSync(fs.readFileSync(data+'/attachments.bin.gz'));
const model=createModel(meta,Uint8Array.from(packed).buffer,readJson('coupling').frames);
let worstArm=0,worstHeart=0,poses=0;
for(const flex of [0,20,45,75,95]){
  model.arm(flex,0);
  const fixed=Float32Array.from(model.items.ulna.position);
  const initial=model.labels.radial.clone();
  for(const spin of [0,15,35,55,75]){
    model.arm(flex,spin);
    assert.deepEqual(model.items.ulna.position,fixed);
    if(spin===75){
      assert(initial.distanceTo(model.labels.radial)>5);
      if(flex===0){
        const radius=model.items.radius;
        const wrist=Array.from({length:radius.rest.length/3},(_,i)=>i).filter(i=>radius.rest[i*3+2]<825);
        const anteriorTravel=wrist.reduce((sum,i)=>sum+radius.position[i*3+1]-radius.rest[i*3+1],0)/wrist.length;
        assert(anteriorTravel < -8);
      }
    }
    worstArm=Math.max(worstArm,model.metrics.residual);poses++;
  }
}
for(const row of readJson('circulation').trace){
  model.heart(row);
  worstHeart=Math.max(worstHeart,model.metrics.residual);
}
assert(worstArm<.001&&worstHeart<.001);
const box={position:[0,0,0,1,0,0,1,1,0,0,1,0,0,0,1,1,0,1,1,1,1,0,1,1],
  geometry:{index:{array:[0,1,2,0,2,3,4,6,5,4,7,6,0,5,1,0,4,5,1,6,2,1,5,6,2,7,3,2,6,7,3,4,0,3,7,4]}}};
const canvas={getContext(){return {createImageData:(w,h)=>({data:new Uint8Array(w*h*4)}),putImageData(){}};}};
const layers=[{s:box,rgb:[255,255,255]}];
assert.equal(section(canvas,{x:.5,y:.5,z:.5},layers,0),64);
assert.equal(section(canvas,{x:.5,y:.5,z:.5},layers,1),0);
console.log(JSON.stringify({elbowPoses:poses,elbowMaxSeamMm:worstArm,heartPhases:readJson('circulation').trace.length,heartMaxAnchorMm:worstHeart,cardiacAnchorVertices:meta.cords.reduce((n,c)=>n+c.roots.length,0)}));
