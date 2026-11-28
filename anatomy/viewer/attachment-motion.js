import * as T from 'three';
import {makeField,bindPoint,interpolate} from './motion-lattice.js';
import {conform} from './conforming-mesh.js';

const v = a => new T.Vector3(...a);
const smooth = T.MathUtils.smoothstep;
const read = (a,i) => new T.Vector3().fromArray(a,i*3);
const mean = points => points.reduce((s,p)=>s.add(p),new T.Vector3()).multiplyScalar(1/points.length);
function rotation(point,origin,axis,angle) {
  return point.sub(origin).applyAxisAngle(axis,angle).add(origin);
}
function sample(anchor,array) {
  return anchor.ids.reduce((p,id,k)=>p.addScaledVector(read(array,id),anchor.weights[k]),new T.Vector3());
}
function shape(rest,indices) {
  const position = Float32Array.from(rest);
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position',new T.BufferAttribute(position,3));
  geometry.setAttribute('restPosition',new T.BufferAttribute(Float32Array.from(rest),3));
  geometry.setIndex(new T.BufferAttribute(Uint32Array.from(indices),1));
  geometry.computeVertexNormals();
  return {rest:Float32Array.from(rest),position,geometry};
}
function finish(s) {
  s.geometry.attributes.position.needsUpdate=true;
  s.geometry.computeVertexNormals();
  s.geometry.computeBoundingSphere();
}
function tube(rest,rows,cols) {
  const ix=[];
  for(let j=0;j<rows;j++) for(let i=0;i<cols;i++){
    const a=j*cols+i, b=j*cols+(i+1)%cols;
    ix.push(a,b,a+cols,b,b+cols,a+cols);
  }
  for(let i=1;i<cols-1;i++) ix.push(0,i+1,i,rows*cols,rows*cols+i,rows*cols+i+1);
  return shape(rest,ix);
}
const blankTube=(rows,cols)=>tube(new Float32Array((rows+1)*cols*3),rows,cols);
export function createModel(meta,bytes,couplingFrames) {
  const items={}, tendons=[], cords=[];
  for(const [name,desc] of Object.entries(meta.meshes)){
    const count=desc.vertices*3, rest=new Float32Array(bytes,desc.offset,count);
    items[name]=shape(rest,new Uint32Array(bytes,desc.offset+4*count,desc.triangles*3));
  }
  const pivot=v(meta.pivot), hinge=v(meta.axis).normalize(), head=v(meta.radialHead);
  const spin=head.clone().sub(v(meta.ulnarHead)).normalize();
  const npath=meta.nervePath.map(v).sort((a,b)=>a.z-b.z);
  function nerveCenter(z) {
    let i=1;
    while(i<npath.length-1 && z>npath[i].z)i++;
    const a=npath[i-1],b=npath[i];
    return a.clone().lerp(b,T.MathUtils.clamp((z-a.z)/Math.max(.01,b.z-a.z),0,1));
  }
  for(const [id,data] of meta.tendons.entries()){
    const ends=data.contacts.map(a=>sample(a,items.radius.rest));
    const base=mean(ends), name='tendon'+id;
    items[name]=blankTube(18,ends.length);
    tendons.push({...data,ends,base,name});
  }
  const valve=meta.valve, normal=v(valve.normal), center=v(valve.center);
  for(const c of meta.cords){
    const s=items[c.leaf];
    const roots=c.roots.map(([i,pm,anchor])=>({i,pm,anchor,origin:read(s.rest,i),support:sample(anchor,items[pm].rest)}));
    const seam=valve.bounds[c.leaf][0],ix=s.geometry.index.array, classified=[[],[]];
    for(let i=0;i<ix.length;i+=3){
      const triangle=[ix[i],ix[i+1],ix[i+2]];
      const deep=mean(triangle.map(j=>read(s.rest,j))).sub(center).dot(normal)<seam;
      classified[Number(deep)].push(...triangle);
    }
    s.geometry.setIndex(new T.BufferAttribute(Uint32Array.from(classified.flat()),1));
    s.geometry.addGroup(0,classified[0].length,0);
    s.geometry.addGroup(classified[0].length,classified[1].length,1);
    cords.push({...c,roots});
  }
  const heartField=makeField('heart'),bound={};
  // Register the tips once in the rest atlas. Every subsequent pose maps the
  // whole surface, including the triangle that supports each tip, identically.
  for(const c of cords){
    const s=items[c.leaf];
    for(let i=0;i<s.rest.length/3;i++){
      const r=c.roots[c.nearest[i]],p=read(s.rest,i);
      p.addScaledVector(r.support.clone().sub(r.origin),1-smooth(p.distanceTo(r.origin),0,4)).toArray(s.position,3*i);
    }
    finish(s);
  }
  for(const name of ['anterior','posterior','papA','papP']){
    const s=items[name],geometry=conform(s.geometry,heartField.domain,'heart');
    const position=geometry.attributes.position.array,rest=position.slice();
    geometry.setAttribute('restPosition',new T.BufferAttribute(rest,3));
    items[name]={geometry,position,rest};
    bound[name]=Array.from({length:rest.length/3},(_,i)=>bindPoint(heartField.domain,rest[3*i],rest[3*i+1],rest[3*i+2]));
  }
  const labels={};
  let anchors=[], metrics={};
  function deform(name,fn) {
    const s=items[name],p=new T.Vector3();
    for(let i=0;i<s.position.length/3;i++)fn(p.fromArray(s.rest,3*i),i).toArray(s.position,3*i);
    finish(s);
  }
  function arm(flex,twist) {
    // With +X left and -Y anterior, the left radius sweeps anteriorly in pronation.
    const h=T.MathUtils.degToRad(flex), r=-T.MathUtils.degToRad(twist);
    const bend=p=>rotation(p,pivot,hinge,h);
    const turn=p=>rotation(p,head,spin,r);
    deform('radius',p=>bend(turn(p)));
    deform('ulna',bend);
    let residual=0;
    anchors=[];
    for(const t of tendons){
      const ends=t.contacts.map(a=>sample(a,items.radius.position));
      const delta=mean(ends).sub(t.base);
      const muscle=items[t.muscle];
      deform(t.muscle,p=>{
        const w=1-smooth(p.z,1080,1295);
        return p.addScaledVector(delta,.44*w*w).addScaledVector(new T.Vector3(0,-1,0),4*Math.sin(h)*Math.sin(w*Math.PI));
      });
      const starts=t.rim.map(i=>read(muscle.position,i)), s=items[t.name];
      const cols=ends.length;
      for(let i=0;i<cols;i++){
        const a=starts[i], e=ends[i];
        const restEnd=t.ends[i], axial=head.clone().addScaledVector(spin,restEnd.clone().sub(head).dot(spin));
        const outward=restEnd.clone().sub(axial).normalize().applyAxisAngle(spin,r).applyAxisAngle(hinge,h);
        const shoulder=a.clone().lerp(e,.31);
        shoulder.y-=7+5*Math.sin(h);
        const guide=e.clone().addScaledVector(outward,10).addScaledVector(spin.clone().applyAxisAngle(hinge,h),13);
        const curve=new T.CubicBezierCurve3(a,shoulder,guide,e);
        for(let j=0;j<=18;j++)curve.getPoint(j/18).toArray(s.position,(j*cols+i)*3);
        residual=Math.max(residual,read(s.position,18*cols+i).distanceTo(e),read(s.position,i).distanceTo(a));
      }
      finish(s);
      labels[t.name]=ends[0];
      anchors.push(...ends);
    }
    const glide=4.5*Math.sin(h);
    function nervePoint(p){
      const w=1-smooth(p.z,997,1094);
      const amount=glide*Math.sin(w*Math.PI);
      const z=p.z;
      p.add(nerveCenter(z+amount).sub(nerveCenter(z)));
      return rotation(p,pivot,hinge,h*w);
    }
    deform('nerve',nervePoint);
    labels.nerve=nervePoint(nerveCenter(1044));
    labels.radial=mean(anchors);
    labels.forearm=bend(head.clone().lerp(v(meta.ulnarHead),.43));
    metrics={residual,glide,points:anchors.length};
  }
  function heart(row) {
    const phase=Math.round(row[0]*couplingFrames.length)%couplingFrames.length;
    heartField.update(couplingFrames[phase]);
    const scratch=[];
    for(const [name,bindings] of Object.entries(bound)){
      const s=items[name];
      for(let i=0;i<bindings.length;i++){
        interpolate(bindings[i],heartField.data,scratch);
        for(let k=0;k<3;k++)s.position[i*3+k]=s.rest[i*3+k]+scratch[k];
      }
      finish(s);
    }
    anchors=[];let residual=0,spanChange=0;
    for(const c of cords){
      const s=items[c.leaf],bases=c.roots.map(r=>{
        const p=r.support,delta=interpolate(bindPoint(heartField.domain,p.x,p.y,p.z),heartField.data);
        return p.clone().add(v(delta));
      });
      c.roots.forEach((r,i)=>{
        anchors.push(bases[i]);
        residual=Math.max(residual,bases[i].distanceTo(read(s.position,r.i)));
      });
      const tip=read(s.position,c.tag),i=c.nearest[c.tag];
      spanChange+=tip.distanceTo(bases[i])-read(s.rest,c.tag).distanceTo(c.roots[i].support);
      if(c.leaf==='anterior')labels.cord=tip;
      else labels.pap=bases[i];
    }
    metrics={residual,pressure:row[14]-row[13],excursion:spanChange/cords.length,points:anchors.length};
  }
  return {items,arm,heart,labels,get anchors(){return anchors;},get metrics(){return metrics;}};
}
