// The contact solver works in metres. Display, material coordinates and ray queries use mm.
import {World, Body, Vec3, Plane, Cylinder, Box, SAPBroadphase} from 'cannon-es';


function hull(points){
  const sorted=[...new Map(points.map(p=>[p.join(','),p])).values()].sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
  if(sorted.length<3)return sorted;
  function half(list){
    const h=[];
    for(const p of list){
      while(h.length>=2){
        const a=h.at(-2),b=h.at(-1);
        if((b[0]-a[0])*(p[1]-a[1])>(b[1]-a[1])*(p[0]-a[0]))break;
        h.pop();
      }
      h.push(p);
    }
    return h.slice(0,-1);
  }
  return [...half(sorted),...half(sorted.slice().reverse())];
}

export class RangeDynamics {
  constructor(floor){
    this.floor=floor;
    this.world=new World({gravity:new Vec3(0,0,-9.81),allowSleep:true});
    this.world.broadphase=new SAPBroadphase(this.world);
    this.world.solver.iterations=18;
    this.world.defaultContactMaterial.friction=.66;
    this.world.defaultContactMaterial.restitution=.025;
    const ground=new Body({mass:0,shape:new Plane(),position:new Vec3(0,0,-.085)});
    this.world.addBody(ground);
    const pad=new Cylinder(.840,.861,.044,36);
    for(const v of pad.vertices)v.z*=.70;
    pad.computeNormals();pad.computeEdges();pad.updateBoundingSphereRadius();
    const platform=new Body({mass:0,shape:pad,position:new Vec3(.24,0,floor/1000-.022)});
    platform.quaternion.setFromAxisAngle(new Vec3(1,0,0),Math.PI/2);
    this.world.addBody(platform);
  }

  make(sim,id,cells,parent){
    const sum=new Vec3(), tiles=new Map(),contacts=[];
    const radius=sim.pitch/2;
    for(const i of cells){
      const [x,y,z]=sim.center(i);
      sum.x+=x;sum.y+=y;sum.z+=z;
      // Keep each size-limited contact box inside a single region of the dummy.
      const k=[sim.zone[i],Math.floor(x/100),Math.floor(y/100),Math.floor(z/125)].join('/');
      let t=tiles.get(k);
      if(!t){t=[x,y,z,x,y,z];tiles.set(k,t);}
      t[0]=Math.min(t[0],x);t[1]=Math.min(t[1],y);t[2]=Math.min(t[2],z);
      t[3]=Math.max(t[3],x);t[4]=Math.max(t[4],y);t[5]=Math.max(t[5],z);
      if(z-radius<=this.floor+sim.pitch){
        for(const dx of [-radius,radius])for(const dy of [-radius,radius])contacts.push([x+dx,y+dy]);
      }
    }
    const center=sum.scale(1/cells.length);
    const polygon=hull(contacts);
    const supported=polygon.length>=3&&polygon.every((a,i)=>{
      const b=polygon[(i+1)%polygon.length];
      return (b[0]-a[0])*(center.y-a[1])-(b[1]-a[1])*(center.x-a[0])>=0;
    });
    const standing=id===1 && supported && (!parent||parent.standing);
    const rigid=new Body({mass:standing?0:cells.length*(sim.pitch*.001)**3*590,
      linearDamping:.06,angularDamping:.16,sleepSpeedLimit:.10,sleepTimeLimit:.48});
    const origin=center.scale(.001);
    if(parent){
      const r=origin.vsub(parent.origin);
      parent.rigid.quaternion.vmult(r,r);
      parent.rigid.position.vadd(r,rigid.position);
      rigid.quaternion.copy(parent.rigid.quaternion);
      parent.rigid.angularVelocity.cross(r,rigid.velocity);
      rigid.velocity.vadd(parent.rigid.velocity,rigid.velocity);
      rigid.angularVelocity.copy(parent.rigid.angularVelocity);
    }else rigid.position.copy(origin);
    for(const [x,y,z,X,Y,Z] of tiles.values()){
      const size=new Vec3(X-x+sim.pitch,Y-y+sim.pitch,Z-z+sim.pitch).scale(.0005);
      const local=new Vec3(x+X,y+Y,z+Z).scale(.0005).vsub(origin);
      rigid.addShape(new Box(size),local);
    }
    rigid.updateMassProperties();
    this.world.addBody(rigid);
    return {id,cells,rigid,origin,standing,support:polygon};
  }

  step(dt,bodies){
    this.world.step(dt);
    // Enforce the two thin support surfaces even when a fast, small fragment
    // crosses a platform between discrete contacts.
    const corner=new Vec3();
    for(const b of bodies.values()){
      const r=b.rigid;
      if(b.standing||r.sleepState===2||r.position.z-r.boundingRadius>.02)continue;
      let penetration=0;
      r.shapes.forEach((box,i)=>{
        const o=r.shapeOffsets[i],h=box.halfExtents;
        for(const x of [-h.x,h.x])for(const y of [-h.y,h.y])for(const z of [-h.z,h.z]){
          corner.set(o.x+x,o.y+y,o.z+z);r.pointToWorldFrame(corner,corner);
          const onPad=((corner.x-.24)/.840)**2+(corner.y/.588)**2<=1;
          const ground=onPad?this.floor*.001:-.085;
          penetration=Math.max(penetration,ground-corner.z);
        }
      });
      if(penetration>.0008){
        r.position.z+=penetration-.0005;r.aabbNeedsUpdate=true;
        if(r.velocity.z<0)r.velocity.z*=.35;
      }
    }
    const main=bodies.get(1);
    if(!main || main.standing || main.rigid.sleepState===2)return;
    // Dissipate the sideways landing in the padded upper shell. The supporting
    // sole still pivots freely prior to contact. No target orientation is imposed.
    const r=main.rigid;
    for(const contact of this.world.contacts){
      const rel=contact.bi===r?contact.ri:contact.bj===r?contact.rj:null;
      if(!rel)continue;
      const at=r.vectorToLocalFrame(rel).vadd(main.origin);
      if(at.z<.92)continue;
      r.angularVelocity.scale(Math.exp(-5.5*dt),r.angularVelocity);
      r.velocity.x*=Math.exp(-2.2*dt);r.velocity.y*=Math.exp(-2.2*dt);
      if(r.velocity.z>.15)r.velocity.z*=Math.exp(-7*dt);
      break;
    }
  }

  remove(b){this.world.removeBody(b.rigid);}
}

export function localPoint(body,p){
  const q=body.rigid.pointToLocalFrame(new Vec3(...p).scale(.001)).vadd(body.origin).scale(1000);
  return [q.x,q.y,q.z];
}
export function localVector(body,d){
  return body.rigid.vectorToLocalFrame(new Vec3(...d)).toArray();
}
export function worldPoint(body,p){
  return body.rigid.pointToWorldFrame(new Vec3(...p).scale(.001).vsub(body.origin)).scale(1000).toArray();
}
