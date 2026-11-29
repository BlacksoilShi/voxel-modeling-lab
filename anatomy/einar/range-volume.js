// Integer occupancy is the authority for hits, support, moving fragments and new cut faces.
import {RangeDynamics,localPoint,localVector} from './range-rigid.js';

// Continuous fracture variation in the brush's material frame. The renderer
// uses the same radius function as the surface sample and occupancy tests.
export function cutRadius(c,x,y,z,t){
  const a=c.p[0]*.037+c.p[2]*.011;
  const grain=.52*Math.sin(8*x+4*z+a+t*.038)*Math.sin(6*y-4*z+a)
             +.31*Math.sin(15*z+5*y-a+t*.065)+.17*Math.cos(22*x-9*y+a);
  return c.radius*(1+.075*grain);
}
export function brushDistance(point,cut){
  const x=point[0]-cut.p[0], y=point[1]-cut.p[1], z=point[2]-cut.p[2];
  const t=Math.max(0,Math.min(cut.depth,x*cut.d[0]+y*cut.d[1]+z*cut.d[2]));
  const a=x-t*cut.d[0],b=y-t*cut.d[1],c=z-t*cut.d[2],r=Math.hypot(a,b,c);
  const inv=1/Math.max(.00001,r);
  return r-cutRadius(cut,a*inv,b*inv,c*inv,t);
}
export class RangeVolume {
  constructor(buffer) {
    const view = new DataView(buffer);
    this.pitch = view.getFloat32(0, true);
    const triple = at => [0,1,2].map(k => view.getInt32(at+k*4,true));
    this.lo = triple(4);
    this.size = triple(16);
    const [nx,ny] = this.size;
    this.xy = nx*ny;
    const [x,y,z] = triple(28);
    this.anchor = x+y*nx+z*this.xy;
    const length=nx*ny*this.size[2];
    this.material = new Uint8Array(buffer,40,length);
    this.zone = new Uint8Array(buffer,40+length);
    if(this.zone.length!==length) throw Error('靶体数据长度异常');
    this.members = [];
    this.material.forEach((v,i)=>{if(v)this.members.push(i);});
    this.neighbors = [-1,1,-nx,nx,-this.xy,this.xy];
    this.queue = new Int32Array(this.members.length);
    this.visited = new Uint8Array(this.material.length);
    this.owner = new Uint32Array(this.material.length);
    this.floor = Math.floor(this.members[0]/this.xy);
    this.dynamics=new RangeDynamics((this.floor+this.lo[2])*this.pitch);
    this.reset();
  }

  reset() {
    if(this.bodies)for(const b of this.bodies.values())this.dynamics.remove(b);
    this.owner.fill(0);
    for(const i of this.members)this.owner[i]=1;
    const body=this.dynamics.make(this,1,this.members);
    body.cuts=[];
    this.bodies=new Map([[1,body]]);
    this.accumulator=0;
    this.nextId=2; this.removed=0;
  }

  center(i) {
    const [nx,ny]=this.size;
    return [(i%nx+this.lo[0]+.5)*this.pitch,
            (Math.floor(i/nx)%ny+this.lo[1]+.5)*this.pitch,
            (Math.floor(i/this.xy)+this.lo[2]+.5)*this.pitch];
  }

  // Slab interval followed by exact grid traversal; an empty cell never blocks the ray.
  trace(origin, dir) {
    let best=null;
    for(const body of this.bodies.values()){
      const start=localPoint(body,origin),direction=localVector(body,dir);
      const h=this.traceBody(body,start,direction);
      if(h && (!best || h.distance<best.distance)){
        best={...h,local:h.point,point:origin.map((v,k)=>v+h.distance*dir[k])};
      }
    }
    return best;
  }

  traceBody(body,origin,dir){
    const pos=origin.map((v,k)=>v/this.pitch-this.lo[k]);
    const delta=dir.map(v=>v/this.pitch);
    let enter=0, leave=Infinity;
    for(let k=0;k<3;k++){
      if(Math.abs(delta[k])<1e-12){if(pos[k]<0||pos[k]>=this.size[k])return null;continue;}
      const a=-pos[k]/delta[k], b=(this.size[k]-pos[k])/delta[k];
      enter=Math.max(enter,Math.min(a,b)); leave=Math.min(leave,Math.max(a,b));
    }
    if(leave<=enter)return null;
    let t=enter+1e-5;
    const cell=pos.map((v,k)=>Math.floor(v+t*delta[k]));
    const stride=[1,this.size[0],this.xy], step=delta.map(Math.sign);
    const dt=delta.map(v=>v===0?Infinity:1/Math.abs(v));
    const edge=cell.map((c,k)=>step[k]===0?Infinity:(c+(step[k]>0?1:0)-pos[k])/delta[k]);
    while(t<=leave && cell.every((v,k)=>v>=0&&v<this.size[k])){
      const wi=cell[0]+cell[1]*stride[1]+cell[2]*stride[2], source=wi;
      if(this.owner[source]===body.id)return {source, body:this.owner[source], distance:t, point:origin.map((v,k)=>v+t*dir[k])};
      const k=edge.indexOf(Math.min(...edge));
      t=edge[k];edge[k]+=dt[k];cell[k]+=step[k];
    }
    return null;
  }

  strike(hit, dir, radius, depth) {
    const body=this.bodies.get(hit.body);
    const cut={p:hit.local??localPoint(body,hit.point),d:localVector(body,dir),radius,depth,metal:this.material[hit.source]===10};
    const removed=[],remaining=[];
    for(const i of body.cells){
      if(brushDistance(this.center(i),cut)<=0){this.owner[i]=0;removed.push(i);}
      else remaining.push(i);
    }
    if(!removed.length)return {removed,detached:0,detachedRegions:[],parent:body,children:[body],cut:null};
    this.removed+=removed.length;
    const groups=[];
    const visited=this.visited,queue=this.queue;
    for(const seed of remaining){
      if(visited[seed])continue;
      let read=0,write=1;queue[0]=seed;visited[seed]=1;
      while(read<write){
        const i=queue[read++];
        for(const d of this.neighbors){
          const next=i+d;
          if(this.owner[next]===body.id&&!visited[next]){visited[next]=1;queue[write++]=next;}
        }
      }
      groups.push(queue.slice(0,write));
    }
    for(const i of remaining) visited[i]=0;
    this.bodies.delete(body.id);this.dynamics.remove(body);
    const children=[];
    let detached=0;
    const detachedRegions=new Set();
    const keep=groups.find(c=>c.includes(this.anchor)) ??
      groups.reduce((best,c)=>!best||c.length>best.length?c:best,null);
    for(const cells of groups){
      const id=cells===keep?body.id:this.nextId++;
      if(id!==body.id){
        detached++;
        const counts=new Uint32Array(6);
        for(const i of cells)counts[this.zone[i]]++;
        detachedRegions.add(counts.indexOf(Math.max(...counts)));
      }
      const next=this.dynamics.make(this,id,cells,body);
      next.cuts=[...body.cuts,cut];
      this.bodies.set(id,next);children.push(next);
      for(const i of cells)this.owner[i]=id;
    }
    for(const b of this.bodies.values())if(!b.standing)b.rigid.wakeUp();
    return {removed,detached,detachedRegions:[...detachedRegions],parent:body,children,cut};
  }

  advance(dt) {
    if(![...this.bodies.values()].some(b=>!b.standing&&b.rigid.sleepState!==2))return false;
    this.accumulator+=Math.min(dt,.1);
    while(this.accumulator>=1/90){
      this.dynamics.step(1/90,this.bodies);
      this.accumulator-=1/90;
    }
    return true;
  }
}
