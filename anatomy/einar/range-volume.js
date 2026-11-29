// Integer occupancy is the authority for hits, support, moving fragments and new cut faces.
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
    this.world = new Int32Array(this.material.length);
    this.drop = new Uint8Array(Math.ceil(this.material.length/1024)*1024);
    this.floor = Math.floor(this.members[0]/this.xy);
    this.reset();
  }

  reset() {
    this.owner.fill(0); this.world.fill(0); this.drop.fill(255);
    for(const i of this.members){this.owner[i]=1; this.world[i]=i+1; this.drop[i]=0;}
    this.bodies = new Map([[1,{id:1,cells:this.members,offset:0,speed:0,travel:0,rest:true}]]);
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
      const wi=cell[0]+cell[1]*stride[1]+cell[2]*stride[2], source=this.world[wi]-1;
      if(source>=0)return {source, body:this.owner[source], distance:t, point:origin.map((v,k)=>v+t*dir[k])};
      const k=edge.indexOf(Math.min(...edge));
      t=edge[k];edge[k]+=dt[k];cell[k]+=step[k];
    }
    return null;
  }

  strike(hit, dir, radius, depth) {
    const body=this.bodies.get(hit.body);
    const removed=[],remaining=[];
    for(const i of body.cells){
      const p=this.center(i);
      p[2]-=body.offset*this.pitch;
      const x=p[0]-hit.point[0], y=p[1]-hit.point[1], z=p[2]-hit.point[2];
      const along=x*dir[0]+y*dir[1]+z*dir[2];
      // A rounded-ended gameplay brush, measured in world coordinates.
      const end=Math.max(0,Math.min(depth,along));
      if((x-end*dir[0])**2+(y-end*dir[1])**2+(z-end*dir[2])**2<=radius**2){
        this.world[i-body.offset*this.xy]=0;
        this.owner[i]=0; this.drop[i]=255; removed.push(i);
      }else remaining.push(i);
    }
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
    this.bodies.delete(body.id);
    let detached=0;
    const detachedRegions=new Set();
    // The torso fixture holds its connected material. Other components are free bodies.
    const keep=body.id===1?groups.find(c=>c.includes(this.anchor)):
      groups.reduce((best,c)=>!best||c.length>best.length?c:best,null);
    for(const cells of groups){
      const id=cells===keep?body.id:this.nextId++;
      if(id!==body.id){
        detached++;
        const counts=new Uint32Array(6);
        for(const i of cells)counts[this.zone[i]]++;
        detachedRegions.add(counts.indexOf(Math.max(...counts)));
      }
      const next={id,cells,offset:body.offset,speed:body.speed,travel:0,rest:id===1};
      this.bodies.set(id,next);
      for(const i of cells)this.owner[i]=id;
      if(id!==1)next.bottom=cells.filter(i=>this.owner[i-this.xy]!==id);
    }
    // Removing material can also remove a support under an already resting piece.
    for(const b of this.bodies.values())if(b.id!==1)b.rest=false;
    return {removed,detached,detachedRegions:[...detachedRegions]};
  }

  advance(dt) {
    let changed=false;
    const sorted=[...this.bodies.values()].filter(b=>b.id!==1&&!b.rest)
      .sort((a,b)=>a.cells[0]-a.offset*this.xy-(b.cells[0]-b.offset*this.xy));
    for(const body of sorted){
      body.speed+=dt*6400;
      body.travel+=dt*body.speed;
      while(body.travel>=this.pitch){
        body.travel-=this.pitch;
        const blocked=body.bottom.some(i=>{
          const at=i-body.offset*this.xy;
          return Math.floor(at/this.xy)<=this.floor || this.world[at-this.xy]!==0;
        });
        if(blocked){body.speed=0;body.travel=0;body.rest=true;break;}
        for(const i of body.cells)this.world[i-body.offset*this.xy]=0;
        body.offset++;
        for(const i of body.cells){this.world[i-body.offset*this.xy]=i+1;this.drop[i]=body.offset;}
        changed=true;
        for(const other of this.bodies.values())if(other.rest&&other.id!==1)other.rest=false;
      }
    }
    return changed;
  }
}
