import * as T from 'three';
import {brushDistance,cutRadius} from './range-volume.js';

// Bounded material queries at display resolution. Sample between the baked values
// so the material rim is continuous as the brush crosses the structural grid.
function envelopeAt(sim,field,p){
  const a=p.map((v,k)=>(v/sim.pitch-sim.lo[k])*2-.5),base=a.map(Math.floor);
  const [w,h,d]=sim.size.map(n=>n*2);
  if(base.some((n,k)=>n<0||n+1>=[w,h,d][k]))return -127;
  const f=a.map((v,k)=>v-base[k]);
  let sum=0;
  for(let z=0;z<2;z++)for(let y=0;y<2;y++)for(let x=0;x<2;x++)
    sum+=field[base[0]+x+w*(base[1]+y+h*(base[2]+z))]*(x?f[0]:1-f[0])*(y?f[1]:1-f[1])*(z?f[2]:1-f[2]);
  return sum;
}

function gridIndex(sim,x,y,z){
  const a=Math.floor(x/sim.pitch)-sim.lo[0],b=Math.floor(y/sim.pitch)-sim.lo[1],c=Math.floor(z/sim.pitch)-sim.lo[2];
  return a+b*sim.size[0]+c*sim.xy;
}
function nearOwner(sim,i,allowed){
  if(allowed.has(sim.owner[i]))return sim.owner[i];
  for(let r=1;r<=2;r++){
    let owner=0,best=Infinity;
    for(let z=-r;z<=r;z++)for(let y=-r;y<=r;y++)for(let x=-r;x<=r;x++){
      const d=x*x+y*y+z*z;
      if(d>=best)continue;
      const id=sim.owner[i+x+y*sim.size[0]+z*sim.xy];
      if(allowed.has(id)){best=d;owner=id;}
    }
    if(owner)return owner;
  }
  return 0;
}

function cutGeometry(sim,field,body,cut,material){
  const axis=new T.Vector3(...cut.d), tangent=new T.Vector3(0,0,1);
  if(Math.abs(tangent.dot(axis))>.9)tangent.set(1,0,0);
  tangent.cross(axis).normalize();
  const cross=axis.clone().cross(tangent),origin=new T.Vector3(...cut.p);
  const rings=[],arc=Math.ceil(Math.PI*.5*cut.radius/5),around=Math.ceil(Math.PI*2*cut.radius/5);
  for(let i=0;i<=arc;i++){const a=-Math.PI*.5+i/arc*Math.PI*.5;rings.push([cut.radius*Math.sin(a),Math.cos(a),Math.sin(a)]);}
  const steps=Math.ceil(cut.depth/5);
  for(let i=1;i<=steps;i++)rings.push([cut.depth*i/steps,1,0]);
  for(let i=1;i<=arc;i++){const a=i/arc*Math.PI*.5;rings.push([cut.depth+cut.radius*Math.sin(a),Math.cos(a),Math.sin(a)]);}
  const verts=[],norms=[],shades=[];
  const allowed=new Set(sim.bodies.keys()),otherCuts=body.cuts.filter(c=>c!==cut);
  function write(v){verts.push(...v.p);norms.push(...v.n);shades.push(...v.color);}
  function tri(a,b,c){
    if(a.s<=0&&b.s<=0&&c.s<=0)return;
    const mid=a.p.map((v,k)=>(v+b.p[k]+c.p[k])/3);
    if(nearOwner(sim,gridIndex(sim,...mid),allowed)!==body.id)return;
    const poly=[];let prev=c;
    for(const curr of [a,b,c]){
      if((prev.s>0)!==(curr.s>0)){
        const t=prev.s/(prev.s-curr.s);
        const mix=key=>prev[key].map((v,k)=>v+t*(curr[key][k]-v));
        poly.push({p:mix('p'),n:mix('n'),color:mix('color')});
      }
      if(curr.s>0)poly.push(curr);prev=curr;
    }
    for(let i=2;i<poly.length;i++){write(poly[0]);write(poly[i-1]);write(poly[i]);}
  }
  let last;
  for(const [along,radial,axial] of rings){
    const row=[];
    for(let j=0;j<around;j++){
      const angle=2*Math.PI*j/around;
      const side=tangent.clone().multiplyScalar(Math.cos(angle)).addScaledVector(cross,Math.sin(angle));
      const t=Math.max(0,Math.min(cut.depth,along));
      const unit=side.multiplyScalar(radial).addScaledVector(axis,axial);
      const radius=cutRadius(cut,unit.x,unit.y,unit.z,t);
      const p=origin.clone().addScaledVector(axis,t).addScaledVector(unit,radius).toArray();
      const n=new T.Vector3(...[0,1,2].map(k=>{
        const a=p.slice(),b=p.slice();a[k]-=.55;b[k]+=.55;
        return brushDistance(a,cut)-brushDistance(b,cut);
      })).normalize().toArray();
      let s=envelopeAt(sim,field,p);
      for(const other of otherCuts)s=Math.min(s,brushDistance(p,other));
      // A shallow contrasting rim gives way to the darker composite core.
      const rim=Math.exp(-Math.max(0,s)/6);
      const band=Math.exp(-((s-5)**2)/8);
      const core=cut.metal?[.18,.145,.093]:[.081,.092,.086];
      const color=core.map((v,k)=>v+rim*[.33,.27,.20][k]+band*.08);
      row.push({p,n,s,color});
    }
    if(last)for(let j=0;j<around;j++){const k=(j+1)%around;tri(last[j],row[j],last[k]);tri(last[k],row[j],row[k]);}
    last=row;
  }
  if(!verts.length)return null;
  const geo=new T.BufferGeometry();
  geo.setAttribute('position',new T.Float32BufferAttribute(verts,3));
  geo.setAttribute('normal',new T.Float32BufferAttribute(norms,3));
  geo.setAttribute('color',new T.Float32BufferAttribute(shades,3));
  return new T.Mesh(geo,material);
}

export class RangeSurface {
  constructor(sim,field,root,layers){
    Object.assign(this,{sim,field,root,layers});this.parts=new Map();
    this.proxyBox=new T.BoxGeometry();
    this.shadowOnly=new T.MeshBasicMaterial({colorWrite:false,depthWrite:false});
    this.cap=new T.MeshStandardMaterial({vertexColors:true,roughness:.72,metalness:.24,side:T.DoubleSide});
    this.cap.onBeforeCompile=shader=>{
      shader.vertexShader='varying vec3 finishPos;\n'+shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nfinishPos=position;');
      shader.fragmentShader='varying vec3 finishPos;\n'+shader.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
        float grain=sin(dot(finishPos,vec3(.81,.44,.67))+sin(dot(finishPos,vec3(.061,.11,.17)))*2.);
        diffuseColor.rgb*=1.+.048*grain;`);
    };
  }
  disposePart(part){
    this.root.remove(part.group);
    for(const o of part.group.children){
      if(o.isPoints){
        if(o.geometry.index){
          // The occupancy edit owns its index. The attribute buffers are shared
          // with surviving fragments and must remain resident.
          o.geometry.attributes={};o.geometry.dispose();
        }
        o.material.dispose();
      }
      else if(o.isInstancedMesh)o.dispose();
      else o.geometry.dispose();
    }
  }
  create(body,lists){
    const group=new T.Group();group.matrixAutoUpdate=false;
    const rotation=new T.Matrix3();
    for(let l=0;l<this.layers.length;l++){
      const layer=this.layers[l],indices=lists?.[l];
      if(lists&&!indices?.length)continue;
      let geo=layer.geo;
      if(indices){geo=new T.BufferGeometry();for(const [k,a] of Object.entries(layer.geo.attributes))geo.setAttribute(k,a);geo.setIndex(new T.BufferAttribute(indices,1));}
      const mat=layer.mat.clone();mat.uniforms={...layer.mat.uniforms,partRotation:{value:rotation}};
      const points=new T.Points(geo,mat);points.frustumCulled=false;group.add(points);
    }
    for(const cut of body.cuts){
      const cap=cutGeometry(this.sim,this.field,body,cut,this.cap);
      if(cap)group.add(cap);
    }
    const hull=new T.InstancedMesh(this.proxyBox,this.shadowOnly,body.rigid.shapes.length);
    const matrix=new T.Matrix4();
    body.rigid.shapes.forEach((box,i)=>{
      const pos=body.rigid.shapeOffsets[i].vadd(body.origin).scale(1000);
      matrix.makeScale(...box.halfExtents.scale(2000).toArray()).setPosition(...pos.toArray());
      hull.setMatrixAt(i,matrix);
    });
    hull.castShadow=true;hull.frustumCulled=false;group.add(hull);
    this.parts.set(body.id,{group,rotation,lists});this.root.add(group);
  }
  reset(){
    for(const p of this.parts.values())this.disposePart(p);
    this.parts.clear();this.create(this.sim.bodies.get(1),null);this.sync();
  }
  change(result){
    if(!result.cut)return;
    const prev=this.parts.get(result.parent.id);
    const lists=new Map(result.children.map(b=>[b.id,[]]));
    const allowed=new Set(lists.keys()),cache=new Map();
    for(let l=0;l<this.layers.length;l++){
      const layer=this.layers[l],attr=layer.geo.attributes.position;
      const old=prev.lists?.[l],dest=new Map(result.children.map(b=>[b.id,[]]));
      const a=attr.array,pitch=layer.pitch,cut=result.cut;
      const min=cut.p.map((x,k)=>Math.min(x,x+cut.depth*cut.d[k])-cut.radius*1.08);
      const max=cut.p.map((x,k)=>Math.max(x,x+cut.depth*cut.d[k])+cut.radius*1.08);
      const count=prev.lists?(old?.length??0):attr.count;
      for(let j=0;j<count;j++){
        const v=old?old[j]:j, x=(a[v*3]+.5)*pitch,y=(a[v*3+1]+.5)*pitch,z=(a[v*3+2]+.5)*pitch;
        if(x>=min[0]&&x<=max[0]&&y>=min[1]&&y<=max[1]&&z>=min[2]&&z<=max[2]&&brushDistance([x,y,z],cut)<=0)continue;
        const cell=layer.cell[v];let id=this.sim.owner[cell];
        if(!allowed.has(id)){
          if(!cache.has(cell))cache.set(cell,nearOwner(this.sim,cell,allowed));
          id=cache.get(cell);
        }
        if(id)dest.get(id).push(v);
      }
      for(const [id,arr] of dest)lists.get(id)[l]=new Uint32Array(arr);
    }
    this.disposePart(prev);this.parts.delete(result.parent.id);
    for(const b of result.children)this.create(b,lists.get(b.id));
    this.sync();
  }
  sync(){
    for(const [id,part] of this.parts){
      const b=this.sim.bodies.get(id),q=b.rigid.quaternion;
      part.group.matrix.makeRotationFromQuaternion(new T.Quaternion(q.x,q.y,q.z,q.w));part.rotation.setFromMatrix4(part.group.matrix);
      const center=new T.Vector3(...b.origin.toArray()).multiplyScalar(1000).applyMatrix3(part.rotation);
      const pos=new T.Vector3(...b.rigid.position.toArray()).multiplyScalar(1000).sub(center);
      part.group.matrix.setPosition(pos);part.group.matrixWorldNeedsUpdate=true;
    }
  }
}

export function surfaceCells(sim,xyz,pitch){
  const ids=new Uint32Array(xyz.length/3);
  for(let i=0;i<ids.length;i++)ids[i]=gridIndex(sim,(xyz[i*3]+.5)*pitch,(xyz[i*3+1]+.5)*pitch,(xyz[i*3+2]+.5)*pitch);
  return ids;
}
