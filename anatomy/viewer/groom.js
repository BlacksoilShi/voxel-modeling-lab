import * as T from 'three';

export async function loadGroom(id) {
  const response=await fetch('../data/groom-'+id+'.gz');
  if(!response.ok)throw Error('毛发束加载失败 '+response.status);
  const raw=await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const [count,steps]=new Uint32Array(raw,0,2),origin=new Float32Array(raw,8,3);
  const centers=new Uint16Array(raw,20,count*steps*3);
  const radii=new Uint8Array(raw,20+centers.byteLength,count),tints=new Uint8Array(raw,20+centers.byteLength+count,count);
  const sides=3,total=count*steps*sides;
  const positions=new Float32Array(total*3),normals=new Int8Array(total*3),colors=new Uint8Array(total*3);
  const index=new Uint32Array(count*(steps-1)*sides*6);
  const direction=new T.Vector3(),u=new T.Vector3(),v=new T.Vector3(),out=new T.Vector3();
  const radial=Array.from({length:sides},(_,i)=>[Math.cos(2*Math.PI*i/sides),Math.sin(2*Math.PI*i/sides)]);
  let at=0;
  for(let strand=0;strand<count;strand++){
    const tone=tints[strand]/255,rootRadius=radii[strand]/4096;
    for(let j=0;j<steps;j++){
      const pos=3*(strand*steps+j),prev=j===0?pos:pos-3,next=j===steps-1?pos:pos+3;
      out.set(centers[next]-centers[prev],centers[next+1]-centers[prev+1],centers[next+2]-centers[prev+2]);
      if(out.lengthSq()>.01)direction.copy(out).normalize();else if(j===0)direction.set(0,0,1);
      if(j===0){u.set(Math.abs(direction.x)<.8?1:0,Math.abs(direction.x)<.8?0:1,0);}
      u.addScaledVector(direction,-u.dot(direction)).normalize();v.crossVectors(direction,u);
      const t=j/(steps-1),radius=rootRadius*(1-.9*t*t),base=(strand*steps+j)*sides;
      for(let k=0;k<sides;k++){
        const [c,s]=radial[k];out.copy(u).multiplyScalar(c).addScaledVector(v,s);
        for(let h=0;h<3;h++){
          positions[3*(base+k)+h]=origin[h]+centers[pos+h]/128+out.getComponent(h)*radius;
          normals[3*(base+k)+h]=Math.round(out.getComponent(h)*127);
        }
        colors.set([Math.round(7+tone*24+3*t),Math.round(4+tone*14+2*t),Math.round(3+tone*9+t)],3*(base+k));
        if(j+1<steps){
          const a=base+k,b=base+(k+1)%sides;
          index[at++]=a;index[at++]=b;index[at++]=a+sides;index[at++]=b;index[at++]=b+sides;index[at++]=a+sides;
        }
      }
    }
  }
  const g=new T.BufferGeometry();
  g.setAttribute('position',new T.BufferAttribute(positions,3));g.setAttribute('normal',new T.BufferAttribute(normals,3,true));g.setAttribute('color',new T.BufferAttribute(colors,3,true));g.setIndex(new T.BufferAttribute(index,1));
  return new T.Mesh(g,new T.MeshStandardMaterial({vertexColors:true,roughness:.44}));
}
