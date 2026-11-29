import * as T from 'three';
import {vertex, fragment, lighting} from './voxel-surface.js';
import {RangeVolume} from './range-volume.js';

const groups=['pants','sweater','jacket','satchel','glove','boots','mechanical','skin','eyes','hat','strands','lashes'];
async function bytes(name){
  const r=await fetch('data/'+name+'.gz'); if(!r.ok)throw Error(name+' '+r.status);
  return new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}
const deform = `
uniform sampler2D shifts;
uniform vec3 gridSize,gridLo;
uniform float damagePitch;
float displacement(vec3 positionMM){
  vec3 cell=floor(positionMM/damagePitch)-gridLo;
  float id=cell.x+gridSize.x*(cell.y+gridSize.y*cell.z);
  vec2 uv=(vec2(mod(id,1024.),floor(id/1024.))+.5)/vec2(1024.,ceil(gridSize.x*gridSize.y*gridSize.z/1024.));
  return floor(texture2D(shifts,uv).r*255.+.5);
}`;
const movingVertex=deform+vertex.replace('centerView = (viewMatrix',`
    float shift=displacement((grid+.5)*pitch);
    if(shift>254.){gl_Position=vec4(2.,2.,2.,1.);gl_PointSize=1.;return;}
    grid.z-=shift*damagePitch/pitch;
    centerView = (modelViewMatrix`);
const staticVertex=vertex.replace('centerView = (viewMatrix','centerView = (modelViewMatrix');

function surfaceMesh(group,part,buffer,material){
  const n=part.vertices,off=part.meshOffset, dv=new DataView(buffer);
  const xyz=new Float32Array(n*3);
  for(let i=0;i<xyz.length;i++)xyz[i]=dv.getInt16(off+i*2,true)*.1;
  const color=new Uint8Array(buffer,off+6*n,3*n);
  const count=part.triangles*3, idx=new Uint32Array(count);
  for(let j=0;j<count;j++)idx[j]=dv.getUint32(off+9*n+j*4,true);
  const g=new T.BufferGeometry();
  g.setAttribute('position',new T.BufferAttribute(xyz,3));
  g.setAttribute('color',new T.BufferAttribute(color,3,true));g.setIndex(new T.BufferAttribute(idx,1));
  g.computeVertexNormals();g.computeBoundingBox();
  const mesh=new T.Mesh(g,material);mesh.userData.layer=group;
  return mesh;
}

export async function loadTargets(view,progress){
  const model=await (await fetch('data/model.json')).json();
  const [solid,reference]=await Promise.all([bytes('range-volume'),bytes('mesh')]);
  const sim=new RangeVolume(solid);
  const texture=new T.DataTexture(sim.drop,1024,sim.drop.length/1024,T.RedFormat);
  texture.unpackAlignment=1;texture.needsUpdate=true;
  const voxel=new T.Group(), mesh=new T.Group(), colliders=[];
  const moveUniforms={shifts:{value:texture},gridSize:{value:new T.Vector3(...sim.size)},gridLo:{value:new T.Vector3(...sim.lo)},damagePitch:{value:sim.pitch}};
  const common={camRot:{value:view.rotation},viewport:{value:view.pixels},proj:{value:view.camera.projectionMatrix}};
  const materials={};
  for(const group of groups){
    const fiber=['strands','lashes'].includes(group);
    const [packed,planes]=await Promise.all([bytes(group+'-lod'),fiber?null:bytes(group+'-lod-planes')]);
    const n=packed.byteLength/12, dv=new DataView(packed);
    const xyz=new Int16Array(3*n), rgb=new Uint8Array(3*n), norm=new Int8Array(3*n);
    for(let i=0;i<n;i++)for(let k=0;k<3;k++){
      xyz[3*i+k]=dv.getInt16(12*i+k*2,true);rgb[3*i+k]=dv.getUint8(12*i+6+k);norm[3*i+k]=dv.getInt8(12*i+9+k);
    }
    const geo=new T.BufferGeometry();
    geo.setAttribute('position',new T.BufferAttribute(xyz,3));
    geo.setAttribute('ink',new T.BufferAttribute(rgb,3,true));geo.setAttribute('surface',new T.BufferAttribute(norm,3,true));
    if(planes)geo.setAttribute('planeCode',new T.BufferAttribute(new Int8Array(planes),3));
    const gloss=group==='mechanical'?.21:group==='eyes'?.8:.025;
    const uniforms={...common,...moveUniforms,pitch:{value:model.lodPitch},fiber:{value:+fiber},block:{value:.025},reconstruct:{value:true},gloss:{value:gloss}};
    const mat=new T.ShaderMaterial({defines:planes?{LOCAL_PLANE:1}:{},uniforms,vertexShader:movingVertex,fragmentShader:fragment});
    const cloud=new T.Points(geo,mat);cloud.frustumCulled=false;voxel.add(cloud);
    if(fiber){
      const m=new T.ShaderMaterial({uniforms,vertexShader:staticVertex,fragmentShader:fragment});
      const other=new T.Points(geo,m);other.frustumCulled=false;mesh.add(other);
    }else{
      const key=String(gloss);
      materials[key]??=new T.ShaderMaterial({side:T.DoubleSide,vertexColors:true,uniforms:{...common,gloss:{value:gloss}},
        vertexShader:'varying vec3 ink,norm;void main(){ink=color;norm=normal;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
        fragmentShader:`uniform mat3 camRot;uniform float gloss;varying vec3 ink,norm;void main(){vec3 albedo=ink,n=normalize(norm);${lighting}}`});
      for(const p of model.parts.filter(p=>p.group===group&&p.triangles)){
        const obj=surfaceMesh(group,p,reference,materials[key]);mesh.add(obj);colliders.push(obj);
      }
    }
    progress(group);
  }

  const cutMat=new T.MeshStandardMaterial({side:T.DoubleSide,vertexColors:true,roughness:.83,metalness:.16});
  const cuts=new T.Group();voxel.add(cuts);
  function rebuildCuts(){
    for(const o of [...cuts.children]){cuts.remove(o);o.geometry.dispose();}
    for(const body of sim.bodies.values()){
      const verts=[],colors=[],indices=[];
      for(const i of body.cells){
        for(let k=0;k<6;k++){
          const j=i+sim.neighbors[k];
          if(!sim.material[j]||sim.owner[j]) continue;
          const p=sim.center(i),axis=k>>1,sgn=k%2?1:-1;
          const u=(axis+1)%3,v=(axis+2)%3;
          const shade= .80+.20*((i*17)%23)/22;
          const col=(sim.material[i]===10?[.34,.27,.17]:sim.material[i]===3?[.43,.43,.36]:[.16,.26,.27]).map(c=>c*shade);
          const start=verts.length/3;
          for(const [a,b] of [[-1,-1],[1,-1],[1,1],[-1,1]]){
            const q=p.slice();q[axis]+=sgn*sim.pitch*.5;q[u]+=a*sim.pitch*.5;q[v]+=b*sim.pitch*.5;
            verts.push(...q);colors.push(...col);
          }
          const corners=sgn>0?[0,1,2,0,2,3]:[0,2,1,0,3,2];
          for(const c of corners)indices.push(start+c);
        }
      }
      if(!indices.length)continue;
      const g=new T.BufferGeometry();
      g.setAttribute('position',new T.Float32BufferAttribute(verts,3));g.setAttribute('color',new T.Float32BufferAttribute(colors,3));
      g.setIndex(indices);g.computeVertexNormals();
      const obj=new T.Mesh(g,cutMat);obj.userData.body=body.id;cuts.add(obj);
    }
  }
  function sync(){texture.needsUpdate=true;for(const obj of cuts.children)obj.position.z=-sim.pitch*sim.bodies.get(obj.userData.body).offset;}
  return {voxel,mesh,sim,colliders,rebuildCuts,sync};
}
