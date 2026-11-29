import * as T from 'three';
import {vertex, fragment, lighting} from './voxel-surface.js';
import {RangeSurface,surfaceCells} from './range-surface.js';
import {RangeVolume} from './range-volume.js';

const groups=['pants','sweater','jacket','satchel','glove','boots','mechanical','skin','eyes','hat','strands','lashes'];
async function bytes(name){
  const r=await fetch('data/'+name+'.gz'); if(!r.ok)throw Error(name+' '+r.status);
  return new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}
const staticVertex=vertex.replace('centerView = (viewMatrix','centerView = (modelViewMatrix');
const movingFragment='uniform mat3 partRotation;\n'+fragment
  .replace('vec3 origin = camRot * vec3((gl_FragCoord.xy - pixelCenter) * mmPerSample, 0.);',
           'vec3 origin = (camRot * vec3((gl_FragCoord.xy - pixelCenter) * mmPerSample, 0.)) * partRotation;')
  .replace('vec3 ray = -camRot[2];','vec3 ray = -camRot[2] * partRotation;')
  .replace('if (fiber>.5', 'n=partRotation*n; strand=partRotation*strand; if (fiber>.5');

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
  const [solid,reference,envelope]=await Promise.all([bytes('range-volume'),bytes('mesh'),bytes('range-envelope')]);
  const sim=new RangeVolume(solid);
  const voxel=new T.Group(),mesh=new T.Group(),colliders=[],layers=[];
  const common={camRot:{value:view.rotation},viewport:{value:view.pixels},proj:{value:view.camera.projectionMatrix}};
  const materials={};
  for(const group of groups){
    const fiber=['strands','lashes'].includes(group);
    const fine=['jacket','satchel','pants','boots','glove','mechanical'].includes(group);
    const keyName=group+(fine?'':'-lod'),pitch=fine?model.pitch[group]:model.lodPitch;
    const [packed,planes]=await Promise.all([bytes(keyName),fiber?null:bytes(keyName+'-planes')]);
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
    const uniforms={...common,pitch:{value:pitch},fiber:{value:+fiber},block:{value:.025},reconstruct:{value:true},gloss:{value:gloss}};
    const mat=new T.ShaderMaterial({defines:planes?{LOCAL_PLANE:1}:{},uniforms,vertexShader:staticVertex,fragmentShader:movingFragment});
    layers.push({geo,mat,pitch,cell:surfaceCells(sim,xyz,pitch)});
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

  const surface=new RangeSurface(sim,new Int8Array(envelope),voxel,layers);
  return {voxel,mesh,sim,colliders,surface};
}
