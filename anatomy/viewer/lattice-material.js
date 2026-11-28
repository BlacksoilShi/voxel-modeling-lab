import * as T from 'three';
import {makeField} from './motion-lattice.js';
import {conform} from './conforming-mesh.js';

const glsl=`
uniform highp sampler3D motionGrid;
uniform vec3 gridOrigin,gridSize;
uniform float gridStep;
vec3 fieldAt(ivec3 i){return texelFetch(motionGrid,i,0).xyz;}
vec3 gradientAt(ivec3 i,int axis){return texelFetch(motionGrid,i+ivec3(0,0,(axis+1)*int(gridSize.z)),0).xyz;}
void localPose(vec3 p,out vec3 moved,out mat3 J){
  vec3 q=clamp((p-gridOrigin)/gridStep,vec3(0.),gridSize-1.);
  ivec3 cell=ivec3(min(floor(q),gridSize-2.));
  vec3 f=q-vec3(cell);
  int a=f.x>=f.y?(f.x>=f.z?0:2):(f.y>=f.z?1:2);
  int c=f.x<=f.y?(f.x<=f.z?0:2):(f.y<=f.z?1:2);
  if(a==c){a=0;c=2;}
  int b=3-a-c;
  ivec3 ea=ivec3(0),eb=ivec3(0);ea[a]=1;eb[b]=1;
  vec3 s=fieldAt(cell),u=fieldAt(cell+ea),v=fieldAt(cell+ea+eb),w=fieldAt(cell+ivec3(1));
  J=mat3(1.);
  vec4 weights=vec4(1.-f[a],f[a]-f[b],f[b]-f[c],f[c]);
  for(int k=0;k<3;k++)J[k]+=weights.x*gradientAt(cell,k)+weights.y*gradientAt(cell+ea,k)
    +weights.z*gradientAt(cell+ea+eb,k)+weights.w*gradientAt(cell+ivec3(1),k);
  moved=p+s+(u-s)*f[a]+(v-u)*f[b]+(w-v)*f[c];
}`;
export function createLatticeView(name){
  const field=makeField(name),{origin,size,step}=field.domain;
  const N=field.data.length/4,packed=new Float32Array(N*16);
  const tex=new T.Data3DTexture(packed,size[0],size[1],size[2]*4);
  function update(params){
    field.update(params);packed.set(field.data);
    // Average neighbouring tangents for continuous lighting across tet faces.
    // Vertex positions continue to use the exact affine map of the cell.
    const strides=[1,size[0],size[0]*size[1]];
    for(let a=0;a<3;a++)for(let i=0;i<N;i++){
      const coord=Math.floor(i/strides[a])%size[a];
      const lo=i-(coord>0?strides[a]:0),hi=i+(coord<size[a]-1?strides[a]:0);
      const inv=1/(step*((hi-lo)/strides[a]));
      for(let k=0;k<3;k++)packed[((a+1)*N+i)*4+k]=(field.data[hi*4+k]-field.data[lo*4+k])*inv;
    }
    tex.needsUpdate=true;
  }
  tex.format=T.RGBAFormat;tex.type=T.FloatType;tex.minFilter=tex.magFilter=T.NearestFilter;tex.needsUpdate=true;
  const colors=new Map();
  function material(source){
    const key=source.color.getHex();
    if(colors.has(key))return colors.get(key);
    const m=new T.MeshStandardMaterial({color:key,roughness:source.roughness,side:T.DoubleSide});
    m.onBeforeCompile=s=>{
      Object.assign(s.uniforms,{motionGrid:{value:tex},gridOrigin:{value:new T.Vector3(...origin)},gridSize:{value:new T.Vector3(...size)},gridStep:{value:step}});
      s.vertexShader=glsl+"\n"+s.vertexShader.replace('#include <beginnormal_vertex>',`#include <beginnormal_vertex>
      vec3 posed;mat3 J;localPose(position,posed,J);objectNormal=transpose(inverse(J))*objectNormal;`).replace('#include <begin_vertex>','vec3 transformed=posed;');
    };
    m.customProgramCacheKey=()=>'conforming-lattice';colors.set(key,m);return m;
  }
  return {field,update,mesh(geometry,source,wall){
    const mat=material(source);
    // Heart walls have independent opacity controls even when another label shares their tint.
    const m=wall?new T.MeshStandardMaterial().copy(mat):mat;
    if(wall){m.onBeforeCompile=mat.onBeforeCompile;m.customProgramCacheKey=mat.customProgramCacheKey;}
    return {geometry:conform(geometry,field.domain,name),material:m};
  }};
}
