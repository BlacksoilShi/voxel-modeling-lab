import * as T from 'three';

export async function loadGroom(id) {
  const response=await fetch('../data/groom-'+id+'.gz');
  if(!response.ok)throw Error('毛发束加载失败 '+response.status);
  const raw=await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const [count,steps]=new Uint32Array(raw,0,2),origin=new Float32Array(raw,8,3);
  const centers=new Uint16Array(raw,20,count*steps*3);
  const radii=new Uint8Array(raw,20+centers.byteLength,count),tints=new Uint8Array(raw,20+centers.byteLength+count,count);
  const bodyHair=id==='body-hair',precision=bodyHair?32:128;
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
          positions[3*(base+k)+h]=origin[h]+centers[pos+h]/precision+out.getComponent(h)*radius;
          normals[3*(base+k)+h]=Math.round(out.getComponent(h)*127);
        }
        const pigment=bodyHair?[40+tone*34,24+tone*22,17+tone*14]:[7+tone*24+3*t,4+tone*14+2*t,3+tone*9+t];
        colors.set(pigment,3*(base+k));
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

// Elliptical, tapering sections follow the same guides used by the solid voxel head.
let packedLocks;
async function readLocks(){
  const response=await fetch('../data/groom-locks.gz');
  if(!response.ok)throw Error('发束加载失败 '+response.status);
  return new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}
export async function loadLocks(coarse=false){
  packedLocks??=readLocks().catch(e=>{packedLocks=null;throw e;});
  const bytes=await packedLocks;
  const [count,steps]=new Uint32Array(bytes,0,2),origin=new Float32Array(bytes,8,3);
  const q=new Uint16Array(bytes,20,count*steps*3),width=new Uint8Array(bytes,20+q.byteLength);
  // Keep a continuous undercoat beneath the individual near-field fibers.
  const cols=3,total=count*steps*cols;
  const positions=new Float32Array(total*3),colors=new Uint8Array(total*3),uv=new Float32Array(total*2);
  const tangents=new Int8Array(total*3),surfaceNormals=new Int8Array(total*3);
  const index=new Uint32Array(count*(steps-1)*(cols-1)*6);
  const center=new T.Vector3(),axis=new T.Vector3(),normal=new T.Vector3(),across=new T.Vector3(),v=new T.Vector3();
  let at=0;
  for(let strand=0;strand<count;strand++){
    const tone=.28+.72*((strand*16807%1009)/1009);
    for(let j=0;j<steps;j++){
      const k=strand*steps+j,p=k*3,a=(k-Math.min(j,2))*3,b=(k+Math.min(steps-1-j,2))*3,t=j/(steps-1);
      center.set(origin[0]+q[p]/128,origin[1]+q[p+1]/128,origin[2]+q[p+2]/128);
      axis.set(q[b]-q[a],q[b+1]-q[a+1],q[b+2]-q[a+2]).normalize();
      if(axis.lengthSq()<.1)axis.set(0,0,-1);
      normal.set(center.x+.7,center.y+70,(center.z-1544)*.82).normalize();
      across.crossVectors(axis,normal).normalize();normal.crossVectors(across,axis).normalize();
      const rand=((strand*173)%1021)/1021;
      const w=width[k]/64;
      const light=tone*(.52+.48*t)*(.52+.70*rand);
      for(let h=0;h<cols;h++){
        const x=h-1,i=k*cols+h;
        const spread=x*w*(coarse?1.18:1.06);
        const rise=w*(.30+(.12+.1*rand)*(1-x*x))+.28*t*rand;
        v.copy(center).addScaledVector(across,spread).addScaledVector(normal,rise-(coarse?0:.75))
          .addScaledVector(axis,(rand-.5)*4.8*t*t);
        v.toArray(positions,3*i);tangents.set([axis.x*127,axis.y*127,axis.z*127],3*i);
        // Broad diffuse response follows the lock envelope, while the
        // narrow directional highlight uses its actual strand tangent.
        v.copy(normal).addScaledVector(across,.22*x).addScaledVector(axis,.09*Math.sin(3*t)).normalize();
        surfaceNormals.set([v.x*127,v.y*127,v.z*127],3*i);
        const strandTone=light*(1-.13*x*x);
        colors.set([4+17*strandTone,2+10*strandTone,2+7*strandTone],3*i);
        uv.set([x+.11*rand,t],2*i);
        if(j+1<steps&&h<cols-1){
          index.set([i,i+1,i+cols,i+1,i+cols+1,i+cols],at);at+=6;
        }
      }
    }
  }
  const g=new T.BufferGeometry();
  g.setAttribute('position',new T.BufferAttribute(positions,3));
  g.setAttribute('lockAxis',new T.BufferAttribute(tangents,3,true));
  g.setAttribute('color',new T.BufferAttribute(colors,3,true));g.setAttribute('uv',new T.BufferAttribute(uv,2));
  g.setIndex(new T.BufferAttribute(index,1));g.setAttribute('normal',new T.BufferAttribute(surfaceNormals,3,true));
  const mat=new T.MeshStandardMaterial({vertexColors:true,side:T.DoubleSide,roughness:.72,alphaToCoverage:true,alphaTest:.05});
  mat.onBeforeCompile=s=>{
    s.vertexShader='attribute vec3 lockAxis; varying vec3 hairAxis; varying vec2 lockUV;\n'+s.vertexShader.replace('#include <uv_vertex>','#include <uv_vertex>\nlockUV=uv;hairAxis=mat3(modelViewMatrix)*lockAxis;');
    s.fragmentShader='varying vec3 hairAxis; varying vec2 lockUV;\n'+s.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
      float phase=lockUV.x*22.+2.*sin(lockUV.y*5.+lockUV.x*3.);
      float fibers=sin(phase)*(1.-smoothstep(.5,3.,fwidth(phase)));
      diffuseColor.rgb*=.90+.34*fibers+.15*lockUV.y;`);
    // Break up the opaque support ribbon as it tapers into separately drawn fibers.
    s.fragmentShader=s.fragmentShader.replace('#include <alphatest_fragment>',`#include <alphatest_fragment>
      float edge=smoothstep(.54,1.04,abs(lockUV.x));
      float tip=smoothstep(.59,.99,lockUV.y);
      float strand=.5+.5*sin(47.*lockUV.x+1.4*sin(lockUV.y*9.));
      diffuseColor.a*=1.-clamp(.57*edge+tip*(.42+.57*strand),0.,1.);`);
    s.fragmentShader=s.fragmentShader.replace('#include <opaque_fragment>',`
      vec3 strandDir=normalize(hairAxis);
      vec3 h=normalize(normalize(vViewPosition)+normalize(mat3(viewMatrix)*vec3(-1.25,-2.6,1.4)));
      float strandDot=dot(strandDir,h)+.16;
      float sheen=exp(-12.*strandDot*strandDot);
      float breakup=.30+.30*lockUV.y+.22*fibers+.15*cos(7.*lockUV.x+.8*lockUV.y);
      outgoingLight+=vec3(.085,.064,.050)*sheen*max(0.,breakup)*(.3+.7*max(0.,dot(normal,h)));
      #include <opaque_fragment>`);
  };
  const fill=new T.Mesh(g,mat);
  if(coarse)return fill;
  const groom=new T.Group();groom.add(fill,lockFibers(q,width,origin,count,steps));return groom;
}

function lockFibers(q,width,origin,count,steps){
  const texWidth=512,texHeight=Math.ceil(count*steps/texWidth);
  const path=new Float32Array(texWidth*texHeight*4);
  for(let i=0;i<count*steps;i++){
    for(let k=0;k<3;k++)path[4*i+k]=q[3*i+k]/128+origin[k];
    path[4*i+3]=width[i]/64;
  }
  const texture=new T.DataTexture(path,texWidth,texHeight,T.RGBAFormat,T.FloatType);
  texture.needsUpdate=true;
  const fibers=24,coordinates=[],indices=[];
  for(let f=0;f<fibers;f++)for(let j=0;j<steps;j++){
    const i=coordinates.length/3;
    coordinates.push(j,-1,f,j,1,f);
    if(j+1<steps)indices.push(i,i+1,i+2,i+1,i+3,i+2);
  }
  const g=new T.InstancedBufferGeometry();
  g.setAttribute('position',new T.Float32BufferAttribute(coordinates,3));g.setIndex(indices);
  g.setAttribute('guide',new T.InstancedBufferAttribute(Float32Array.from({length:count},(_,i)=>i),1));g.instanceCount=count;
  const mat=new T.ShaderMaterial({
    side:T.DoubleSide,alphaToCoverage:true,
    uniforms:{paths:{value:texture},dims:{value:new T.Vector2(texWidth,texHeight)},pixelHeight:{value:1000}},
    vertexShader:`
      attribute float guide;
      uniform sampler2D paths;uniform vec2 dims;uniform float pixelHeight;
      varying float shade,gloss,coverage,edge;
      float random1(float a){return fract(sin(a)*4375.219);}
      vec4 samplePath(float j){
        float i=guide*${steps}.+clamp(j,0.,${steps-1}.);
        return texture2D(paths,(vec2(mod(i,dims.x),floor(i/dims.x))+.5)/dims);
      }
      void main(){
        float j=position.x,t=j/${steps-1}.,id=guide*29.+position.z;
        float seed=random1(id+.17),tip=random1(id+4.2);
        vec4 c=samplePath(j);vec3 d=samplePath(j+1.).xyz-samplePath(j-1.).xyz;
        vec3 tangent=normalize(d+vec3(.00001));
        vec3 radial=normalize((c.xyz-vec3(-.7,-70.,1544.))*vec3(1.,1.,.82));
        vec3 side=normalize(cross(tangent,radial)+vec3(.00001));
        float lane=(position.z+seed)/${fibers}.*2.-1.;
        float bend=sin(5.*t+6.28*tip)*.24*t;
        vec3 point=c.xyz+side*(lane*c.w*1.14+bend+lane*t*t*(.5+tip));
        point+=radial*(c.w*(.23+.42*(1.-lane*lane))+.3+.58*seed+.65*sin(t*3.14));
        point+=tangent*((tip-.42)*5.*t*t);
        vec3 view=(modelViewMatrix*vec4(point,1.)).xyz;
        vec3 vt=normalize(mat3(modelViewMatrix)*tangent);
        vec3 crossView=normalize(cross(vt,normalize(-view))+vec3(.00001));
        float radius=(.033+.027*seed)*(1.-.87*pow(t,3.));
        float minWidth=max(.0001,-view.z/(projectionMatrix[1][1]*pixelHeight));
        float drawWidth=max(radius,minWidth*.92);
        view+=crossView*position.y*drawWidth;
        coverage=clamp(radius/drawWidth,.16,1.);edge=position.y;
        vec3 key=normalize(mat3(viewMatrix)*vec3(-1.25,-2.6,1.4));
        vec3 h=normalize(key+normalize(-view));
        float kth=dot(vt,h)+.12;
        gloss=exp(-17.*kth*kth)*(.45+.55*tip);
        shade=(.30+.70*seed)*(.62+.38*t)*(.80+.20*dot(normalize(mat3(viewMatrix)*radial),key));
        gl_Position=projectionMatrix*vec4(view,1.);
      }`,
    fragmentShader:`varying float shade,gloss,coverage,edge;
      void main(){
        vec3 pigment=mix(vec3(.013,.008,.005),vec3(.085,.047,.026),shade);
        pigment+=vec3(.092,.070,.051)*gloss*(.55+.45*shade);
        gl_FragColor=vec4(pigment,coverage*(1.-.43*pow(abs(edge),3.)));
        #include <colorspace_fragment>
      }`
  });
  const m=new T.Mesh(g,mat),size=new T.Vector2();
  m.frustumCulled=false;
  m.onBeforeRender=r=>{mat.uniforms.pixelHeight.value=r.getDrawingBufferSize(size).y;};
  return m;
}
