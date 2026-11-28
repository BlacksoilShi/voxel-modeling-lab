import * as T from 'three';
import {surfaceMaterial} from './tissue-appearance.js';

export async function makeHair(){
  const [spec,bytes]=await Promise.all([
    fetch('../data/hair.json').then(r=>r.json()),
    fetch('../data/hair-display.gz').then(r=>new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())
  ]);
  const [n,f]=new Uint32Array(bytes,0,2),group=new T.Group();
  const hair=new T.BufferGeometry();
  hair.setAttribute('position',new T.BufferAttribute(new Float32Array(bytes,8,n*3),3));
  hair.setIndex(new T.BufferAttribute(new Uint32Array(bytes,8+n*12,f*3),1));
  hair.computeVertexNormals();
  const colors=new Uint8Array(n*3);
  spec.meshRanges.forEach(([first,count],i)=>{
    const tone=(Math.sin(i*452.12)*1729)%1*.5+.5;
    for(let j=first;j<first+count;j++)colors.set([9+tone*20,5+tone*12,3+tone*8],3*j);
  });
  hair.setAttribute('color',new T.BufferAttribute(colors,3,true));
  const shafts=new T.Mesh(hair,new T.MeshStandardMaterial({vertexColors:true,roughness:.42}));
  shafts.castShadow=true;shafts.receiveShadow=true;group.add(shafts);
  const scalp=new T.BufferGeometry(),ix=[];
  scalp.setAttribute('position',new T.Float32BufferAttribute(spec.scalp.flat(),3));
  for(let y=0;y<14;y++)for(let x=0;x<14;x++){const i=y*15+x;ix.push(i,i+1,i+16,i,i+16,i+15);}
  scalp.setIndex(ix);scalp.computeVertexNormals();
  const skin=new T.Mesh(scalp,surfaceMaterial('skin','#d4a58c',scalp));skin.receiveShadow=true;group.add(skin);
  const center=new T.Vector3();
  for(const r of spec.roots)center.add(new T.Vector3(...r));
  center.divideScalar(spec.roots.length);center.z+=2.4;
  // Pick a front-row root so other shafts do not hide the emergence point.
  const root=spec.roots.reduce((a,b)=>Math.hypot(b[0]-10.8,b[1]+105.2)<Math.hypot(a[0]-10.8,a[1]+105.2)?b:a);
  const pick=spec.roots.indexOf(root),[first,count]=spec.meshRanges[pick];
  const centerline=[];
  for(let i=first;i<first+count;i+=16){
    const c=new T.Vector3();for(let k=0;k<16;k++)c.add(new T.Vector3().fromBufferAttribute(hair.attributes.position,i+k));
    centerline.push(c.divideScalar(16));
  }
  const shaftCenter=centerline.reduce((a,b)=>Math.abs(b.z-root[2]-1.1)<Math.abs(a.z-root[2]-1.1)?b:a);
  function isolate(enabled){
    const start=enabled?first*6-12*pick:0,length=enabled?count*6-12:hair.index.count;
    hair.setDrawRange(start,length);
  }
  return {group,center:center.toArray(),root,shaftCenter:shaftCenter.toArray(),isolate,spec};
}
