import * as T from 'three';
export async function makeHair(){
 const [spec,bytes]=await Promise.all([fetch('../data/hair.json').then(r=>r.json()),fetch('../data/hair-display.gz').then(r=>new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())]);const [n,f]=new Uint32Array(bytes,0,2),group=new T.Group();
 const hair=new T.BufferGeometry();hair.setAttribute('position',new T.BufferAttribute(new Float32Array(bytes,8,n*3),3));hair.setIndex(new T.BufferAttribute(new Uint32Array(bytes,8+n*12,f*3),1));hair.computeVertexNormals();group.add(new T.Mesh(hair,new T.MeshStandardMaterial({color:'#42342d',roughness:.64,side:T.DoubleSide})));
 const scalp=new T.BufferGeometry();scalp.setAttribute('position',new T.Float32BufferAttribute(spec.scalp.flat(),3));const ix=[];for(let y=0;y<14;y++)for(let x=0;x<14;x++){const i=y*15+x;ix.push(i,i+1,i+16,i,i+16,i+15)}scalp.setIndex(ix);scalp.computeVertexNormals();group.add(new T.Mesh(scalp,new T.MeshStandardMaterial({color:'#c9937d',roughness:.9,side:T.DoubleSide})));
 const c=new T.Vector3();for(const r of spec.roots)c.add(new T.Vector3(...r));c.multiplyScalar(1/spec.roots.length);c.z+=2;return {group,center:c.toArray(),spec};
}
