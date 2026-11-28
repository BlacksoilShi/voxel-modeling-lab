import fs from 'node:fs';import path from 'node:path';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js';import {Vector3} from 'three';
const folder=process.argv[2],loader=new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
for(const file of fs.readdirSync(folder).filter(f=>f.endsWith('.glb'))){
 const bytes=fs.readFileSync(path.join(folder,file)),g=await loader.parseAsync(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length),'');g.scene.updateMatrixWorld(true);const v=[],f=[];
 g.scene.traverse(n=>{if(!n.isMesh)return;const a=n.geometry.attributes.position,start=v.length/3;for(let i=0;i<a.count;i++)v.push(...new Vector3().fromBufferAttribute(a,i).applyMatrix4(n.matrixWorld).toArray());for(const i of n.geometry.index.array)f.push(i+start)});
 const hdr=new Uint32Array([v.length/3,f.length/3]);fs.writeFileSync(path.join(folder,file.replace('.glb','.bin')),Buffer.concat([Buffer.from(hdr.buffer),Buffer.from(new Float32Array(v).buffer),Buffer.from(new Uint32Array(f).buffer)]))
}
