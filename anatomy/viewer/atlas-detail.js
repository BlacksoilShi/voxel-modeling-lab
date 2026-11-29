import * as T from 'three';

const shards=new Map();
async function member(kind,p,hd,specimen=null){
  const [shard,offset,length]=hd[kind],key=specimen?'specimen-'+(kind==='grid'?'grid-':'')+specimen+'-'+shard:kind+'-'+(p.storageGroup||p.group)+'-'+shard;
  if(!shards.has(key)){
    const pending=(async()=>{
      const response=await fetch('../data/hd-'+key+'.gz');
      if(!response.ok)throw Error('高清资源 '+response.status);
      return new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    })();
    shards.set(key,pending);
    if(shards.size>32)shards.delete(shards.keys().next().value);
    pending.catch(()=>shards.delete(key));
  }
  return new Uint8Array(await shards.get(key),offset,length);
}
export async function detailNormals(p,hd){
  const b=await member('normal',p,hd);
  return new Int8Array(b.buffer,b.byteOffset,b.byteLength);
}
export async function sourceGeometry(p,hd,specimen=null){
  const b=await member('mesh',p,hd,specimen),n=hd.vertices;
  const coords=new Uint16Array(b.slice(0,6*n).buffer),xyz=new Float32Array(3*n);
  for(let i=0;i<xyz.length;i++)xyz[i]=coords[i]/32+hd.origin[i%3];
  const geometry=new T.BufferGeometry();
  geometry.setAttribute('position',new T.BufferAttribute(xyz,3));
  geometry.setAttribute('normal',new T.BufferAttribute(new Int8Array(b.slice(6*n,9*n).buffer),3,true));
  const indices=b.slice(9*n).buffer;
  geometry.setIndex(new T.BufferAttribute(n<65536?new Uint16Array(indices):new Uint32Array(indices),1));
  return geometry;
}
// Midpoints are shared in first-seen edge order, identical to the offline normal bake.
// Geometry always lies on the original triangle, including across a tissue contact.
export function contactDetail(base,normals,refine){
  const result=new T.BufferGeometry(),count=base.attributes.position.count;
  if(!refine){
    for(const [key,attr] of Object.entries(base.attributes))result.setAttribute(key,attr);
    result.setIndex(base.index);
    result.setAttribute('normal',new T.BufferAttribute(normals.subarray(0,count*3),3,true));
    return result;
  }
  const ix=base.index.array,mids=new Map(),ends=[],indices=new Uint32Array(ix.length*4);
  function midpoint(a,b){
    const key=Math.min(a,b)*count+Math.max(a,b);
    if(mids.has(key))return mids.get(key);
    const index=count+ends.length/2;mids.set(key,index);ends.push(a,b);return index;
  }
  for(let i=0;i<ix.length;i+=3){
    const a=ix[i],b=ix[i+1],c=ix[i+2],ab=midpoint(a,b),bc=midpoint(b,c),ca=midpoint(c,a);
    indices.set([a,ab,ca,ab,b,bc,ca,bc,c,ab,bc,ca],i*4);
  }
  const total=count+ends.length/2;
  if(normals.length!==total*3)throw Error('高清边索引不匹配');
  for(const [key,attr] of Object.entries(base.attributes)){
    if(key==='normal')continue;
    const stride=attr.itemSize,values=new Float32Array(total*stride);
    values.set(attr.array);
    for(let j=0;j<ends.length;j+=2)for(let h=0;h<stride;h++)
      values[(count+j/2)*stride+h]=(attr.array[ends[j]*stride+h]+attr.array[ends[j+1]*stride+h])*.5;
    result.setAttribute(key,new T.BufferAttribute(values,stride));
  }
  result.setIndex(new T.BufferAttribute(indices,1));
  result.setAttribute('normal',new T.BufferAttribute(normals,3,true));
  return result;
}
// Full x-ray intersections precede cropping to the 48³ window. An enclosed
// patch therefore fills correctly even when both shell crossings are outside it.
function surfaceRays(geometry,y0,z0,ny,nz,s){
  const xyz=geometry.attributes.position.array,ix=geometry.index.array;
  const hits=Array.from({length:ny*nz},()=>[]);
  for(let i=0;i<ix.length;i+=3){
    const a=3*ix[i],b=3*ix[i+1],c=3*ix[i+2];
    const low=(a,b,c,origin)=>Math.max(0,Math.ceil(Math.min(a,b,c)*s-.5)-origin);
    const high=(a,b,c,origin,count)=>Math.min(count-1,Math.floor(Math.max(a,b,c)*s-.5)-origin);
    const zmin=low(xyz[a+2],xyz[b+2],xyz[c+2],z0),zmax=high(xyz[a+2],xyz[b+2],xyz[c+2],z0,nz);
    if(zmin>zmax)continue;
    const ymin=low(xyz[a+1],xyz[b+1],xyz[c+1],y0),ymax=high(xyz[a+1],xyz[b+1],xyz[c+1],y0,ny);
    const by=xyz[b+1]-xyz[a+1],bz=xyz[b+2]-xyz[a+2],cy=xyz[c+1]-xyz[a+1],cz=xyz[c+2]-xyz[a+2],det=by*cz-bz*cy;
    if(Math.abs(det)<1e-12)continue;
    for(let z=zmin;z<=zmax;z++)for(let y=ymin;y<=ymax;y++){
      const dy=(y0+y+.500001)/s-xyz[a+1],dz=(z0+z+.500003)/s-xyz[a+2];
      const u=(dy*cz-dz*cy)/det,w=(by*dz-bz*dy)/det;
      if(u>=0&&w>=0&&u+w<1)hits[z*ny+y].push(xyz[a]+u*(xyz[b]-xyz[a])+w*(xyz[c]-xyz[a]));
    }
  }
  return hits;
}
export function voxelPatch(geometry,pt,n=48,s=8){
  const [x0,y0,z0]=pt.toArray().map(a=>Math.floor(a*s)-Math.floor(n/2));
  const hits=surfaceRays(geometry,y0,z0,n,n,s);
  const result=new ArrayBuffer(20+n**3),bits=new Uint8Array(result,20);
  new Int32Array(result,0,5).set([x0,y0,z0,n,s]);
  hits.forEach((ray,j)=>{
    ray.sort((a,b)=>a-b);
    for(let k=1;k<ray.length;k+=2){
      const a=Math.max(0,Math.ceil(ray[k-1]*s-.5)-x0),b=Math.min(n,Math.ceil(ray[k]*s-.5)-x0);
      if(a<b)bits.fill(1,j*n+a,j*n+b);
    }
  });
  return result;
}

export function surfacePlane(geometry,height,s=8){
  if(!geometry.boundingBox)geometry.computeBoundingBox();
  const bounds=geometry.boundingBox,y0=Math.floor(bounds.min.y*s),z=Math.floor(height*s);
  const rays=surfaceRays(geometry,y0,z,Math.ceil(bounds.max.y*s)-y0+1,1,s),rows=[];
  rays.forEach((ray,i)=>{
    ray.sort((a,b)=>a-b);
    for(let k=1;k<ray.length;k+=2){
      const a=Math.ceil(ray[k-1]*s-.5),b=Math.ceil(ray[k]*s-.5);
      if(b>a)rows.push(a,b-a,y0+i,z);
    }
  });
  return rows;
}
export async function specimenRows(p,hd,sex){
  const b=await member('grid',p,hd,sex);
  return new Int16Array(b.buffer,b.byteOffset,b.byteLength/2);
}
export function nativePlane(rows,z){
  function lower(value){
    let lo=0,hi=rows.length/4;
    while(lo<hi){const mid=(lo+hi)>>>1;if(rows[mid*4+3]<value)lo=mid+1;else hi=mid;}
    return lo*4;
  }
  return rows.subarray(lower(z),lower(z+1));
}
export function nativePatch(rows,pt,offset,n=48,s=4){
  const [x,y,z]=pt.toArray().map((v,i)=>Math.floor((v-offset[i])*s)-n/2);
  const out=new ArrayBuffer(20+n**3),bits=new Uint8Array(out,20);
  new Int32Array(out,0,5).set([x,y,z,n,s]);
  for(let k=0;k<n;k++){
    const plane=nativePlane(rows,z+k);
    for(let i=0;i<plane.length;i+=4){
      const j=plane[i+2]-y,a=Math.max(0,plane[i]-x),b=Math.min(n,plane[i]+plane[i+1]-x);
      if(j>=0&&j<n&&a<b)bits.fill(1,(k*n+j)*n+a,(k*n+j)*n+b);
    }
  }
  return out;
}
