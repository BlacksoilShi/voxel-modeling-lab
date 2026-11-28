// Cut crossing source triangles on the x/y/z cell faces and the three
// diagonal plane families. Clipping interpolates the original surface exactly.
import * as T from 'three';
export function conform(source,domain,name){
  const pos=source.getAttribute('position'),norm=source.getAttribute('normal'),old=source.index.array;
  const {origin,size,step}=domain;
  source.computeBoundingBox();
  const {min,max}=source.boundingBox;
  if(max.z<=origin[2]||name==='neck'&&min.z>=origin[2]+step*(size[2]-1))return source;
  const x=Array.from(pos.array),n=[];
  const normal=new T.Vector3();
  for(let i=0;i<pos.count;i++)n.push(...normal.fromBufferAttribute(norm,i).toArray());
  const out=[],families=[[0,-1],[1,-1],[2,-1],[0,1],[0,2],[1,2]],cache=new Map();
  const q=(i,k)=>(x[3*i+k]-origin[k])/step;
  const coord=(i,a,b)=>q(i,a)-(b<0?0:q(i,b));
  function split(poly,a,b,level,family){
    const low=[],high=[];
    for(let j=0;j<poly.length;j++){
      const i=poly[j],k=poly[(j+1)%poly.length];
      const d=coord(i,a,b)-level,e=coord(k,a,b)-level;
      if(d<=1e-8)low.push(i);
      if(d>=-1e-8)high.push(i);
      if((d< -1e-8&&e>1e-8)||(d>1e-8&&e< -1e-8)){
        const key=family+'/'+level+'/'+Math.min(i,k)+'/'+Math.max(i,k);
        let v=cache.get(key);
        if(v===undefined){
          v=x.length/3;const t=d/(d-e);
          for(let h=0;h<3;h++){
            x.push(x[3*i+h]+t*(x[3*k+h]-x[3*i+h]));
            n.push(n[3*i+h]+t*(n[3*k+h]-n[3*i+h]));
          }
          cache.set(key,v);
        }
        low.push(v);high.push(v);
      }
    }
    return [low,high].filter(p=>p.length>=3);
  }
  const groupEnds=source.groups.map(g=>g.start+g.count),groups=[];
  let gi=0,groupStart=0;
  for(let j=0;j<old.length;j+=3){
    const original=[old[j],old[j+1],old[j+2]];
    let polys=[original];
    const outside=[0,1,2].some(a=>original.every(i=>q(i,a)<=0)||original.every(i=>q(i,a)>=size[a]-1));
    if(!outside){
      for(let family=0;family<6;family++){
        const [a,b]=families[family],limits=original.map(i=>coord(i,a,b));
        const lo=Math.floor(Math.min(...limits)+1e-8)+1,hi=Math.ceil(Math.max(...limits)-1e-8);
        for(let level=lo;level<hi;level++){
          polys=polys.flatMap(poly=>{
            let lower=false,upper=false;
            for(const i of poly){const d=coord(i,a,b)-level;lower||=d< -1e-8;upper||=d>1e-8;}
            return lower&&upper?split(poly,a,b,level,family):[poly];
          });
        }
      }
    }
    for(const poly of polys)for(let k=1;k+1<poly.length;k++)out.push(poly[0],poly[k],poly[k+1]);
    if(j+3===groupEnds[gi]){groups.push([groupStart,out.length-groupStart,source.groups[gi].materialIndex]);groupStart=out.length;gi++;}
  }
  if(x.length===pos.array.length)return source;
  const result=new T.BufferGeometry();
  result.setAttribute('position',new T.Float32BufferAttribute(x,3));
  result.setAttribute('normal',new T.Float32BufferAttribute(n,3));
  result.setIndex(out);for(const g of groups)result.addGroup(...g);
  return result;
}
