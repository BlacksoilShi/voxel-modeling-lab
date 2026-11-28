// Each cell is split along its body diagonal into six tetrahedra. All tissue
// labels and tracers at one rest position sample exactly the same affine map.
const smooth=(lo,hi,x)=>{const t=Math.max(0,Math.min(1,(x-lo)/(hi-lo)));return t*t*(3-2*t);};
export const domains={
  neck:{origin:[-221,-295,1340],size:[45,45,16],step:10},
  heart:{origin:[-90,-234,1110],size:[39,39,37],step:6}
};
const chambers=[[33,-119,1223,31,38,45],[20,-147,1226,36,30,46],[19,-94,1244,32,27,30],[-14,-121,1231,26,36,47]];
const valves=[
  {c:[0,-135,1220],n:[.10,-.85,.52],width:14},
  {c:[30,-135,1254],n:null,width:9},
  {c:[28,-100,1219],n:[.636,.650,-.417],width:16},
  {c:[21,-119,1248],n:null,width:9}
];
function cardiacBasis(x,y,z){
  // Compact support also pins the distant ends of the great vessels.
  const edge=domains.heart.origin, size=domains.heart.size;
  const taper=[x,y,z].reduce((w,p,i)=>w*smooth(0,18,Math.min(p-edge[i],edge[i]+(size[i]-1)*6-p)),1);
  const basis=[];
  for(const [cx,cy,cz,rx,ry,rz] of chambers){
    const dx=x-cx,dy=y-cy,dz=z-cz;
    const w=taper*Math.exp(-.5*((dx/rx)**2+(dy/ry)**2+(dz/rz)**2));
    basis.push(w*dx,w*dy,w*dz);
  }
  for(const {c,n,width} of valves){
    const d=[x-c[0],y-c[1],z-c[2]],w=taper*Math.exp(-d.reduce((a,b)=>a+b*b,0)/(2*width*width));
    const along=n?d.reduce((s,v,i)=>s+v*n[i],0):0;
    for(let i=0;i<3;i++)basis.push(w*(n?n[i]*along:d[i]));
  }
  return basis;
}
export function valveDrive(row){
  return [0,1,4,5].map((k,i)=>i===0||i===2?.46*smooth(0,110,row[17+k])-.30*smooth(1,25,row[i===0?10:14]-row[i===0?9:13]):.25*smooth(0,170,row[17+k]));
}
export function bindPoint(domain,x,y,z){
  const {origin,size,step}=domain,base=[],f=[];
  for(const [i,p] of [x,y,z].entries()){
    const a=Math.max(0,Math.min(size[i]-1,(p-origin[i])/step));
    base[i]=Math.min(size[i]-2,Math.floor(a));f[i]=a-base[i];
  }
  const d=[0,1,2].sort((a,b)=>f[b]-f[a]), stride=[1,size[0],size[0]*size[1]];
  const i=base[0]+base[1]*stride[1]+base[2]*stride[2];
  return {indices:[i,i+stride[d[0]],i+stride[d[0]]+stride[d[1]],i+stride[0]+stride[1]+stride[2]],weights:[1-f[d[0]],f[d[0]]-f[d[1]],f[d[1]]-f[d[2]],f[d[2]]]};
}
export function interpolate(binding,field,out=[0,0,0]){
  out[0]=out[1]=out[2]=0;
  for(let j=0;j<4;j++){
    const o=binding.indices[j]*4,w=binding.weights[j];
    for(let k=0;k<3;k++)out[k]+=field[o+k]*w;
  }
  return out;
}
export function makeField(name){
  const domain=domains[name],{origin,size,step}=domain,N=size.reduce((a,b)=>a*b);
  const data=new Float32Array(N*4);
  const terms=new Float32Array(N*(name==='heart'?24:3));
  for(let z=0,i=0;z<size[2];z++)for(let y=0;y<size[1];y++)for(let x=0;x<size[0];x++,i++){
    const X=origin[0]+x*step,Y=origin[1]+y*step,Z=origin[2]+z*step;
    if(name==='heart')terms.set(cardiacBasis(X,Y,Z),i*24);
    else{
      const dx=X+1.291465,dy=Y+75.379257,r=Math.hypot(dx,dy);
      // The lower mandibular arch is anterior to the high cervical joints.
      const posterior=8*smooth(18,65,dy)*(1-smooth(78,119,r));
      const full=1453-49*smooth(23,77,r)+posterior+10*smooth(102,185,r);
      const base=1360+3*smooth(91,160,r);
      terms.set([dx,dy,smooth(base,full,Z)*(1-smooth(143,216,r))],i*3);
    }
  }
  return {domain,data,terms,update(params){
    for(let i=0;i<N;i++){
      const o=4*i;
      if(name==='neck'){
        const j=i*3,a=params*terms[j+2],s=Math.sin(a),c=Math.cos(a)-1;
        data[o]=c*terms[j]-s*terms[j+1];data[o+1]=s*terms[j]+c*terms[j+1];
      }else{
        let X=0,Y=0,Z=0;
        for(let k=0,j=i*24;k<8;k++,j+=3){X+=terms[j]*params[k];Y+=terms[j+1]*params[k];Z+=terms[j+2]*params[k];}
        data[o]=X;data[o+1]=Y;data[o+2]=Z;
      }
    }
  }};
}
