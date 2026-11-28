// Scan the posed mesh at voxel centres. Complete x intersections precede cropping so
// an object containing the full patch is classified correctly. Each label keeps its own parity.
export function section(canvas,center,layers,offset) {
  const n=96,pitch=.125, z=(Math.floor((center.z+offset)/pitch)+.5)*pitch;
  const x0=Math.floor(center.x/pitch)-n/2, y0=Math.floor(center.y/pitch)-n/2;
  canvas.width=canvas.height=n;
  const ctx=canvas.getContext('2d'),img=ctx.createImageData(n,n);
  for(let i=0;i<n*n;i++)img.data.set([28,38,37,255],4*i);
  const occupied=new Uint8Array(n*n);
  for(const {s,rgb,at} of layers){
    const p=s.position,ix=s.geometry.index.array,rays=Array.from({length:n},()=>[]);
    for(let k=0;k<ix.length;k+=3){
      const a=3*ix[k],b=3*ix[k+1],c=3*ix[k+2];
      if(Math.min(p[a+2],p[b+2],p[c+2])>z||Math.max(p[a+2],p[b+2],p[c+2])<=z)continue;
      const seg=[];
      for(const [i,j] of [[a,b],[b,c],[c,a]]){
        if((p[i+2]>z)===(p[j+2]>z))continue;
        const t=(z-p[i+2])/(p[j+2]-p[i+2]);
        seg.push([p[i]+t*(p[j]-p[i]),p[i+1]+t*(p[j+1]-p[i+1])]);
      }
      if(seg.length!==2)continue;
      let [[x1,y1],[x2,y2]]=seg;
      if(y2<y1){[y1,y2]=[y2,y1];[x1,x2]=[x2,x1];}
      for(let y=Math.max(0,Math.ceil(y1/pitch-y0-.5));y<n&&(y+y0+.5)*pitch<y2;y++){
        const py=(y+y0+.5)*pitch;
        rays[y].push(x1+(x2-x1)*(py-y1)/(y2-y1));
      }
    }
    rays.forEach((xs,y)=>{
      xs.sort((a,b)=>a-b);
      for(let i=0;i+1<xs.length;i+=2)
        for(let x=Math.max(0,Math.ceil(xs[i]/pitch-x0-.5));x<n&&(x+x0+.5)*pitch<xs[i+1];x++){
          const color=at?at((x+x0+.5)*pitch,(y+y0+.5)*pitch,z):rgb;
          if(color){const j=(n-1-y)*n+x;occupied[j]=1;img.data.set([...color,255],j*4);}
        }
    });
  }
  ctx.putImageData(img,0,0);
  return occupied.reduce((a,b)=>a+b,0);
}
