const layers=[['bone','实体骨块','#f2ddad'],['underbody','配准皮肤','#ed9b77'],['skin','原作皮肤','#ffbc93'],['eyes','眼球','#d0d8e6'],['mechanical','机械','#86bccc'],['clothes','衣物','#acb6a0'],['strands','毛发','#8e8076']];
const selected=new Set(layers.map(l=>l[0])),canvas=document.querySelector('canvas'),ctx=canvas.getContext('2d');
const batches=new Map();let model,loaded=false;
async function data(name){const r=await fetch('data/'+name+'.gz');if(!r.ok)throw Error(name);return new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();}
function draw(){
 const z=+document.querySelector('#z').value;document.querySelector('output').textContent=z+' mm';if(!loaded)return;
 let spans=[];for(const [g,buf] of batches){
 const label=['hat','glove','satchel','pants','boots','jacket','sweater'].includes(g)?'clothes':g==='lashes'?'strands':g;
 if(!selected.has(label))continue;
 const pitch=model.pitch[g],zi=Math.floor(z/pitch),rows=buf.get(zi);if(!rows)continue;
 const color=layers.find(l=>l[0]===label)[2];
 for(let i=0;i<rows.length;i+=3)spans.push([rows[i]*pitch,rows[i+1]*pitch,rows[i+2]*pitch,pitch,color]);}
 const w=canvas.clientWidth,h=canvas.clientHeight,dpr=devicePixelRatio;canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
 if(spans.length){
 let x=Infinity,y=Infinity,xx=-Infinity,yy=-Infinity;for(const [a,b,c,d] of spans){x=Math.min(x,a);y=Math.min(y,b);xx=Math.max(xx,a+c);yy=Math.max(yy,b+d);}
 const scale=Math.min((w-50)/(xx-x),(h-50)/(yy-y)),left=(w-scale*(xx-x))/2,top=(h-scale*(yy-y))/2;
 for(const [a,b,c,d,color] of spans){ctx.fillStyle=color;ctx.fillRect(left+(a-x)*scale,top+(b-y)*scale,c*scale+.1,d*scale+.1);}
 }
 document.querySelector('#count').textContent=spans.length.toLocaleString()+' 条可见占用记录';
}
async function init(){
 model=await(await fetch('data/model.json')).json();
 for(const [k,title,color] of layers){let l=document.createElement('label'),b=document.createElement('input');b.type='checkbox';b.checked=true;l.style.color=color;b.onchange=()=>{b.checked?selected.add(k):selected.delete(k);draw();};l.append(b,title);document.querySelector('#checks').append(l);}
 // Sort a compact integer index by height once; slicing then visits one plane only.
 await Promise.all(Object.keys(model.pitch).filter(g=>g!=='hairbase').map(async g=>{
 let raw=new DataView(await data(g==='bone'?'bone-solid':g)),step=g==='bone'?8:12,n=raw.byteLength/step;
 let counts=new Map();for(let o=0;o<raw.byteLength;o+=step){let z=raw.getInt16(o+(g==='bone'?6:4),true);counts.set(z,(counts.get(z)||0)+1);}
 const index=new Map(),cursor=new Map();for(const [z,n] of counts){index.set(z,new Int16Array(n*3));cursor.set(z,0);}
 for(let i=0;i<n;i++){let o=i*step,z=raw.getInt16(o+(g==='bone'?6:4),true),out=index.get(z),k=cursor.get(z);out[k]=raw.getInt16(o,true);out[k+1]=raw.getInt16(o+(g==='bone'?4:2),true);out[k+2]=g==='bone'?raw.getInt16(o+2,true):1;cursor.set(z,k+3);}
 batches.set(g,index);}));
 loaded=true;draw();
}
document.querySelector('#z').oninput=draw;window.onresize=draw;init().catch(e=>document.querySelector('#count').textContent='载入失败 '+e.message);
