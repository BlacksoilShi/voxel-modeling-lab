// Capture the same occupied cells with both settings and the matching mesh silhouette.
const {chromium}=require('playwright');
const fs=require('node:fs');
const path=require('node:path');
const assert=require('node:assert/strict');
const out=process.argv[2];
if(!out)throw new Error('Supply an output directory for the comparison captures.');
fs.mkdirSync(out,{recursive:true});
(async()=>{
 const browser=await chromium.launch({channel:'chrome',args:['--use-angle=metal']});
 try{
  const page=await browser.newPage({viewport:{width:1120,height:760},deviceScaleFactor:1});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('console',m=>{if(m.type()==='error'&&!m.text().includes('404'))errors.push(m.text());});
  await page.addInitScript(()=>{
    const get=HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext=function(type,attrs){
      if(type==='webgl2')attrs={...attrs,preserveDrawingBuffer:true};
      return get.call(this,type,attrs);
    };
  });
  await page.goto(process.argv[3]||'http://127.0.0.1:8786/einar/?view=profile');
  async function ready(){
    await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('拖动'),null,{timeout:90000});
    await page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))));
  }
  async function capture(name){
    await ready();
    const png=await page.locator('canvas').evaluate(c=>c.toDataURL());
    fs.writeFileSync(path.join(out,name+'.png'),Buffer.from(png.split(',')[1],'base64'));
  }
  await ready();
  await page.uncheck('#aa');await capture('profile-raw');
  await page.check('#aa');await capture('profile-aa');
  await page.click('[data-view="face"]');await ready();
  await page.uncheck('#aa');await capture('face-raw');
  await page.check('#aa');await capture('face-aa');
  await page.selectOption('#part','GEO-einar_hat');await ready();
  const box=await page.locator('canvas').boundingBox();
  const x=box.x+box.width*.5,y=box.y+box.height*.5;
  for(let i=0;i<5;i++){
    if(i){await page.mouse.move(x,y);await page.mouse.down();await page.mouse.move(x+1,y);await page.mouse.up();}
    await page.click('[data-mode="voxel"]');await page.uncheck('#aa');await capture('hat-raw-'+i);
    await page.check('#aa');await capture('hat-aa-'+i);
    await page.click('[data-mode="mesh"]');await capture('hat-mesh-'+i);
  }
  await page.click('[data-mode="voxel"]');await page.check('#block');await capture('hat-block');
  await page.selectOption('#test','elbow');
  await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('接触壳'));
  await page.selectOption('#grid','4');await page.locator('#frame').fill('30');
  assert((await page.locator('#stat').textContent()).includes('31 / 61'));
  assert.deepEqual(errors,[]);
  console.log('Rendered both surface modes, five orbit angles, mesh reference, block faces and collision playback.');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
