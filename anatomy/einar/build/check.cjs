const {chromium}=require('playwright');
const path=require('node:path');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({channel:'chrome',args:['--use-angle=metal']});
 try{
 const page=await browser.newPage({viewport:{width:1280,height:850}});
 const errors=[];page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});
 page.on('console',m=>{if(m.type()==='error'&&!m.text().includes('404')){errors.push(m.text());console.error(m.text());}});
 await page.goto(process.argv[2]||'http://127.0.0.1:8786/einar/');
 async function ready(){await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('拖动'),{},{timeout:60000});await page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))));}
 async function shot(name){await page.locator('#stage').screenshot({path:path.resolve(__dirname,'../previews',name+'.jpg'),quality:90});}
 await ready();await page.check('#fine');await ready();await shot('body');await page.uncheck('#fine');await ready();
 await page.click('[data-view="back"]');await ready();await shot('back');
 await page.click('[data-view="profile"]');await ready();await shot('profile');
 await page.click('[data-view="nape"]');await ready();await shot('nape');
 await page.click('[data-view="face"]');await ready();await shot('face');
 await page.click('[data-mode="mesh"]');await ready();await shot('reference');
 await page.click('[data-mode="voxel"]');await ready();await page.click('[data-view="hand"]');await ready();await shot('mechanical');
 await page.click('#bones');await ready();await shot('bones');
 await page.selectOption('#part','FJ3289');await ready();assert((await page.locator('#status').textContent()).includes('预览'));
 await page.click('#reset');await ready();
 for(const test of ['jaw','elbow','arm']){
 await page.selectOption('#test',test);await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('接触壳'));
 await page.locator('#frame').fill('30');await page.locator('#frame').dispatchEvent('input');assert((await page.locator('#stat').textContent()).includes('31 / 61'));
 const report=await (await page.request.get(new URL('data/contacts.json',page.url()).href)).json();
 const row=report.cases.find(c=>c.id===test);
 for(const step of ['4','2']){
 await page.selectOption('#grid',step);
 assert((await page.locator('#stat').textContent()).endsWith(step+' mm 体素 '+row.grid[step].contacts[30]+' 点'));
 }
 await shot('contact-'+test);}
 await page.goto(new URL('slice.html',page.url()).href);await page.waitForFunction(()=>document.querySelector('#count').textContent.includes('条可见'));
 await page.locator('#z').fill('1205');await page.locator('#z').dispatchEvent('input');await page.locator('canvas').screenshot({path:path.resolve(__dirname,'../previews/slice.jpg'),quality:90});
 console.log(JSON.stringify(errors));assert.equal(errors.length,0);
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
