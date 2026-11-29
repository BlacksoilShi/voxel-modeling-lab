const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const output = require('node:path').resolve(__dirname, '../previews');
(async () => {
  const browser = await chromium.launch({channel:'chrome',args:['--use-angle=metal']});
  try {
    const page = await browser.newPage({baseURL:process.argv[2] || 'http://127.0.0.1:8786',viewport:{width:1340,height:860}});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,180))});
    await page.goto(process.argv[2] || 'http://127.0.0.1:8786');
    await page.waitForFunction(()=>window.atlasReady);
    async function ready() {
      await page.locator('#loading').waitFor({state:'hidden',timeout:90000});
      await page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))));
    }
    for(const key of ['body','brain','outer','hairMicro','organs','nerve','vessels','arm','neck','breath','heart']){
      await page.locator('[data-key="'+key+'"]').click();await ready();
      const input={arm:['angle','75'],neck:['driveRange','33'],breath:['driveRange','100'],heart:['phase','35']}[key];
      if(input){await page.locator('#'+input[0]).fill(input[1]);await page.locator('#'+input[0]).dispatchEvent('input')}
      if(key==='arm'){await page.locator('#play').click();await page.waitForFunction(()=>Number(document.querySelector('#angle').value)<40);await page.locator('#play').click();await page.locator('#angle').fill('75');await page.locator('#angle').dispatchEvent('input')}
      await page.locator('#stage').screenshot({path:output+'/'+key+'.jpg',quality:91});
    }
    await page.locator('[data-key="arm"]').click();await ready();await page.locator('#slice').click();await page.waitForFunction(()=>document.querySelector('#legend').textContent.includes('实际占用'));
    await page.locator('#height').fill('1028');await page.locator('#height').dispatchEvent('input');await page.locator('#snap').selectOption('capture-max');
    await page.waitForFunction(()=>document.querySelector('#legend').textContent.includes('重建动作帧'));
    await page.locator('#stage').screenshot({path:output+'/posed-section.jpg',quality:92});
    const rest=await page.request.get('/slice?z=1028&groups=nerve,muscular,skeletal&pose=capture-min'),bent=await page.request.get('/slice?z=1028&groups=nerve,muscular,skeletal&pose=flex75');
    const a=await rest.body(),b=await bent.body();assert(a.length>80&&b.length>80&&!a.equals(b));
    await page.locator('[data-key="organs"]').click();await ready();await page.locator('#slice').click();await page.locator('#height').fill('1190');await page.locator('#height').dispatchEvent('input');await page.waitForFunction(()=>document.querySelector('#legend').textContent.includes('实际占用'));await page.locator('#stage').screenshot({path:output+'/slice.jpg'});
    await page.locator('[data-key="arm"]').click();await ready();await page.locator('#patch').click();await page.waitForFunction(()=>document.querySelector('#legend').textContent.includes('取样窗'));await page.locator('#stage').screenshot({path:output+'/patch.jpg'});
    await page.locator('#home').click();await ready();await page.locator('#search').fill('正中神经');await page.locator('#matches button').first().click();await ready();assert((await page.locator('#selected').textContent()).includes('median nerve'));
    for(const [id,source,label] of [['FJ3177','male','标本原始占用横切'],['FJ3256','female','标本原始占用横切'],['FJ3177','','配准高清表面横切'],['FJ1462M','','边缘未闭合']]){
      await page.goto('/#part/'+id+(source?'/'+source:''));await ready();
      await page.locator('#slice').click();
      await page.waitForFunction(label=>document.querySelector('#legend').textContent.includes(label),label);
      await page.locator('#surface').click();await ready();
      await page.locator('#patch').click();
      await page.waitForFunction(()=>document.querySelector('#legend').textContent.includes('取样窗'));
    }
    for(const [key,region] of [['body','chest'],['outer','brow'],['outer','hand'],['hairMicro','roots'],['hairMicro','shaft']]){
      await page.locator('[data-key="'+key+'"]').click();await ready();
      await page.locator('[data-region="'+region+'"]').click();await ready();
      assert.equal(await page.locator('[data-region="'+region+'"]').getAttribute('aria-pressed'),'true');
      await page.locator('#scale').waitFor({state:'visible'});
      if(key!=='hairMicro'){
        await page.locator('#quality').click();await ready();
        await page.locator('#quality').click();await ready();
      }
    }
    await page.locator('[data-key="solid"]').click();await ready();
    await page.locator('[data-region="back"]').click();await ready();
    const capture={style:'#legend,#scale{visibility:hidden}'};
    const edited=await page.locator('#scene').screenshot(capture);
    await page.locator('#solidBaseline').check();await ready();
    const reference=await page.locator('#scene').screenshot(capture);assert(!edited.equals(reference));
    await page.locator('#solidBaseline').uncheck();await ready();
    await page.locator('#patch').click();await page.waitForFunction(()=>document.querySelector('#legend').textContent.includes('48³'));
    await page.locator('#surface').click();await ready();await page.locator('#slice').click();
    await page.waitForFunction(()=>document.querySelector('#legend').textContent.includes('截面格'));
    assert.deepEqual(errors,[]);console.log('12 views, measured playback, 2 different posed voxel sections, local solid cells, and structure search verified.');
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
