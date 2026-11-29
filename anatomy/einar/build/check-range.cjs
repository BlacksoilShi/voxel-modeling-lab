const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const path=require('node:path');
(async()=>{
  const browser=await chromium.launch({channel:'chrome',args:['--use-angle=metal']});
  try{
    const page=await browser.newPage({viewport:{width:1360,height:864},deviceScaleFactor:1});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
    await page.goto(process.argv[2]||'http://127.0.0.1:8786/einar/range.html');
    await page.waitForSelector('[data-ready="1"]',{timeout:90000});
    const text=id=>page.locator(id).textContent();
    await page.click('[data-size=wide]');
    await page.mouse.click(464,248);
    assert.match(await text('#flash'),/机械左臂局部脱落/);
    const first=await text('#voxelRead');
    assert.match(first,/已打通/);assert.match(await text('#meshRead'),/弹痕 1/);
    await page.waitForTimeout(1700);
    await page.click('#probe');assert.match(await text('#flash'),/A 弹道畅通.*B 仍阻挡/);
    if(process.argv[3])await page.screenshot({path:path.resolve(process.argv[3])});
    await page.click('#repeat');assert.match(await text('#meshRead'),/弹痕 2/);
    assert.equal((await text('#voxelRead')).split('累计')[1],first.split('累计')[1]);
    await page.mouse.click(559,617);
    assert.match(await text('#voxelRead'),/本发 −[1-9]/);assert.match(await text('#meshRead'),/弹道畅通/);
    await page.click('#reset');assert.match(await text('#voxelRead'),/累计缺失 0 格 · 游离块 0/);
    await page.click('[data-pair="0"]');await page.mouse.click(960,248);
    assert.match(await text('#meshRead'),/弹痕 1/);assert.match(await text('#voxelRead'),/累计缺失 0/);
    await page.mouse.move(350,300);await page.mouse.down();await page.mouse.move(415,315,{steps:5});await page.mouse.up();
    assert.match(await text('#score'),/^1 发/);
    await page.click('#challenge');assert.match(await text('#score'),/^0 发/);
    await page.waitForFunction(()=>document.querySelector('#challenge').textContent.includes('结束'));
    await page.click('#challenge');assert.match(await text('#flash'),/自由练习/);
    await page.setViewportSize({width:390,height:844});
    assert(await page.locator('#reset').isVisible());
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    assert.deepEqual(errors,[]);console.log('Passed paired and free fire, repeated probe, fallen target, camera drag, reset and score controls.');
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
