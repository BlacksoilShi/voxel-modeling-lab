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
    let fallen=false;
    for(const [x,y] of [[559,617],[534,622],[546,626],[560,629],[516,626]]){
      await page.mouse.click(x,y);fallen=/本发 −[1-9]/.test(await text('#flash'));if(fallen)break;
    }
    assert(fallen,'settled fragment should still be hittable');assert.match(await text('#meshRead'),/弹道畅通/);
    await page.click('#reset');assert.match(await text('#voxelRead'),/累计缺失 0 格 · 游离块 0/);
    await page.click('[data-pair="0"]');await page.mouse.click(960,248);
    assert.match(await text('#meshRead'),/弹痕 1/);assert.match(await text('#voxelRead'),/累计缺失 0/);
    await page.mouse.move(350,300);await page.mouse.down();await page.mouse.move(415,315,{steps:5});await page.mouse.up();
    assert.match(await text('#score'),/^1 发/);
    await page.click('#challenge');assert.match(await text('#score'),/^0 发/);
    await page.waitForFunction(()=>document.querySelector('#challenge').textContent.includes('结束'));
    await page.click('#challenge');assert.match(await text('#flash'),/自由练习/);
    await page.click('#film');
    assert(!(await page.locator('#tag-v').isVisible()));
    await page.keyboard.press('Space');
    await page.waitForFunction(()=>document.querySelector('#flash').textContent.includes('右腿局部脱落'),null,{timeout:30000});
    await page.keyboard.press('r');assert.match(await text('#voxelRead'),/累计缺失 0/);
    await page.keyboard.press('v');await page.waitForFunction(()=>document.title.includes('录制中'));
    await page.waitForTimeout(1200);
    const download=page.waitForEvent('download');await page.keyboard.press('v');
    const clip=await download;assert.match(clip.suggestedFilename(),/\.(mp4|webm)$/);
    const stream=await clip.createReadStream();let bytes=0;for await(const chunk of stream)bytes+=chunk.length;
    assert(bytes>3000,'recorded canvas must contain video');
    await page.keyboard.press('Escape');
    assert(await page.locator('#film').isVisible());
    await page.setViewportSize({width:390,height:844});
    assert(await page.locator('#reset').isVisible());
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    assert.deepEqual(errors,[]);console.log('Passed paired and free fire, repeated probe, fallen target, camera drag, reset and score controls.');
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
