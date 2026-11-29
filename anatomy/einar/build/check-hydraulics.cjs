const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

async function main() {
  const output = process.argv[2];
  const url = new URL(process.argv[3] || 'http://127.0.0.1:8786/einar/');
  url.searchParams.set('view', 'hydraulics');
  if (output) fs.mkdirSync(output, { recursive: true });
  const browser = await chromium.launch({ channel: 'chrome', args: ['--use-angle=metal'] });
  try {
    const page = await browser.newPage({ viewport: { width: 1182, height: 660 }, deviceScaleFactor: 1 });
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('console', m => {
      if (m.type() === 'error' && !m.text().includes('404')) errors.push(m.text());
    });
    await page.goto(url.href);
    async function ready() {
      await page.waitForFunction(() => document.querySelector('#status').textContent.includes('拖动'), null, { timeout: 90000 });
      await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
    }
    await ready();
    await page.addStyleTag({ content: '#status{visibility:hidden}' });
    const stage = page.locator('#stage');
    for (let i = 0; i < 3; i++) {
      if (i) {
        await page.mouse.move(740, 300);
        await page.mouse.down();
        await page.mouse.move(740 + 20 * i, 312);
        await page.mouse.up();
        await ready();
      }
      const images = [];
      for (const mode of ['voxel', 'mesh']) {
        await page.click('[data-mode="' + mode + '"]');
        await ready();
        const png = await stage.screenshot();
        if (output) fs.writeFileSync(path.join(output, mode + '-' + i + '.png'), png);
        images.push(png.toString('base64'));
      }
      const error = await page.evaluate(async encoded => {
        const data = [];
        for (const png of encoded) {
          const blob = await (await fetch('data:image/png;base64,' + png)).blob();
          const bitmap = await createImageBitmap(blob);
          const ctx = new OffscreenCanvas(bitmap.width, bitmap.height).getContext('2d');
          ctx.drawImage(bitmap, 0, 0);
          data.push(ctx.getImageData(0, 0, bitmap.width, bitmap.height).data);
          bitmap.close();
        }
        let sum = 0;
        for (let j = 0; j < data[0].length; j += 4) {
          for (let ch = 0; ch < 3; ch++) sum += Math.abs(data[0][j + ch] - data[1][j + ch]);
        }
        return sum / (data[0].length * .75);
      }, images);
      console.log('View', i + 1, 'mean RGB error', error.toFixed(3));
      assert(error > 0 && error < 2, 'Check mechanical surface parity and that both modes rendered');
    }
    await page.click('[data-mode="voxel"]');
    await ready();
    const smooth = await stage.screenshot();
    await page.check('#block');
    await ready();
    assert(!smooth.equals(await stage.screenshot()), 'Block view should show the occupied cubes');
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
