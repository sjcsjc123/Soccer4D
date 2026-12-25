// Capture the WebGL2 framebuffer using the same viewer and source-frame lookup as playback.
// All assets are fulfilled from the local export with networking disabled.
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require(process.env.SOCCER_PLAYWRIGHT_PACKAGE || 'playwright');
const {web, output, ids} = JSON.parse(fs.readFileSync(0, 'utf8'));
const origin = 'http://replay.invalid';

async function capture(browser) {
  const page = await browser.newPage({
    viewport: {width: 1500, height: 1000},
    deviceScaleFactor: 1,
    offline: true,
    serviceWorkers: 'block',
  });
  const errors = [];
  page.on('pageerror', err => errors.push(err.message));
  await page.route('**/*', route => {
    const url = new URL(route.request().url());
    const rel = url.pathname === '/' ? 'index.html' : url.pathname.slice(1);
    if (url.origin !== origin || !/^(frames\/)?[\w.-]+$/.test(rel)) return route.abort();
    const file = path.join(web, rel);
    if (!fs.existsSync(file) || !fs.statSync(file).isFile()) {
      if (rel !== 'favicon.ico') errors.push('Missing ' + rel);
      return route.abort();
    }
    return route.fulfill({path: file});
  });
  try {
    await page.goto(origin + '/');
    await page.waitForFunction(() => window.viewer && glState.ready && glState.anim &&
      glState.pitchTexReady && glState.pbrKitsReady === Object.keys(glState.pbrKits).length);
    await page.evaluate(() => {
      viewer.setView('orig');
      state.trailRadius = 0;
    });
    for (const fid of ids) {
      await page.evaluate(fid => {
        const i = state.frameIndex.get(fid);
        if (i === undefined) throw new Error('Unknown frame ' + fid);
        viewer.seek(i);
      }, fid);
      await page.waitForFunction(fid => !state.pending && !state.drawPending &&
        viewer.state.frame.frameId === fid, fid);
      const data = await page.evaluate(() => {
        const f = viewer.state.frame;
        const [w, h] = f.imageSize;
        const canvas = glState.canvas;
        canvas.style.cssText = `position:fixed;width:${w}px!important;height:${h}px!important;max-width:none;max-height:none;left:0;top:0`;
        drawWorldWebGL();
        if (glState.gl.getError() || canvas.width !== w || canvas.height !== h ||
            viewer.state.view !== 'orig' || !images.get(f.frameId)?.loaded) {
          throw new Error('Invalid WebGL capture for frame ' + f.frameId);
        }
        return canvas.toDataURL('image/jpeg', 0.98).split(',')[1];
      });
      fs.writeFileSync(path.join(output, fid + '.jpg'), Buffer.from(data, 'base64'));
    }
    if (errors.length) throw new Error('Replay resource or script error');
  } catch (err) {
    throw new Error([err.message, ...errors.slice(0, 5)].join('\n'));
  }
}

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.SOCCER_CHROMIUM_EXECUTABLE || undefined,
    headless: true,
    args: ['--disable-background-networking', '--disable-dev-shm-usage', '--use-angle=swiftshader',
           '--enable-unsafe-swiftshader', '--host-resolver-rules=MAP * ~NOTFOUND'],
  });
  try {
    await capture(browser);
  } finally {
    await browser.close();
  }
})().catch(err => { console.error(err); process.exitCode = 1; });
