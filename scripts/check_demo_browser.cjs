// Run against a local demo/serve.py. Reads the full ArrayBuffer that backs WebGL uniforms.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {chromium} = require(process.env.SOCCER_PLAYWRIGHT_PACKAGE || 'playwright');
const root = path.resolve(__dirname, '../demo/assets/clips');
const pins = JSON.parse(fs.readFileSync(path.join(root, 'audit/index.json'), 'utf8'));
const address = new URL(process.argv[2] || 'http://127.0.0.1:8765/index.html');
assert.ok(['127.0.0.1', 'localhost', '[::1]'].includes(address.hostname));

async function check() {
  const browser = await chromium.launch({args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']});
  try {
    const page = await browser.newPage({reducedMotion:'reduce', serviceWorkers:'block'});
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.goto(address.href, {waitUntil:'domcontentloaded'});
    const cards = page.locator('#gallery button');
    await page.waitForFunction(() => document.querySelectorAll('#gallery button').length === 6);
    await page.evaluate(() => performance.setResourceTimingBufferSize(2000));
    const rows = [];
    for (let n = 0; n < 6; n++) {
      if (n > 0) await cards.nth(n).click();
      await page.waitForFunction(i => index === i && scene?.ready && !sceneFailed &&
        version.value === 'reviewed' && document.getElementById('checksum').dataset.status === 'ok',
        n, {timeout:60000});
      const row = await page.evaluate(async () => {
        const buf = scene.anim.mats.buffer;
        const sha = await crypto.subtle.digest('SHA-256', buf);
        const frames = scene.data.frames;
        return {
          id: clip().id, path: scenePath, frames: frames.length, first: frames[0].frameId,
          last: frames.at(-1).frameId, startTime: frames[0].time, animationFrames: scene.anim.N,
          requested: performance.getEntriesByType('resource').some(x=>x.name.endsWith(scenePath+'/smplx_anim.bin')),
          bytes: buf.byteLength, glError: scene.gl.getError(), movie: new URL(movie.src).pathname,
          hash: Array.from(new Uint8Array(sha),x=>x.toString(16).padStart(2,'0')).join('')
        };
      });
      const audit = path.join(root, 'audit', row.id);
      const lock = fs.readFileSync(path.join(audit, 'prediction_lock.sha256'), 'utf8');
      const expected = lock.match(/^([0-9a-f]{64})\s+web\/smplx_anim\.bin$/m)?.[1];
      const cfg = JSON.parse(fs.readFileSync(path.join(audit, 'review_requests/config.json'), 'utf8'));
      assert.equal(row.path, 'assets/clips/'+row.id+'/reviewed');
      assert.ok(row.requested && row.movie.endsWith('/'+row.id+'/videos/reviewed.mp4'));
      assert.equal(row.first, cfg.first_frame);
      assert.equal(row.last, cfg.last_frame);
      assert.equal(row.frames, row.last-row.first+1);
      assert.equal(row.frames, row.animationFrames);
      assert.equal(row.startTime, 0);
      assert.equal(row.glError, 0);
      assert.equal(row.hash, expected);
      assert.equal(row.hash, pins[row.id]['reviewed/smplx_anim.bin']);
      rows.push(row);
      console.error('Verified', row.id, row.hash);
    }
    assert.equal(new Set(rows.map(x=>x.id)).size, 6);
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({browser:browser.version(), rows, errors}, null, 2));
  } finally {
    await browser.close();
  }
}
check().catch(e => {console.error(e); process.exitCode = 1;});
