"""Small synthetic clip for the standalone and served viewer's common projection path."""
import base64
import json
import shutil
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from soccer_recon.reconstruction.export_bundle import (
    _lens_remap,
    export_offline_replay_html,
    export_scene_glb,
)

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


class ViewerTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.web = Path(tmp.name) / 'web'
        self.replay = Path(tmp.name) / 'standalone.html'
        shutil.copytree(Path(__file__).resolve().parents[1] / 'web_template', self.web)
        (self.web / 'frames').mkdir()
        frames = []
        for i, k1 in enumerate([-.18, .20, 0.]):
            # Deliberately off-center principal point and unequal focal lengths.
            cam = dict(K=[[640, 0, 350], [0, 620, 260], [0, 0, 1]],
                       R=[[1, 0, 0], [0, -1, 0], [0, 0, -1]], C=[0, 0, 21], k1=k1)
            image = f'frames/{i:06d}.jpg'
            cv2.imwrite(str(self.web / image), np.full((54, 96, 3), 40 + i * 70, np.uint8))
            frames.append(dict(frameId=i, time=i / 25, camera=cam, image=image, imageSize=[800, 500],
                               xyz=[8.8, -4.5, 1], players=[]))
        self.data = dict(meta=dict(sequenceId='test', fps=25, hasGlb=True), frames=frames)
        scene = b'{"asset":{"version":"2.0"},"scenes":[{}]}'
        scene += b' ' * (-len(scene) % 4)
        self.glb = struct.pack('<4sIII4s', b'glTF', 2, 20 + len(scene), len(scene), b'JSON') + scene
        (self.web / 'scene.glb').write_bytes(self.glb)
        (self.web / 'motion.json').write_text(json.dumps(dict(meta=dict(actors=[]), frames=frames)))
        (self.web / 'players_appearance.json').write_text('{"actors":[]}')
        # The offline viewer loads a PBR mesh even for this zero-player clip.
        (self.web / 'smplx_pbr_mesh.bin').write_bytes(struct.pack('<4sIII', b'PBRM', 0, 0, 1))
        (self.web / 'smplx_anim.bin').write_bytes(struct.pack('<6I', 3, 0, 0, 0, 0, 0))
        for name in ('pitch_rgb.jpg', 'ad_boards_far.jpg', 'ad_boards_near.jpg', 'kit_home.png',
                     'kit_away.png', 'kit_referee.png', 'kit_gk.png'):
            cv2.imwrite(str(self.web / name), np.full((24, 24, 3), (40, 105, 34), np.uint8))

    def export(self, **kwargs):
        (self.web / 'data.json').write_text(json.dumps(self.data))
        export_offline_replay_html(self.replay, self.web, **kwargs)

    def test_no_glb_ignores_stale_file(self):
        payload = base64.b64encode(self.glb)
        (self.web / 'frames/999999.jpg').write_bytes(b'old clip')
        self.export()
        self.assertIn(payload, self.replay.read_bytes())
        self.assertNotIn('frames/999999.jpg', self.replay.read_text())
        self.export(include_glb=False)
        self.assertNotIn(payload, self.replay.read_bytes())
        self.data['meta']['hasGlb'] = False
        self.export()
        self.assertNotIn(payload, self.replay.read_bytes())

    def test_stale_boards_are_excluded_from_offline_viewer_and_glb(self):
        # Old initial builds can still advertise and supply both JPEGs.
        self.data['meta'].update(hasAdBoardsFar=True, hasAdBoardsNear=True)
        self.export()
        html = self.replay.read_text()
        self.assertIn('pitch_rgb.jpg', html)
        self.assertNotIn('ad_boards_', html)

        def scene(**options):
            cam = self.data['frames'][0]['camera']
            cameras = [tuple(np.asarray(cam[k]) for k in ('K', 'R', 'C'))] * 2
            path = self.web / 'scene.glb'
            export_scene_glb(path, self.web, [0, 1], 25, cameras, np.zeros((2, 3)),
                             {}, [[], []], [], {}, **options)
            blob = path.read_bytes()
            length = struct.unpack_from('<I', blob, 12)[0]
            return json.loads(blob[20:20 + length])

        legacy = scene(legacy_boards=True)
        self.assertIn('FarAdBoards', [n['name'] for n in legacy['nodes']])
        current = scene()
        self.assertEqual([im['name'] for im in current['images']], ['pitch_rgb'])
        for group in ('materials', 'meshes', 'nodes'):
            self.assertFalse(any('board' in item['name'].lower() for item in current[group]))
        self.assertIn('GoalFrames', [n['name'] for n in current['nodes']])
        (self.web / 'ad_boards_far.jpg').unlink()
        self.assertEqual(current, scene())

    def test_original_video_radial_map(self):
        for frame in self.data['frames']:
            cam = frame['camera']
            K = np.asarray(cam['K'], dtype=float)
            pinhole, map_x, map_y = _lens_remap(K, cam['k1'], (800, 500))
            self.assertEqual(map_x.dtype, np.float32)
            self.assertEqual(map_y.dtype, np.float32)
            for x, y in ((0, 499), (350, 260), (790, 40), (605, 396)):
                u = (map_x[y, x] - K[0, 2]) / pinhole[0, 0]
                v = (map_y[y, x] - K[1, 2]) / pinhole[1, 1]
                gain = 1 + cam['k1'] * (u*u + v*v)
                self.assertAlmostEqual(K[0, 2] + K[0, 0] * u * gain, x, delta=.001)
                self.assertAlmostEqual(K[1, 2] + K[1, 1] * v * gain, y, delta=.001)

    @unittest.skipIf(sync_playwright is None, 'requires Playwright and Chromium')
    def test_offline_lens_and_download(self):
        self.data['meta'].update(hasAdBoardsFar=True, hasAdBoardsNear=True)
        self.export()
        with sync_playwright() as pw:
            browser = pw.chromium.launch(args=['--enable-unsafe-swiftshader'])
            page = browser.new_page(viewport=dict(width=1440, height=1050))
            page.set_default_timeout(10000)
            page.goto(self.replay.as_uri())
            page.wait_for_function("window.viewer && $('loading').hidden")
            # The old blue boxes were baked into the same vertex buffer as the goalposts.
            max_y = page.evaluate("""() => {
                const gl = glState.gl, solid = glState.geoms.solidProps;
                gl.bindVertexArray(solid.vao);
                const xyz = new Float32Array(solid.count * 3);
                gl.bindBuffer(gl.ARRAY_BUFFER, gl.getVertexAttrib(0, gl.VERTEX_ATTRIB_ARRAY_BUFFER_BINDING));
                gl.getBufferSubData(gl.ARRAY_BUFFER, 0, xyz);
                gl.bindVertexArray(null);
                return Math.max(...xyz.filter((_, j) => j % 3 === 1).map(Math.abs));
            }""")
            self.assertGreater(max_y, 3.66)
            self.assertLess(max_y, 4.0)
            page.click('#origView')
            page.click('#peekOrigBtn')
            for i in (0, 1, 2, 0):
                page.evaluate('i => viewer.setFrame(i)', i)
                page.wait_for_function('i => state.index === i && !state.pending', arg=i)
                # Check actual framebuffer pixels, not just the JS camera formula.
                result = page.evaluate("""() => {
                    drawWorldWebGL();
                    const gl = glState.gl, {width:w,height:h} = gl.canvas;
                    const rgba = new Uint8Array(w*h*4);
                    gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,rgba);
                    const f = current(), uv = projectBroadcast(f.xyz, f.camera);
                    const {x,y} = project(f.xyz, camera(w,h));
                    const peek = $('worldPeekImg').getContext('2d').getImageData(60,60,1,1).data[0];
                    // Keep the projected shadow identical in both passes. Isolate
                    // the whole ball silhouette, including dark panels and shading.
                    const sphere = glState.geoms.sphere, count = sphere.count;
                    const background = new Uint8Array(rgba.length);
                    sphere.count = 0;
                    drawWorldWebGL();
                    gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,background);
                    sphere.count = count;
                    let n=0, sx=0, sy=0;
                    for (let j=0; j<w*h; j++) {
                      const k = 4*j;
                      if (Math.max(Math.abs(rgba[k]-background[k]),
                                   Math.abs(rgba[k+1]-background[k+1]),
                                   Math.abs(rgba[k+2]-background[k+2])) > 12) {
                        n++; sx+=j%w+.5; sy+=h-Math.floor(j/w)-.5;
                      }
                    }
                    return {uv,x,y,w,h,peek,ball:[sx/n,sy/n],error:gl.getError()};
                }""")
                self.assertEqual(result['error'], 0)
                self.assertAlmostEqual(result['peek'], 40 + i * 70, delta=2)
                gain = 1 + self.data['frames'][i]['camera']['k1'] * (.44 ** 2 + .225 ** 2)
                uv = np.array([350 + 640 * .44 * gain, 260 + 620 * .225 * gain])
                np.testing.assert_allclose(result['uv'], uv)
                viewport = np.array([result['w'], result['h']])
                expected = (uv - [400, 250]) * min(viewport / [800, 500]) + viewport / 2
                np.testing.assert_allclose([result['x'], result['y']], expected)
                np.testing.assert_allclose(result['ball'], expected, atol=1.5)
            with page.expect_download() as download:
                page.click('#downloadGlb')
            self.assertEqual(download.value.path().read_bytes(), self.glb)
            self.export(include_glb=False)
            page.goto(self.replay.as_uri() + '?without')
            page.wait_for_function("window.viewer && $('loading').hidden")
            self.assertTrue(page.is_hidden('#downloadGlb'))
            browser.close()
