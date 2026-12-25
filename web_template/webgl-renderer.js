'use strict';

// Zero-dependency WebGL2 Multi-Mode 3D Soccer Renderer:
// - Real stitched San Siro broadcast turf mosaic + procedural close-up grass blade detail + crisp UEFA chalk lines
// - Volumetric 3D shaded white goalposts, crossbars and goal nets
// - Solution 4A ('gs3d'): Interactive GPU LBS-Skinned Anisotropic 3D Gaussian Splatting (22,000 splats/archetype,
//   trained from 360-deg photorealistic real-human studio turnarounds, exact EWA 3D->2D covariance projection,
//   progressive distance LOD + 512-bucket counting sort + polygonOffset depth pre-pass for exact ball occlusion!)
// - Solution 2 ('pbr', preserved 100% intact!): Clean UV-mapped PBR clothed footballers with 1024px team kit atlases
// - Legacy Comparison ('rgb'): Previous direct broadcast-RGB projection mesh
// - Skeleton ('skeleton'): 3D depth-tested anatomical skeletons

const ASSET_VER = 'issia3';

const glState = {
  ready: false,
  failed: false,
  gl: null,
  canvas: null,
  pbrMesh: null,        // { V, F, vao } (also used as lightweight depth pre-pass for 3DGS!)
  pbrKits: {},          // { milan, liverpool, milan_gk, referee } WebGLTexture
  pbrKitsReady: 0,
  appearance: [],
  gs3d: null,           // Solution 4A rigged 3DGS data + textures + sort scratch buffers
  gs3dLoading: false,
  uvTex: null,
  uvTexLoading: false,
  uvTexFailed: false,
  rgbMesh: null,        // Legacy RGB comparison mesh
  rgbLoaded: false,
  rgbLoading: false,
  actorColorBufsReal: [],
  anim: null,           // { N, offsets, actorIdx, mats }
  pitchTex: null,
  pitchTexReady: false,
  liveTex: null,
  liveTexFrameId: -1,
  lensTex: null,
  progs: {},
  geoms: {},
};

// ---------------- Linear Algebra & Exact Camera Matrix (100% identical to app.js!) ----------------
function buildOriginalViewProjMatrix(cam, imgSize, w, h) {
  const K = cam.K, R = cam.R, C = cam.C;
  const imgW = (imgSize && imgSize[0]) || 1920;
  const imgH = (imgSize && imgSize[1]) || 1080;
  const scale = Math.min(w / imgW, h / imgH);
  const ox = (w - imgW * scale) * 0.5;
  const oy = (h - imgH * scale) * 0.5;
  const fx = K[0][0], fy = K[1][1], cx = K[0][2], cy = K[1][2];

  const fxNdc = (2.0 * scale * fx) / Math.max(1, w);
  const bx = (2.0 * (ox + scale * cx)) / Math.max(1, w) - 1.0;
  const fyNdc = -(2.0 * scale * fy) / Math.max(1, h);
  const by = 1.0 - (2.0 * (oy + scale * cy)) / Math.max(1, h);

  // Barrel distortion needs pixels outside the pinhole frame. On the
  // monotonic branch ru/rd <= 1.5, so 1 + k1 * 1.5^2 * rdMax^2 is a
  // conservative scale for the wider pinhole render about the principal point.
  const k1 = Number(cam.k1 || 0);
  const maxR2 = ((1 + Math.abs(bx)) / fxNdc) ** 2 + ((1 + Math.abs(by)) / fyNdc) ** 2;
  const zoom = Math.max(2 / 3, Math.min(1, 1 + 2.25 * k1 * maxR2));
  const ax = fxNdc * zoom, ay = fyNdc * zoom;
  const near = 0.25, far = 420.0;
  const A = (far + near) / (far - near);
  const B = (-2.0 * far * near) / (far - near);

  const r0 = R[0], r1 = R[1], r2 = R[2];
  const d0 = -(r0[0] * C[0] + r0[1] * C[1] + r0[2] * C[2]);
  const d1 = -(r1[0] * C[0] + r1[1] * C[1] + r1[2] * C[2]);
  const d2 = -(r2[0] * C[0] + r2[1] * C[1] + r2[2] * C[2]);

  const m = new Float32Array(16);
  m[0]  = ax * r0[0] + bx * r2[0]; m[4]  = ax * r0[1] + bx * r2[1]; m[8]  = ax * r0[2] + bx * r2[2]; m[12] = ax * d0 + bx * d2;
  m[1]  = ay * r1[0] + by * r2[0]; m[5]  = ay * r1[1] + by * r2[1]; m[9]  = ay * r1[2] + by * r2[2]; m[13] = ay * d1 + by * d2;
  m[2]  = A * r2[0];               m[6]  = A * r2[1];               m[10] = A * r2[2];               m[14] = A * d2 + B;
  m[3]  = r2[0];                   m[7]  = r2[1];                   m[11] = r2[2];                   m[15] = d2;

  return {
    viewProj: m,
    lens: k1 ? { k1, zoom, bx, by, fxNdc, fyNdc } : null,
    camPos: [C[0], C[1], C[2]],
    right: [r0[0], r0[1], r0[2]],
    up: [-r1[0], -r1[1], -r1[2]],
    fwd: [r2[0], r2[1], r2[2]],
    focal: fx * scale,
  };
}

function buildViewProjMatrix(w, h) {
  if (state.view === 'orig') {
    const f = current();
    if (f?.camera?.K && f?.camera?.R && f?.camera?.C) {
      return buildOriginalViewProjMatrix(f.camera, f.imageSize || [1920, 1080], w, h);
    }
  }
  const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch), a = state.yaw;
  const toward = [cp * Math.cos(a), cp * Math.sin(a), sp];
  const right  = [-Math.sin(a), Math.cos(a), 0];
  const up     = [-sp * Math.cos(a), -sp * Math.sin(a), cp];
  const fwd    = [-toward[0], -toward[1], -toward[2]];
  const camPos = [
    state.target[0] + state.distance * toward[0],
    state.target[1] + state.distance * toward[1],
    state.target[2] + state.distance * toward[2],
  ];
  const focal = Math.min(w, h) * 1.28;
  const sx = (2.0 * focal) / Math.max(1, w);
  const sy = (2.0 * focal) / Math.max(1, h);
  const near = 0.25, far = 420.0;
  const A = (far + near) / (far - near);
  const B = (-2.0 * far * near) / (far - near);

  const dR = -(camPos[0] * right[0] + camPos[1] * right[1] + camPos[2] * right[2]);
  const dU = -(camPos[0] * up[0]    + camPos[1] * up[1]    + camPos[2] * up[2]);
  const dF = -(camPos[0] * fwd[0]   + camPos[1] * fwd[1]   + camPos[2] * fwd[2]);

  const m = new Float32Array(16);
  m[0]  = sx * right[0]; m[4]  = sx * right[1]; m[8]  = sx * right[2]; m[12] = sx * dR;
  m[1]  = sy * up[0];    m[5]  = sy * up[1];    m[9]  = sy * up[2];    m[13] = sy * dU;
  m[2]  = A * fwd[0];    m[6]  = A * fwd[1];    m[10] = A * fwd[2];    m[14] = A * dF + B;
  m[3]  = fwd[0];        m[7]  = fwd[1];        m[11] = fwd[2];        m[15] = dF;
  return { viewProj: m, camPos, right, up, fwd, focal };
}

function buildBroadcastProjMatrix(cam, imgSize = [1920, 1080]) {
  const K = cam.K, R = cam.R, C = cam.C;
  const invW = 1.0 / imgSize[0], invH = 1.0 / imgSize[1];
  const t = [
    -(R[0][0] * C[0] + R[0][1] * C[1] + R[0][2] * C[2]),
    -(R[1][0] * C[0] + R[1][1] * C[1] + R[1][2] * C[2]),
    -(R[2][0] * C[0] + R[2][1] * C[1] + R[2][2] * C[2]),
  ];
  const r0 = [
    (K[0][0] * R[0][0] + K[0][2] * R[2][0]) * invW,
    (K[0][0] * R[0][1] + K[0][2] * R[2][1]) * invW,
    (K[0][0] * R[0][2] + K[0][2] * R[2][2]) * invW,
    (K[0][0] * t[0]    + K[0][2] * t[2])    * invW,
  ];
  const r1 = [
    (K[1][1] * R[1][0] + K[1][2] * R[2][0]) * invH,
    (K[1][1] * R[1][1] + K[1][2] * R[2][1]) * invH,
    (K[1][1] * R[1][2] + K[1][2] * R[2][2]) * invH,
    (K[1][1] * t[1]    + K[1][2] * t[2])    * invH,
  ];
  const r2 = [R[2][0], R[2][1], R[2][2], t[2]];

  const m = new Float32Array(16);
  m[0] = r0[0]; m[4] = r0[1]; m[8]  = r0[2]; m[12] = r0[3];
  m[1] = r1[0]; m[5] = r1[1]; m[9]  = r1[2]; m[13] = r1[3];
  m[2] = r2[0]; m[6] = r2[1]; m[10] = r2[2]; m[14] = r2[3];
  m[3] = 0;     m[7] = 0;     m[11] = 0;     m[15] = 1;
  return m;
}

// ---------------- Shader Compilation Helpers ----------------
function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    throw new Error('GLSL compile error: ' + gl.getShaderInfoLog(sh));
  }
  return sh;
}

function createProgram(gl, vsSrc, fsSrc) {
  const prog = gl.createProgram();
  gl.attachShader(prog, compileShader(gl, gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(prog, compileShader(gl, gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error('GLSL link error: ' + gl.getProgramInfoLog(prog));
  }
  return prog;
}

// ---------------- GLSL Shaders ----------------
// Apply distortion to the composed image, not just mesh vertices. Even the
// two long pitch triangles, field markings, shadows and trails follow the lens.
const LENS_VS = `#version 300 es
out vec2 v_ndc;
void main() {
  v_ndc = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
  gl_Position = vec4(v_ndc, 0.0, 1.0);
}`;

const LENS_FS = `#version 300 es
precision highp float;
in vec2 v_ndc;
uniform sampler2D u_scene;
uniform vec2 u_center, u_focal;
uniform float u_k1, u_zoom;
out vec4 fragColor;
void main() {
  vec2 delta = v_ndc - u_center;
  vec2 d = delta / u_focal;
  float q = u_k1 * dot(d, d);
  // Invert rd = ru * (1 + k1 * ru^2) for s = ru/rd on the near branch.
  if (q < -4.0 / 27.0) {
    fragColor = vec4(0.05, 0.115, 0.13, 1.0);
    return;
  }
  float s = 1.0;
  for (int i = 0; i < 7; ++i) {
    float a = q * s * s;
    s -= (s * (1.0 + a) - 1.0) / max(1e-6, 1.0 + 3.0 * a);
  }
  vec2 uv = 0.5 + 0.5 * (u_center + delta * (s * u_zoom));
  fragColor = texture(u_scene, uv);
}`;

function applyOriginalLens(gl, lens, w, h) {
  // Copy this very draw before presenting. Keep the default canvas MSAA
  // resolve, with no readback, extra animation callback or previous-frame lag.
  gl.activeTexture(gl.TEXTURE0);
  if (!glState.lensTex) {
    glState.lensTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, glState.lensTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  } else {
    gl.bindTexture(gl.TEXTURE_2D, glState.lensTex);
  }
  if (glState.lensW !== w || glState.lensH !== h) {
    gl.copyTexImage2D(gl.TEXTURE_2D, 0, gl.RGB, 0, 0, w, h, 0);
    glState.lensW = w;
    glState.lensH = h;
  } else {
    gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, w, h);
  }
  const prog = glState.progs.lens;
  gl.useProgram(prog);
  gl.disable(gl.BLEND);
  gl.disable(gl.DEPTH_TEST);
  gl.uniform1i(gl.getUniformLocation(prog, 'u_scene'), 0);
  gl.uniform2f(gl.getUniformLocation(prog, 'u_center'), lens.bx, lens.by);
  gl.uniform2f(gl.getUniformLocation(prog, 'u_focal'), lens.fxNdc, lens.fyNdc);
  gl.uniform1f(gl.getUniformLocation(prog, 'u_k1'), lens.k1);
  gl.uniform1f(gl.getUniformLocation(prog, 'u_zoom'), lens.zoom);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

const PITCH_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec2 a_uv;
uniform mat4 u_viewProj;
out vec2 v_uv;
out vec3 v_worldPos;
void main() {
  v_uv = a_uv;
  v_worldPos = a_pos;
  gl_Position = u_viewProj * vec4(a_pos, 1.0);
}`;

const PITCH_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
in vec3 v_worldPos;
uniform sampler2D u_pitchTex;
uniform float u_useRealTurf;
uniform vec3 u_viewCamPos;
out vec4 fragColor;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}

// Filter each stripe at its projected pixel scale. At grazing angles even
// the entire width of a line can fit between two adjacent pixel centres.
float paintStripe(float d, float halfWidth) {
  float pixel = max(fwidth(d), 1e-5);
  return clamp(0.5 + (halfWidth - abs(d)) / pixel, 0.0, 1.0);
}

float pitchLineMask(vec2 p, float lw) {
  vec2 a = abs(p);
  float boundary = max(a.x - 52.5, a.y - 34.0);
  float halfway = max(abs(p.x), a.y - 34.0);
  float area = max(abs(a.x - 44.25) - 8.25, a.y - 20.16);
  float goalArea = max(abs(a.x - 49.75) - 2.75, a.y - 9.16);
  float r = length(p);
  float rp = length(a - vec2(41.5, 0.0));
  float m = max(paintStripe(boundary, lw), paintStripe(halfway, lw));
  m = max(m, max(paintStripe(area, lw), paintStripe(goalArea, lw)));
  m = max(m, max(paintStripe(r - 9.15, lw), paintStripe(r, 0.22)));
  m = max(m, paintStripe(rp, 0.20));
  return max(m, paintStripe(rp - 9.15, lw) * (1.0 - step(36.0, a.x)));
}

void main() {
  vec3 col;
  float camDist = length(u_viewCamPos - v_worldPos);
  float closeFade = 1.0 - smoothstep(10.0, 42.0, camDist);
  float grassGrain = ((vnoise(v_worldPos.xy * 18.0) - 0.5) * 0.65 + (vnoise(v_worldPos.xy * 52.0) - 0.5) * 0.35) * closeFade;

  if (u_useRealTurf > 0.5) {
    col = texture(u_pitchTex, v_uv).rgb;
    col += vec3(0.045, 0.075, 0.028) * grassGrain;
    float lm = pitchLineMask(v_worldPos.xy, 0.062);
    col = mix(col, vec3(0.92, 0.95, 0.92), lm * (0.45 + 0.42 * closeFade));
    float distEdge = max(max(abs(v_worldPos.x) - 53.0, abs(v_worldPos.y) - 34.5), 0.0);
    col *= mix(1.02, 0.72, smoothstep(0.0, 3.5, distEdge));
  } else {
    float lm = pitchLineMask(v_worldPos.xy, 0.080);
    bool inPitch = abs(v_worldPos.x) <= 52.5 && abs(v_worldPos.y) <= 34.0;
    if (!inPitch) {
      col = vec3(0.08, 0.20, 0.17);
    } else {
      float stripe = mod(floor((v_worldPos.x + 52.5) / 5.8333), 2.0);
      col = mix(vec3(0.11, 0.27, 0.21), vec3(0.135, 0.305, 0.23), stripe);
      col += vec3(0.025, 0.04, 0.02) * grassGrain;
      float gx = abs(fract((v_worldPos.x + 50.0) / 5.0 + 0.5) - 0.5) * 5.0;
      float gy = abs(fract((v_worldPos.y + 30.0) / 5.0 + 0.5) - 0.5) * 5.0;
      if (gx < 0.035 || gy < 0.035) col += vec3(0.025, 0.04, 0.03);
    }
    col = mix(col, vec3(0.84, 0.90, 0.85), lm * 0.82);
  }
  fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}`;

// ---------------- Solution 4A: GPU LBS-Skinned Anisotropic 3D Gaussian Splatting Shaders ----------------
const GS3D_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_quad;    // [-1,-1], [1,-1], [-1,1], [1,1]
layout(location = 1) in float a_splatId; // sorted splat index 0..N_gs-1

uniform mat4 u_viewProj;
uniform vec3 u_camPos;
uniform vec3 u_camRight;
uniform vec3 u_camUp;
uniform vec3 u_camFwd;
uniform float u_focalPx;
uniform vec2 u_viewport;

uniform vec4 u_bones[66];       // 22 bones * 3 rows of 3x4 affine skinning matrix
uniform int u_archRowOff;       // archetype row offset inside stacked 128-wide data textures
uniform float u_lodScale;       // progressive LOD radius compensation
uniform float u_selected;

uniform sampler2D u_gsPosSclX;  // RGBA32F: pos.xyz, scale.x
uniform sampler2D u_gsSclYZ;    // RGBA32F: scale.y, scale.z, 0, 0
uniform sampler2D u_gsRgba;     // RGBA8:   real-human rgb + opacity
uniform sampler2D u_gsBidx;     // RGBA8:   bone idx / 255
uniform sampler2D u_gsBw;       // RGBA8:   bone weights
uniform sampler2D u_gsQuat;     // RGBA8:   (q_wxyz + 1) * 0.5

out vec2 v_local;
out vec3 v_color;
out float v_opacity;

mat3 quatToMat3(vec4 q) {
  float w = q.x, x = q.y, y = q.z, z = q.w;
  return mat3(
    vec3(1.0 - 2.0*(y*y + z*z), 2.0*(x*y + w*z),       2.0*(x*z - w*y)),
    vec3(2.0*(x*y - w*z),       1.0 - 2.0*(x*x + z*z), 2.0*(y*z + w*x)),
    vec3(2.0*(x*z + w*y),       2.0*(y*z - w*x),       1.0 - 2.0*(x*x + y*y))
  );
}

void main() {
  int sid = int(a_splatId + 0.5);
  ivec2 tcS = ivec2(sid & 127, sid >> 7);
  ivec2 tcA = ivec2(sid & 127, u_archRowOff + (sid >> 7));

  vec4 posSx = texelFetch(u_gsPosSclX, tcA, 0);
  vec4 syz   = texelFetch(u_gsSclYZ,   tcA, 0);
  vec4 rgba  = texelFetch(u_gsRgba,    tcA, 0);
  vec4 bidxF = texelFetch(u_gsBidx,    tcS, 0) * 255.0;
  vec4 bwF   = texelFetch(u_gsBw,      tcS, 0);
  vec4 qRaw  = texelFetch(u_gsQuat,    tcS, 0) * 255.0 - 128.0;

  // Exact 4-bone SMPL-X LBS skinning
  vec4 w = bwF / max(bwF.x + bwF.y + bwF.z + bwF.w, 1e-5);
  ivec4 idx = ivec4(bidxF + 0.5) * 3;
  vec4 r0 = u_bones[idx.x + 0]*w.x + u_bones[idx.y + 0]*w.y + u_bones[idx.z + 0]*w.z + u_bones[idx.w + 0]*w.w;
  vec4 r1 = u_bones[idx.x + 1]*w.x + u_bones[idx.y + 1]*w.y + u_bones[idx.z + 1]*w.z + u_bones[idx.w + 1]*w.w;
  vec4 r2 = u_bones[idx.x + 2]*w.x + u_bones[idx.y + 2]*w.y + u_bones[idx.z + 2]*w.z + u_bones[idx.w + 2]*w.w;

  vec4 p4 = vec4(posSx.xyz, 1.0);
  vec3 wp = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));

  vec3 rel = wp - u_camPos;
  float xc = dot(rel, u_camRight);
  float yc = dot(rel, u_camUp);
  float zc = dot(rel, u_camFwd);
  if (zc < 0.35) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    v_local = vec2(9.0);
    v_color = vec3(0.0);
    v_opacity = 0.0;
    return;
  }

  // World 3x3 affine basis A = M3 * R(q) * diag(scale * u_lodScale)
  mat3 M3 = transpose(mat3(r0.xyz, r1.xyz, r2.xyz));
  mat3 Rq = quatToMat3(normalize(qRaw));
  vec3 s  = vec3(posSx.w, syz.x, syz.y) * u_lodScale;
  mat3 A  = M3 * mat3(Rq[0] * s.x, Rq[1] * s.y, Rq[2] * s.z);
  mat3 CovW = A * transpose(A);

  // Camera-space 3D covariance CovC = Wv * CovW * Wv^T
  mat3 Wv = transpose(mat3(u_camRight, u_camUp, u_camFwd));
  mat3 CovC = Wv * CovW * transpose(Wv);

  // Exact perspective EWA Jacobian J mapping camera space -> CSS pixel space
  float invZ  = 1.0 / zc;
  float invZ2 = invZ * invZ;
  vec3 j0 = vec3(u_focalPx * invZ, 0.0, -u_focalPx * xc * invZ2);
  vec3 j1 = vec3(0.0, u_focalPx * invZ, -u_focalPx * yc * invZ2);
  float a = dot(j0, CovC * j0) + 0.36;
  float b = dot(j0, CovC * j1);
  float c = dot(j1, CovC * j1) + 0.36;

  float mid  = 0.5 * (a + c);
  float det  = max(a * c - b * b, 1e-5);
  float disc = sqrt(max(mid * mid - det, 0.0));
  float lam1 = mid + disc;
  float lam2 = max(mid - disc, 0.28);
  vec2 e1 = (abs(b) < 1e-5) ? ((a >= c) ? vec2(1.0, 0.0) : vec2(0.0, 1.0)) : normalize(vec2(lam1 - c, b));
  vec2 e2 = vec2(-e1.y, e1.x);

  float r1px = min(2.55 * sqrt(lam1), 46.0);
  float r2px = min(2.55 * sqrt(lam2), 46.0);
  vec2 offPx = a_quad.x * r1px * e1 + a_quad.y * r2px * e2;

  vec4 clip = u_viewProj * vec4(wp, 1.0);
  clip.xy += (offPx * 2.0 / u_viewport) * clip.w;
  gl_Position = clip;

  // Subtle San Siro stadium night relighting on studio-captured real-human Gaussians!
  vec3 wn = normalize(M3 * Rq[2]);
  vec3 L1 = normalize(vec3(0.42, -0.50, 0.76));
  vec3 V  = normalize(u_camPos - wp);
  float ndl = 0.5 + 0.5 * dot(wn, L1);
  float hemi = 0.5 + 0.5 * wn.z;
  float relit = mix(0.84, 1.08, 0.60 * ndl + 0.40 * hemi);
  vec3 col = rgba.rgb * relit;
  float rim = pow(1.0 - max(dot(wn, V), 0.0), 3.0);
  col += vec3(0.05, 0.07, 0.08) * rim;
  if (u_selected > 0.5) {
    col += vec3(0.14, 0.24, 0.12) * (0.12 + 0.75 * rim);
  }

  v_local = a_quad * 2.55;
  v_color = clamp(col, 0.0, 1.0);
  v_opacity = rgba.a;
}`;

const GS3D_FS = `#version 300 es
precision highp float;
in vec2 v_local;
in vec3 v_color;
in float v_opacity;
out vec4 fragColor;
void main() {
  float r2 = dot(v_local, v_local);
  if (r2 > 6.5025) discard;
  float alpha = min(0.99, v_opacity * exp(-0.5 * r2));
  if (alpha < 0.018) discard;
  fragColor = vec4(v_color, alpha);
}`;

// Lightweight Depth Pre-Pass Shader (matches PBR_PLAYER_VS skinning for exact 3DGS ball & back-side occlusion!)
const DEPTH_PRE_FS = `#version 300 es
precision highp float;
out vec4 fragColor;
void main() { fragColor = vec4(0.0); }`;

// ---------------- Solution 2 (Preserved 100% Intact): Broadcast-Grade PBR UV Clothed Footballers ----------------
const PBR_PLAYER_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_norm;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_bidx;
layout(location = 4) in vec4 a_bw;
layout(location = 5) in vec4 a_matAo;

uniform mat4 u_viewProj;
uniform vec4 u_bones[66];

out vec3 v_worldPos;
out vec3 v_worldNorm;
out vec2 v_uv;
out float v_ao;
out vec3 v_localPos;
flat out int v_matId;
flat out int v_globe;

void main() {
  vec4 w = a_bw / max(a_bw.x + a_bw.y + a_bw.z + a_bw.w, 1e-5);
  ivec4 idx = ivec4(a_bidx + 0.5) * 3;
  vec4 r0 = u_bones[idx.x + 0]*w.x + u_bones[idx.y + 0]*w.y + u_bones[idx.z + 0]*w.z + u_bones[idx.w + 0]*w.w;
  vec4 r1 = u_bones[idx.x + 1]*w.x + u_bones[idx.y + 1]*w.y + u_bones[idx.z + 1]*w.z + u_bones[idx.w + 1]*w.w;
  vec4 r2 = u_bones[idx.x + 2]*w.x + u_bones[idx.y + 2]*w.y + u_bones[idx.z + 2]*w.z + u_bones[idx.w + 2]*w.w;

  vec4 p4 = vec4(a_pos, 1.0);
  v_worldPos = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
  v_worldNorm = normalize(vec3(dot(r0.xyz, a_norm), dot(r1.xyz, a_norm), dot(r2.xyz, a_norm)));
  v_uv = a_uv;
  v_ao = a_matAo.y / 255.0;
  v_localPos = a_pos;
  v_matId = int(a_matAo.x + 0.5);
  v_globe = ((gl_VertexID >= 6541 && gl_VertexID < 7627) || (gl_VertexID >= 7661 && gl_VertexID < 7667)) ? 1 : 0;
  gl_Position = u_viewProj * vec4(v_worldPos, 1.0);
}`;

// ---------------- Real-Avatar 360-deg Anatomical UV-Textured Footballers ('uvtex') ----------------
const UVTEX_PLAYER_FS = `#version 300 es
precision highp float;
in vec3 v_worldPos;
in vec3 v_worldNorm;
in vec2 v_uv;
in float v_ao;
in vec3 v_localPos;
flat in int v_matId;
flat in int v_globe;

uniform sampler2D u_uvTex;
uniform vec3 u_viewCamPos;
uniform float u_selected;

out vec4 fragColor;

float ggxD_uv(float ndh, float rough) {
  float a = max(rough * rough, 0.04);
  float a2 = a * a;
  float denom = ndh * ndh * (a2 - 1.0) + 1.0;
  return a2 / (3.14159265 * denom * denom + 1e-5);
}

void main() {
  vec3 N = normalize(v_worldNorm);
  vec3 V = normalize(u_viewCamPos - v_worldPos);
  vec2 uvSample = vec2(v_uv.x, 1.0 - v_uv.y);
  vec3 albedo = texture(u_uvTex, uvSample).rgb;

  vec3 dpdx = dFdx(v_worldPos);
  vec3 dpdy = dFdy(v_worldPos);
  vec3 T = normalize(dpdx + vec3(1e-5, 0.0, 0.0));
  vec3 B = normalize(cross(N, T) + vec3(0.0, 1e-5, 0.0));
  float rough = 0.80, specScale = 0.04, sheenAmt = 0.06, wrap = 0.14;
  float clothAO = 1.0;

  if (v_matId == 2 || v_matId == 3) {
    float weave = sin(v_uv.x * 520.0 + v_uv.y * 520.0) * sin(v_uv.x * 520.0 - v_uv.y * 520.0);
    float foldFreq = (v_matId == 2) ? 28.0 : 34.0;
    float foldX = sin(v_localPos.x * foldFreq + v_localPos.y * 14.0) * cos(v_localPos.z * 22.0);
    float foldEnv = (v_matId == 2)
      ? (0.35 + 0.65 * (1.0 - smoothstep(-0.02, 0.32, v_localPos.y)))
      : (0.40 + 0.60 * (1.0 - smoothstep(-0.28, -0.08, v_localPos.y)));
    N = normalize(N + T * (0.042 * foldEnv * foldX + 0.014 * weave) + B * (0.026 * foldEnv * foldX));
    clothAO = 1.0 - 0.045 * foldEnv * (0.5 - 0.5 * foldX);
    rough = (v_matId == 2) ? 0.78 : 0.72;
    specScale = (v_matId == 2) ? 0.045 : 0.065;
    sheenAmt = 0.13;
  } else if (v_matId == 4) {
    float rib = sin(v_uv.x * 420.0);
    N = normalize(N + T * (0.032 * rib));
    rough = 0.88; specScale = 0.02; sheenAmt = 0.08;
  } else if (v_matId == 5) {
    rough = 0.28; specScale = 0.26; sheenAmt = 0.03;
  } else if (v_matId == 1 || v_matId == 6) {
    rough = 0.48; specScale = 0.06; sheenAmt = 0.04; wrap = 0.28;
  } else if (v_matId == 0) {
    rough = 0.56; specScale = 0.08; sheenAmt = 0.06;
  }

  vec3 L1 = normalize(vec3(0.46, -0.50, 0.7335));
  vec3 L2 = normalize(vec3(-0.55, 0.45, 0.65));
  float ndl1 = max((dot(N, L1) + wrap) / (1.0 + wrap), 0.0);
  float ndl2 = max((dot(N, L2) + wrap) / (1.0 + wrap), 0.0);
  float ndv = max(dot(N, V), 0.0);

  vec3 H1 = normalize(L1 + V);
  vec3 H2 = normalize(L2 + V);
  float nh1 = max(dot(N, H1), 0.0);
  float spec = (ggxD_uv(nh1, rough) * 0.65 + ggxD_uv(max(dot(N, H2), 0.0), rough) * 0.35) * specScale * 0.22;

  float aoEff = (0.72 + 0.28 * v_ao) * clothAO;
  vec3 diffLight = vec3(0.68, 0.70, 0.73) + vec3(0.32, 0.31, 0.29) * ndl1 + vec3(0.14, 0.15, 0.17) * ndl2;
  float fres = pow(1.0 - ndv, 3.4);
  vec3 sheenCol = mix(albedo * 1.25 + vec3(0.08), vec3(0.82, 0.84, 0.88), 0.35) * (fres * sheenAmt);
  vec3 col = albedo * diffLight * aoEff + vec3(0.95, 0.96, 1.0) * spec + sheenCol;

  // Corneal eye globe shading (iris swatch at 615,193 + pupil + sclera + corneal glint)
  if (v_globe == 1) {
    vec2 q = uvSample * 1023.0;
    float ex = abs(q.x - 801.17) - 20.35;
    float ey = q.y - 261.8;
    float dx = (q.x > 801.17)
      ? (1.56 * ex - 0.036 * ex * ex - 0.023 * ey * ey - 0.061)
      : (1.656 * ex - 0.047 * ex * ex - 0.028 * ey * ey - 0.084);
    vec2 ed = vec2(dx + 0.72, 1.09 * ey + 0.76);
    float er = length(ed);
    float streak = cos(atan(ed.y, ed.x) * 31.0 + er * 0.7);
    vec3 iris = texelFetch(u_uvTex, ivec2(615, 193), 0).rgb * (0.80 + 0.10 * streak + 0.135 * ed.y / 5.5);
    iris = mix(vec3(0.050, 0.041, 0.039), iris, smoothstep(2.05, 2.95, er));
    iris *= 1.0 - 0.42 * smoothstep(4.7, 5.9, er);
    vec3 white = vec3(0.694, 0.642, 0.604) * (1.0 - 0.37 * smoothstep(4.0, 10.0, abs(ed.x)));
    vec3 eyeAlb = mix(iris, white, smoothstep(5.32, 6.44, er));
    float cover = (0.34 + 0.66 * smoothstep(-3.1, 2.7, ed.y)) * (0.52 + 0.48 * ndv) * (1.0 - 0.29 * smoothstep(2.9, 4.9, ed.y));
    vec3 eyeIllum = (0.59 * diffLight + vec3(0.41)) * cover;
    float glint = clamp(dot(N, normalize(0.80 * V + 0.20 * L1)), 0.0, 1.0);
    float eyeSpec = (0.62 * pow(glint, 255.0) + 0.036 * pow(nh1, 38.0) + 0.009 * pow(max(0.0, 1.0 - ndv), 3.0)) * cover;
    col = eyeAlb * eyeIllum + vec3(1.0) * eyeSpec;
  }

  if (u_selected > 0.5) col += vec3(0.16, 0.28, 0.14) * (0.16 + 0.84 * pow(1.0 - ndv, 2.2));
  fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}`;

const PBR_PLAYER_FS = `#version 300 es
precision highp float;
in vec3 v_worldPos;
in vec3 v_worldNorm;
in vec2 v_uv;
in float v_ao;
flat in int v_matId;

uniform sampler2D u_kitTex;
uniform vec3 u_viewCamPos;
uniform vec3 u_skinCol;
uniform vec3 u_hairCol;
uniform vec3 u_bootCol;
uniform vec3 u_bootAccent;
uniform float u_hasGloves;
uniform float u_selected;

out vec4 fragColor;

void main() {
  vec3 N = normalize(v_worldNorm);
  vec3 V = normalize(u_viewCamPos - v_worldPos);
  vec3 texC = texture(u_kitTex, v_uv).rgb;

  vec3 albedo = texC;
  float rough = 0.78, f0 = 0.03, wrap = 0.15;

  if (v_matId == 0) {
    albedo = u_hairCol * (0.45 + 0.65 * texC);
    rough = 0.86; f0 = 0.025; wrap = 0.18;
  } else if (v_matId == 1 || (v_matId == 6 && u_hasGloves < 0.5)) {
    albedo = u_skinCol * (texC / 0.96);
    rough = 0.48; f0 = 0.035; wrap = 0.28;
  } else if (v_matId == 6) {
    albedo = texC;
    rough = 0.54; f0 = 0.04; wrap = 0.15;
  } else if (v_matId == 5) {
    vec3 upper = u_bootCol * (0.35 + 0.72 * texC.r);
    upper = mix(upper, u_bootAccent, texC.g);
    float luma = (u_bootCol.r + u_bootCol.g + u_bootCol.b) * 0.3333;
    vec3 sole = (luma < 0.45) ? vec3(0.90, 0.92, 0.94) : vec3(0.16, 0.18, 0.21);
    albedo = mix(upper, sole, texC.b);
    rough = 0.24; f0 = 0.075; wrap = 0.08;
  } else {
    rough = (v_matId == 4) ? 0.84 : 0.76;
    f0 = 0.03; wrap = 0.16;
  }

  vec3 L1 = normalize(vec3( 0.42, -0.50, 0.76));
  vec3 L2 = normalize(vec3(-0.46,  0.48, 0.74));
  float ndv  = max(dot(N, V), 0.0);
  float ndl1 = clamp((dot(N, L1) + wrap) / (1.0 + wrap), 0.0, 1.0);
  float ndl2 = clamp((dot(N, L2) + wrap) / (1.0 + wrap), 0.0, 1.0);

  vec3 H1 = normalize(L1 + V);
  vec3 H2 = normalize(L2 + V);
  float expP = pow(1.0 - rough, 2.0) * 64.0 + 4.0;
  float spec = (pow(max(dot(N, H1), 0.0), expP) * 0.75 + pow(max(dot(N, H2), 0.0), expP) * 0.35) * f0 * (1.8 - rough);

  vec3 hemi = mix(vec3(0.15, 0.23, 0.12), vec3(0.37, 0.40, 0.45), 0.5 + 0.5 * N.z);
  float rim = pow(1.0 - ndv, 3.2) * (0.14 + ((v_matId == 2 || v_matId == 3) ? 0.14 : 0.0));
  vec3 direct = ndl1 * vec3(0.84, 0.82, 0.78) + ndl2 * vec3(0.36, 0.40, 0.46);
  vec3 col = albedo * (hemi * v_ao + direct * (0.55 + 0.45 * v_ao)) + vec3(1.0, 0.98, 0.95) * spec + vec3(0.35, 0.40, 0.46) * rim;
  if (u_selected > 0.5) col += vec3(0.16, 0.28, 0.14) * (0.18 + 0.82 * pow(1.0 - ndv, 2.2));
  col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
  fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}`;

// ---------------- Legacy Direct-RGB Projection Shaders (A/B Comparison) ----------------
const RGB_PLAYER_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_norm;
layout(location = 2) in vec4 a_bidx;
layout(location = 3) in vec4 a_bw;
layout(location = 4) in vec3 a_color;
uniform mat4 u_viewProj;
uniform vec4 u_bones[66];
out vec3 v_worldPos;
out vec3 v_worldNorm;
out vec3 v_bakedColor;
void main() {
  vec4 w = a_bw / max(a_bw.x + a_bw.y + a_bw.z + a_bw.w, 1e-5);
  ivec4 idx = ivec4(a_bidx + 0.5) * 3;
  vec4 r0 = u_bones[idx.x + 0]*w.x + u_bones[idx.y + 0]*w.y + u_bones[idx.z + 0]*w.z + u_bones[idx.w + 0]*w.w;
  vec4 r1 = u_bones[idx.x + 1]*w.x + u_bones[idx.y + 1]*w.y + u_bones[idx.z + 1]*w.z + u_bones[idx.w + 1]*w.w;
  vec4 r2 = u_bones[idx.x + 2]*w.x + u_bones[idx.y + 2]*w.y + u_bones[idx.z + 2]*w.z + u_bones[idx.w + 2]*w.w;
  vec4 p4 = vec4(a_pos, 1.0);
  v_worldPos = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
  v_worldNorm = normalize(vec3(dot(r0.xyz, a_norm), dot(r1.xyz, a_norm), dot(r2.xyz, a_norm)));
  v_bakedColor = a_color;
  gl_Position = u_viewProj * vec4(v_worldPos, 1.0);
}`;

const RGB_PLAYER_FS = `#version 300 es
precision highp float;
in vec3 v_worldPos;
in vec3 v_worldNorm;
in vec3 v_bakedColor;
uniform mat4 u_broadcastP;
uniform vec3 u_broadcastCamPos;
uniform vec3 u_viewCamPos;
uniform sampler2D u_broadcastTex;
uniform float u_liveMix;
uniform float u_isGK;
uniform float u_selected;
out vec4 fragColor;
void main() {
  vec3 N = normalize(v_worldNorm);
  vec3 albedo = v_bakedColor;
  if (u_liveMix > 0.01) {
    vec3 bc = (u_broadcastP * vec4(v_worldPos, 1.0)).xyz;
    if (bc.z > 1.0) {
      vec2 buv = bc.xy / bc.z;
      if (buv.x > 0.004 && buv.x < 0.996 && buv.y > 0.004 && buv.y < 0.996 && !(buv.x < 0.345 && buv.y < 0.125)) {
        float wLive = smoothstep(0.28, 0.62, dot(N, normalize(u_broadcastCamPos - v_worldPos)));
        if (wLive > 0.001) {
          vec3 liveRgb = texture(u_broadcastTex, buv).rgb;
          bool isGrass = (u_isGK > 0.5)
            ? (liveRgb.g > liveRgb.r + 0.08 && liveRgb.g > liveRgb.b + 0.10)
            : (liveRgb.g > liveRgb.r + 0.05 && liveRgb.g > liveRgb.b + 0.07 && liveRgb.g > 0.25);
          if (!isGrass) albedo = mix(albedo, liveRgb, wLive * u_liveMix);
        }
      }
    }
  }
  vec3 L1 = normalize(vec3(0.38, -0.52, 0.76));
  vec3 L2 = normalize(vec3(-0.42, 0.48, 0.77));
  vec3 V  = normalize(u_viewCamPos - v_worldPos);
  float shade = mix(0.68, 0.90, 0.5 + 0.5 * N.z) + 0.22 * max(dot(N, L1), 0.0) + 0.10 * max(dot(N, L2), 0.0);
  float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0);
  vec3 col = albedo * shade + vec3(0.08, 0.10, 0.11) * rim;
  if (u_selected > 0.5) col += vec3(0.18, 0.28, 0.16) * (0.25 + 0.75 * rim);
  fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}`;

const SOLID_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_norm;
layout(location = 2) in vec3 a_col;
uniform mat4 u_viewProj;
out vec3 v_norm;
out vec3 v_col;
void main() { v_norm = a_norm; v_col = a_col; gl_Position = u_viewProj * vec4(a_pos, 1.0); }`;

const SOLID_FS = `#version 300 es
precision highp float;
in vec3 v_norm;
in vec3 v_col;
out vec4 fragColor;
void main() {
  float diff = 0.52 + 0.48 * max(dot(normalize(v_norm), normalize(vec3(0.38, -0.48, 0.79))), 0.0);
  fragColor = vec4(clamp(v_col * diff, 0.0, 1.0), 1.0);
}`;

const SHADOW_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_quad;
uniform mat4 u_viewProj;
uniform vec3 u_center;
uniform vec2 u_radius;
out vec2 v_local;
void main() {
  v_local = a_quad;
  gl_Position = u_viewProj * vec4(u_center.x + a_quad.x * u_radius.x, u_center.y + a_quad.y * u_radius.y, u_center.z, 1.0);
}`;

const SHADOW_FS = `#version 300 es
precision highp float;
in vec2 v_local;
uniform float u_alpha;
uniform vec3 u_color;
out vec4 fragColor;
void main() {
  float r2 = dot(v_local, v_local);
  if (r2 > 1.0) discard;
  fragColor = vec4(u_color, exp(-3.2 * r2) * (1.0 - r2) * u_alpha);
}`;

const BALL_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
uniform mat4 u_viewProj;
uniform vec3 u_center;
uniform float u_radius;
uniform float u_spin;
out vec3 v_norm;
out vec3 v_local;
void main() {
  float c = cos(u_spin), s = sin(u_spin);
  vec3 p = vec3(a_pos.x * c - a_pos.z * s, a_pos.y, a_pos.x * s + a_pos.z * c);
  v_local = a_pos;
  v_norm = normalize(p);
  gl_Position = u_viewProj * vec4(u_center + p * u_radius, 1.0);
}`;

const BALL_FS = `#version 300 es
precision highp float;
in vec3 v_norm;
in vec3 v_local;
uniform vec3 u_viewCamPos;
uniform vec3 u_center;
uniform vec3 u_tint;
uniform float u_patterned;
out vec4 fragColor;
void main() {
  vec3 N = normalize(v_norm);
  vec3 L = normalize(vec3(0.35, -0.45, 0.82));
  vec3 V = normalize(u_viewCamPos - u_center);
  vec3 H = normalize(L + V);
  vec3 base = u_tint;
  if (u_patterned > 0.5) {
    float pat = sin(v_local.x * 9.0) * sin(v_local.y * 9.0) * sin(v_local.z * 9.0);
    base = mix(vec3(0.96, 0.97, 0.98), vec3(0.14, 0.22, 0.36), smoothstep(0.28, 0.42, abs(pat)));
  }
  float diff = 0.50 + 0.54 * max(dot(N, L), 0.0);
  float spec = pow(max(dot(N, H), 0.0), 32.0) * 0.48;
  fragColor = vec4(clamp(base * diff + vec3(spec), 0.0, 1.0), 1.0);
}`;

const LINE_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec4 a_col;
uniform mat4 u_viewProj;
out vec4 v_col;
void main() { v_col = a_col; gl_Position = u_viewProj * vec4(a_pos, 1.0); }`;

const LINE_FS = `#version 300 es
precision highp float;
in vec4 v_col;
out vec4 fragColor;
void main() { fragColor = v_col; }`;

// ---------------- Procedural Geometry & Texture Helpers ----------------
function createSphereGeom(gl, latN = 18, lonN = 24) {
  const verts = [], idx = [];
  for (let i = 0; i <= latN; i++) {
    const th = i * Math.PI / latN, st = Math.sin(th), ct = Math.cos(th);
    for (let j = 0; j <= lonN; j++) {
      const ph = j * 2 * Math.PI / lonN;
      verts.push(st * Math.cos(ph), st * Math.sin(ph), ct);
    }
  }
  for (let i = 0; i < latN; i++) {
    for (let j = 0; j < lonN; j++) {
      const a = i * (lonN + 1) + j, b = a + lonN + 1;
      idx.push(a, b, a + 1, b, b + 1, a + 1);
    }
  }
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const vb = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vb);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  const ib = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(idx), gl.STATIC_DRAW);
  gl.bindVertexArray(null);
  return { vao, count: idx.length };
}

function createSolidStadiumPropsGeom(gl) {
  const pos = [], norm = [], col = [];
  const pushBox = (x0, x1, y0, y1, z0, z1, rgb) => {
    const faces = [
      { n: [ 0, 0, 1], p: [[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]] },
      { n: [ 0, 0,-1], p: [[x0,y1,z0],[x1,y1,z0],[x1,y0,z0],[x0,y0,z0]] },
      { n: [ 1, 0, 0], p: [[x1,y0,z0],[x1,y1,z0],[x1,y1,z1],[x1,y0,z1]] },
      { n: [-1, 0, 0], p: [[x0,y1,z0],[x0,y0,z0],[x0,y0,z1],[x0,y1,z1]] },
      { n: [ 0, 1, 0], p: [[x1,y1,z0],[x0,y1,z0],[x0,y1,z1],[x1,y1,z1]] },
      { n: [ 0,-1, 0], p: [[x0,y0,z0],[x1,y0,z0],[x1,y0,z1],[x0,y0,z1]] },
    ];
    for (const f of faces) {
      const [a, b, c, d] = f.p;
      for (const v of [a, b, c, a, c, d]) {
        pos.push(v[0], v[1], v[2]);
        norm.push(f.n[0], f.n[1], f.n[2]);
        col.push(rgb[0], rgb[1], rgb[2]);
      }
    }
  };
  const postW = [0.95, 0.96, 0.97], rP = 0.065;
  for (const s of [-1, 1]) {
    const gx = s * 52.5, bx = s * 54.7;
    pushBox(gx - rP, gx + rP, -3.66 - rP, -3.66 + rP, 0, 2.44 + rP, postW);
    pushBox(gx - rP, gx + rP,  3.66 - rP,  3.66 + rP, 0, 2.44 + rP, postW);
    pushBox(gx - rP, gx + rP, -3.66 - rP,  3.66 + rP, 2.44 - rP, 2.44 + rP, postW);
    const xMin = Math.min(gx, bx), xMax = Math.max(gx, bx);
    pushBox(bx - 0.04, bx + 0.04, -3.66, -3.62, 0, 1.85, [0.76, 0.80, 0.82]);
    pushBox(bx - 0.04, bx + 0.04,  3.62,  3.66, 0, 1.85, [0.76, 0.80, 0.82]);
    pushBox(bx - 0.04, bx + 0.04, -3.66,  3.66, 1.82, 1.88, [0.76, 0.80, 0.82]);
    pushBox(xMin, xMax, -3.66, -3.60, 0, 0.07, [0.72, 0.76, 0.78]);
    pushBox(xMin, xMax,  3.60,  3.66, 0, 0.07, [0.72, 0.76, 0.78]);
    pushBox(bx - 0.04, bx + 0.04, -3.66, 3.66, 0, 0.07, [0.72, 0.76, 0.78]);
  }
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const up = (loc, arr) => {
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(arr), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
  };
  up(0, pos); up(1, norm); up(2, col);
  gl.bindVertexArray(null);
  return { vao, count: pos.length / 3 };
}

function createGoalNetsGeom(gl) {
  const pos = [], col = [];
  const pushLine = (a, b, rgba) => {
    pos.push(a[0], a[1], a[2], b[0], b[1], b[2]);
    col.push(...rgba, ...rgba);
  };
  const netCol = [0.90, 0.95, 0.92, 0.36];
  for (const s of [-1, 1]) {
    const gx = s * 52.5, bx = s * 54.7;
    pushLine([gx, -3.66, 2.44], [bx, -3.66, 1.85], [0.85, 0.88, 0.90, 0.85]);
    pushLine([gx,  3.66, 2.44], [bx,  3.66, 1.85], [0.85, 0.88, 0.90, 0.85]);
    const across = 54, high = 14;
    const y = i => 3.66 * (2 * i / across - 1);
    const z = i => 1.85 * i / high;
    for (let i = 0; i <= across; ++i) {
      pushLine([gx, y(i), 2.44], [bx, y(i), 1.85], netCol);
      for (let j = 0; j < high; ++j)
        pushLine([bx, y(i), z(j)], [bx, y(i), z(j + 1)], netCol);
    }
    for (let j = 0; j <= high; ++j) {
      for (let i = 0; i < across; ++i)
        pushLine([bx, y(i), z(j)], [bx, y(i + 1), z(j)], netCol);
      for (const edge of [-3.66, 3.66])
        pushLine([gx, edge, z(j)], [bx, edge, z(j)], netCol);
    }
  }
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const pb = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, pb);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pos), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  const cb = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, cb);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(col), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  return { vao, count: pos.length / 3, pb, rest: new Float32Array(pos), stretched: false };
}

// The mesh yields locally under the ball. Keep the frame fixed and derive displacement
// from the current position so a seek and sequential playback give the same result.
function updateGoalNet(gl, net, ball, radius) {
  const inside = validPoint(ball) && Math.abs(ball[1]) < 3.66 && ball[2] < 1.85;
  const stretch = inside ? Math.abs(ball[0]) + radius - 54.7 : 0;
  if (stretch <= 0 && !net.stretched) return;
  const pos = net.rest.slice();
  net.stretched = stretch > 0;
  if (net.stretched) {
    const sign = Math.sign(ball[0]);
    const span = Math.sqrt(2 * radius * stretch) + radius;
    for (let i = 0; i < pos.length; i += 3) {
      if (Math.abs(pos[i] - sign * 54.7) > 0.001) continue;
      const y = pos[i + 1], z = pos[i + 2];
      const edge = Math.min(3.66 - Math.abs(y), z, 1.85 - z);
      const d2 = (y - ball[1]) ** 2 + (z - ball[2]) ** 2;
      const weight = Math.exp(-0.5 * d2 / (span * span)) * clamp(edge / radius, 0, 1);
      pos[i] += sign * stretch * weight;
    }
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, net.pb);
  gl.bufferSubData(gl.ARRAY_BUFFER, 0, pos);
}

function loadTextureMipmapped(gl, url, fallbackRgba, onDone) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(fallbackRgba));
  const img = new Image();
  img.onload = () => {
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const aniso = gl.getExtension('EXT_texture_filter_anisotropic');
    if (aniso) {
      const maxA = gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT);
      gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, maxA));
    }
    if (onDone) onDone();
    scheduleDraw();
  };
  img.src = url;
  return tex;
}

function createDataTex(gl, internalFmt, fmt, type, w, h, data) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, w, h, 0, fmt, type, data);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return tex;
}

// ---------------- Solution 4A: Load & Upload Rigged 3DGS Binary (smplx_3dgs.bin) ----------------
async function loadGs3dAssets(gl) {
  if (glState.gs3d || glState.gs3dLoading) return;
  glState.gs3dLoading = true;
  try {
    const res = await fetch(`smplx_3dgs.bin?v=${ASSET_VER}`);
    if (!res.ok) throw new Error('smplx_3dgs.bin load failed');
    const buf = await res.arrayBuffer();
    const dv = new DataView(buf);
    const nArch = dv.getUint32(4, true);
    const nGs   = dv.getUint32(8, true);
    const nAct  = dv.getUint32(12, true);
    let off = 16;

    const actorArch = new Uint8Array(buf, off, nAct);
    off += nAct + ((4 - (nAct % 4)) % 4);
    const bidx = new Uint8Array(buf, off, nGs * 4); off += nGs * 4;
    const bw   = new Uint8Array(buf, off, nGs * 4); off += nGs * 4;
    const qI8  = new Int8Array(buf, off, nGs * 4);  off += nGs * 4;

    const TW = 128;
    const rowsPerArch = Math.ceil(nGs / TW);
    const texCellsS = TW * rowsPerArch;
    const texCellsA = TW * rowsPerArch * nArch;

    // Pack shared canonical textures (128 x rowsPerArch)
    const bidxTexArr = new Uint8Array(texCellsS * 4);
    const bwTexArr   = new Uint8Array(texCellsS * 4);
    const qTexArr    = new Uint8Array(texCellsS * 4);
    bidxTexArr.set(bidx);
    bwTexArr.set(bw);
    for (let i = 0; i < nGs * 4; i++) qTexArr[i] = Math.max(0, Math.min(255, qI8[i] + 128));

    // Pack per-archetype stacked textures (128 x (nArch * rowsPerArch)) + CPU sort arrays!
    const posSclXArr = new Float32Array(texCellsA * 4);
    const sclYZArr   = new Float32Array(texCellsA * 4);
    const rgbaTexArr = new Uint8Array(texCellsA * 4);
    const archPosCPU = [];
    const domBoneCPU = new Uint8Array(nGs);
    for (let i = 0; i < nGs; i++) domBoneCPU[i] = bidx[i * 4];

    for (let a = 0; a < nArch; a++) {
      const posF32 = new Float32Array(buf, off, nGs * 3); off += nGs * 12;
      const sclU16 = new Uint16Array(buf, off, nGs * 3);  off += nGs * 6;
      const rgbaU8 = new Uint8Array(buf, off, nGs * 4);   off += nGs * 4;
      archPosCPU.push(new Float32Array(posF32));

      const baseCell = a * texCellsS;
      for (let i = 0; i < nGs; i++) {
        const dst4 = (baseCell + i) * 4;
        posSclXArr[dst4 + 0] = posF32[i * 3 + 0];
        posSclXArr[dst4 + 1] = posF32[i * 3 + 1];
        posSclXArr[dst4 + 2] = posF32[i * 3 + 2];
        posSclXArr[dst4 + 3] = sclU16[i * 3 + 0] * 0.0001;
        sclYZArr[dst4 + 0]   = sclU16[i * 3 + 1] * 0.0001;
        sclYZArr[dst4 + 1]   = sclU16[i * 3 + 2] * 0.0001;
        rgbaTexArr[dst4 + 0] = rgbaU8[i * 4 + 0];
        rgbaTexArr[dst4 + 1] = rgbaU8[i * 4 + 1];
        rgbaTexArr[dst4 + 2] = rgbaU8[i * 4 + 2];
        rgbaTexArr[dst4 + 3] = rgbaU8[i * 4 + 3];
      }
    }

    const texPosSclX = createDataTex(gl, gl.RGBA32F, gl.RGBA, gl.FLOAT, TW, rowsPerArch * nArch, posSclXArr);
    const texSclYZ   = createDataTex(gl, gl.RGBA32F, gl.RGBA, gl.FLOAT, TW, rowsPerArch * nArch, sclYZArr);
    const texRgba    = createDataTex(gl, gl.RGBA8,   gl.RGBA, gl.UNSIGNED_BYTE, TW, rowsPerArch * nArch, rgbaTexArr);
    const texBidx    = createDataTex(gl, gl.RGBA8,   gl.RGBA, gl.UNSIGNED_BYTE, TW, rowsPerArch, bidxTexArr);
    const texBw      = createDataTex(gl, gl.RGBA8,   gl.RGBA, gl.UNSIGNED_BYTE, TW, rowsPerArch, bwTexArr);
    const texQuat    = createDataTex(gl, gl.RGBA8,   gl.RGBA, gl.UNSIGNED_BYTE, TW, rowsPerArch, qTexArr);

    // Instanced quad VAO + dynamic Uint16 sorted splat-ID buffer
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const qBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, qBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    const idBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, idBuf);
    gl.bufferData(gl.ARRAY_BUFFER, nGs * 2, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 1, gl.UNSIGNED_SHORT, false, 0, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.bindVertexArray(null);

    glState.gs3d = {
      nArch, nGs, rowsPerArch, actorArch, archPosCPU, domBoneCPU,
      texPosSclX, texSclYZ, texRgba, texBidx, texBw, texQuat,
      vao, idBuf,
      // Pre-allocated zero-GC scratch arrays for 512-bucket counting sort (~0.2ms/player!)
      depths: new Float32Array(nGs),
      counts: new Uint32Array(512),
      sortedIds: new Uint16Array(nGs),
      boneDot: new Float32Array(22 * 4),
    };
    scheduleDraw();
  } catch (err) {
    console.warn('3DGS 4A load error:', err);
  } finally {
    glState.gs3dLoading = false;
  }
}

// Fast 512-bucket back-to-front depth sort for K splats of one animated player (~0.18 ms for 22,000 splats!)
function sortPlayerSplatsBackToFront(gs, archIdx, matSlice, camPos, camFwd, K) {
  const pos = gs.archPosCPU[archIdx];
  const dom = gs.domBoneCPU;
  const depths = gs.depths;
  const counts = gs.counts;
  const sorted = gs.sortedIds;
  const bd = gs.boneDot;
  const fx = camFwd[0], fy = camFwd[1], fz = camFwd[2];
  const cDot = camPos[0] * fx + camPos[1] * fy + camPos[2] * fz;

  // Precompute depth projection row for all 22 bones ONCE!
  for (let b = 0; b < 22; b++) {
    const o = b * 12;
    const o4 = b * 4;
    bd[o4 + 0] = fx * matSlice[o + 0] + fy * matSlice[o + 4] + fz * matSlice[o + 8];
    bd[o4 + 1] = fx * matSlice[o + 1] + fy * matSlice[o + 5] + fz * matSlice[o + 9];
    bd[o4 + 2] = fx * matSlice[o + 2] + fy * matSlice[o + 6] + fz * matSlice[o + 10];
    bd[o4 + 3] = fx * matSlice[o + 3] + fy * matSlice[o + 7] + fz * matSlice[o + 11] - cDot;
  }

  let zMin = 1e9, zMax = -1e9;
  for (let i = 0; i < K; i++) {
    const o4 = dom[i] * 4;
    const i3 = i * 3;
    const z = bd[o4] * pos[i3] + bd[o4 + 1] * pos[i3 + 1] + bd[o4 + 2] * pos[i3 + 2] + bd[o4 + 3];
    depths[i] = z;
    if (z < zMin) zMin = z;
    if (z > zMax) zMax = z;
  }

  counts.fill(0);
  const invSpan = 511.0 / Math.max(zMax - zMin, 1e-4);
  // Bucket 0 = FARTHEST (zMax), bucket 511 = NEAREST (zMin) -> back-to-front draw order!
  for (let i = 0; i < K; i++) {
    const b = ((zMax - depths[i]) * invSpan) | 0;
    counts[b < 0 ? 0 : (b > 511 ? 511 : b)]++;
  }
  let sum = 0;
  for (let b = 0; b < 512; b++) {
    const c = counts[b];
    counts[b] = sum;
    sum += c;
  }
  for (let i = 0; i < K; i++) {
    const b = ((zMax - depths[i]) * invSpan) | 0;
    const bi = b < 0 ? 0 : (b > 511 ? 511 : b);
    sorted[counts[bi]++] = i;
  }
  return sorted.subarray(0, K);
}

// Lazy-load legacy RGB-baked comparison mesh only if user switches to 'rgb'
async function ensureLegacyRgbMeshLoaded() {
  if (glState.rgbLoaded || glState.rgbLoading || !glState.gl) return;
  glState.rgbLoading = true;
  try {
    const gl = glState.gl;
    const [meshRes, colRes] = await Promise.all([
      fetch(`smplx_mesh.bin?v=${ASSET_VER}`),
      fetch(`smplx_colors.bin?v=${ASSET_VER}`),
    ]);
    if (!meshRes.ok || !colRes.ok) return;
    const [meshBuf, colBuf] = await Promise.all([meshRes.arrayBuffer(), colRes.arrayBuffer()]);

    const mView = new DataView(meshBuf);
    const V = mView.getUint32(0, true), F = mView.getUint32(4, true);
    let off = 8;
    const vRest  = new Float32Array(meshBuf, off, V * 3); off += V * 12;
    const nRest  = new Float32Array(meshBuf, off, V * 3); off += V * 12;
    const bIdxU8 = new Uint8Array(meshBuf, off, V * 4);   off += V * 4;
    const bWU8   = new Uint8Array(meshBuf, off, V * 4);   off += V * 4;
    const faces  = new Uint16Array(meshBuf, off, F * 3);

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const up = (loc, data, size, type, norm) => {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, type, norm, 0, 0);
    };
    up(0, vRest, 3, gl.FLOAT, false);
    up(1, nRest, 3, gl.FLOAT, false);
    up(2, bIdxU8, 4, gl.UNSIGNED_BYTE, false);
    up(3, bWU8, 4, gl.UNSIGNED_BYTE, true);
    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, faces, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    glState.rgbMesh = { V, F, vao };

    const cView = new DataView(colBuf);
    const nActors = cView.getUint32(0, true), cV = cView.getUint32(4, true);
    const realAll = new Uint8Array(colBuf, 8, nActors * cV * 3);
    glState.actorColorBufsReal = [];
    for (let a = 0; a < nActors; a++) {
      const br = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, br);
      gl.bufferData(gl.ARRAY_BUFFER, realAll.subarray(a * cV * 3, (a + 1) * cV * 3), gl.STATIC_DRAW);
      glState.actorColorBufsReal.push(br);
    }
    glState.rgbLoaded = true;
    scheduleDraw();
  } catch (err) {
    console.warn('Legacy RGB comparison mesh unavailable:', err);
  } finally {
    glState.rgbLoading = false;
  }
}

// ---------------- Init WebGL2 & Load Both Solution 2 (PBR) + Solution 4A (3DGS) ----------------
async function loadUvTexAssets(gl, manifestFile = 'player_uv_textures.json') {
  if (glState.uvTex || glState.uvTexLoading) return;
  glState.uvTexLoading = true;
  try {
    const [meshRes, metaRes] = await Promise.all([
      fetch(`smplx_uv_mesh.bin?v=${ASSET_VER}`),
      fetch(`${manifestFile}?v=${ASSET_VER}`),
    ]);
    if (!meshRes.ok || !metaRes.ok) throw new Error('UVBM / player_uv_textures load failed');
    const [buf, meta] = await Promise.all([meshRes.arrayBuffer(), metaRes.json()]);
    const dv = new DataView(buf);
    const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
    if (magic !== 'UVBM') throw new Error(`Invalid UVBM magic: ${magic}`);
    const V = dv.getUint32(4, true), F = dv.getUint32(8, true);
    let off = 16;
    const vRest  = new Float32Array(buf, off, V * 3); off += V * 12;
    const nRest  = new Float32Array(buf, off, V * 3); off += V * 12;
    const uvArr  = new Float32Array(buf, off, V * 2); off += V * 8;
    const bIdxU8 = new Uint8Array(buf, off, V * 4);   off += V * 4;
    const bWU8   = new Uint8Array(buf, off, V * 4);   off += V * 4;
    const matAo  = new Uint8Array(buf, off, V * 4);   off += V * 4;
    const faces  = new Uint16Array(buf, off, F * 3);

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const up = (loc, data, size, type, norm) => {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, type, norm, 0, 0);
    };
    up(0, vRest, 3, gl.FLOAT, false);
    up(1, nRest, 3, gl.FLOAT, false);
    up(2, uvArr, 2, gl.FLOAT, false);
    up(3, bIdxU8, 4, gl.UNSIGNED_BYTE, false);
    up(4, bWU8, 4, gl.UNSIGNED_BYTE, true);
    up(5, matAo, 4, gl.UNSIGNED_BYTE, false);
    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, faces, gl.STATIC_DRAW);
    gl.bindVertexArray(null);

    const texNames = meta.textures || [];
    const textures = [];
    const loadPromises = texNames.map((fname) => new Promise((resolve) => {
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([180, 180, 180, 255]));
      textures.push(tex);
      const img = new Image();
      img.onload = () => {
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        gl.generateMipmap(gl.TEXTURE_2D);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        const aniso = gl.getExtension('EXT_texture_filter_anisotropic');
        if (aniso) {
          gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
        }
        resolve();
      };
      img.onerror = () => resolve();
      img.src = `${fname}?v=${ASSET_VER}`;
    }));
    await Promise.all(loadPromises);
    glState.uvTex = { V, F, vao, textures, actorTex: meta.actor_tex || [] };
  } catch (err) {
    console.warn('UVTex asset load failed:', err);
    glState.uvTexFailed = true;
  } finally {
    glState.uvTexLoading = false;
  }
}

async function initWebGLWorld() {
  if (glState.gl || glState.ready || glState.failed) return;
  const canvas = $('worldCanvas');
  glState.canvas = canvas;
  const gl = canvas.getContext('webgl2', { antialias: true, alpha: false, powerPreference: 'high-performance' });
  if (!gl) {
    glState.failed = true;
    console.warn('WebGL2 unavailable, falling back to 2D canvas');
    scheduleDraw();
    return;
  }
  glState.gl = gl;

  try {
    glState.progs.pitch     = createProgram(gl, PITCH_VS, PITCH_FS);
    glState.progs.pbrPlayer = createProgram(gl, PBR_PLAYER_VS, PBR_PLAYER_FS);
    glState.progs.uvTexPlayer = createProgram(gl, PBR_PLAYER_VS, UVTEX_PLAYER_FS);
    glState.progs.solid     = createProgram(gl, SOLID_VS, SOLID_FS);
    glState.progs.shadow    = createProgram(gl, SHADOW_VS, SHADOW_FS);
    glState.progs.ball      = createProgram(gl, BALL_VS, BALL_FS);
    glState.progs.line      = createProgram(gl, LINE_VS, LINE_FS);
    glState.progs.lens      = createProgram(gl, LENS_VS, LENS_FS);

    const pitchVerts = new Float32Array([
      -56,  38, 0,  0, 0,   56,  38, 0,  1, 0,   56, -38, 0,  1, 1,
      -56,  38, 0,  0, 0,   56, -38, 0,  1, 1,  -56, -38, 0,  0, 1,
    ]);
    const pVao = gl.createVertexArray();
    gl.bindVertexArray(pVao);
    const pBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, pBuf);
    gl.bufferData(gl.ARRAY_BUFFER, pitchVerts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);
    gl.bindVertexArray(null);
    glState.geoms.pitch = { vao: pVao, count: 6 };

    const shVao = gl.createVertexArray();
    gl.bindVertexArray(shVao);
    const shBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, shBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    glState.geoms.shadow = { vao: shVao, count: 6 };

    glState.geoms.sphere = createSphereGeom(gl, 18, 24);
    glState.geoms.solidProps = createSolidStadiumPropsGeom(gl);
    glState.geoms.goalNets = createGoalNetsGeom(gl);

    const dynVao = gl.createVertexArray();
    gl.bindVertexArray(dynVao);
    const dynPosBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, dynPosBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const dynColBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, dynColBuf);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    glState.geoms.dynLine = { vao: dynVao, posBuf: dynPosBuf, colBuf: dynColBuf };

    glState.pitchTex = loadTextureMipmapped(gl, `pitch_rgb.jpg?v=${ASSET_VER}`, [45, 95, 58, 255], () => {
      glState.pitchTexReady = true;
    });
    const kitFallbacks = {
      home: [244, 246, 248, 255], away: [28, 46, 112, 255],
      gk: [42, 46, 52, 255], referee: [208, 36, 34, 255],
    };
    for (const [kname, fb] of Object.entries(kitFallbacks)) {
      glState.pbrKits[kname] = loadTextureMipmapped(gl, `kit_${kname}.png?v=${ASSET_VER}`, fb, () => {
        glState.pbrKitsReady++;
      });
    }

    glState.liveTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, glState.liveTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([128, 128, 128, 255]));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    const [pbrRes, appRes, animRes] = await Promise.all([
      fetch(`smplx_pbr_mesh.bin?v=${ASSET_VER}`),
      fetch(`players_appearance.json?v=${ASSET_VER}`),
      fetch(`smplx_anim.bin?v=${ASSET_VER}`),
    ]);
    if (!pbrRes.ok || !appRes.ok || !animRes.ok) throw new Error('3D 球员资源加载失败');
    const [pbrBuf, appJson, animBuf] = await Promise.all([
      pbrRes.arrayBuffer(), appRes.json(), animRes.arrayBuffer(),
    ]);

    glState.appearance = appJson.actors || [];
    for (const {kit} of glState.appearance) {
      if (!/^[a-zA-Z0-9_-]+$/.test(kit) || kit in glState.pbrKits) continue;
      glState.pbrKits[kit] = loadTextureMipmapped(gl, `kit_${kit}.png?v=${ASSET_VER}`, kitFallbacks.gk, () => {
        glState.pbrKitsReady++;
      });
    }

    const mView = new DataView(pbrBuf);
    const V = mView.getUint32(4, true), F = mView.getUint32(8, true);
    let off = 16;
    const vRest  = new Float32Array(pbrBuf, off, V * 3); off += V * 12;
    const nRest  = new Float32Array(pbrBuf, off, V * 3); off += V * 12;
    const uvArr  = new Float32Array(pbrBuf, off, V * 2); off += V * 8;
    const bIdxU8 = new Uint8Array(pbrBuf, off, V * 4);   off += V * 4;
    const bWU8   = new Uint8Array(pbrBuf, off, V * 4);   off += V * 4;
    const matAo  = new Uint8Array(pbrBuf, off, V * 4);   off += V * 4;
    const faces  = new Uint16Array(pbrBuf, off, F * 3);

    const meshVao = gl.createVertexArray();
    gl.bindVertexArray(meshVao);
    const up = (loc, data, size, type, norm) => {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, type, norm, 0, 0);
    };
    up(0, vRest, 3, gl.FLOAT, false);
    up(1, nRest, 3, gl.FLOAT, false);
    up(2, uvArr, 2, gl.FLOAT, false);
    up(3, bIdxU8, 4, gl.UNSIGNED_BYTE, false);
    up(4, bWU8, 4, gl.UNSIGNED_BYTE, true);
    up(5, matAo, 4, gl.UNSIGNED_BYTE, false);
    const ibFaces = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibFaces);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, faces, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    glState.pbrMesh = { V, F, vao: meshVao };

    const aView = new DataView(animBuf);
    const Nframes = aView.getUint32(0, true), totalPF = aView.getUint32(4, true);
    let aOff = 8;
    const offsets  = new Uint32Array(animBuf, aOff, Nframes + 1); aOff += (Nframes + 1) * 4;
    const actorIdx = new Uint8Array(animBuf, aOff, totalPF);      aOff += totalPF + ((4 - (totalPF % 4)) % 4);
    const mats     = new Float32Array(animBuf, aOff, totalPF * 22 * 12);
    glState.anim = { N: Nframes, offsets, actorIdx, mats };

    if (appJson && appJson.uvTexturesManifest) {
      await loadUvTexAssets(gl, appJson.uvTexturesManifest);
      if (glState.uvTex) {
        const optUv = document.getElementById('optUvTex');
        if (optUv) optUv.hidden = false;
        if (typeof motionState !== 'undefined') {
          motionState.style = 'uvtex';
          const sel = document.getElementById('motionStyle');
          if (sel) sel.value = 'uvtex';
        }
      }
    }
    glState.ready = true;
    scheduleDraw();
  } catch (err) {
    console.error('WebGL2 init error:', err);
    glState.failed = true;
  }
}

function syncLiveBroadcastTexture(f) {
  if (!glState.ready || !f) return false;
  const item = images.get(f.frameId);
  if (!item?.loaded) return false;
  if (glState.liveTexFrameId === f.frameId) return true;
  const gl = glState.gl;
  gl.bindTexture(gl.TEXTURE_2D, glState.liveTex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, item.image);
  glState.liveTexFrameId = f.frameId;
  return true;
}

// ---------------- Main WebGL2 3D Scene Draw ----------------
function drawWorldWebGL() {
  if (!glState.ready || !state.data) return;
  const canvas = glState.canvas;
  const r = canvas.getBoundingClientRect();
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const cw = Math.max(1, Math.round(r.width * dpr));
  const ch = Math.max(1, Math.round(r.height * dpr));
  if (canvas.width !== cw || canvas.height !== ch) {
    canvas.width = cw;
    canvas.height = ch;
  }
  const gl = glState.gl;
  gl.viewport(0, 0, cw, ch);
  gl.clearColor(0.050, 0.115, 0.130, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  const f = current();
  if (!f) return;

  const { viewProj, camPos, right, up, fwd, focal, lens } = buildViewProjMatrix(r.width, r.height);
  const useRealTurf = $('showRealTurf')?.checked && glState.pitchTexReady;
  const useLiveProj = $('showLiveProj')?.checked;

  gl.enable(gl.DEPTH_TEST);
  gl.depthFunc(gl.LEQUAL);
  gl.depthMask(true);
  gl.disable(gl.BLEND);

  // 1. Draw Pitch (Real San Siro RGB mosaic + close-up grass blades + crisp UEFA lines)
  {
    const prog = glState.progs.pitch;
    gl.useProgram(prog);
    gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'u_viewProj'), false, viewProj);
    gl.uniform1f(gl.getUniformLocation(prog, 'u_useRealTurf'), useRealTurf ? 1.0 : 0.0);
    gl.uniform3f(gl.getUniformLocation(prog, 'u_viewCamPos'), camPos[0], camPos[1], camPos[2]);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, glState.pitchTex);
    gl.uniform1i(gl.getUniformLocation(prog, 'u_pitchTex'), 0);
    gl.bindVertexArray(glState.geoms.pitch.vao);
    gl.drawArrays(gl.TRIANGLES, 0, glState.geoms.pitch.count);
    gl.bindVertexArray(null);
  }

  // 2. Draw Soft Contact Shadows under Players & Ball
  {
    const prog = glState.progs.shadow;
    gl.useProgram(prog);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'u_viewProj'), false, viewProj);
    const locC = gl.getUniformLocation(prog, 'u_center');
    const locR = gl.getUniformLocation(prog, 'u_radius');
    const locA = gl.getUniformLocation(prog, 'u_alpha');
    const locCol = gl.getUniformLocation(prog, 'u_color');
    gl.bindVertexArray(glState.geoms.shadow.vao);

    if ($('showPlayers').checked) {
      const pls = motionState.data ? motionPlayers() : (f.players || []);
      for (const pl of pls) {
        if (!Array.isArray(pl.xy)) continue;
        gl.uniform3f(locC, pl.xy[0], pl.xy[1], 0.014);
        gl.uniform2f(locR, 0.56, 0.44);
        gl.uniform1f(locA, 0.52);
        gl.uniform3f(locCol, 0.02, 0.05, 0.03);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        // Per-foot crisp ground contact shadows (attenuate smoothly when a foot lifts!)
        if (pl.joints) {
          for (const fk of ['leftToe', 'rightToe']) {
            const fp = pl.joints[fk];
            if (validPoint(fp)) {
              const lift = Math.max(0.0, fp[2] - 0.04);
              const fAlp = 0.56 * Math.exp(-5.5 * lift);
              if (fAlp > 0.08) {
                gl.uniform3f(locC, fp[0], fp[1], 0.016);
                gl.uniform2f(locR, 0.24, 0.19);
                gl.uniform1f(locA, fAlp);
                gl.uniform3f(locCol, 0.01, 0.04, 0.02);
                gl.drawArrays(gl.TRIANGLES, 0, 6);
              }
            }
          }
        }
        if (String(pl.id) === motionState.actorId) {
          gl.uniform3f(locC, pl.xy[0], pl.xy[1], 0.020);
          gl.uniform2f(locR, 0.85, 0.85);
          gl.uniform1f(locA, 0.36);
          gl.uniform3f(locCol, 0.78, 0.94, 0.54);
          gl.drawArrays(gl.TRIANGLES, 0, 6);
        }
      }
    }
    const bp = position();
    if (validPoint(bp)) {
      const rad = 0.24 + 0.14 * Math.min(bp[2], 3.5);
      const alp = Math.max(0.22, 0.68 - 0.14 * bp[2]);
      gl.uniform3f(locC, bp[0], bp[1], 0.018);
      gl.uniform2f(locR, rad, rad);
      gl.uniform1f(locA, alp);
      gl.uniform3f(locCol, 0.01, 0.04, 0.02);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }
    gl.bindVertexArray(null);
    gl.depthMask(true);
  }

  // 3. Draw the goalposts, crossbars and nets
  {
    const prog = glState.progs.solid;
    gl.useProgram(prog);
    gl.disable(gl.BLEND);
    gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'u_viewProj'), false, viewProj);
    gl.bindVertexArray(glState.geoms.solidProps.vao);
    gl.drawArrays(gl.TRIANGLES, 0, glState.geoms.solidProps.count);
    gl.bindVertexArray(null);

    const lprog = glState.progs.line;
    gl.useProgram(lprog);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.uniformMatrix4fv(gl.getUniformLocation(lprog, 'u_viewProj'), false, viewProj);
    updateGoalNet(gl, glState.geoms.goalNets, position(), state.data.meta.ballRadiusM ?? 0.11);
    gl.bindVertexArray(glState.geoms.goalNets.vao);
    gl.drawArrays(gl.LINES, 0, glState.geoms.goalNets.count);
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
  }

  // 4. Draw Dynamic 3D Ball Trajectories (+ optional 3D Skeletons)
  {
    const lPos = [], lCol = [];
    const pushSeg = (a, b, rgba) => {
      lPos.push(a[0], a[1], a[2], b[0], b[1], b[2]);
      lCol.push(...rgba, ...rgba);
    };
    const addTrail = (mode, hexRgb) => {
      if (f.ballVisible === false) return;
      const fs = state.data.frames;
      for (let i = Math.max(1, state.index - state.trailRadius + 1); i < Math.min(fs.length, state.index + state.trailRadius + 1); i++) {
        if (fs[i].cutBefore) continue;
        const a = position(fs[i - 1], mode), b = position(fs[i], mode);
        if (!validPoint(a) || !validPoint(b)) continue;
        const alpha = i <= state.index ? (mode === state.mode ? 0.92 : 0.55) : 0.25;
        pushSeg(a, b, [hexRgb[0], hexRgb[1], hexRgb[2], alpha]);
      }
    };
    const estRgb = [0.835, 0.706, 1.0], rawRgb = [0.467, 0.796, 0.843], fitgRgb = [1.0, 0.573, 0.282];
    const noFgRgb = [0.980, 0.800, 0.082], noFgEvRgb = [0.204, 0.827, 0.600], gtRgb = [1.0, 1.0, 1.0];
    addTrail(state.mode, state.mode === 'raw' ? rawRgb : estRgb);
    if ($('showGt')?.checked) {
      addTrail('gt', gtRgb);
      if (validPoint(f.gtXyz)) pushSeg([f.gtXyz[0], f.gtXyz[1], 0.02], f.gtXyz, [1.0, 1.0, 1.0, 0.72]);
    }
    if ($('showNoFitg')?.checked) {
      addTrail('nofitg', noFgRgb);
      if (validPoint(f.noFitgXyz)) pushSeg([f.noFitgXyz[0], f.noFitgXyz[1], 0.02], f.noFitgXyz, [noFgRgb[0], noFgRgb[1], noFgRgb[2], 0.62]);
    }
    if ($('showNoFitgEv')?.checked) {
      addTrail('nofitgev', noFgEvRgb);
      if (validPoint(f.noFitgEvXyz)) pushSeg([f.noFitgEvXyz[0], f.noFitgEvXyz[1], 0.02], f.noFitgEvXyz, [noFgEvRgb[0], noFgEvRgb[1], noFgEvRgb[2], 0.55]);
    }
    if (f.ballVisible !== false && $('showFitg')?.checked) {
      const fs = state.data.frames;
      for (let i = Math.max(1, state.index - state.trailRadius + 1); i < Math.min(fs.length, state.index + state.trailRadius + 1); i++) {
        if (fs[i].cutBefore) continue;
        const a = fs[i - 1].fitgXyz, b = fs[i].fitgXyz;
        if (!validPoint(a) || !validPoint(b)) continue;
        const alpha = i <= state.index ? 0.90 : 0.36;
        pushSeg(a, b, [fitgRgb[0], fitgRgb[1], fitgRgb[2], alpha]);
      }
      if (validPoint(f.fitgXyz)) {
        pushSeg([f.fitgXyz[0], f.fitgXyz[1], 0.02], f.fitgXyz, [fitgRgb[0], fitgRgb[1], fitgRgb[2], 0.55]);
      }
    }
    if ($('showRaw')?.checked) {
      const other = state.mode === 'raw' ? 'estimate' : 'raw';
      addTrail(other, other === 'raw' ? rawRgb : estRgb);
    }
    const bp = position();
    if (state.trailRadius && validPoint(bp)) {
      const cBall = state.mode === 'raw' ? rawRgb : estRgb;
      pushSeg([bp[0], bp[1], 0.02], bp, [cBall[0], cBall[1], cBall[2], 0.65]);
    }
    if ($('showPlayers').checked && motionState.enabled && motionState.style === 'skeleton') {
      for (const pl of motionPlayers()) {
        const j = pl.joints;
        if (!j) continue;
        for (const [a, b] of MOTION_BONES) {
          if (!validPoint(j[a]) || !validPoint(j[b])) continue;
          const col = (a.startsWith('left') || b.startsWith('left'))
            ? [0.49, 0.88, 0.96, 0.95]
            : ((a.startsWith('right') || b.startsWith('right')) ? [1.0, 0.62, 0.50, 0.95] : [0.78, 0.94, 0.54, 0.95]);
          pushSeg(j[a], j[b], col);
        }
      }
    }
    if (lPos.length > 0) {
      const prog = glState.progs.line;
      gl.useProgram(prog);
      gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'u_viewProj'), false, viewProj);
      gl.bindVertexArray(glState.geoms.dynLine.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, glState.geoms.dynLine.posBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lPos), gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, glState.geoms.dynLine.colBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lCol), gl.DYNAMIC_DRAW);
      gl.drawArrays(gl.LINES, 0, lPos.length / 3);
      gl.bindVertexArray(null);
    }
  }

  // Helper to draw 3D UEFA Football (called BEFORE 3DGS translucent splats so depth pre-pass occludes ball cleanly!)
  const drawFootball = () => {
    const prog = glState.progs.ball;
    gl.useProgram(prog);
    gl.disable(gl.BLEND);
    gl.depthMask(true);
    gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'u_viewProj'), false, viewProj);
    gl.uniform3f(gl.getUniformLocation(prog, 'u_viewCamPos'), camPos[0], camPos[1], camPos[2]);
    const locC = gl.getUniformLocation(prog, 'u_center');
    const locR = gl.getUniformLocation(prog, 'u_radius');
    const locS = gl.getUniformLocation(prog, 'u_spin');
    const locT = gl.getUniformLocation(prog, 'u_tint');
    const locP = gl.getUniformLocation(prog, 'u_patterned');
    gl.bindVertexArray(glState.geoms.sphere.vao);

    const ballRad = state.data.meta.ballRadiusM ?? (state.view === 'orig' ? 0.115 : clamp(0.115 + state.distance * 0.0020, 0.115, 0.22));
    if ($('showGt')?.checked && validPoint(f.gtXyz)) {
      gl.uniform3f(locC, f.gtXyz[0], f.gtXyz[1], f.gtXyz[2]);
      gl.uniform1f(locR, ballRad * 0.88);
      gl.uniform1f(locS, 0.0);
      gl.uniform3f(locT, 1.0, 1.0, 1.0);
      gl.uniform1f(locP, 0.0);
      gl.drawElements(gl.TRIANGLES, glState.geoms.sphere.count, gl.UNSIGNED_SHORT, 0);
    }
    if ($('showNoFitg')?.checked && validPoint(f.noFitgXyz)) {
      gl.uniform3f(locC, f.noFitgXyz[0], f.noFitgXyz[1], f.noFitgXyz[2]);
      gl.uniform1f(locR, ballRad * 0.80);
      gl.uniform1f(locS, 0.0);
      gl.uniform3f(locT, 0.98, 0.80, 0.08);
      gl.uniform1f(locP, 0.0);
      gl.drawElements(gl.TRIANGLES, glState.geoms.sphere.count, gl.UNSIGNED_SHORT, 0);
    }
    if ($('showNoFitgEv')?.checked && validPoint(f.noFitgEvXyz)) {
      gl.uniform3f(locC, f.noFitgEvXyz[0], f.noFitgEvXyz[1], f.noFitgEvXyz[2]);
      gl.uniform1f(locR, ballRad * 0.72);
      gl.uniform1f(locS, 0.0);
      gl.uniform3f(locT, 0.20, 0.83, 0.60);
      gl.uniform1f(locP, 0.0);
      gl.drawElements(gl.TRIANGLES, glState.geoms.sphere.count, gl.UNSIGNED_SHORT, 0);
    }
    if ($('showFitg')?.checked && validPoint(f.fitgXyz)) {
      gl.uniform3f(locC, f.fitgXyz[0], f.fitgXyz[1], f.fitgXyz[2]);
      gl.uniform1f(locR, ballRad * 0.74);
      gl.uniform1f(locS, 0.0);
      gl.uniform3f(locT, 1.0, 0.573, 0.282);
      gl.uniform1f(locP, 0.0);
      gl.drawElements(gl.TRIANGLES, glState.geoms.sphere.count, gl.UNSIGNED_SHORT, 0);
    }
    if ($('showRaw').checked) {
      const other = state.mode === 'raw' ? 'estimate' : 'raw';
      const q = position(f, other);
      if (validPoint(q)) {
        gl.uniform3f(locC, q[0], q[1], q[2]);
        gl.uniform1f(locR, ballRad * 0.78);
        gl.uniform1f(locS, 0.0);
        if (other === 'raw') gl.uniform3f(locT, 0.47, 0.80, 0.84);
        else gl.uniform3f(locT, 0.84, 0.71, 1.0);
        gl.uniform1f(locP, 0.0);
        gl.drawElements(gl.TRIANGLES, glState.geoms.sphere.count, gl.UNSIGNED_SHORT, 0);
      }
    }
    const bp = position();
    if (validPoint(bp)) {
      gl.uniform3f(locC, bp[0], bp[1], bp[2]);
      gl.uniform1f(locR, ballRad);
      gl.uniform1f(locS, state.index * 0.45);
      gl.uniform3f(locT, 0.97, 0.97, 0.98);
      gl.uniform1f(locP, state.mode === 'estimate' ? 1.0 : 0.0);
      if (state.mode === 'raw') gl.uniform3f(locT, 0.47, 0.80, 0.84);
      gl.drawElements(gl.TRIANGLES, glState.geoms.sphere.count, gl.UNSIGNED_SHORT, 0);
    }
    gl.bindVertexArray(null);
  };

  // 5. Draw 3D Players according to active style ('gs3d' 4A / 'pbr' Sol-2 / 'rgb' Legacy / 'skeleton')!
  let ballDrawn = false;
  if ($('showPlayers').checked && motionState.enabled && glState.anim) {
    const fi = state.index;
    const s0 = glState.anim.offsets[fi], s1 = glState.anim.offsets[fi + 1];
    const actorsMeta = motionState.data?.meta?.actors || [];
    const activeStyle = (motionState.style === 'gs3d' && !glState.gs3d)
      ? 'pbr'
      : ((motionState.style === 'uvtex' && !glState.uvTex) ? 'pbr' : motionState.style);

    if (activeStyle === 'uvtex' && glState.uvTex) {
      // --- Real-Photo 360-deg Anatomical UV-Textured Footballers (identical dkw skeleton matrices!) ---
      const uvObj = glState.uvTex;
      const prog = glState.progs.uvTexPlayer;
      gl.useProgram(prog);
      gl.disable(gl.BLEND);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);

      gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'u_viewProj'), false, viewProj);
      gl.uniform3f(gl.getUniformLocation(prog, 'u_viewCamPos'), camPos[0], camPos[1], camPos[2]);
      gl.uniform1i(gl.getUniformLocation(prog, 'u_uvTex'), 0);
      const locBones = gl.getUniformLocation(prog, 'u_bones');
      const locSel   = gl.getUniformLocation(prog, 'u_selected');

      gl.activeTexture(gl.TEXTURE0);
      gl.bindVertexArray(uvObj.vao);
      let boundTex = null;

      for (let idx = s0; idx < s1; idx++) {
        const aIdx = glState.anim.actorIdx[idx];
        const tIdx = uvObj.actorTex[aIdx] ?? 0;
        const tex = uvObj.textures[tIdx] || uvObj.textures[0];
        const actor = actorsMeta[aIdx];
        const isSel = String(actor?.id) === motionState.actorId;
        if (tex && tex !== boundTex) {
          gl.bindTexture(gl.TEXTURE_2D, tex);
          boundTex = tex;
        }
        gl.uniform4fv(locBones, glState.anim.mats.subarray(idx * 22 * 12, (idx + 1) * 22 * 12));
        gl.uniform1f(locSel, isSel ? 1.0 : 0.0);
        gl.drawElements(gl.TRIANGLES, uvObj.F * 3, gl.UNSIGNED_SHORT, 0);
      }
      gl.bindVertexArray(null);
      gl.disable(gl.CULL_FACE);
    } else if (activeStyle === 'gs3d' && glState.gs3d) {
      // --- SOLUTION 4A: Interactive GPU LBS-Skinned Anisotropic 3D Gaussian Splatting! ---
      const gs = glState.gs3d;

      // 5a. Lightweight Depth-Only Pre-Pass (offset ~1.4cm inside body so back-side splats are culled & ball occludes accurately!)
      if (glState.pbrMesh) {
        const dprog = glState.progs.depthPre;
        gl.useProgram(dprog);
        gl.colorMask(false, false, false, false);
        gl.depthMask(true);
        gl.disable(gl.BLEND);
        gl.enable(gl.CULL_FACE);
        gl.cullFace(gl.BACK);
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(2.5, 10.0);
        gl.uniformMatrix4fv(gl.getUniformLocation(dprog, 'u_viewProj'), false, viewProj);
        const locDBones = gl.getUniformLocation(dprog, 'u_bones');
        gl.bindVertexArray(glState.pbrMesh.vao);
        for (let idx = s0; idx < s1; idx++) {
          gl.uniform4fv(locDBones, glState.anim.mats.subarray(idx * 22 * 12, (idx + 1) * 22 * 12));
          gl.drawElements(gl.TRIANGLES, glState.pbrMesh.F * 3, gl.UNSIGNED_SHORT, 0);
        }
        gl.bindVertexArray(null);
        gl.disable(gl.POLYGON_OFFSET_FILL);
        gl.disable(gl.CULL_FACE);
        gl.colorMask(true, true, true, true);
      }

      // Draw opaque 3D football now while depth buffer has exact player silhouettes!
      drawFootball();
      ballDrawn = true;

      // 5b. Sort visible players back-to-front by camera distance
      const order = [];
      for (let idx = s0; idx < s1; idx++) {
        const o = idx * 22 * 12;
        const px = glState.anim.mats[o + 3], py = glState.anim.mats[o + 7], pz = glState.anim.mats[o + 11];
        const dist = (px - camPos[0]) * fwd[0] + (py - camPos[1]) * fwd[1] + (pz - camPos[2]) * fwd[2];
        if (dist > 0.4) order.push({ idx, dist });
      }
      order.sort((a, b) => b.dist - a.dist);

      // 5c. Render GPU-skinned anisotropic 3DGS splats with progressive distance LOD!
      const prog = glState.progs.gs3d;
      gl.useProgram(prog);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);

      gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'u_viewProj'), false, viewProj);
      gl.uniform3f(gl.getUniformLocation(prog, 'u_camPos'), camPos[0], camPos[1], camPos[2]);
      gl.uniform3f(gl.getUniformLocation(prog, 'u_camRight'), right[0], right[1], right[2]);
      gl.uniform3f(gl.getUniformLocation(prog, 'u_camUp'), up[0], up[1], up[2]);
      gl.uniform3f(gl.getUniformLocation(prog, 'u_camFwd'), fwd[0], fwd[1], fwd[2]);
      gl.uniform1f(gl.getUniformLocation(prog, 'u_focalPx'), focal);
      gl.uniform2f(gl.getUniformLocation(prog, 'u_viewport'), Math.max(1, r.width), Math.max(1, r.height));

      const bindTex = (unit, tex, name) => {
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.uniform1i(gl.getUniformLocation(prog, name), unit);
      };
      bindTex(0, gs.texPosSclX, 'u_gsPosSclX');
      bindTex(1, gs.texSclYZ,   'u_gsSclYZ');
      bindTex(2, gs.texRgba,    'u_gsRgba');
      bindTex(3, gs.texBidx,    'u_gsBidx');
      bindTex(4, gs.texBw,      'u_gsBw');
      bindTex(5, gs.texQuat,    'u_gsQuat');

      const locBones   = gl.getUniformLocation(prog, 'u_bones');
      const locArchOff = gl.getUniformLocation(prog, 'u_archRowOff');
      const locLodScl  = gl.getUniformLocation(prog, 'u_lodScale');
      const locSel     = gl.getUniformLocation(prog, 'u_selected');

      gl.bindVertexArray(gs.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, gs.idBuf);

      for (const item of order) {
        const idx = item.idx;
        const aIdx = glState.anim.actorIdx[idx];
        const arch = gs.actorArch[aIdx] || 0;
        const actor = actorsMeta[aIdx];
        const isSel = String(actor?.id) === motionState.actorId;
        const matSlice = glState.anim.mats.subarray(idx * 22 * 12, (idx + 1) * 22 * 12);

        // Adaptive progressive LOD: full 22,000 splats up close / selected, 7,500 mid, 3,200 far -> 60 FPS!
        let K = gs.nGs;
        if (!isSel) {
          if (item.dist > 34.0) K = 3200;
          else if (item.dist > 17.0) K = 7500;
        }
        const lodScale = Math.sqrt(gs.nGs / K);
        const sortedSub = sortPlayerSplatsBackToFront(gs, arch, matSlice, camPos, fwd, K);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, sortedSub);

        gl.uniform4fv(locBones, matSlice);
        gl.uniform1i(locArchOff, arch * gs.rowsPerArch);
        gl.uniform1f(locLodScl, lodScale);
        gl.uniform1f(locSel, isSel ? 1.0 : 0.0);

        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, K);
      }
      gl.bindVertexArray(null);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    } else if (activeStyle === 'pbr' && glState.pbrMesh) {
      // --- SOLUTION 2 (Preserved Intact): Clean PBR 1024x1024 UV Clothed Footballers! ---
      const prog = glState.progs.pbrPlayer;
      gl.useProgram(prog);
      gl.disable(gl.BLEND);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);

      gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'u_viewProj'), false, viewProj);
      gl.uniform3f(gl.getUniformLocation(prog, 'u_viewCamPos'), camPos[0], camPos[1], camPos[2]);
      gl.uniform1i(gl.getUniformLocation(prog, 'u_kitTex'), 0);

      const locBones   = gl.getUniformLocation(prog, 'u_bones');
      const locSkin    = gl.getUniformLocation(prog, 'u_skinCol');
      const locHair    = gl.getUniformLocation(prog, 'u_hairCol');
      const locBoot    = gl.getUniformLocation(prog, 'u_bootCol');
      const locBootAcc = gl.getUniformLocation(prog, 'u_bootAccent');
      const locGloves  = gl.getUniformLocation(prog, 'u_hasGloves');
      const locSel     = gl.getUniformLocation(prog, 'u_selected');

      gl.activeTexture(gl.TEXTURE0);
      gl.bindVertexArray(glState.pbrMesh.vao);
      let boundKit = null;

      for (let idx = s0; idx < s1; idx++) {
        const aIdx = glState.anim.actorIdx[idx];
        const app = glState.appearance[aIdx] || {
          kit: 'home', skin: [0.80, 0.58, 0.43], hair: [0.16, 0.12, 0.10],
          boot: [0.92, 0.94, 0.96], bootAccent: [0.18, 0.20, 0.24], gloves: false,
        };
        const actor = actorsMeta[aIdx];
        const isSel = String(actor?.id) === motionState.actorId;
        if (app.kit !== boundKit) {
          gl.bindTexture(gl.TEXTURE_2D, glState.pbrKits[app.kit] || glState.pbrKits.home);
          boundKit = app.kit;
        }
        gl.uniform4fv(locBones, glState.anim.mats.subarray(idx * 22 * 12, (idx + 1) * 22 * 12));
        gl.uniform3f(locSkin, app.skin[0], app.skin[1], app.skin[2]);
        gl.uniform3f(locHair, app.hair[0], app.hair[1], app.hair[2]);
        gl.uniform3f(locBoot, app.boot[0], app.boot[1], app.boot[2]);
        gl.uniform3f(locBootAcc, app.bootAccent[0], app.bootAccent[1], app.bootAccent[2]);
        gl.uniform1f(locGloves, app.gloves ? 1.0 : 0.0);
        gl.uniform1f(locSel, isSel ? 1.0 : 0.0);
        gl.drawElements(gl.TRIANGLES, glState.pbrMesh.F * 3, gl.UNSIGNED_SHORT, 0);
      }
      gl.bindVertexArray(null);
      gl.disable(gl.CULL_FACE);
    } else if (activeStyle === 'rgb') {
      if (!glState.rgbLoaded) {
        ensureLegacyRgbMeshLoaded();
      } else if (glState.rgbMesh) {
        const liveReady = syncLiveBroadcastTexture(f);
        const prog = glState.progs.rgbPlayer;
        gl.useProgram(prog);
        gl.disable(gl.BLEND);
        gl.enable(gl.CULL_FACE);
        gl.cullFace(gl.BACK);

        gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'u_viewProj'), false, viewProj);
        gl.uniform3f(gl.getUniformLocation(prog, 'u_viewCamPos'), camPos[0], camPos[1], camPos[2]);
        const bP = buildBroadcastProjMatrix(f.camera, f.imageSize || [1920, 1080]);
        gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'u_broadcastP'), false, bP);
        gl.uniform3f(gl.getUniformLocation(prog, 'u_broadcastCamPos'), f.camera.C[0], f.camera.C[1], f.camera.C[2]);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, glState.liveTex);
        gl.uniform1i(gl.getUniformLocation(prog, 'u_broadcastTex'), 1);

        const locBones   = gl.getUniformLocation(prog, 'u_bones');
        const locLiveMix = gl.getUniformLocation(prog, 'u_liveMix');
        const locIsGK    = gl.getUniformLocation(prog, 'u_isGK');
        const locSel     = gl.getUniformLocation(prog, 'u_selected');
        const liveMixBase = (useLiveProj && liveReady) ? 0.90 : 0.0;

        gl.bindVertexArray(glState.rgbMesh.vao);
        for (let idx = s0; idx < s1; idx++) {
          const aIdx = glState.anim.actorIdx[idx];
          const actor = actorsMeta[aIdx];
          gl.bindBuffer(gl.ARRAY_BUFFER, glState.actorColorBufsReal[aIdx]);
          gl.enableVertexAttribArray(4);
          gl.vertexAttribPointer(4, 3, gl.UNSIGNED_BYTE, true, 0, 0);
          gl.uniform4fv(locBones, glState.anim.mats.subarray(idx * 22 * 12, (idx + 1) * 22 * 12));
          gl.uniform1f(locLiveMix, liveMixBase);
          gl.uniform1f(locIsGK, actor?.team === 'gk' ? 1.0 : 0.0);
          gl.uniform1f(locSel, String(actor?.id) === motionState.actorId ? 1.0 : 0.0);
          gl.drawElements(gl.TRIANGLES, glState.rgbMesh.F * 3, gl.UNSIGNED_SHORT, 0);
        }
        gl.bindVertexArray(null);
        gl.disable(gl.CULL_FACE);
      }
    }
  }

  // 6. Draw 3D Shaded UEFA Football (if not already drawn before translucent 3DGS pass)
  if (!ballDrawn) drawFootball();
  if (lens) applyOriginalLens(gl, lens, cw, ch);
}
