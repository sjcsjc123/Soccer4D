// Standalone Interactive 3D Draggable WebGL2 Soccer Scene (Real-Avatar UVTex + 1:1 FIFA Ball + Stadium LEDs)
'use strict';

(function (global) {
  const PITCH_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec2 a_uv;
uniform mat4 u_viewProj;
out vec3 v_worldPos;
out vec2 v_uv;
void main() {
  v_worldPos = a_pos;
  v_uv = a_uv;
  gl_Position = u_viewProj * vec4(a_pos, 1.0);
}`;

  const PITCH_FS = `#version 300 es
precision highp float;
in vec3 v_worldPos;
in vec2 v_uv;
uniform sampler2D u_pitchTex;
uniform float u_useRealTex;
uniform float u_mood; // 0 = webgl bright, 1 = blender_v1 stadium, 2 = raytrace cinema
out vec4 fragColor;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
float vnoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}
float paintStripe(float d, float halfWidth) {
  float pixel = max(fwidth(d), 1e-5);
  return clamp(0.5 + (halfWidth - abs(d)) / pixel, 0.0, 1.0);
}
float pitchLineMask(vec2 p, float lw) {
  vec2 a = abs(p);
  float boundary = max(a.x - 52.5, a.y - 34.0);
  float halfway  = max(abs(p.x), a.y - 34.0);
  float area     = max(abs(a.x - 44.25) - 8.25, a.y - 20.16);
  float goalArea = max(abs(a.x - 49.75) - 2.75, a.y - 9.16);
  float r  = length(p);
  float rp = length(a - vec2(41.5, 0.0));
  float m = max(paintStripe(boundary, lw), paintStripe(halfway, lw));
  m = max(m, max(paintStripe(area, lw), paintStripe(goalArea, lw)));
  m = max(m, max(paintStripe(r - 9.15, lw), paintStripe(r, 0.115)));
  m = max(m, paintStripe(rp, 0.115));
  return max(m, paintStripe(rp - 9.15, lw) * (1.0 - step(36.0, a.x)));
}

void main() {
  vec2 p = v_worldPos.xy;
  float lm = pitchLineMask(p, 0.055);
  bool inPitch = abs(p.x) <= 52.5 && abs(p.y) <= 34.0;
  float grain = (vnoise(p * 3.8) - 0.5) * 0.55 + (vnoise(p * 14.0) - 0.5) * 0.45;
  vec3 col;

  if (u_mood < 0.5 && u_useRealTex > 0.5) {
    vec3 realC = texture(u_pitchTex, vec2(0.5) + p * vec2(1.0/112.0, -1.0/76.0)).rgb;
    col = realC + vec3(0.015, 0.028, 0.012) * grain;
    col = mix(col, vec3(0.92, 0.94, 0.91), lm * 0.85);
    float distEdge = max(max(abs(p.x) - 53.0, abs(p.y) - 34.5), 0.0);
    col *= mix(1.0, 0.65, smoothstep(0.0, 4.0, distEdge));
  } else {
    float stripe = mod(floor((p.x + 52.5) / 5.8333), 2.0);
    if (!inPitch) {
      vec2 uv = vec2(0.5) + p * vec2(1.0/112.0, -1.0/76.0);
      float edge = max(abs(p.x) - 52.5, abs(p.y) - 34.0);
      col = mix(texture(u_pitchTex, uv).rgb * 0.90, vec3(0.095,0.17,0.135), smoothstep(1.2, 6.0, edge));
    } else if (u_mood > 1.5) {
      // Cinema raytrace rich grass blade texture
      float tuft = (vnoise(p * 28.0) - 0.5) * 0.08 + (vnoise(p * 6.5) - 0.5) * 0.04;
      vec3 cDark  = vec3(0.115, 0.245, 0.105);
      vec3 cLight = vec3(0.165, 0.315, 0.132);
      col = mix(cDark, cLight, stripe) + vec3(0.55, 1.0, 0.45) * tuft;
      // Subtle stadium floodlight falloff near corners
      float vig = 1.0 - 0.14 * smoothstep(32.0, 62.0, length(p * vec2(0.75, 1.0)));
      col *= vig;
    } else {
      // Use the shot-specific turf, shading it lightly along the mowing direction.
      vec3 cDark  = vec3(0.145, 0.305, 0.140);
      vec3 cLight = vec3(0.205, 0.385, 0.178);
      vec3 sampled = texture(u_pitchTex, vec2(0.5) + p * vec2(1.0/112.0, -1.0/76.0)).rgb;
      col = mix(mix(cDark, cLight, stripe), sampled, 0.86 * u_useRealTex);
      col += vec3(0.027, 0.048, 0.023) * grain;
    }
    col = mix(col, vec3(0.92, 0.94, 0.91), lm * 0.90);
  }
  fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}`;

  const LED_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec2 a_uv;
uniform mat4 u_viewProj;
out vec2 v_uv;
void main() {
  v_uv = a_uv;
  gl_Position = u_viewProj * vec4(a_pos, 1.0);
}`;

  const LED_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform float u_bright;
out vec4 fragColor;
void main() {
  vec3 c = texture(u_tex, v_uv).rgb * u_bright;
  if (u_bright > 1.5) {
    // Two terraces. Filter high frequencies when the view is oblique.
    vec2 uv = vec2(v_uv.x, v_uv.y * 2.0);
    vec3 seats = textureGrad(u_tex, fract(uv), dFdx(uv)*1.65, dFdy(uv)*1.65).rgb;
    vec3 crowd = vec3(0.065,0.085,0.125) + 1.85 * seats;
    float rail = 1.0 - smoothstep(0.015, 0.025, abs(v_uv.y - 0.50));
    c = mix(crowd, vec3(0.16,0.20,0.27), rail);
  }
  fragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}`;

  const UVTEX_PLAYER_VS = `#version 300 es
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

out vec4 fragColor;

float ggxD(float ndh, float rough) {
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
    N = normalize(N + T * (0.032 * sin(v_uv.x * 420.0)));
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
  float spec = (ggxD(nh1, rough) * 0.65 + ggxD(max(dot(N, H2), 0.0), rough) * 0.35) * specScale * 0.22;

  float aoEff = (0.72 + 0.28 * v_ao) * clothAO;
  vec3 diffLight = vec3(0.66, 0.68, 0.72) + vec3(0.34, 0.33, 0.30) * ndl1 + vec3(0.15, 0.16, 0.18) * ndl2;
  float fres = pow(1.0 - ndv, 3.4);
  vec3 sheenCol = mix(albedo * 1.25 + vec3(0.08), vec3(0.82, 0.84, 0.88), 0.35) * (fres * sheenAmt);
  vec3 col = albedo * diffLight * aoEff + vec3(0.95, 0.96, 1.0) * spec + sheenCol;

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
  fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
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

  // Authentic 12-pentagon Telstar soccer ball shader!
  const BALL_FS = `#version 300 es
precision highp float;
in vec3 v_norm;
in vec3 v_local;
uniform vec3 u_viewCamPos;
uniform vec3 u_center;
out vec4 fragColor;
void main() {
  vec3 N = normalize(v_norm);
  vec3 p = normalize(v_local);
  float phi = 1.61803398875;
  float invL = inversesqrt(1.0 + phi * phi);
  float a = invL, b = phi * invL;
  float md = 0.0;
  md = max(md, abs(dot(p, vec3(0.0,  a,  b))));
  md = max(md, abs(dot(p, vec3(0.0,  a, -b))));
  md = max(md, abs(dot(p, vec3( a,  b, 0.0))));
  md = max(md, abs(dot(p, vec3( a, -b, 0.0))));
  md = max(md, abs(dot(p, vec3( b, 0.0,  a))));
  md = max(md, abs(dot(p, vec3( b, 0.0, -a))));
  float isBlack = smoothstep(0.910, 0.928, md);
  vec3 base = mix(vec3(0.95, 0.96, 0.97), vec3(0.07, 0.08, 0.10), isBlack);
  vec3 L = normalize(vec3(0.38, -0.45, 0.81));
  vec3 V = normalize(u_viewCamPos - u_center);
  vec3 H = normalize(L + V);
  float diff = 0.52 + 0.50 * max(dot(N, L), 0.0);
  float spec = pow(max(dot(N, H), 0.0), 42.0) * 0.55;
  fragColor = vec4(clamp(base * diff + vec3(spec), 0.0, 1.0), 1.0);
}`;

  const SHADOW_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 a_xy;
uniform mat4 u_viewProj;
uniform vec2 u_center;
uniform float u_radius;
out vec2 v_uv;
void main() {
  v_uv = a_xy;
  vec3 wp = vec3(u_center.x + a_xy.x * u_radius, u_center.y + a_xy.y * u_radius, 0.015);
  gl_Position = u_viewProj * vec4(wp, 1.0);
}`;

  const SHADOW_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform float u_alpha;
out vec4 fragColor;
void main() {
  float r = length(v_uv);
  float a = smoothstep(1.0, 0.12, r) * u_alpha;
  fragColor = vec4(0.02, 0.05, 0.03, a);
}`;

  const LINE_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec4 a_col;
uniform mat4 u_viewProj;
out vec4 v_col;
void main() {
  v_col = a_col;
  gl_Position = u_viewProj * vec4(a_pos, 1.0);
}`;

  const LINE_FS = `#version 300 es
precision highp float;
in vec4 v_col;
out vec4 fragColor;
void main() { fragColor = v_col; }`;

  function compileShader(gl, type, src) {
    const sh = gl.createShader(type);
    if (!sh) throw new Error('WebGL shader allocation failed');
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const message = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error(message || 'Shader compile error');
    }
    return sh;
  }

  function linkProgram(gl, p, vsSrc, fsSrc) {
    for (const [kind, src] of [[gl.VERTEX_SHADER, vsSrc], [gl.FRAGMENT_SHADER, fsSrc]]) {
      const shader = compileShader(gl, kind, src);
      gl.attachShader(p, shader);
      gl.deleteShader(shader); // Released with its program, including partial loads.
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(p) || 'Program link error');
    }
    return p;
  }

  function buildSphere(stacks = 18, slices = 28) {
    const verts = [], idx = [];
    for (let i = 0; i <= stacks; i++) {
      const phi = (Math.PI * i) / stacks;
      const sp = Math.sin(phi), cp = Math.cos(phi);
      for (let j = 0; j <= slices; j++) {
        const th = (2 * Math.PI * j) / slices;
        verts.push(sp * Math.cos(th), sp * Math.sin(th), cp);
      }
    }
    for (let i = 0; i < stacks; i++) {
      for (let j = 0; j < slices; j++) {
        const a = i * (slices + 1) + j, b = a + slices + 1;
        idx.push(a, b, a + 1, b, b + 1, a + 1);
      }
    }
    return { verts: new Float32Array(verts), idx: new Uint16Array(idx) };
  }

  function buildGoalLines() {
    const pos = [], col = [];
    const addSeg = (a, b, c) => {
      pos.push(a[0], a[1], a[2], b[0], b[1], b[2]);
      col.push(c[0], c[1], c[2], c[3], c[0], c[1], c[2], c[3]);
    };
    const postCol = [0.96, 0.97, 0.99, 0.96];
    const netCol  = [0.85, 0.90, 0.94, 0.48];
    for (const sgn of [-1, 1]) {
      const gx = sgn * 52.5;
      const bx = sgn * (52.5 + 2.25);
      const y0 = -3.66, y1 = 3.66, h = 2.44;
      // Frame posts & crossbar (slightly thickened via triple lines)
      for (const d of [-0.04, 0.0, 0.04]) {
        addSeg([gx, y0 + d, 0], [gx, y0 + d, h], postCol);
        addSeg([gx, y1 + d, 0], [gx, y1 + d, h], postCol);
        addSeg([gx, y0, h + d], [gx, y1, h + d], postCol);
      }
      // Support frame
      addSeg([gx, y0, h], [bx, y0, h], [0.82, 0.86, 0.90, 0.72]);
      addSeg([gx, y1, h], [bx, y1, h], [0.82, 0.86, 0.90, 0.72]);
      addSeg([bx, y0, 0], [bx, y0, h], [0.82, 0.86, 0.90, 0.72]);
      addSeg([bx, y1, 0], [bx, y1, h], [0.82, 0.86, 0.90, 0.72]);
      addSeg([bx, y0, h], [bx, y1, h], [0.82, 0.86, 0.90, 0.72]);
      addSeg([bx, y0, 0], [bx, y1, 0], [0.82, 0.86, 0.90, 0.72]);
      addSeg([gx, y0, 0], [bx, y0, 0], [0.82, 0.86, 0.90, 0.72]);
      addSeg([gx, y1, 0], [bx, y1, 0], [0.82, 0.86, 0.90, 0.72]);
      // Back & top & side woven net grid
      for (let i = 1; i <= 18; i++) {
        const y = y0 + ((y1 - y0) * i) / 19;
        addSeg([bx, y, 0], [bx, y, h], netCol);
        addSeg([gx, y, h], [bx, y, h], netCol);
      }
      for (let k = 1; k <= 7; k++) {
        const z = (h * k) / 8;
        addSeg([bx, y0, z], [bx, y1, z], netCol);
        addSeg([gx, y0, z], [bx, y0, z], netCol);
        addSeg([gx, y1, z], [bx, y1, z], netCol);
      }
      for (let m = 1; m <= 5; m++) {
        const x = gx + ((bx - gx) * m) / 6;
        addSeg([x, y0, 0], [x, y0, h], netCol);
        addSeg([x, y1, 0], [x, y1, h], netCol);
        addSeg([x, y0, h], [x, y1, h], netCol);
      }
    }
    return { pos: new Float32Array(pos), col: new Float32Array(col), count: pos.length / 3 };
  }

  // Fill gaps for framing only. The ball visibility and its measured coordinates
  // remain untouched. Filtering in source time makes repeated seeks reproducible.
  function cameraTargets(frames, fallback, fps) {
    const points = Array(frames.length);
    let prev = -1;
    frames.forEach(({ ballVisible, xyz }, i) => {
      if (ballVisible === false || !Number.isFinite(xyz?.[0]) || !Number.isFinite(xyz?.[1])) return;
      const p = [xyz[0], xyz[1]];
      const start = prev < 0 ? p : points[prev];
      for (let j = prev + 1; j < i; j++) {
        const t = (j - prev) / (i - prev);
        points[j] = start.map((v, axis) => v + t * (p[axis] - v));
      }
      points[i] = p;
      prev = i;
    });
    points.fill(prev < 0 ? fallback : points[prev], prev + 1);
    const sigma = Math.max(1, 0.08 * fps);
    const radius = Math.ceil(3 * sigma);
    const weights = Array.from({ length: radius + 1 }, (_, i) => Math.exp(-0.5 * (i / sigma) ** 2));
    return points.map((_, i) => {
      let x = 0, y = 0, sum = 0;
      for (let j = Math.max(0, i - radius); j <= Math.min(points.length - 1, i + radius); j++) {
        const w = weights[Math.abs(j - i)];
        x += points[j][0] * w;
        y += points[j][1] * w;
        sum += w;
      }
      return [x / sum, y / sum, 0.9];
    });
  }

  class SoccerScene3D {
    constructor(canvas, opts) {
      this.canvas = canvas;
      this.baseUrl = opts.web3dDir;
      this.ledUrl = opts.ledUrl || '';
      this.standsUrl = opts.standsUrl;
      this.defaultPreset = opts.defaultCam || { target: [22, 0, 1.0], yaw: -1.65, pitch: 0.34, dist: 34 };
      this.mood = opts.mood ?? 2; // 0=webgl, 1=blender_v1, 2=raytrace
      this.viewMode = 'follow';   // 'follow' | 'orbit' | 'orig' | 'top'
      this.frameIdx = 0;
      this.ready = false;
      this.dirty = true;
      this.visible = true;
      this.onInteract = opts.onInteract || null;
      this.onReady = opts.onReady || null;
      this.onError = opts.onError || null;
      this.fps = Number.isFinite(opts.fps) && opts.fps > 0 ? opts.fps : 25;
      this._abort = new AbortController();
      this._resources = [];
      this._raf = null;
      this.destroyed = false;

      this.cam = {
        target: [...this.defaultPreset.target],
        yaw: this.defaultPreset.yaw,
        pitch: this.defaultPreset.pitch,
        dist: this.defaultPreset.dist,
      };
      this.drag = { active: false, btn: 0, x: 0, y: 0 };

      try {
        this._initGL();
        this._bindControls();
        this._loadAssets().catch(error => this._fail(error));
      } catch (error) {
        queueMicrotask(() => this._fail(error));
      }
    }

    _fail(error) {
      if (this.destroyed) return;
      const notify = this.onError;
      this.destroy();
      if (notify) notify(error);
      else console.error(error);
    }

    _allocate(kind) {
      const obj = this.gl['create' + kind]();
      if (!obj) throw new Error('WebGL allocation failed: ' + kind);
      this._resources.push([kind, obj]);
      return obj;
    }

    destroy({ loseContext = false } = {}) {
      if (this.destroyed) return;
      this.destroyed = true;
      this.ready = false;
      this._abort.abort();
      this._resize?.disconnect();
      if (this._raf !== null) cancelAnimationFrame(this._raf);
      const gl = this.gl;
      if (gl && !gl.isContextLost()) {
        gl.useProgram(null);
        gl.bindVertexArray(null);
        for (const [kind, obj] of this._resources.reverse()) gl['delete' + kind](obj);
        if (loseContext) gl.getExtension('WEBGL_lose_context')?.loseContext();
      }
      this._resources.length = 0;
      this.data = this.anim = this.uvMesh = this.smoothBall = null;
      this.onReady = this.onInteract = this.onError = null;
      this.gl = this.canvas = this._resize = null;
    }

    dispose(opts) {
      this.destroy(opts);
    }

    get dirty() { return this._dirty; }
    set dirty(value) {
      this._dirty = value;
      if (!value || !this.ready || !this.visible || this._raf !== null) return;
      this._raf = requestAnimationFrame(() => {
        this._raf = null;
        this.present();
      });
    }

    present() {
      if (!this.dirty || !this.ready || !this.visible) return;
      try { this.draw(); } catch (error) { this._fail(error); }
    }

    get visible() { return this._visible; }
    set visible(value) {
      this._visible = value;
      if (value) this.dirty = true;
    }

    _initGL() {
      const gl = this.canvas.getContext('webgl2', { antialias: true, alpha: false, preserveDrawingBuffer: false });
      if (!gl) throw new Error('WebGL2 unavailable');
      this.gl = gl;

      const program = (vs, fs) => linkProgram(gl, this._allocate('Program'), vs, fs);
      this.progs = {
        pitch:  program(PITCH_VS, PITCH_FS),
        led:    program(LED_VS, LED_FS),
        player: program(UVTEX_PLAYER_VS, UVTEX_PLAYER_FS),
        ball:   program(BALL_VS, BALL_FS),
        shadow: program(SHADOW_VS, SHADOW_FS),
        line:   program(LINE_VS, LINE_FS),
      };

      // Include grass outside the advertising boards when viewing from the sideline.
      const pw = 66.0, ph = 47.0;
      const pVerts = new Float32Array([
        -pw, -ph, 0, 0, 1,
         pw, -ph, 0, 1, 1,
         pw,  ph, 0, 1, 0,
        -pw, -ph, 0, 0, 1,
         pw,  ph, 0, 1, 0,
        -pw,  ph, 0, 0, 0,
      ]);
      const pVao = this._allocate('VertexArray');
      gl.bindVertexArray(pVao);
      const pBuf = this._allocate('Buffer');
      gl.bindBuffer(gl.ARRAY_BUFFER, pBuf);
      gl.bufferData(gl.ARRAY_BUFFER, pVerts, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);
      gl.bindVertexArray(null);
      this.pitchGeom = { vao: pVao, count: 6 };

      // Facing inward keeps nearby walls out of the broadcast camera's sightline.
      const ring = (x, y, rise, rake, repeats) => {
        const vertices = [];
        const corners = [[-x,y],[x,y],[x,-y],[-x,-y]];
        for (let i=0; i<4; ++i) {
          const [ax,ay] = corners[i], [bx,by] = corners[(i+1)%4];
          const rep = (i%2 ? y/x : 1) * repeats;
          const upper = (u,v,t) => [u+Math.sign(u)*rake,v+Math.sign(v)*rake,rise,t,0];
          const a=[ax,ay,0,0,1], b=[bx,by,0,rep,1];
          const c=upper(bx,by,rep), d=upper(ax,ay,0);
          vertices.push(...a,...b,...c,...a,...c,...d);
        }
        const vao=this._allocate('VertexArray');
        gl.bindVertexArray(vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this._allocate('Buffer'));
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(vertices), gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);
        gl.bindVertexArray(null);
        return {vao, count:vertices.length/5};
      };
      this.ledGeom = ring(57,37.2,1.15,0,7);
      this.standsGeom = ring(58,38,24,5,2.2);

      // Sphere for Telstar ball
      const sp = buildSphere(18, 28);
      const sVao = this._allocate('VertexArray');
      gl.bindVertexArray(sVao);
      const sVb = this._allocate('Buffer');
      gl.bindBuffer(gl.ARRAY_BUFFER, sVb);
      gl.bufferData(gl.ARRAY_BUFFER, sp.verts, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      const sIb = this._allocate('Buffer');
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, sIb);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, sp.idx, gl.STATIC_DRAW);
      gl.bindVertexArray(null);
      this.ballGeom = { vao: sVao, count: sp.idx.length };

      // Soft contact shadow quad
      const shVao = this._allocate('VertexArray');
      gl.bindVertexArray(shVao);
      const shVb = this._allocate('Buffer');
      gl.bindBuffer(gl.ARRAY_BUFFER, shVb);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, 1,1, -1,-1, 1,1, -1,1]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);
      this.shadowGeom = { vao: shVao, count: 6 };

      // 3D Goalposts + Woven Nets
      const gData = buildGoalLines();
      const gVao = this._allocate('VertexArray');
      gl.bindVertexArray(gVao);
      const gPb = this._allocate('Buffer');
      gl.bindBuffer(gl.ARRAY_BUFFER, gPb);
      gl.bufferData(gl.ARRAY_BUFFER, gData.pos, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      const gCb = this._allocate('Buffer');
      gl.bindBuffer(gl.ARRAY_BUFFER, gCb);
      gl.bufferData(gl.ARRAY_BUFFER, gData.col, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);
      this.goalGeom = { vao: gVao, count: gData.count };
    }

    async _read(url, type) {
      const response = await fetch(url, { signal: this._abort.signal });
      if (!response.ok) throw new Error(`HTTP ${response.status}: ${url}`);
      return response[type]();
    }

    async _loadTexture(url, repeat = false) {
      const blob = await this._read(url, 'blob');
      if (this.destroyed) return;
      const img = await createImageBitmap(blob);
      try {
        if (this.destroyed) return;
        const gl = this.gl;
        const tex = this._allocate('Texture');
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        gl.generateMipmap(gl.TEXTURE_2D);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, repeat ? gl.REPEAT : gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        const aniso = gl.getExtension('EXT_texture_filter_anisotropic');
        if (aniso) {
          gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
        }
        return { tex, ready: true };
      } finally {
        img.close();
      }
    }

    async _loadAssets() {
      const gl = this.gl;
      const b = this.baseUrl;
      const [data, meshBuf, animBuf, uvMeta] = await Promise.all([
        this._read(`${b}/data.json`, 'json'),
        this._read(`${b}/smplx_uv_mesh.bin`, 'arrayBuffer'),
        this._read(`${b}/smplx_anim.bin`, 'arrayBuffer'),
        this._read(`${b}/player_uv_textures.json`, 'json'),
      ]);
      if (this.destroyed) return;
      if (!Array.isArray(data.frames) || !data.frames.length || !uvMeta.textures?.length) {
        throw new Error('Incomplete scene or player texture metadata');
      }
      this.data = data;

      // Parse UVBM
      const dv = new DataView(meshBuf);
      const V = dv.getUint32(4, true), F = dv.getUint32(8, true);
      if (dv.getUint32(0) !== 0x5556424d || !V || !F || meshBuf.byteLength < 16 + V * 44 + F * 6) {
        throw new Error('Invalid UVBM player mesh');
      }
      let off = 16;
      const vRest  = new Float32Array(meshBuf, off, V * 3); off += V * 12;
      const nRest  = new Float32Array(meshBuf, off, V * 3); off += V * 12;
      const uvArr  = new Float32Array(meshBuf, off, V * 2); off += V * 8;
      const bIdxU8 = new Uint8Array(meshBuf, off, V * 4);   off += V * 4;
      const bWU8   = new Uint8Array(meshBuf, off, V * 4);   off += V * 4;
      const matAo  = new Uint8Array(meshBuf, off, V * 4);   off += V * 4;
      const faces  = new Uint16Array(meshBuf, off, F * 3);

      const vao = this._allocate('VertexArray');
      gl.bindVertexArray(vao);
      const up = (loc, arr, size, type, norm) => {
        const buf = this._allocate('Buffer');
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, size, type, norm, 0, 0);
      };
      up(0, vRest, 3, gl.FLOAT, false);
      up(1, nRest, 3, gl.FLOAT, false);
      up(2, uvArr, 2, gl.FLOAT, false);
      up(3, bIdxU8, 4, gl.UNSIGNED_BYTE, false);
      up(4, bWU8, 4, gl.UNSIGNED_BYTE, true);
      up(5, matAo, 4, gl.UNSIGNED_BYTE, false);
      const ib = this._allocate('Buffer');
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, faces, gl.STATIC_DRAW);
      gl.bindVertexArray(null);

      // Parse smplx_anim.bin
      const av = new DataView(animBuf);
      const N = av.getUint32(0, true), totPF = av.getUint32(4, true);
      let ao = 8;
      const offsets  = new Uint32Array(animBuf, ao, N + 1); ao += (N + 1) * 4;
      const actorIdx = new Uint8Array(animBuf, ao, totPF);  ao += totPF + ((4 - (totPF % 4)) % 4);
      const mats     = new Float32Array(animBuf, ao, totPF * 22 * 12);
      if (data.frames.length !== N || offsets[0] !== 0 || offsets[N] !== totPF ||
          offsets.some((off, i) => i > 0 && off < offsets[i - 1])) {
        throw new Error('Animation and source frames do not match');
      }
      const actorTex = uvMeta.actor_tex || [];
      for (const actor of new Set(actorIdx)) {
        if (!uvMeta.textures[actorTex[actor]]) throw new Error('Missing texture mapping for actor ' + actor);
      }
      this.anim = { N, offsets, actorIdx, mats };

      // Only start a few decodes at once. Keep atlas slot order stable even when
      // the requests finish out of order, and never draw placeholder players.
      const textures = new Array(uvMeta.textures.length);
      const jobs = [async () => { this.pitchTex = await this._loadTexture(`${b}/pitch_rgb.jpg`); }];
      if (this.ledUrl) jobs.push(async () => {
        try { this.ledTex = await this._loadTexture(this.ledUrl, true); }
        catch (error) { if (!this.destroyed) console.warn('Optional stadium board unavailable', error); }
      });
      if (this.standsUrl) jobs.push(async () => {
        try { this.standsTex = await this._loadTexture(this.standsUrl, true); }
        catch (error) { if (!this.destroyed) console.warn('Optional stands unavailable', error); }
      });
      uvMeta.textures.forEach((name, i) => jobs.push(async () => {
        textures[i] = await this._loadTexture(`${b}/${name}`);
      }));
      const worker = async () => {
        while (!this.destroyed && jobs.length) await jobs.shift()();
      };
      await Promise.all([worker(), worker(), worker()]);
      if (this.destroyed) return;
      this.uvMesh = { V, F, vao, textures, actorTex };
      this.smoothBall = cameraTargets(data.frames, this.defaultPreset.target, this.fps);
      this.frameIdx = Math.min(this.frameIdx, N - 1);
      if (this.viewMode === 'follow') this.cam.target = [...this.smoothBall[this.frameIdx]];
      this.ready = true;
      this.dirty = true;
      if (this.onReady) this.onReady();
    }

    _bindControls() {
      const c = this.canvas;
      const signal = this._abort.signal;
      const on = (event, fn, extra = {}) => c.addEventListener(event, fn, { signal, ...extra });
      const invalidate = () => {
        if (this.destroyed) return;
        if (this.viewMode === 'top') this.cam.dist = this._fieldDistance() * this._topZoom;
        this.dirty = true;
      };
      if (typeof ResizeObserver !== 'undefined') {
        this._resize = new ResizeObserver(invalidate);
        this._resize.observe(c);
      }
      window.addEventListener('resize', invalidate, { signal });
      on('webglcontextlost', () => this._fail(new Error('WebGL context lost')));

      on('contextmenu', e => e.preventDefault());
      on('pointerdown', e => {
        if (!this.ready || this.drag.active) return;
        c.setPointerCapture(e.pointerId);
        const pan = e.button === 2 || e.shiftKey;
        // Smoothly unlock from orig broadcast camera the instant user drags!
        if (this.viewMode === 'orig') {
          this._adoptOrigAsOrbit();
          this.viewMode = 'orbit';
        }
        if (this.viewMode === 'top' || (pan && this.viewMode === 'follow')) this.viewMode = 'orbit';
        this.drag = { active: true, id: e.pointerId, btn: pan ? 2 : 0, x: e.clientX, y: e.clientY };
        if (this.onInteract) this.onInteract(this.viewMode);
      });
      on('pointermove', e => {
        if (!this.drag.active || this.drag.id !== e.pointerId) return;
        const dx = e.clientX - this.drag.x;
        const dy = e.clientY - this.drag.y;
        this.drag.x = e.clientX;
        this.drag.y = e.clientY;
        if (this.drag.btn === 0) {
          this.cam.yaw -= dx * 0.0075;
          this.cam.pitch = Math.max(0.06, Math.min(1.48, this.cam.pitch + dy * 0.0065));
        } else {
          // Pan along ground plane
          const panScale = this.cam.dist * 0.0018;
          const rx = -Math.sin(this.cam.yaw), ry = Math.cos(this.cam.yaw);
          const fx = -Math.cos(this.cam.yaw), fy = -Math.sin(this.cam.yaw);
          this.cam.target[0] = Math.max(-54, Math.min(54, this.cam.target[0] - dx * rx * panScale + dy * fx * panScale));
          this.cam.target[1] = Math.max(-36, Math.min(36, this.cam.target[1] - dx * ry * panScale + dy * fy * panScale));
        }
        this.dirty = true;
      });
      const endDrag = e => { if (this.drag.id === e.pointerId) this.drag.active = false; };
      on('lostpointercapture', endDrag);
      on('pointerup', endDrag);
      on('pointercancel', endDrag);
      on('wheel', e => {
        if (!this.ready) return;
        e.preventDefault();
        if (this.viewMode === 'orig') {
          this._adoptOrigAsOrbit();
          this.viewMode = 'orbit';
        }
        if (this.onInteract) this.onInteract(this.viewMode);
        const factor = Math.exp(e.deltaY * 0.0012);
        const maxDist = this.viewMode === 'top' ? this._fieldDistance() : 92;
        this.cam.dist = Math.max(4.0, Math.min(maxDist, this.cam.dist * factor));
        if (this.viewMode === 'top') this._topZoom = this.cam.dist / maxDist;
        this.dirty = true;
      }, { passive: false });
    }

    _adoptOrigAsOrbit() {
      const f = this.data?.frames?.[this.frameIdx];
      if (!f?.camera?.C || !f?.camera?.R) return;
      const C = f.camera.C, R = f.camera.R;
      const fwd = [R[2][0], R[2][1], R[2][2]];
      const t = Math.abs(fwd[2]) > 0.05 ? Math.max(8, Math.min(65, (0.9 - C[2]) / fwd[2])) : 32;
      const tgt = [C[0] + fwd[0] * t, C[1] + fwd[1] * t, 0.9];
      const dx = C[0] - tgt[0], dy = C[1] - tgt[1], dz = C[2] - tgt[2];
      const dist = Math.hypot(dx, dy, dz);
      this.cam.target = tgt;
      this.cam.dist = Math.max(5, Math.min(88, dist));
      this.cam.yaw = Math.atan2(dy, dx);
      this.cam.pitch = Math.max(0.08, Math.min(1.45, Math.asin(Math.max(-0.98, Math.min(0.98, dz / Math.max(1e-4, dist))))));
    }

    setFrame(idx) {
      if (this.destroyed || !Number.isFinite(idx)) return;
      const end = this.data ? this.data.frames.length - 1 : Infinity;
      const clamped = Math.max(0, Math.min(end, Math.round(idx)));
      if (clamped !== this.frameIdx) {
        this.frameIdx = clamped;
        if (this.viewMode === 'follow' && this.smoothBall) {
          this.cam.target = [...this.smoothBall[clamped]];
        }
        this.dirty = true;
      }
    }

    setMood(moodNum) {
      if (this.mood !== moodNum) {
        this.mood = moodNum;
        this.dirty = true;
      }
    }

    _fieldDistance() {
      const w = this.canvas.clientWidth || 16, h = this.canvas.clientHeight || 9;
      return 1.18 * Math.min(w, h) * Math.max(112 / w, 74 / h);
    }

    setViewMode(mode) {
      if (this.destroyed) return;
      const previous = this.viewMode;
      this.viewMode = mode;
      if (mode === 'top') {
        this._topZoom = 1;
        this.cam.target = [0, 0, 0];
        this.cam.pitch = Math.PI / 2;
        this.cam.yaw = -Math.PI / 2;
        this.cam.dist = this._fieldDistance();
      } else if (mode === 'follow' || mode === 'reset' || (mode === 'orbit' && previous === 'top')) {
        if (mode === 'reset') this.viewMode = 'follow';
        this.cam.target = [...(this.smoothBall?.[this.frameIdx] || this.defaultPreset.target)];
        this.cam.yaw = this.defaultPreset.yaw;
        this.cam.pitch = this.defaultPreset.pitch;
        this.cam.dist = this.defaultPreset.dist;
      } else if (mode === 'orbit' && previous === 'orig') {
        this._adoptOrigAsOrbit();
      }
      this.dirty = true;
    }

    _buildCamera(w, h) {
      const f = this.data.frames[this.frameIdx];
      if (this.viewMode === 'orig' && f?.camera?.K && f?.camera?.R && f?.camera?.C) {
        const K = f.camera.K, R = f.camera.R, C = f.camera.C;
        const imgW = (f.imageSize && f.imageSize[0]) || 1920;
        const imgH = (f.imageSize && f.imageSize[1]) || 1080;
        const scale = Math.min(w / imgW, h / imgH); // Preserve the full broadcast crop at all sizes.
        const ox = (w - imgW * scale) * 0.5;
        const oy = (h - imgH * scale) * 0.5;
        const fx = K[0][0], fy = K[1][1], cx = K[0][2], cy = K[1][2];
        const ax = (2.0 * scale * fx) / Math.max(1, w);
        const bx = (2.0 * (ox + scale * cx)) / Math.max(1, w) - 1.0;
        const ay = -(2.0 * scale * fy) / Math.max(1, h);
        const by = 1.0 - (2.0 * (oy + scale * cy)) / Math.max(1, h);
        const near = 0.25, far = 420.0;
        const A = (far + near) / (far - near), B = (-2.0 * far * near) / (far - near);
        const r0 = R[0], r1 = R[1], r2 = R[2];
        const d0 = -(r0[0]*C[0] + r0[1]*C[1] + r0[2]*C[2]);
        const d1 = -(r1[0]*C[0] + r1[1]*C[1] + r1[2]*C[2]);
        const d2 = -(r2[0]*C[0] + r2[1]*C[1] + r2[2]*C[2]);
        const m = new Float32Array([
          ax*r0[0]+bx*r2[0], ay*r1[0]+by*r2[0], A*r2[0], r2[0],
          ax*r0[1]+bx*r2[1], ay*r1[1]+by*r2[1], A*r2[1], r2[1],
          ax*r0[2]+bx*r2[2], ay*r1[2]+by*r2[2], A*r2[2], r2[2],
          ax*d0+bx*d2,       ay*d1+by*d2,       A*d2+B,  d2,
        ]);
        return { viewProj: m, camPos: [C[0], C[1], C[2]] };
      }

      const cp = Math.cos(this.cam.pitch), sp = Math.sin(this.cam.pitch), a = this.cam.yaw;
      const toward = [cp * Math.cos(a), cp * Math.sin(a), sp];
      const right  = [-Math.sin(a), Math.cos(a), 0];
      const up     = [-sp * Math.cos(a), -sp * Math.sin(a), cp];
      const fwd    = [-toward[0], -toward[1], -toward[2]];
      const camPos = [
        this.cam.target[0] + this.cam.dist * toward[0],
        this.cam.target[1] + this.cam.dist * toward[1],
        this.cam.target[2] + this.cam.dist * toward[2],
      ];
      const focal = Math.min(w, h) * 1.18;
      const sx = (2.0 * focal) / Math.max(1, w);
      const sy = (2.0 * focal) / Math.max(1, h);
      const near = 0.25, far = 420.0;
      const A = (far + near) / (far - near), B = (-2.0 * far * near) / (far - near);
      const dR = -(camPos[0]*right[0] + camPos[1]*right[1] + camPos[2]*right[2]);
      const dU = -(camPos[0]*up[0]    + camPos[1]*up[1]    + camPos[2]*up[2]);
      const dF = -(camPos[0]*fwd[0]   + camPos[1]*fwd[1]   + camPos[2]*fwd[2]);
      const m = new Float32Array([
        sx*right[0], sy*up[0], A*fwd[0], fwd[0],
        sx*right[1], sy*up[1], A*fwd[1], fwd[1],
        sx*right[2], sy*up[2], A*fwd[2], fwd[2],
        sx*dR,       sy*dU,    A*dF+B,   dF,
      ]);
      return { viewProj: m, camPos };
    }

    draw() {
      if (!this.ready || !this.visible) return;
      const gl = this.gl;
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      const cw = Math.max(2, Math.floor(this.canvas.clientWidth * dpr));
      const ch = Math.max(2, Math.floor(this.canvas.clientHeight * dpr));
      if (this.canvas.width !== cw || this.canvas.height !== ch) {
        this.canvas.width = cw;
        this.canvas.height = ch;
      }
      gl.viewport(0, 0, cw, ch);

      if (this.mood > 1.5) gl.clearColor(0.035, 0.050, 0.080, 1.0);
      else if (this.mood > 0.5) gl.clearColor(0.045, 0.068, 0.105, 1.0);
      else gl.clearColor(0.055, 0.110, 0.130, 1.0);

      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LESS);

      const { viewProj, camPos } = this._buildCamera(cw, ch);
      const fi = this.frameIdx;
      const f = this.data.frames[fi];

      // 1. Pitch
      gl.useProgram(this.progs.pitch);
      gl.disable(gl.CULL_FACE);
      gl.disable(gl.BLEND);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.progs.pitch, 'u_viewProj'), false, viewProj);
      gl.uniform1f(gl.getUniformLocation(this.progs.pitch, 'u_useRealTex'), this.pitchTex.ready ? 1.0 : 0.0);
      gl.uniform1f(gl.getUniformLocation(this.progs.pitch, 'u_mood'), this.mood);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.pitchTex.tex);
      gl.uniform1i(gl.getUniformLocation(this.progs.pitch, 'u_pitchTex'), 0);
      gl.bindVertexArray(this.pitchGeom.vao);
      gl.drawArrays(gl.TRIANGLES, 0, this.pitchGeom.count);

      // 2. Stadium boards and tiers. Respect face orientation for outside views.
      if (this.mood >= 0.5 && this.ledTex) {
        gl.useProgram(this.progs.led);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.progs.led, 'u_viewProj'), false, viewProj);
        gl.uniform1f(gl.getUniformLocation(this.progs.led, 'u_bright'), this.mood > 1.5 ? 1.08 : 0.98);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.ledTex.tex);
        gl.uniform1i(gl.getUniformLocation(this.progs.led, 'u_tex'), 0);
        gl.enable(gl.CULL_FACE);
        gl.cullFace(gl.BACK);
        gl.bindVertexArray(this.ledGeom.vao);
        gl.drawArrays(gl.TRIANGLES, 0, this.ledGeom.count);
        if (this.standsTex) {
          gl.uniform1f(gl.getUniformLocation(this.progs.led, 'u_bright'), 3.6);
          gl.bindTexture(gl.TEXTURE_2D, this.standsTex.tex);
          gl.bindVertexArray(this.standsGeom.vao);
          gl.drawArrays(gl.TRIANGLES, 0, this.standsGeom.count);
        }
        gl.disable(gl.CULL_FACE);
      }

      // 3. Soft Ground Shadows under players & ball
      const s0 = this.anim.offsets[fi], s1 = this.anim.offsets[fi + 1];
      gl.useProgram(this.progs.shadow);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.progs.shadow, 'u_viewProj'), false, viewProj);
      const locShC = gl.getUniformLocation(this.progs.shadow, 'u_center');
      const locShR = gl.getUniformLocation(this.progs.shadow, 'u_radius');
      const locShA = gl.getUniformLocation(this.progs.shadow, 'u_alpha');
      gl.bindVertexArray(this.shadowGeom.vao);
      for (let idx = s0; idx < s1; idx++) {
        const o = idx * 22 * 12;
        const px = this.anim.mats[o + 3], py = this.anim.mats[o + 7];
        gl.uniform2f(locShC, px, py);
        gl.uniform1f(locShR, 0.72);
        gl.uniform1f(locShA, 0.36);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }
      if (f.ballVisible !== false && f.xyz && Number.isFinite(f.xyz[0])) {
        const bz = Math.max(0, f.xyz[2] || 0);
        gl.uniform2f(locShC, f.xyz[0], f.xyz[1]);
        gl.uniform1f(locShR, 0.16 + Math.min(0.35, bz * 0.06));
        gl.uniform1f(locShA, Math.max(0.08, 0.40 - bz * 0.05));
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }
      gl.depthMask(true);

      // 4. 3D Goalposts & Woven Nets
      gl.useProgram(this.progs.line);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.progs.line, 'u_viewProj'), false, viewProj);
      gl.bindVertexArray(this.goalGeom.vao);
      gl.drawArrays(gl.LINES, 0, this.goalGeom.count);

      // 5. Real-Avatar SMPL-X 3D Players (identical untouched dkw skeleton!)
      gl.useProgram(this.progs.player);
      gl.disable(gl.BLEND);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.progs.player, 'u_viewProj'), false, viewProj);
      gl.uniform3f(gl.getUniformLocation(this.progs.player, 'u_viewCamPos'), camPos[0], camPos[1], camPos[2]);
      gl.uniform1i(gl.getUniformLocation(this.progs.player, 'u_uvTex'), 0);
      const locBones = gl.getUniformLocation(this.progs.player, 'u_bones');
      gl.activeTexture(gl.TEXTURE0);
      gl.bindVertexArray(this.uvMesh.vao);
      let boundTex = null;
      for (let idx = s0; idx < s1; idx++) {
        const aIdx = this.anim.actorIdx[idx];
        const tIdx = this.uvMesh.actorTex[aIdx] ?? 0;
        const texObj = this.uvMesh.textures[tIdx] || this.uvMesh.textures[0];
        if (texObj && texObj.tex !== boundTex) {
          gl.bindTexture(gl.TEXTURE_2D, texObj.tex);
          boundTex = texObj.tex;
        }
        gl.uniform4fv(locBones, this.anim.mats.subarray(idx * 22 * 12, (idx + 1) * 22 * 12));
        gl.drawElements(gl.TRIANGLES, this.uvMesh.F * 3, gl.UNSIGNED_SHORT, 0);
      }
      gl.bindVertexArray(null);
      gl.disable(gl.CULL_FACE);

      // 6. 1:1 FIFA Telstar 3D Soccer Ball
      if (f.ballVisible !== false && f.xyz && Number.isFinite(f.xyz[0])) {
        gl.useProgram(this.progs.ball);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.progs.ball, 'u_viewProj'), false, viewProj);
        gl.uniform3f(gl.getUniformLocation(this.progs.ball, 'u_viewCamPos'), camPos[0], camPos[1], camPos[2]);
        gl.uniform3f(gl.getUniformLocation(this.progs.ball, 'u_center'), f.xyz[0], f.xyz[1], Math.max(0.115, f.xyz[2] || 0.115));
        gl.uniform1f(gl.getUniformLocation(this.progs.ball, 'u_radius'), 0.115);
        gl.uniform1f(gl.getUniformLocation(this.progs.ball, 'u_spin'), fi * 0.35);
        gl.bindVertexArray(this.ballGeom.vao);
        gl.drawElements(gl.TRIANGLES, this.ballGeom.count, gl.UNSIGNED_SHORT, 0);
        gl.bindVertexArray(null);
      }

      this.dirty = false;
    }
  }

  global.SoccerScene3D = SoccerScene3D;
})(window);
