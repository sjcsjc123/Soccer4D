"""Corneal shading for the validated anatomical_uv512 topology (portrait-v1).

Use the UV of the separate eye globes, never the face's overlapping UV.
The small quadratic maps the front of each globe back to millimetres in
the neutral rig. The irises look forward in head space. They do not encode
where the player is looking in the source footage.
"""

from __future__ import annotations

import numpy as np

EYE_START, EYE_END = 6482, 7574
VERTEX_RUNS = ((6541, 7627), (7661, 7667))
SWATCH = (615, 193)


def verify_globes(atlas):
    vm = atlas["vmapping"]
    mask = (vm >= EYE_START) & (vm < EYE_END)
    expected = np.zeros(len(vm), dtype=bool)
    for start, stop in VERTEX_RUNS:
        expected[start:stop] = True
    if mask.sum() != 1092 or not np.array_equal(expected, mask):
        raise ValueError("globe vertex order has changed")
    if np.any(np.ptp(mask[atlas["faces_uv"]].astype(np.int8), axis=1)):
        raise ValueError("eye and eyelid share a triangle")
    p = atlas["pos_u"][mask]
    uv = atlas["verts_uv"][mask] * [1023, -1023] + [0, 1023]
    sign = np.sign(p[:, 0])
    x = sign * (uv[:, 0] - 801.17) - 20.35
    y = uv[:, 1] - 261.8
    front = p[:, 2] > 0.0535
    dx = np.where(
        sign > 0,
        1.56 * x - 0.036 * x * x - 0.023 * y * y - 0.061,
        1.656 * x - 0.047 * x * x - 0.028 * y * y - 0.084,
    )
    err = dx - (sign * (p[:, 0] * 1000 + 2.984) - 29.984)
    if not front.any() or np.max(np.abs(err[front])) > 0.45:
        raise ValueError("globe chart calibration changed")
    return mask


def illuminate(stage, faces, uv, tex, col, lighting, spec, nh, nv, normal, view, light):
    """Offline counterpart of patch(). Only evaluated for a tagged atlas."""
    import torch

    indices = stage.vm[faces[:, 0]]
    mask = (indices >= EYE_START) & (indices < EYE_END)
    q = (uv[mask] + 1.0) * 511.5
    x = (q[:, :1] - 801.17).abs() - 20.35
    y = q[:, 1:] - 261.8
    dx = torch.where(
        q[:, :1] > 801.17,
        1.56 * x - 0.036 * x * x - 0.023 * y * y - 0.061,
        1.656 * x - 0.047 * x * x - 0.028 * y * y - 0.084,
    )
    dx += 0.72
    dy = 1.09 * y + 0.76
    radius = torch.sqrt(dx * dx + dy * dy)
    iris = tex[SWATCH[1], SWATCH[0]]
    streak = torch.cos(torch.atan2(dy, dx) * 31.0 + radius * 0.7)
    color = iris * (0.80 + 0.10 * streak + 0.135 * dy / 5.5)

    def smooth(z):
        u = z.clamp(0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    color = torch.lerp(stage.t([0.050, 0.041, 0.039]), color, smooth((radius - 2.05) / 0.90))
    color *= 1.0 - 0.42 * smooth((radius - 4.7) / 1.2)
    sclera = stage.t([0.694, 0.642, 0.604]) * (1.0 - 0.37 * smooth((dx.abs() - 4.0) / 6.0))
    col[mask] = torch.lerp(color, sclera, smooth((radius - 5.32) / 1.12))
    cover = (
        (0.34 + 0.66 * smooth((dy + 3.1) / 5.8))
        * (0.52 + 0.48 * nv[mask])
        * (1.0 - 0.29 * smooth((dy - 2.9) / 2.0))
    )
    lighting[mask] = (0.59 * lighting[mask] + 0.41) * cover
    softbox = torch.nn.functional.normalize(0.80 * view[mask] + 0.20 * light, dim=-1)
    glint = (normal[mask] * softbox).sum(-1, keepdim=True).clamp(0.0, 1.0)
    spec[mask] = (0.62 * glint.pow(255) + 0.036 * nh[mask].pow(38) + 0.009 * (1.0 - nv[mask]) ** 3) * cover


def _replace_once(text: str, old: str, new: str) -> str:
    if old not in text:
        raise ValueError(f"Expected snippet not found in target page: {old[:80]!r}")
    return text.replace(old, new, 1)


def patch(page):
    replace_once = _replace_once

    page = replace_once(page, "out vec3 v_localPos;", "out vec3 v_localPos;\nflat out int v_globe;")
    test = " || ".join(f"(gl_VertexID >= {lo} && gl_VertexID < {hi})" for lo, hi in VERTEX_RUNS)
    page = replace_once(
        page, "v_localPos = a_pos;", "v_localPos = a_pos;\n  v_globe = (" + test + ") ? 1 : 0;"
    )
    page = replace_once(page, "uniform bool u_portrait;", "uniform bool u_portrait;\nflat in int v_globe;")
    anchor = "if (kit) highlight += .011*pow(max(1.-ndv,0.),3.);"
    eye = """
    if (u_portrait && v_globe == 1) {
      vec2 q = uvSample * 1023.;
      float x = abs(q.x-801.17)-20.35;
      float y = q.y-261.8;
      float dx = q.x > 801.17 ? 1.56*x-.036*x*x-.023*y*y-.061 : 1.656*x-.047*x*x-.028*y*y-.084;
      vec2 d = vec2(dx+.72,1.09*y+.76);
      float r = length(d);
      float streak = cos(atan(d.y,d.x)*31.+r*.7);
      vec3 iris = texelFetch(u_uvTex, ivec2(615,193), 0).rgb * (.80+.10*streak+.135*d.y/5.5);
      iris = mix(vec3(.050,.041,.039), iris, smoothstep(2.05,2.95,r));
      iris *= 1.-.42*smoothstep(4.7,5.9,r);
      vec3 white = vec3(.694,.642,.604)*(1.-.37*smoothstep(4.,10.,abs(d.x)));
      albedo = mix(iris,white,smoothstep(5.32,6.44,r));
      float cover = (.34+.66*smoothstep(-3.1,2.7,d.y))*(.52+.48*ndv)*(1.-.29*smoothstep(2.9,4.9,d.y));
      illum = (.59*illum+.41)*cover;
      float glint = clamp(dot(N,normalize(.80*V+.20*light)),0.,1.);
      highlight = (.62*pow(glint,255.)+.036*pow(nh,38.)+.009*pow(max(0.,1.-ndv),3.))*cover;
    }"""
    return replace_once(page, anchor, anchor + eye)
