'use strict';

const INITIAL_MOTION_ACTOR = new URLSearchParams(location.hash.slice(1)).get('actor') || 'ball';

const motionState = {
  data: null,
  byFrame: new Map(),
  actorId: 'ball',
  enabled: true,
  style: 'pbr',
  error: null,
};

const MOTION_BONES = [
  ['pelvis', 'neck'], ['neck', 'head'],
  ['neck', 'leftShoulder'], ['neck', 'rightShoulder'],
  ['pelvis', 'leftHip'], ['pelvis', 'rightHip'],
  ['leftShoulder', 'rightShoulder'], ['leftHip', 'rightHip'],
  ['leftShoulder', 'leftElbow'], ['leftElbow', 'leftWrist'],
  ['rightShoulder', 'rightElbow'], ['rightElbow', 'rightWrist'],
  ['leftHip', 'leftKnee'], ['leftKnee', 'leftAnkle'], ['leftAnkle', 'leftToe'],
  ['rightHip', 'rightKnee'], ['rightKnee', 'rightAnkle'], ['rightAnkle', 'rightToe'],
];

function motionPlayers() {
  return motionState.byFrame.get(current()?.frameId)?.players || [];
}

function motionActor() {
  return motionPlayers().find(p => String(p.id) === motionState.actorId) || null;
}

function motionPalette(team) {
  const s = String(team || '').toLowerCase();
  if (s === 'gk' || /keep/.test(s)) {
    return { shirt: '#3a404a', shadow: '#1d2026', shorts: '#262930', socks: '#2d3138', boots: '#d6dbe0', accent: '#cbd5e1', stripe: '#9aa3af' };
  }
  if (s === 'home' || /white/.test(s)) {
    return { shirt: '#f1f5f9', shadow: '#94a3b8', shorts: '#f1f5f9', socks: '#e2e8f0', boots: '#1e293b', accent: '#ffffff', stripe: '#1e2024' };
  }
  if (s === 'away' || /navy|blue/.test(s)) {
    return { shirt: '#1e3a8a', shadow: '#172554', shorts: '#172554', socks: '#1e3a8a', boots: '#f1f5f9', accent: '#facc15', stripe: '#eab308' };
  }
  if (/ref/.test(s)) {
    return { shirt: '#dc2626', shadow: '#991b1b', shorts: '#1e2024', socks: '#1e2024', boots: '#111827', accent: '#fca5a5', stripe: null };
  }
  return { shirt: '#a8aeb1', shadow: '#646e73', shorts: '#66777c', socks: '#85969b', boots: '#d3d7d5', accent: '#d0dadd', stripe: null };
}

function motionFocusTarget() {
  const actor = motionActor();
  if (motionState.actorId !== 'ball' && actor) {
    const p = motionState.enabled ? (actor.joints?.pelvis || [...actor.xy, 0.9]) : [...actor.xy, 0.9];
    return [p[0], p[1], Math.max(0.7, p[2])];
  }
  return null;
}

function motionSetActor(id, { close = true, seek = true } = {}) {
  motionState.actorId = String(id);
  $('actorSelect').value = motionState.actorId;
  if (seek && id !== 'ball' && !motionActor() && motionState.data) {
    const candidates = state.data.frames
      .map((f, i) => ({ i, f }))
      .filter(({ f }) => (motionState.byFrame.get(f.frameId)?.players || []).some(p => String(p.id) === motionState.actorId));
    if (candidates.length) {
      const nearest = candidates.reduce((a, b) => Math.abs(a.i - state.index) <= Math.abs(b.i - state.index) ? a : b);
      setFrame(nearest.i);
      notify(`已跳到该球员可见帧 ${nearest.f.frameId}`);
    }
  }
  state.follow = true;
  state.view = 'follow';
  if (close) {
    state.distance = id === 'ball' ? 24 : 7.2;
    state.pitch = id === 'ball' ? 0.56 : 0.30;
    const actor = motionActor();
    state.yaw = actor && Number.isFinite(actor.heading) ? actor.heading - 1.25 : -1.18;
  }
  $('showPlayers').checked = true;
  ['follow', 'full', 'top', 'side'].forEach(v => $(v + 'View').classList.toggle('active', v === 'follow'));
  setFrame(state.requested, { pause: false });
}

function motionUpdate() {
  const actor = motionActor();
  const hasFocus = motionState.actorId !== 'ball';
  const all = motionPlayers();
  if (state.follow) {
    const focus = motionFocusTarget();
    if (focus) state.target = focus;
  }
  $('enableMotion').checked = motionState.enabled;
  $('motionSwitchState').textContent = motionState.enabled ? '开' : '关';
  $('motionCount').textContent = glState.failed ? 'WebGL2 不可用 · 简化预览' : motionState.enabled
    ? (motionState.style === 'pbr' ? '方案二 PBR 高清球衣 3D 已开启' : (motionState.style === 'rgb' ? '旧版实景 RGB 投影对照' : '3D 关节骨架已开启'))
    : '静态位置标记';
  $('motionStyle').disabled = !motionState.enabled;
  if ($('showLiveProj')) $('showLiveProj').parentElement.hidden = !(motionState.enabled && motionState.style === 'rgb');
  $('poseHint').textContent = motionState.enabled
    ? (motionState.style === 'pbr' ? 'WebGL2 PBR 高清球衣 3D（方案二 · 360° 自由特写）' : (motionState.style === 'rgb' ? '旧版实景 RGB 投影（A/B 对照）' : 'SMPL-X 3D 关节骨架'))
    : '静态标记 · 仅显示地面位置';

  const curFid = current()?.frameId;
  for (const b of document.querySelectorAll('[data-motion-frame]')) {
    b.classList.toggle('active', Math.abs(Number(b.dataset.motionFrame) - curFid) <= 2);
  }

  if (!motionState.enabled) {
    $('actionTitle').textContent = '3D 球员姿态已关闭';
    $('actionNote').textContent = '当前仅显示标定投影至球场地面的静态位置标记。打开“3D 动作”即可恢复关节动画。';
    return;
  }
  if (!motionState.data) {
    $('actionTitle').textContent = motionState.error ? '动作数据载入失败' : '正在载入球员 3D 动作';
    $('actionNote').textContent = motionState.error || '正在读取 SMPL-X 骨骼数据。';
    return;
  }
  if (hasFocus && actor) {
    $('worldStatus').textContent = `${actor.label} · ${actor.action || '3D 姿态'}`;
    $('actionTitle').textContent = `${actor.label} · ${actor.action || '3D 姿态'}`;
    const srcTag = actor.poseSource === 'smplx_visual_keypose' ? 'SMPL-X + 局部原图 IK 精修' : 'SMPL-X 时序平滑';
    $('actionNote').textContent = `${actor.note || ''}（${srcTag}）`;
  } else if (hasFocus) {
    $('actionTitle').textContent = '该球员当前帧不在镜头画面内';
    $('actionNote').textContent = '保留当前视角；点击其他帧或切换跟随主体可继续查看。';
  } else {
    const visible = all.filter(a => a.box).length;
    $('actionTitle').textContent = `当前帧检测到 ${visible} 人 · 展示 ${all.length} 条轨迹`;
    $('actionNote').textContent = '可在左侧叠加 3D 骨架核对原图，或选择跟随主体查看动作近景。';
  }
}

function drawMotionImage(ctx, f, s, ox, oy, w, h) {
  const actor = motionActor();
  if (!actor?.box || motionState.actorId === 'ball') return;
  const b = actor.box;
  const color = motionPalette(actor.team).accent;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.setLineDash([5, 3]);
  ctx.strokeRect(ox + b[0] * s - 3, oy + b[1] * s - 3, (b[2] - b[0]) * s + 6, (b[3] - b[1]) * s + 6);
  ctx.setLineDash([]);
  const label = `${actor.label} · ${actor.action || '3D 姿态'}`;
  ctx.font = '10px system-ui, sans-serif';
  const tw = ctx.measureText(label).width;
  const x = clamp(ox + b[0] * s, 6, w - tw - 16);
  const y = clamp(oy + b[1] * s - 10, 62, h - 35);
  ctx.fillStyle = '#101c23ea';
  ctx.fillRect(x - 4, y - 13, tw + 12, 20);
  ctx.fillStyle = color;
  ctx.fillText(label, x, y + 1);
  ctx.restore();
}

function motionLimb(ctx, a, b, c, color, radius, outline = true) {
  if (!validPoint(a) || !validPoint(b)) return;
  const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
  const v = project(mid, c);
  if (!v) return;
  const width = Math.max(0.9, 2 * radius * v.scale);
  if (outline) line3(ctx, a, b, c, '#101b21e8', width + 1.2);
  line3(ctx, a, b, c, color, width);
}

function drawMotionPlayer(ctx, player, c) {
  const j = player.joints;
  if (!j || !validPoint(j.pelvis)) return;
  const v = project(j.pelvis, c);
  if (!v || v.x < -110 || v.x > c.w + 110 || v.y < -190 || v.y > c.h + 190) return;
  const palette = motionPalette(player.team);
  const selected = String(player.id) === motionState.actorId;
  const base = player.xy || j.pelvis;

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Ground shadow disc
  const shadow = [];
  for (let k = 0; k < 18; k++) {
    const t = k * Math.PI / 9;
    shadow.push([base[0] + 0.36 * Math.cos(t), base[1] + 0.27 * Math.sin(t), 0.015]);
  }
  polygon3(ctx, shadow, c, '#0515108c');
  if (selected) circle3(ctx, base[0], base[1], 0.62, c, palette.accent + 'c4', 1.6);

  if (motionState.style === 'skeleton') {
    for (const [a, b] of MOTION_BONES) {
      if (validPoint(j[a]) && validPoint(j[b])) {
        const col = a.startsWith('left') || b.startsWith('left')
          ? '#7de0f5'
          : (a.startsWith('right') || b.startsWith('right') ? '#ff9f7f' : palette.accent);
        motionLimb(ctx, j[a], j[b], c, col, 0.024, false);
      }
    }
    for (const [name, p] of Object.entries(j)) {
      if (!validPoint(p)) continue;
      const q = project(p, c);
      if (!q) continue;
      ctx.beginPath();
      ctx.arc(q.x, q.y, Math.max(1.6, 0.032 * q.scale), 0, Math.PI * 2);
      ctx.fillStyle = name.startsWith('left') ? '#7de0f5' : (name.startsWith('right') ? '#ff9f7f' : '#eef5f4');
      ctx.fill();
    }
  } else {
    const skin = '#d1a783';
    const parts = [];
    const add = (a, b, color, radius) => {
      if (validPoint(j[a]) && validPoint(j[b])) {
        parts.push({
          p: [(j[a][0] + j[b][0]) / 2, (j[a][1] + j[b][1]) / 2, (j[a][2] + j[b][2]) / 2],
          draw: () => motionLimb(ctx, j[a], j[b], c, color, radius),
        });
      }
    };
    for (const side of ['left', 'right']) {
      add(side + 'Hip', side + 'Knee', palette.shorts, 0.090);
      add(side + 'Knee', side + 'Ankle', palette.socks, 0.060);
      add(side + 'Ankle', side + 'Toe', palette.boots, 0.066);
      add(side + 'Shoulder', side + 'Elbow', palette.shirt, 0.066);
      add(side + 'Elbow', side + 'Wrist', skin, 0.046);
    }

    if (['leftShoulder', 'rightShoulder', 'leftHip', 'rightHip'].every(k => validPoint(j[k]))) {
      const a = j.leftShoulder, b = j.rightShoulder, d = j.leftHip, e = j.rightHip;
      const hdg = Number.isFinite(player.heading) ? player.heading : 0;
      const forward = [Math.cos(hdg), Math.sin(hdg), 0];
      const offset = (p, sc) => [p[0] + forward[0] * sc, p[1] + forward[1] * sc, p[2]];
      const center = [(j.pelvis[0] + (j.neck || j.pelvis)[0]) / 2, (j.pelvis[1] + (j.neck || j.pelvis)[1]) / 2, (j.pelvis[2] + (j.neck || j.pelvis)[2]) / 2];
      parts.push({
        p: center,
        draw: () => {
          const front = [offset(a, 0.095), offset(b, 0.095), offset(e, 0.075), offset(d, 0.075)];
          const back = [offset(a, -0.095), offset(b, -0.095), offset(e, -0.075), offset(d, -0.075)];
          const faces = [
            { ps: front, color: palette.shirt },
            { ps: back, color: palette.shadow },
            { ps: [front[0], back[0], back[3], front[3]], color: palette.shadow },
            { ps: [front[1], back[1], back[2], front[2]], color: palette.shirt },
            { ps: [front[0], front[1], back[1], back[0]], color: palette.shirt },
          ];
          const avgZ = ps => toCamera([
            (ps[0][0] + ps[1][0] + ps[2][0] + ps[3][0]) / 4,
            (ps[0][1] + ps[1][1] + ps[2][1] + ps[3][1]) / 4,
            (ps[0][2] + ps[1][2] + ps[2][2] + ps[3][2]) / 4,
          ], c).z;
          faces.sort((f1, f2) => avgZ(f2.ps) - avgZ(f1.ps));
          for (const face of faces) polygon3(ctx, face.ps, c, face.color);
          if (palette.stripe) {
            const m1 = [(front[0][0] + front[1][0]) / 2, (front[0][1] + front[1][1]) / 2, (front[0][2] + front[1][2]) / 2];
            const m2 = [(front[2][0] + front[3][0]) / 2, (front[2][1] + front[3][1]) / 2, (front[2][2] + front[3][2]) / 2];
            motionLimb(ctx, m1, m2, c, palette.stripe, 0.028, false);
          }
        },
      });
    }

    if (validPoint(j.neck) && validPoint(j.head)) {
      parts.push({
        p: j.head,
        draw: () => {
          motionLimb(ctx, j.neck, j.head, c, skin, 0.058);
          const q = project(j.head, c);
          if (q) {
            ctx.beginPath();
            ctx.ellipse(q.x, q.y, Math.max(1.5, 0.115 * q.scale), Math.max(1.8, 0.14 * q.scale), 0, 0, Math.PI * 2);
            ctx.fillStyle = skin;
            ctx.fill();
            ctx.strokeStyle = '#2b3637';
            ctx.lineWidth = 0.7;
            ctx.stroke();
          }
        },
      });
    }

    parts.sort((a, b) => toCamera(b.p, c).z - toCamera(a.p, c).z);
    for (const part of parts) part.draw();
  }

  if (selected) {
    const p = validPoint(j.head) ? j.head : j.pelvis;
    const q = project([p[0], p[1], p[2] + 0.28], c);
    if (q) {
      ctx.font = '10px system-ui, sans-serif';
      const text = `${player.label} · ${player.action || '3D 姿态'}`;
      const tw = ctx.measureText(text).width;
      const x = clamp(q.x - tw / 2, 8, c.w - tw - 8);
      const y = clamp(q.y, 65, c.h - 80);
      ctx.fillStyle = '#0b1c24ee';
      ctx.fillRect(x - 5, y - 14, tw + 10, 22);
      ctx.fillStyle = palette.accent;
      ctx.fillText(text, x, y + 1);
    }
  }
  ctx.restore();
}

async function loadMotion() {
  try {
    const response = await fetch(`motion.json?v=${ASSET_VER}`);
    if (!response.ok) throw new Error(`动作数据加载失败 (${response.status})`);
    const d = await response.json();
    if (!Array.isArray(d.frames)) throw new Error('动作数据格式不完整');
    motionState.data = d;
    motionState.byFrame = new Map(d.frames.map(f => [f.frameId, f]));

    const select = $('actorSelect');
    const allActors = d.meta?.actors || [];
    const mainActors = allActors.filter(a => /passer|goalkeeper|defender|referee|home_player|away_player/.test(a.role || ''));
    const actors = mainActors.length ? mainActors : allActors.slice(0, 10);
    for (const actor of actors) {
      const opt = document.createElement('option');
      opt.value = String(actor.id);
      opt.textContent = actor.label || actor.id;
      select.append(opt);
    }

    for (const text of d.meta?.method || []) {
      const p = document.createElement('p');
      p.textContent = text;
      $('methodText').append(p);
    }

    if (INITIAL_MOTION_ACTOR !== 'ball' && allActors.some(a => String(a.id) === INITIAL_MOTION_ACTOR)) {
      motionSetActor(INITIAL_MOTION_ACTOR, { seek: false });
    } else {
      motionUpdate();
      scheduleDraw();
    }
  } catch (error) {
    motionState.error = error.message;
    motionUpdate();
  }
}

function setupMotion() {
  $('actorSelect').addEventListener('change', e => motionSetActor(e.target.value));
  $('motionStyle').addEventListener('change', e => { motionState.style = e.target.value; motionUpdate(); scheduleDraw(); });
  $('enableMotion').addEventListener('change', e => { motionState.enabled = e.target.checked; motionUpdate(); scheduleDraw(); });

  $('motionCloseup').addEventListener('click', () => {
    if (motionState.actorId === 'ball') {
      const players = motionPlayers().filter(p => p.box);
      const ball = position();
      if (validPoint(ball)) {
        const distance = p => Math.hypot(p.xy[0] - ball[0], p.xy[1] - ball[1]);
        players.sort((a, b) => distance(a) - distance(b));
      }
      if (players.length) motionSetActor(players[0].id);
      else notify('该帧没有可选择的球员');
    } else {
      motionSetActor(motionState.actorId);
    }
  });

  for (const b of document.querySelectorAll('[data-motion-frame]')) {
    b.addEventListener('click', () => {
      const fid = Number(b.dataset.motionFrame);
      const i = state.data.frames.findIndex(f => f.frameId === fid);
      if (i < 0) return;
      setFrame(i);
      const role = b.dataset.motionRole;
      if (role === 'ball') {
        motionSetActor('ball', { close: true });
        return;
      }
      const actors = motionState.data?.meta?.actors || [];
      const actor = actors.find(a => a.role === role);
      if (actor) motionSetActor(actor.id);
    });
  }
  return loadMotion();
}
