'use strict';

const $ = id => document.getElementById(id);
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const fmt = (x, d = 2) => Number.isFinite(x) ? x.toFixed(d) : '—';

const state = {
  data: null,
  index: 0,             // Last pair of frames painted together.
  requested: 0,         // Most recent seek, which may still be decoding.
  pending: false,
  ready: false,
  frameIndex: new Map(),
  mode: 'estimate',
  playing: false,
  follow: true,
  yaw: -1.42,
  pitch: 0.42,
  distance: 26,
  target: [36, -11, 0.5],
  drawPending: false,
  view: 'follow',
  peekToggle: false,
  peekHold: false,
};

const images = new Map();
const COLORS = {
  estimate: '#d5b4ff',
  fitg: '#ff9248',
  nofitg: '#facc15',
  nofitgev: '#34d399',
  gt: '#ffffff',
  raw: '#77cbd7',
};
const SOURCES = {
  monocular_pnlcalib_static_consensus: '单目 PnLCalib 静态共识 (0 GT)',
  valid_pnl: 'PnLCalib 锚点联合优化',
  outlier_pnl_fixed: '跳变位姿已单应修正',
  visual_propagation: '失解帧 · 视觉单应传播',
};

let drag = null, toastTimer, lastTick = 0, playRemainder = 0;

function current() { return state.data?.frames[state.index] || null; }
function position(f = current(), mode = state.mode) {
  if (mode === 'raw') return f?.rawXyz;
  if (mode === 'fitg') return f?.fitgXyz;
  if (mode === 'nofitg') return f?.noFitgXyz;
  if (mode === 'nofitgev') return f?.noFitgEvXyz;
  if (mode === 'gt') return f?.gtXyz;
  return f?.xyz;
}
function validPoint(p) { return Array.isArray(p) && p.length === 3 && p.every(Number.isFinite); }

function notify(s) {
  $('toast').textContent = s;
  $('toast').classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').classList.remove('visible'), 2400);
}

function resizeCanvas(canvas) {
  const r = canvas.getBoundingClientRect();
  const d = Math.min(devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(r.width * d));
  const h = Math.max(1, Math.round(r.height * d));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(d, 0, 0, d, 0, 0);
  return { ctx, w: r.width, h: r.height };
}

function scheduleDraw() {
  if (!state.ready || state.drawPending) return;
  state.drawPending = true;
  requestAnimationFrame(() => {
    state.drawPending = false;
    // Publish the frame number, canvas, skeleton and WebGL transforms together.
    // An earlier seek finishing out of order must never change the new selection.
    if (state.pending) {
      const next = state.data.frames[state.requested];
      const item = images.get(next.frameId);
      if (item?.loaded || item?.error) {
        state.pending = false;
        presentFrame(state.requested);
      }
    }
    if (!$('loading').hidden && state.pending) return;
    drawImage();
    drawWorld();
    syncPeekOverlay();
    drawChart();
    $('loading').hidden = true;
  });
}

function sourceName(f) {
  return SOURCES[f.camera?.source] || f.camera?.source || '相机不可用';
}

function resultName(mode = state.mode) {
  return mode === 'raw' ? '原始模型算解' : '3D 重建结果';
}

function resultNote(f = current()) {
  if (state.mode === 'estimate' && f.reviewNote) return f.reviewNote;
  if (f.ballVisible === false) return '球在镜头外或缺少可靠观测，暂停显示球轨迹。';
  if (state.mode !== 'raw') return $('eventNote').textContent || f.visualNote || f.event;
  if (!validPoint(f.rawXyz)) {
    return f.ball ? '该帧原始 PnLCalib 标定未通过，原始模型无 3D 球坐标。' : '该帧原始 YOLO 漏检足球，无 3D 算解。';
  }
  return `原始 soccer_yolo 2D 球心 + 预测高度 ${fmt(f.heightPrior)} m + 原始 PnLCalib 逐帧算解（未做跳变过滤或物理平滑）。`;
}

function resultProjection(f = current()) {
  return state.mode === 'raw' ? (validPoint(f.rawXyz) && f.ball ? f.ball.uvRaw : null) : f.reprojection;
}

function syncResultUI() {
  const raw = state.mode === 'raw';
  $('enableEstimate').checked = !raw;
  $('estimateSwitchState').textContent = raw ? '关' : '开';
  $('resultModeLabel').textContent = `当前：${resultName()}`;
  $('resultModeLabel').style.color = COLORS[state.mode];
  if (!$('liveGtErr')) {
    $('resultMethod').textContent = current().ballVisible === false
      ? '球在镜头外或缺少可靠观测'
      : raw ? '检测球心 + 预测高度 + 逐帧 PnLCalib'
      : current().fitgXyz ? '当前帧有 Fit-g 物理参考' : '当前帧无 Fit-g 物理参考';
  }
  if ($('showUncertainty')) $('showUncertainty').disabled = raw;
  $('comparisonLabel').textContent = raw ? '叠加重建对照' : '叠加模型对照';
  $('comparisonDot').style.background = COLORS[raw ? 'estimate' : 'raw'];
  $('projectionDot').style.background = COLORS[state.mode];
  $('projectionLabel').textContent = raw ? '模型原始球心' : '3D 重建重投影';
  $('statHeightLabel').textContent = raw ? '模型最高预测' : '重建最高球心';
  const maxZ = state.heightMax[state.mode];
  $('statHeight').innerHTML = `${fmt(maxZ)}<small>m</small>`;
}

function setFrame(index, { pause = true } = {}) {
  if (!state.data || !Number.isFinite(index)) return;
  if (pause && state.playing) setPlaying(false);
  state.requested = clamp(Math.round(index), 0, state.data.frames.length - 1);
  state.pending = true;
  const f = state.data.frames[state.requested];
  const cached = images.get(f.frameId);
  if (cached?.loaded || cached?.error) scheduleDraw();
  else loadImage(f);
}

function presentFrame(index) {
  const previous = state.index;
  state.index = index;
  const f = current();
  const p = position(f);

  $('scrubber').value = state.index;
  $('frameCount').textContent = `${state.index + 1} / ${state.data.frames.length}`;
  $('frameInput').value = f.frameId;
  $('frameBadge').textContent = `FRAME ${String(f.frameId).padStart(6, '0')} · ${fmt(f.time)} s`;
  const event = (state.data.meta.keyframes || []).findLast(k => k.frameId <= f.frameId);
  $('eventNote').textContent = event?.note || event?.label || '';
  $('worldStatus').textContent = state.mode === 'raw' ? '原始模型直接算解' : event?.label || '单目 3D 重建';
  $('chunkSelect').value = (state.data.meta.chunks || []).findLast(c => c.firstFrame <= f.frameId)?.firstFrame ?? '';
  $('eventSelect').value = event?.frameId === f.frameId ? f.frameId : '';

  syncResultUI();
  $('confidence').innerHTML = f.ball ? `${fmt(f.ball.score * 100, 1)}<small>%</small>` : (f.ballVisible === false ? '—' : '无检测');
  if (state.data.meta.visualReview) {
    const method = {detector: '检测与精修', image_review: '画面复核', flight_review: '运动复核', estimated: '轨迹估计', offscreen: '画面外'};
    const raw = state.mode === 'raw';
    $('ballLegend').textContent = raw ? 'YOLO 球心' : '原图球心';
    $('confidence').textContent = raw ? (f.ball ? '模型检测' : '无检测') : method[f.ballSource];
    if (!raw) $('resultMethod').textContent = f.reviewNote || '网格姿势与球心联合拟合';
  }
  const re = state.mode === 'raw' ? (validPoint(f.rawXyz) && f.ball ? 0 : null) : f.reprojectionError;
  $('reprojection').innerHTML = Number.isFinite(re) ? `${fmt(re, 1)}<small>px</small>` : '—';
  $('cameraSource').textContent = f.camera?.originalValid ? 'PnLCalib + 白线边缘精修' : '失解帧 · 白线精修共识';
  $('cameraSource').style.color = f.camera?.originalValid ? '#c6ef8a' : '#e9bb78';
  $('cameraSource').title = `原始 PnLCalib: ${f.camera?.originalStatus} | 逐帧焦距 f=${f.camera?.focal} px`;
  if ($('liveGtErr')) {
    const ef = f.gtErrWithFitg, en = f.gtErrNoFitg, ee = f.gtErrNoFitgEv;
    $('liveGtErr').innerHTML = Number.isFinite(ef)
      ? `<span style="color:#d5b4ff">带Fit-g ${fmt(ef, 2)}m</span> · <span style="color:#facc15">不带 ${fmt(en, 2)}m</span> · <span style="color:#34d399">+事件 ${fmt(ee, 2)}m</span>`
      : '该帧 ISSIA-3D CSV 无真值/三角化异常点';
  }

  ['x', 'y', 'z'].forEach((id, k) => {
    $(id).innerHTML = validPoint(p) ? `${fmt(p[k])}<small>m</small>` : '—';
  });
  $('z').style.color = COLORS[state.mode];
  $('frameNote').textContent = `${f.frameId} · ${fmt(f.time)} s · ${resultNote(f)}`;

  // Ball observation status pill (visible | estimated | offscreen)
  const obsBadge = $('obsStatusBadge');
  if (obsBadge) {
    const obs = f.ballObservation || (f.ballVisible === false ? 'offscreen' : (f.ball ? 'visible' : 'estimated'));
    obsBadge.hidden = false;
    const reasons = {
      rejected_fit: '物理拟合未通过',
      roll_height_conflict: '滚球判断与高度估计冲突',
      uncertain_height: '高度待确认',
      fallback_flight: '根据触球和飞行线索估计',
      solver_disagreement: '两种解算位置相差至少 3 米',
    };
    const warnings = obs === 'offscreen' ? [] : (f.depthWarnings || []);
    const label = obs === 'offscreen' ? '球在画外' : (obs === 'estimated' ? '球位估计' : '球心可见');
    obsBadge.className = `obs-pill ${obs}${warnings.length ? ' uncertain' : ''}`;
    obsBadge.textContent = label + (warnings.length ? ' · 深度待核' : '');
    obsBadge.title = warnings.map(k => reasons[k] || k).join('，');
  }
  if (state.follow && state.view !== 'orig' && motionState.actorId === 'ball') {
    const smT = computeSmoothFollowTarget(index);
    if (smT) state.target = smT;
  }
  motionUpdate();

  const track = $('calibrationTrack').children;
  track[previous]?.classList.remove('selected');
  track[index]?.classList.add('selected');
  if (state.playing && index === state.data.frames.length - 1) setPlaying(false);
  else if (!state.playing) syncHash();
  preload();
}

function syncHash() {
  const f = current();
  if (!f) return;
  const hash = `#frame=${f.frameId}&mode=${state.mode}${motionState.actorId !== 'ball' ? '&actor=' + encodeURIComponent(motionState.actorId) : ''}`;
  if (location.hash !== hash) history.replaceState(null, '', hash);
}

function setPlaying(value) {
  state.playing = !!value;
  if (!value) {
    state.requested = state.index;
    state.pending = false;
    syncHash();
  }
  playRemainder = 0;
  lastTick = performance.now();
  $('playIcon').textContent = value ? 'Ⅱ' : '▶';
  $('playText').textContent = value ? '暂停' : '播放';
  $('play').setAttribute('aria-label', value ? '暂停' : '播放');
}

function togglePlay() {
  if (!state.data) return;
  if (!state.playing && !state.pending && state.index === state.data.frames.length - 1) setFrame(0);
  setPlaying(!state.playing);
}

function tick(t) {
  if (state.playing && state.ready && !state.pending) {
    playRemainder += Math.max(0, t - lastTick) / 1000 * state.data.meta.fps * Number($('speed').value);
    const steps = Math.floor(playRemainder);
    if (steps > 0) {
      playRemainder -= steps;
      const i = Math.min(state.index + steps, state.data.frames.length - 1);
      setFrame(i, { pause: false });
    }
  }
  lastTick = t;
  requestAnimationFrame(tick);
}

function setMode(mode) {
  state.mode = mode === 'raw' ? 'raw' : 'estimate';
  setFrame(state.requested, { pause: false });
}

function computeSmoothFollowTarget(centerIdx) {
  const fs = state.data?.frames;
  if (!fs || !fs.length) return null;
  let sx = 0, sy = 0, sz = 0, sw = 0;
  for (let d = -7; d <= 7; d++) {
    const j = clamp(centerIdx + d, 0, fs.length - 1);
    if (fs[j].shotId !== fs[centerIdx].shotId) continue;
    const w = 8 - Math.abs(d);
    const fj = fs[j];
    const bp = position(fj);
    const pls = (fj.players || []).filter(pl => Array.isArray(pl.xy));
    let px = 0, py = 0, hasP = false;
    if (pls.length) {
      px = pls.reduce((a, pl) => a + pl.xy[0], 0) / pls.length;
      py = pls.reduce((a, pl) => a + pl.xy[1], 0) / pls.length;
      hasP = true;
    }
    if (validPoint(bp)) {
      const blend = state.data.meta.visualReview ? 0.06 : 0.20;
      const tx = hasP ? bp[0] + blend * (px - bp[0]) : bp[0];
      const ty = hasP ? bp[1] + blend * (py - bp[1]) : bp[1];
      const tz = Math.max(0.35, bp[2] * 0.80);
      sx += w * tx; sy += w * ty; sz += w * tz; sw += w;
    } else if (hasP) {
      sx += w * px; sy += w * py; sz += w * 0.6; sw += w;
    }
  }
  return sw > 0 ? [sx / sw, sy / sw, sz / sw] : null;
}

function syncPeekOverlay(f = current()) {
  const img = $('worldPeekImg');
  const btn = $('peekOrigBtn');
  if (!img) return;
  const active = !!(state.peekHold || state.peekToggle);
  if (btn) btn.classList.toggle('active', active);
  const item = images.get(f?.frameId);
  if (!active || !item?.loaded) {
    img.hidden = true;
    return;
  }
  img.hidden = false;
  img.className = state.peekHold ? 'full' : 'blend';
  // Paint the already decoded frame synchronously. A second <img> could still
  // show the previous frame and the preview JPEG may have a different aspect.
  const { ctx, w, h } = resizeCanvas(img);
  const [sw, sh] = f.imageSize || [1920, 1080];
  const s = Math.min(w / sw, h / sh);
  ctx.fillStyle = '#0c151b';
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(item.image, (w - sw * s) / 2, (h - sh * s) / 2, sw * s, sh * s);
}

function setView(view) {
  state.view = view;
  const focus = motionFocusTarget();
  const smBall = computeSmoothFollowTarget(state.index);
  const p = focus || smBall || position();
  const actorFocus = motionState.actorId !== 'ball';
  state.follow = (view !== 'full' && view !== 'orig');
  if (validPoint(p)) state.target = focus || (smBall && !actorFocus ? smBall : [p[0], p[1], Math.max(0.4, p[2] * 0.45)]);
  if (view === 'orig') {
    // Exact calibrated original camera projection (handled directly by buildOriginalViewProjMatrix + camera())
  } else if (view === 'full') {
    state.target = [35, -10, 0];
    state.yaw = -1.52;
    state.pitch = 0.72;
    state.distance = 62;
  } else if (view === 'top') {
    if (focus) state.target = focus;
    state.pitch = 1.54;
    state.yaw = -Math.PI / 2;
    state.distance = actorFocus ? 10 : 32;
  } else if (view === 'side') {
    if (focus) state.target = focus;
    state.pitch = 0.08;
    state.yaw = actorFocus ? (motionActor()?.heading || 0) + Math.PI / 2 : -Math.PI / 2;
    state.distance = actorFocus ? 7.2 : (state.data?.meta?.followDistanceM ?? 24);
  } else {
    state.pitch = actorFocus ? 0.30 : 0.42;
    state.yaw = actorFocus ? (motionActor()?.heading || 0) - 1.25 : -1.42;
    state.distance = actorFocus ? 7.2 : (state.data?.meta?.followDistanceM ?? 24);
  }
  ['follow', 'orig', 'full', 'top', 'side'].forEach(v => {
    const el = $(v + 'View');
    if (el) el.classList.toggle('active', v === view);
  });
  scheduleDraw();
}

function loadImage(f) {
  if (images.has(f.frameId)) return;
  const image = new Image();
  const item = { image, loaded: false, error: false };
  images.set(f.frameId, item);
  const complete = loaded => {
    item.loaded = loaded;
    item.error = !loaded;
    if (state.data.frames[state.requested] === f) scheduleDraw();
  };
  image.onload = () => complete(true);
  image.onerror = () => complete(false);
  image.src = `${f.image}?v=${ASSET_VER}`;
}

// Bound decoded image memory for long videos. Seek requests bypass the prefetch queue.
function preload() {
  const fs = state.data.frames;
  const from = Math.max(0, state.index - 4);
  const to = Math.min(fs.length - 1, state.index + 16);
  for (const [id, item] of images) {
    const i = state.frameIndex.get(id);
    if (i >= from && i <= to) continue;
    if (!item.loaded && !item.error) item.image.removeAttribute('src');
    images.delete(id);
  }
  for (let i = state.index + 1; i <= to; i++) loadImage(fs[i]);
  for (let i = state.index - 1; i >= from; i--) loadImage(fs[i]);
}

// Same normalized radial model as distort_norm_xy in ball3d_physics_wrapper.
function projectLens(x, y, fx, fy, cx, cy, k1 = 0) {
  const gain = 1 + k1 * (x * x + y * y);
  return [cx + fx * x * gain, cy + fy * y * gain];
}

// Project a 3D world point through the broadcast frame's calibrated camera.
function projectBroadcast(pt3, cam) {
  if (!cam?.K || !cam?.R || !cam?.C) return null;
  const dx = pt3[0] - cam.C[0], dy = pt3[1] - cam.C[1], dz = pt3[2] - cam.C[2];
  const R = cam.R, K = cam.K;
  const xc = R[0][0] * dx + R[0][1] * dy + R[0][2] * dz;
  const yc = R[1][0] * dx + R[1][1] * dy + R[1][2] * dz;
  const zc = R[2][0] * dx + R[2][1] * dy + R[2][2] * dz;
  if (zc <= 0.25) return null;
  return projectLens(xc / zc, yc / zc, K[0][0], K[1][1], K[0][2], K[1][2], cam.k1);
}

function drawBroadcastPitchLines(ctx, cam, s, ox, oy) {
  const line = (p1, p2, segs = 20) => {
    ctx.beginPath();
    let started = false;
    for (let i = 0; i <= segs; i++) {
      const t = i / segs;
      const p = [p1[0] + (p2[0] - p1[0]) * t, p1[1] + (p2[1] - p1[1]) * t, p1[2] + (p2[2] - p1[2]) * t];
      const q = projectBroadcast(p, cam);
      if (!q) { started = false; continue; }
      const x = ox + q[0] * s, y = oy + q[1] * s;
      if (started) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      started = true;
    }
    ctx.stroke();
  };
  ctx.save();
  ctx.strokeStyle = '#7dffb28c';
  ctx.lineWidth = 1.25;
  line([-52.5, -34, 0], [52.5, -34, 0]);
  line([-52.5, 34, 0], [52.5, 34, 0]);
  line([-52.5, -34, 0], [-52.5, 34, 0]);
  line([52.5, -34, 0], [52.5, 34, 0]);
  line([0, -34, 0], [0, 34, 0]);
  for (let k = 0; k < 60; k++) {
    const a = k * Math.PI / 30, b = (k + 1) * Math.PI / 30;
    line([9.15 * Math.cos(a), 9.15 * Math.sin(a), 0], [9.15 * Math.cos(b), 9.15 * Math.sin(b), 0], 1);
  }
  for (const side of [-1, 1]) {
    line([side * 52.5, -20.16, 0], [side * 36, -20.16, 0]);
    line([side * 52.5, 20.16, 0], [side * 36, 20.16, 0]);
    line([side * 36, -20.16, 0], [side * 36, 20.16, 0]);
    line([side * 52.5, -9.16, 0], [side * 47, -9.16, 0]);
    line([side * 52.5, 9.16, 0], [side * 47, 9.16, 0]);
    line([side * 47, -9.16, 0], [side * 47, 9.16, 0]);
    line([side * 52.5, -3.66, 0], [side * 52.5, -3.66, 2.44], 3);
    line([side * 52.5, 3.66, 0], [side * 52.5, 3.66, 2.44], 3);
    line([side * 52.5, -3.66, 2.44], [side * 52.5, 3.66, 2.44], 4);
  }
  ctx.restore();
}

function drawBroadcastSkeletons(ctx, cam, s, ox, oy) {
  const pls = motionPlayers();
  if (!pls.length) return;
  ctx.save();
  ctx.lineWidth = 1.4;
  for (const pl of pls) {
    const j = pl.joints;
    if (!j) continue;
    const pal = motionPalette(pl.team);
    const sel = String(pl.id) === motionState.actorId;
    for (const [a, b] of MOTION_BONES) {
      if (!validPoint(j[a]) || !validPoint(j[b])) continue;
      const qa = projectBroadcast(j[a], cam), qb = projectBroadcast(j[b], cam);
      if (!qa || !qb) continue;
      ctx.strokeStyle = sel
        ? (a.startsWith('left') || b.startsWith('left') ? '#7de0f5' : (a.startsWith('right') || b.startsWith('right') ? '#ff9f7f' : '#c6ef8a'))
        : pal.accent + 'cc';
      ctx.beginPath();
      ctx.moveTo(ox + qa[0] * s, oy + qa[1] * s);
      ctx.lineTo(ox + qb[0] * s, oy + qb[1] * s);
      ctx.stroke();
    }
  }
  ctx.restore();
}

function drawImage() {
  const { ctx, w, h } = resizeCanvas($('imageCanvas'));
  ctx.fillStyle = '#0c151b';
  ctx.fillRect(0, 0, w, h);
  const f = current();
  if (!f) return;
  const item = images.get(f.frameId);
  $('imageWait').hidden = !!item?.loaded;
  $('imageWait').textContent = item?.error ? '原始帧载入失败' : '载入原始帧…';
  if (!item?.loaded) return;

  const [sw, sh] = f.imageSize || [1920, 1080];
  const s = Math.min(w / sw, h / sh);
  const ox = (w - sw * s) / 2;
  const oy = (h - sh * s) / 2;
  ctx.drawImage(item.image, ox, oy, sw * s, sh * s);

  if ($('showPitchLines').checked) drawBroadcastPitchLines(ctx, f.camera, s, ox, oy);
  if ($('showSkeleton2d').checked) drawBroadcastSkeletons(ctx, f.camera, s, ox, oy);

  drawMotionImage(ctx, f, s, ox, oy, w, h);

  if ($('showPlayerBoxes').checked) {
    for (const player of f.players || []) {
      const b = player.box;
      if (!b) continue;
      ctx.strokeStyle = motionPalette(player.team).accent + 'a8';
      ctx.lineWidth = 1.0;
      ctx.strokeRect(ox + b[0] * s, oy + b[1] * s, (b[2] - b[0]) * s, (b[3] - b[1]) * s);
    }
  }

  const reviewed = state.mode === 'estimate' && f.ballSource && f.ballSource !== 'detector';
  const uvFocus = reviewed ? f.visualUv : (f.ball ? f.ball.uv : f.visualUv);
  if ($('showBall').checked && uvFocus) {
    const x = ox + uvFocus[0] * s;
    const y = oy + uvFocus[1] * s;
    if (f.ball && !reviewed) {
      const b = f.ball.box;
      ctx.strokeStyle = '#c6ef8a';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(ox + b[0] * s - 2, oy + b[1] * s - 2, (b[2] - b[0]) * s + 4, (b[3] - b[1]) * s + 4);
    } else {
      ctx.strokeStyle = '#e9bb78';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(x, y, 11, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.beginPath();
    ctx.arc(x, y, 11, 0, Math.PI * 2);
    ctx.strokeStyle = '#c6ef8a80';
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x, y, 1.8, 0, Math.PI * 2);
    ctx.fillStyle = '#c6ef8a';
    ctx.fill();

    // Crisp zoomed ball inset in top-right corner
    if (w > 400) {
      const size = 96, crop = 156;
      const cx = clamp(uvFocus[0] - crop / 2, 0, sw - crop);
      const cy = clamp(uvFocus[1] - crop / 2, 0, sh - crop);
      const dx = x > w / 2 ? 14 : w - size - 14, dy = 14;
      ctx.fillStyle = '#0b171fea';
      ctx.fillRect(dx - 3, dy - 3, size + 6, size + 22);
      const sx = item.image.naturalWidth / sw, sy = item.image.naturalHeight / sh;
      ctx.drawImage(item.image, cx * sx, cy * sy, crop * sx, crop * sy, dx, dy, size, size);
      if (f.ball && !reviewed) {
        const b = f.ball.box;
        ctx.strokeStyle = '#c6ef8a';
        ctx.lineWidth = 1;
        ctx.strokeRect(dx + (b[0] - cx) * size / crop, dy + (b[1] - cy) * size / crop, (b[2] - b[0]) * size / crop, (b[3] - b[1]) * size / crop);
      }
      ctx.fillStyle = '#bfd0d7';
      ctx.font = '8.5px system-ui, sans-serif';
      ctx.fillText(reviewed ? '球局部 · 画面复核' : (f.ball ? '球局部 · 同帧放大' : '漏检帧 · 目视定位'), dx + 5, dy + size + 13);
    }
  }

  const projected = resultProjection(f);
  if (projected && (!state.data.meta.visualReview || $('showBall').checked)) {
    const x = ox + projected[0] * s;
    const y = oy + projected[1] * s;
    ctx.strokeStyle = COLORS[state.mode];
    ctx.lineWidth = 1.9;
    ctx.beginPath();
    ctx.moveTo(x - 6, y); ctx.lineTo(x + 6, y);
    ctx.moveTo(x, y - 6); ctx.lineTo(x, y + 6);
    ctx.stroke();
  }
  if ($('showFitg')?.checked && Array.isArray(f.fitgReprojection)) {
    const fx = ox + f.fitgReprojection[0] * s;
    const fy = oy + f.fitgReprojection[1] * s;
    ctx.strokeStyle = COLORS.fitg;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(fx - 4.5, fy - 4.5); ctx.lineTo(fx + 4.5, fy + 4.5);
    ctx.moveTo(fx + 4.5, fy - 4.5); ctx.lineTo(fx - 4.5, fy + 4.5);
    ctx.stroke();
  }
  if ($('showNoFitg')?.checked && Array.isArray(f.noFitgReprojection)) {
    const nx = ox + f.noFitgReprojection[0] * s;
    const ny = oy + f.noFitgReprojection[1] * s;
    ctx.strokeStyle = COLORS.nofitg;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(nx, ny, 5.5, 0, Math.PI * 2);
    ctx.stroke();
  }
  if ($('showGt')?.checked && Array.isArray(f.gtReprojection)) {
    const gx = ox + f.gtReprojection[0] * s;
    const gy = oy + f.gtReprojection[1] * s;
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.6;
    ctx.strokeRect(gx - 5, gy - 5, 10, 10);
  }
}

// Interactive 3D pitch camera (or exact calibrated original camera when state.view === 'orig')
function camera(w, h) {
  if (state.view === 'orig') {
    const f = current();
    if (f?.camera?.K && f?.camera?.R && f?.camera?.C) {
      const K = f.camera.K, R = f.camera.R, C = f.camera.C;
      const imgW = (f.imageSize && f.imageSize[0]) || 1920;
      const imgH = (f.imageSize && f.imageSize[1]) || 1080;
      const scale = Math.min(w / imgW, h / imgH);
      const ox = (w - imgW * scale) * 0.5;
      const oy = (h - imgH * scale) * 0.5;
      return {
        isOrig: true,
        C, R,
        fx: K[0][0] * scale, fy: K[1][1] * scale,
        cx: ox + K[0][2] * scale, cy: oy + K[1][2] * scale,
        k1: Number(f.camera.k1 || 0),
        right: [R[0][0], R[0][1], R[0][2]],
        up: [-R[1][0], -R[1][1], -R[1][2]],
        toward: [-R[2][0], -R[2][1], -R[2][2]],
        focal: K[0][0] * scale,
        w, h,
      };
    }
  }
  const c = Math.cos(state.pitch), s = Math.sin(state.pitch), a = state.yaw;
  const toward = [c * Math.cos(a), c * Math.sin(a), s];
  return {
    isOrig: false,
    right: [-Math.sin(a), Math.cos(a), 0],
    up: [-s * Math.cos(a), -s * Math.sin(a), c],
    toward,
    focal: Math.min(w, h) * 1.28,
    w, h,
  };
}

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

function toCamera(p, c) {
  if (c.isOrig) {
    const v = [p[0] - c.C[0], p[1] - c.C[1], p[2] - c.C[2]];
    return { x: dot(v, c.R[0]), y: -dot(v, c.R[1]), z: dot(v, c.R[2]) };
  }
  const v = [p[0] - state.target[0], p[1] - state.target[1], p[2] - state.target[2]];
  return { x: dot(v, c.right), y: dot(v, c.up), z: state.distance - dot(v, c.toward) };
}

function projectCamPt(v, c) {
  if (c.isOrig) {
    const [x, y] = projectLens(v.x / v.z, -v.y / v.z, c.fx, c.fy, c.cx, c.cy, c.k1);
    return { x, y, z: v.z, scale: c.fx / v.z };
  }
  return { x: c.w / 2 + v.x * c.focal / v.z, y: c.h / 2 - v.y * c.focal / v.z, z: v.z, scale: c.focal / v.z };
}

function project(p, c) {
  const v = toCamera(p, c);
  if (v.z <= (c.isOrig ? 0.25 : 0.3)) return null;
  return projectCamPt(v, c);
}

// The Canvas fallback also needs curved pitch markings between the endpoints.
function projectedEdge(ctx, a, b, c) {
  if (c.isOrig && c.k1) {
    const x = a.x / a.z, y = a.y / a.z;
    const dx = b.x / b.z - x, dy = b.y / b.z - y;
    const steps = Math.min(128, Math.ceil(Math.hypot(dx * c.fx, dy * c.fy) / 24));
    for (let i = 1; i < steps; i++) {
      const t = i / steps;
      const v = projectCamPt({x: x + dx * t, y: y + dy * t, z: 1}, c);
      ctx.lineTo(v.x, v.y);
    }
  }
  const end = projectCamPt(b, c);
  ctx.lineTo(end.x, end.y);
}

function line3(ctx, p, q, c, color, width = 1, dash = []) {
  let a = toCamera(p, c), b = toCamera(q, c);
  const near = 0.35;
  if (a.z < near && b.z < near) return;
  if (a.z < near || b.z < near) {
    const r = (near - a.z) / (b.z - a.z);
    const cut = { x: a.x + r * (b.x - a.x), y: a.y + r * (b.y - a.y), z: near };
    if (a.z < near) a = cut; else b = cut;
  }
  const pa = projectCamPt(a, c);
  ctx.beginPath();
  ctx.moveTo(pa.x, pa.y);
  projectedEdge(ctx, a, b, c);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.stroke();
  ctx.setLineDash([]);
}

function polygon3(ctx, points, c, color) {
  const vertices = points.map(p => toCamera(p, c));
  const out = [];
  const near = 0.4;
  for (let i = 0; i < vertices.length; i++) {
    const a = vertices[i], b = vertices[(i + 1) % vertices.length];
    const ina = a.z >= near, inb = b.z >= near;
    if (ina) out.push(a);
    if (ina !== inb) {
      const t = (near - a.z) / (b.z - a.z);
      out.push({ x: a.x + t * (b.x - a.x), y: a.y + t * (b.y - a.y), z: near });
    }
  }
  if (out.length < 3) return;
  ctx.beginPath();
  const start = projectCamPt(out[0], c);
  ctx.moveTo(start.x, start.y);
  for (let i = 0; i < out.length; i++) projectedEdge(ctx, out[i], out[(i + 1) % out.length], c);
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
}

function rectLines(ctx, x1, y1, x2, y2, c, color, width = 1) {
  const p = [[x1, y1, 0], [x2, y1, 0], [x2, y2, 0], [x1, y2, 0]];
  for (let i = 0; i < 4; i++) line3(ctx, p[i], p[(i + 1) % 4], c, color, width);
}

function circle3(ctx, x, y, r, c, color, width = 1) {
  for (let i = 0; i < 80; i++) {
    const a = i * Math.PI / 40, b = (i + 1) * Math.PI / 40;
    line3(ctx, [x + r * Math.cos(a), y + r * Math.sin(a), 0.01], [x + r * Math.cos(b), y + r * Math.sin(b), 0.01], c, color, width);
  }
}

function text3(ctx, p, text, c, color, size = 10) {
  const v = project(p, c);
  if (!v || v.x < -50 || v.x > c.w + 50 || v.y < -20 || v.y > c.h + 20) return;
  ctx.fillStyle = color;
  ctx.font = `${size}px ui-monospace, monospace`;
  ctx.fillText(text, v.x, v.y);
}

function drawPitch(ctx, c) {
  polygon3(ctx, [[-75, -55, -0.02], [75, -55, -0.02], [75, 55, -0.02], [-75, 55, -0.02]], c, '#14382f');
  for (let k = 0; k < 14; k++) {
    const x = -52.5 + k * 7.5;
    polygon3(ctx, [[x, -34, 0], [x + 7.5, -34, 0], [x + 7.5, 34, 0], [x, 34, 0]], c, k % 2 ? '#214c39' : '#1c4535');
  }
  for (let x = -50; x <= 50; x += 5) line3(ctx, [x, -34, 0.005], [x, 34, 0.005], c, '#c4efb90d', 0.7);
  for (let y = -30; y <= 30; y += 5) line3(ctx, [-52.5, y, 0.005], [52.5, y, 0.005], c, '#c4efb90d', 0.7);
  const white = '#c0d7be9c';
  rectLines(ctx, -52.5, -34, 52.5, 34, c, white, 1.2);
  line3(ctx, [0, -34, 0], [0, 34, 0], c, white, 1.1);
  circle3(ctx, 0, 0, 9.15, c, white, 1.1);
  for (const side of [-1, 1]) {
    rectLines(ctx, side * 52.5, -20.16, side * 36, 20.16, c, white, 1);
    rectLines(ctx, side * 52.5, -9.16, side * 47, 9.16, c, white, 1);
    circle3(ctx, side * 41.5, 0, 0.14, c, white, 1);
    for (const y of [-3.66, 3.66]) line3(ctx, [side * 52.5, y, 0], [side * 52.5, y, 2.44], c, '#dae4d498', 1.2);
    line3(ctx, [side * 52.5, -3.66, 2.44], [side * 52.5, 3.66, 2.44], c, '#dae4d498', 1.2);
    for (let y = -3.66; y <= 3.67; y += 1.22) line3(ctx, [side * 52.5, y, 2.44], [side * 54.5, y, 0], c, '#abc8b329', 0.6);
  }
  if (!state.follow) {
    text3(ctx, [0, -38, 0], 'X / 105 m', c, '#96b2a4', 9);
    text3(ctx, [-58, 0, 0], 'Y / 68 m', c, '#96b2a4', 9);
  }
  const base = state.follow ? [Math.round(state.target[0] / 5) * 5, Math.round(state.target[1] / 5) * 5, 0] : [0, 0, 0];
  line3(ctx, base, [base[0] + 3, base[1], 0], c, '#dd9d7a9c', 1.4);
  line3(ctx, base, [base[0], base[1] + 3, 0], c, '#92b9db9c', 1.4);
  text3(ctx, [base[0] + 3.4, base[1], 0], 'X', c, '#e7b190', 10);
  text3(ctx, [base[0], base[1] + 3.5, 0], 'Y', c, '#afcfe9', 10);
}

function drawPlayer(ctx, player, c) {
  if (player.joints && motionState.enabled) {
    drawMotionPlayer(ctx, player, c);
    return;
  }
  const [x, y] = player.xy;
  const v = project([x, y, 0.85], c);
  if (!v || v.x < -80 || v.x > c.w + 80 || v.y < -120 || v.y > c.h + 120) return;
  const pal = motionPalette(player.team);
  const point = (side, z) => [x + c.right[0] * side, y + c.right[1] * side, z];
  const shadow = [];
  for (let k = 0; k < 16; k++) {
    const a = k * Math.PI / 8;
    shadow.push([x + 0.33 * Math.cos(a), y + 0.33 * Math.sin(a), 0.015]);
  }
  polygon3(ctx, shadow, c, '#07120eb0');
  const limb = (a, b, color, radius) => {
    const width = Math.max(0.8, 2 * radius * v.scale);
    line3(ctx, point(...a), point(...b), c, '#17251fe6', width + 1.4);
    line3(ctx, point(...a), point(...b), c, color, width);
  };
  ctx.save();
  ctx.lineCap = 'round';
  limb([-0.12, 0.88], [-0.14, 0.42], pal.shorts, 0.075);
  limb([-0.14, 0.42], [-0.16, 0.07], pal.socks, 0.062);
  limb([0.12, 0.88], [0.14, 0.42], pal.shorts, 0.075);
  limb([0.14, 0.42], [0.16, 0.07], pal.socks, 0.062);
  polygon3(ctx, [point(-0.23, 1.42), point(0.23, 1.42), point(0.16, 0.89), point(-0.16, 0.89)], c, pal.shirt);
  const head = project([x, y, 1.61], c);
  if (head) {
    ctx.beginPath();
    ctx.arc(head.x, head.y, Math.max(1.4, 0.13 * head.scale), 0, Math.PI * 2);
    ctx.fillStyle = '#e6c39c';
    ctx.fill();
  }
  ctx.restore();
}

function trail(ctx, c, mode, color) {
  if (current()?.ballVisible === false) return;
  const fs = state.data.frames;
  for (let i = Math.max(1, state.index - state.trailRadius + 1); i < Math.min(fs.length, state.index + state.trailRadius + 1); i++) {
    if (fs[i].cutBefore) continue;
    const a = position(fs[i - 1], mode);
    const b = position(fs[i], mode);
    if (validPoint(a) && validPoint(b)) {
      line3(ctx, a, b, c, color + (i <= state.index ? 'cf' : '38'), mode === state.mode ? 2.1 : 1.15, mode === 'raw' ? [3, 4] : []);
    }
  }
}

function marker(ctx, p, c, color, label, selected = false) {
  if (!validPoint(p)) return;
  const v = project(p, c);
  if (!v) return;
  line3(ctx, [p[0], p[1], 0], p, c, color + '90', 1.1, [3, 4]);
  const ground = project([p[0], p[1], 0.02], c);
  if (ground) {
    ctx.beginPath();
    ctx.ellipse(ground.x, ground.y, 7, 2.7, 0, 0, Math.PI * 2);
    ctx.fillStyle = color + '55';
    ctx.fill();
  }
  ctx.beginPath();
  ctx.arc(v.x, v.y, selected ? 7 : 4.2, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.shadowColor = color;
  ctx.shadowBlur = selected ? 12 : 0;
  ctx.fill();
  ctx.shadowBlur = 0;
  ctx.strokeStyle = '#0d2429';
  ctx.lineWidth = 1.5;
  ctx.stroke();
  if (selected) {
    ctx.beginPath();
    ctx.arc(v.x - 1.8, v.y - 2, 1.8, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffffa0';
    ctx.fill();
    const text = `${label} · ${fmt(p[2])} m`;
    ctx.font = '10px system-ui, sans-serif';
    const tw = ctx.measureText(text).width;
    const tx = clamp(v.x + 14, 10, c.w - tw - 20);
    const ty = clamp(v.y - 15, 62, c.h - 85);
    ctx.fillStyle = '#102027ed';
    ctx.beginPath();
    ctx.roundRect(tx - 7, ty - 14, tw + 14, 23, 5);
    ctx.fill();
    ctx.fillStyle = color;
    ctx.fillText(text, tx, ty + 1);
  }
}

function drawWorldHud() {
  const { ctx, w, h } = resizeCanvas($('worldHudCanvas'));
  ctx.clearRect(0, 0, w, h);
  const f = current();
  if (!f) return;
  const c = camera(w, h);

  if (!c.isOrig) {
    // Axis compass on pitch + optional pitch length labels in full view
    if (!state.follow) {
      text3(ctx, [0, -37.5, 0.2], 'X / 105 m', c, '#d7ead8cc', 9.5);
      text3(ctx, [-57.5, 0, 0.2], 'Y / 68 m', c, '#d7ead8cc', 9.5);
    }
    const base = state.follow ? [Math.round(state.target[0] / 5) * 5, Math.round(state.target[1] / 5) * 5, 0.04] : [0, 0, 0.04];
    line3(ctx, base, [base[0] + 3, base[1], 0.04], c, '#e8a57e9c', 1.4);
    line3(ctx, base, [base[0], base[1] + 3, 0.04], c, '#8fc0e69c', 1.4);
    text3(ctx, [base[0] + 3.3, base[1], 0.08], 'X', c, '#f2be9f', 10);
    text3(ctx, [base[0], base[1] + 3.4, 0.08], 'Y', c, '#b5d6f0', 10);
  }

  // Height ±1m sensitivity band along monocular ray
  if ($('showUncertainty')?.checked && f.uncertainty && state.mode === 'estimate') {
    const a = f.uncertainty.low, b = f.uncertainty.high;
    if (validPoint(a) && validPoint(b)) {
      line3(ctx, a, b, c, '#d5b4ff30', 12);
      line3(ctx, a, b, c, '#d5b4ffc8', 1.6, [3, 4]);
      for (const pt of [a, b]) {
        const v = project(pt, c);
        if (v) {
          ctx.beginPath();
          ctx.arc(v.x, v.y, 3.6, 0, Math.PI * 2);
          ctx.strokeStyle = '#d5b4ffd8';
          ctx.lineWidth = 1.1;
          ctx.stroke();
        }
      }
    }
  }

  // Static ground player markers when 3D motion is toggled OFF
  if ($('showPlayers').checked && !motionState.enabled) {
    const pls = f.players || [];
    for (const pl of pls) {
      if (!Array.isArray(pl.xy)) continue;
      drawPlayer(ctx, pl, c);
    }
  }

  // Selected actor floating label pill
  if ($('showPlayers').checked && motionState.actorId !== 'ball') {
    const actor = motionActor();
    if (actor) {
      const top = validPoint(actor.joints?.head) ? actor.joints.head : [...actor.xy, 1.65];
      const q = project([top[0], top[1], top[2] + 0.30], c);
      if (q) {
        const pal = motionPalette(actor.team);
        ctx.font = '10px system-ui, sans-serif';
        const text = `${actor.label} · ${actor.action || '3D 姿态'}`;
        const tw = ctx.measureText(text).width;
        const x = clamp(q.x - tw / 2, 8, c.w - tw - 8);
        const y = clamp(q.y, 58, c.h - 80);
        ctx.fillStyle = '#0b1c24ee';
        ctx.beginPath();
        ctx.roundRect(x - 6, y - 14, tw + 12, 22, 5);
        ctx.fill();
        ctx.fillStyle = pal.accent;
        ctx.fillText(text, x, y + 1);
      }
    }
  }

  // Ball floating coordinate height pills (collision-avoided)
  const p = position();
  let mainPill = null;
  if (validPoint(p)) {
    const v = project(p, c);
    if (v) mainPill = v;
  } else {
    ctx.font = '12px system-ui, sans-serif';
    ctx.fillStyle = '#bacbd0';
    ctx.textAlign = 'center';
    if (f.ballVisible !== false) ctx.fillText('原始模型无 3D 球坐标', w / 2, h / 2);
    ctx.textAlign = 'left';
  }
  const placed = [];
  const drawPill = (anchorX, anchorY, text, fg, bg, prefDx = 14, prefDy = -16) => {
    ctx.font = '9.5px system-ui, sans-serif';
    const tw = ctx.measureText(text).width;
    let tx = clamp(anchorX + prefDx, 10, c.w - tw - 20);
    let ty = clamp(anchorY + prefDy, 54, c.h - 76);
    for (let k = 0; k < 5; k++) {
      const hit = placed.find(p => Math.abs(ty - p.y) < 23 && tx < p.x + p.w + 8 && tx + tw + 8 > p.x);
      if (!hit) break;
      ty = clamp(hit.y + 25, 54, c.h - 76);
    }
    placed.push({ x: tx, y: ty, w: tw });
    ctx.fillStyle = bg;
    ctx.beginPath();
    ctx.roundRect(tx - 6, ty - 13, tw + 12, 21, 5);
    ctx.fill();
    ctx.fillStyle = fg;
    ctx.fillText(text, tx, ty + 1);
  };
  if (mainPill && c.isOrig && state.data.meta.visualReview && $('showBall').checked) {
    ctx.save();
    ctx.beginPath();
    ctx.arc(mainPill.x, mainPill.y, 10.5, 0, Math.PI * 2);
    if (f.ballObservation === 'estimated') ctx.setLineDash([3, 3]);
    ctx.strokeStyle = f.ballObservation === 'estimated' ? '#e9bb78' : '#c6ef8ac0';
    ctx.lineWidth = 1.25;
    ctx.stroke();
    ctx.restore();
  }
  if (mainPill && state.data.meta.showBallLabel !== false) {
    const col = COLORS[state.mode];
    const errStr = state.mode === 'estimate' && Number.isFinite(f.gtErrWithFitg) ? ` (err ${fmt(f.gtErrWithFitg, 2)}m)` : '';
    const text = `${resultName()} · Z=${fmt(p[2])}m${errStr}`;
    drawPill(mainPill.x, mainPill.y, text, col, '#102027ee', 14, -22);
  }
  if ($('showGt')?.checked && validPoint(f.gtXyz)) {
    const vg = project(f.gtXyz, c);
    if (vg) drawPill(vg.x, vg.y, `ISSIA-3D GT · Z=${fmt(f.gtXyz[2])}m`, '#ffffff', '#111827ee', -142, -22);
  }
  if ($('showNoFitg')?.checked && validPoint(f.noFitgXyz)) {
    const vn = project(f.noFitgXyz, c);
    if (vn) {
      const ntext = `不带 Fit-g · Z=${fmt(f.noFitgXyz[2])}m${Number.isFinite(f.gtErrNoFitg) ? ' (err ' + fmt(f.gtErrNoFitg, 2) + 'm)' : ''}`;
      drawPill(vn.x, vn.y, ntext, COLORS.nofitg, '#1d1a0cee', 14, 18);
    }
  }
  if ($('showFitg')?.checked && validPoint(f.fitgXyz)) {
    const vf = project(f.fitgXyz, c);
    if (vf) {
      const mtype = f.fitgMeta?.motionType === 'straight' ? 'roll' : 'arc';
      drawPill(vf.x, vf.y, `Fit-g (${mtype}) · Z=${fmt(f.fitgXyz[2])}m`, COLORS.fitg, '#1b140eee', -138, 18);
    }
  }

  // Local height scale ruler
  if (c.isOrig) return;
  const center = state.target;
  for (const z of [0, 1, 2, 3]) {
    const b0 = [center[0] + 3, center[1] + 2, z];
    if (z < 3) line3(ctx, b0, [b0[0], b0[1], z + 1], c, '#d4e8d675', 0.9);
    text3(ctx, [b0[0] + 0.25, b0[1], z], `${z}m`, c, '#c4deca', 8.5);
  }
}

function drawWorld() {
  if (typeof glState !== 'undefined') {
    if (glState.ready && !glState.failed) {
      drawWorldWebGL();
      drawWorldHud();
      return;
    }
    // CRITICAL: Never call getContext('2d') on #worldCanvas while WebGL2 is still initializing!
    // Once a canvas creates a 2D context, getContext('webgl2') permanently returns null.
    if (!glState.failed) return;
  }
  const hud = $('worldHudCanvas');
  if (hud) { const hctx = hud.getContext('2d'); hctx.clearRect(0, 0, hud.width, hud.height); }
  const { ctx, w, h } = resizeCanvas($('worldCanvas'));
  const bg = ctx.createLinearGradient(0, 0, 0, h);
  bg.addColorStop(0, '#10282c');
  bg.addColorStop(1, '#15362c');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  const f = current();
  if (!f) return;
  const c = camera(w, h);
  drawPitch(ctx, c);

  trail(ctx, c, state.mode, COLORS[state.mode]);
  if ($('showFitg')?.checked) trail(ctx, c, 'fitg', COLORS.fitg);
  if ($('showRaw').checked) {
    const other = state.mode === 'raw' ? 'estimate' : 'raw';
    trail(ctx, c, other, COLORS[other]);
  }

  // Highlight bounce marker subtly on pitch
  const bnc = state.data.meta.events?.bounce?.xyz;
  if (bnc && state.mode === 'estimate') {
    circle3(ctx, bnc[0], bnc[1], 0.35, c, '#e9bb7888', 1.2);
  }

  if ($('showUncertainty')?.checked && f.uncertainty && state.mode === 'estimate') {
    const a = f.uncertainty.low, b = f.uncertainty.high;
    if (validPoint(a) && validPoint(b)) {
      line3(ctx, a, b, c, '#d5b4ff28', 13);
      line3(ctx, a, b, c, '#d5b4ffb0', 1.5, [3, 4]);
      for (const pt of [a, b]) {
        const v = project(pt, c);
        if (v) {
          ctx.beginPath();
          ctx.arc(v.x, v.y, 3.5, 0, Math.PI * 2);
          ctx.strokeStyle = '#d5b4ffc0';
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      }
    }
  }

  const items = [];
  if ($('showPlayers').checked) {
    const plist = motionState.data && motionState.enabled ? motionPlayers() : (f.players || []);
    for (const pl of plist) {
      if (Array.isArray(pl.xy) && pl.xy.every(Number.isFinite)) items.push({ p: [...pl.xy, 0.85], pl });
    }
  }
  if ($('showNoFitg')?.checked && validPoint(f.noFitgXyz)) {
    const vn = project(f.noFitgXyz, c);
    if (vn) {
      const ntext = `不带 Fit-g · Z=${fmt(f.noFitgXyz[2])}m${Number.isFinite(f.gtErrNoFitg) ? ' (err ' + fmt(f.gtErrNoFitg, 2) + 'm)' : ''}`;
      ctx.font = '9.5px system-ui, sans-serif';
      const tw = ctx.measureText(ntext).width;
      const tx = clamp(vn.x + 12, 10, c.w - tw - 20);
      const ty = clamp(vn.y - 12, 62, c.h - 62);
      ctx.fillStyle = '#1d1a0ce8';
      ctx.beginPath();
      ctx.roundRect(tx - 6, ty - 13, tw + 12, 21, 5);
      ctx.fill();
      ctx.fillStyle = COLORS.nofitg;
      ctx.fillText(ntext, tx, ty + 1);
    }
  }
  if ($('showGt')?.checked && validPoint(f.gtXyz)) {
    const vg = project(f.gtXyz, c);
    if (vg) {
      const gtext = `ISSIA-3D GT · Z=${fmt(f.gtXyz[2])}m`;
      ctx.font = '9.5px system-ui, sans-serif';
      const tw = ctx.measureText(gtext).width;
      const tx = clamp(vg.x - tw - 18, 10, c.w - tw - 20);
      const ty = clamp(vg.y - 14, 42, c.h - 62);
      ctx.fillStyle = '#111827e8';
      ctx.beginPath();
      ctx.roundRect(tx - 6, ty - 13, tw + 12, 21, 5);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.fillText(gtext, tx, ty + 1);
    }
  }
  if ($('showFitg')?.checked && validPoint(f.fitgXyz)) {
    items.push({ p: f.fitgXyz, color: COLORS.fitg, label: 'Fit-g 物理' });
  }
  if ($('showRaw').checked) {
    const other = state.mode === 'raw' ? 'estimate' : 'raw';
    const q = position(f, other);
    if (validPoint(q)) items.push({ p: q, color: COLORS[other], label: resultName(other) });
  }
  const p = position();
  if (validPoint(p)) items.push({ p, color: COLORS[state.mode], label: resultName(), selected: true });

  items.sort((a, b) => toCamera(b.p, c).z - toCamera(a.p, c).z);
  for (const it of items) {
    if (it.pl) drawPlayer(ctx, it.pl, c);
    else marker(ctx, it.p, c, it.color, it.label, it.selected);
  }

  if (!validPoint(p)) {
    ctx.font = '12px system-ui, sans-serif';
    ctx.fillStyle = '#bacbd0';
    ctx.textAlign = 'center';
    if (f.ballVisible !== false) ctx.fillText('原始模型无 3D 球坐标', w / 2, h / 2);
    ctx.textAlign = 'left';
  }

  // Local height scale ruler near target
  const center = state.target;
  for (const z of [0, 1, 2, 3]) {
    const base = [center[0] + 3, center[1] + 2, z];
    if (z < 3) line3(ctx, base, [base[0], base[1], z + 1], c, '#c3dac666', 0.8);
    text3(ctx, [base[0] + 0.25, base[1], z], `${z}m`, c, '#a2beac', 8);
  }
}

function drawChart() {
  const { ctx, w, h } = resizeCanvas($('heightChart'));
  ctx.clearRect(0, 0, w, h);
  if (!state.data) return;
  const fs = state.data.frames;
  const getZ = (f, mode) => {
    if (mode === 'raw') return f.heightPrior;
    if (mode === 'fitg') return f.fitgXyz?.[2];
    if (mode === 'nofitg') return f.noFitgXyz?.[2];
    if (mode === 'nofitgev') return f.noFitgEvXyz?.[2];
    if (mode === 'gt') return f.gtXyz?.[2];
    return f.xyz?.[2];
  };
  const showFg = $('showFitg')?.checked ?? true;
  const showNf = $('showNoFitg')?.checked ?? true;
  const showNfe = $('showNoFitgEv')?.checked ?? false;
  const showGt = $('showGt')?.checked ?? true;
  const modes = ['raw'];
  if (showNf) modes.push('nofitg');
  if (showNfe) modes.push('nofitgev');
  if (showFg) modes.push('fitg');
  modes.push('estimate');
  if (showGt) modes.push('gt');
  const maximum = Math.max(2.2, Math.ceil(Math.max(...modes.map(m => state.heightMax[m] || 0)) * 2) / 2);
  const left = 26, right = w - 8, top = 10, bottom = h - 12;
  const x = i => left + (right - left) * i / Math.max(1, fs.length - 1);
  const y = z => bottom - clamp(z, 0, maximum) / maximum * (bottom - top);

  ctx.font = '8.5px ui-monospace, monospace';
  for (const z of [0, maximum / 2, maximum]) {
    ctx.strokeStyle = '#3b505b70';
    ctx.lineWidth = 0.6;
    ctx.beginPath();
    ctx.moveTo(left, y(z));
    ctx.lineTo(right, y(z));
    ctx.stroke();
    ctx.fillStyle = '#78919f';
    ctx.fillText(`${fmt(z, z % 1 ? 1 : 0)}`, 2, y(z) + 3);
  }

  for (const mode of modes) {
    ctx.beginPath();
    let previous = false;
    for (let i = 0; i < fs.length; i++) {
      const z = getZ(fs[i], mode);
      if (!Number.isFinite(z)) { previous = false; continue; }
      if (previous) ctx.lineTo(x(i), y(z)); else ctx.moveTo(x(i), y(z));
      previous = true;
    }
    const isMain = mode === state.mode;
    const isGt = mode === 'gt';
    ctx.strokeStyle = COLORS[mode] + (isGt ? 'f0' : (isMain ? 'ff' : (mode === 'nofitg' ? 'd8' : (mode === 'fitg' ? 'd8' : '78'))));
    ctx.lineWidth = isGt ? 2.2 : (isMain ? 2.2 : (mode === 'nofitg' ? 1.8 : (mode === 'fitg' ? 1.5 : 1.1)));
    ctx.setLineDash(isGt || isMain ? [] : (mode === 'nofitg' ? [6, 3] : (mode === 'fitg' ? [4, 3] : [2, 3])));
    ctx.stroke();
    ctx.setLineDash([]);
  }

  if (modes.includes('estimate')) {
    for (const k of state.data.meta.keyframes || []) {
      const i = state.frameIndex.get(k.frameId);
      if (i == null || !validPoint(fs[i].xyz)) continue;
      ctx.beginPath();
      ctx.arc(x(i), y(fs[i].xyz?.[2] ?? 0), 3.0, 0, Math.PI * 2);
      ctx.fillStyle = COLORS.estimate;
      ctx.fill();
    }
  }

  const cx = x(state.index);
  ctx.strokeStyle = '#c6ef8a';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx, 0);
  ctx.lineTo(cx, h);
  ctx.stroke();

  if (showFg) {
    const zf = getZ(current(), 'fitg');
    if (Number.isFinite(zf)) {
      ctx.beginPath();
      ctx.arc(cx, y(zf), 3.2, 0, Math.PI * 2);
      ctx.fillStyle = COLORS.fitg;
      ctx.fill();
    }
  }
  const z = getZ(current(), state.mode);
  if (Number.isFinite(z)) {
    ctx.beginPath();
    ctx.arc(cx, y(z), 3.8, 0, Math.PI * 2);
    ctx.fillStyle = COLORS[state.mode];
    ctx.fill();
  }
  const text = `${fmt(current()?.time ?? 0)}s`;
  const tx = clamp(cx + 6, 4, w - 42);
  ctx.fillStyle = '#bfd79f';
  ctx.fillText(text, tx, 9);
}

// Wire controls
$('play').addEventListener('click', togglePlay);
$('previous').addEventListener('click', () => setFrame(state.requested - 1));
$('next').addEventListener('click', () => setFrame(state.requested + 1));
$('scrubber').addEventListener('input', e => setFrame(Number(e.target.value)));
$('enableEstimate').addEventListener('change', e => setMode(e.target.checked ? 'estimate' : 'raw'));
$('speed').addEventListener('change', () => { playRemainder = 0; lastTick = performance.now(); });
for (const [id, legend] of [['showNoFitg', '.noFitgLegend'], ['showFitg', '.fitgLegend']]) {
  $(id).addEventListener('change', () => {
    document.querySelectorAll(legend).forEach(el => { el.hidden = !$(id).checked; });
  });
}
document.addEventListener('visibilitychange', () => { if (document.hidden && state.playing) setPlaying(false); });

function goFrame() {
  const n = Number($('frameInput').value);
  const i = state.data.frames.findIndex(f => f.frameId === n);
  if (i < 0) {
    notify(`请输入 ${state.data.meta.firstFrame}–${state.data.meta.lastFrame} 范围内的帧号`);
    return;
  }
  setFrame(i);
}
$('goFrame').addEventListener('click', goFrame);
$('frameInput').addEventListener('keydown', e => { if (e.key === 'Enter') goFrame(); });

for (const name of ['follow', 'orig', 'full', 'top', 'side']) {
  if ($(name + 'View')) $(name + 'View').addEventListener('click', () => setView(name));
}
if ($('peekOrigBtn')) {
  $('peekOrigBtn').addEventListener('click', () => {
    state.peekToggle = !state.peekToggle;
    syncPeekOverlay();
  });
}
$('resetView').addEventListener('click', () => setView('follow'));

for (const name of ['showBall', 'showPlayerBoxes', 'showSkeleton2d', 'showPitchLines', 'showPlayers', 'showRealTurf', 'showLiveProj', 'showGt', 'showNoFitg', 'showNoFitgEv', 'showFitg', 'showRaw']) {
  if ($(name)) $(name).addEventListener('change', scheduleDraw);
}

$('heightChart').addEventListener('click', e => {
  const r = e.currentTarget.getBoundingClientRect();
  setFrame((e.clientX - r.left - 26) / (r.width - 34) * (state.data.frames.length - 1));
});

function exitOrigToOrbit() {
  if (state.view !== 'orig') return;
  const f = current();
  if (f?.camera?.C && f?.camera?.R) {
    const C = f.camera.C, fwd = f.camera.R[2];
    const dist = fwd[2] < -0.05 ? clamp(-C[2] / fwd[2], 12, 140) : 65;
    state.target = [C[0] + dist * fwd[0], C[1] + dist * fwd[1], 0.0];
    state.yaw = Math.atan2(-fwd[1], -fwd[0]);
    state.pitch = clamp(Math.asin(clamp(-fwd[2], -0.98, 0.98)), 0.05, 1.52);
    state.distance = dist;
  }
  state.view = 'free';
  state.follow = false;
  ['follow', 'orig', 'full', 'top', 'side'].forEach(v => $(v + 'View')?.classList.remove('active'));
}

$('worldCanvas').addEventListener('pointerdown', e => {
  exitOrigToOrbit();
  drag = { x: e.clientX, y: e.clientY, yaw: state.yaw, pitch: state.pitch };
  e.currentTarget.setPointerCapture(e.pointerId);
});
$('worldCanvas').addEventListener('pointermove', e => {
  if (!drag) return;
  state.yaw = drag.yaw - (e.clientX - drag.x) * 0.008;
  state.pitch = clamp(drag.pitch + (e.clientY - drag.y) * 0.006, 0.03, 1.55);
  scheduleDraw();
});
for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) {
  $('worldCanvas').addEventListener(name, () => { drag = null; });
}
$('worldCanvas').addEventListener('wheel', e => {
  e.preventDefault();
  exitOrigToOrbit();
  state.distance = clamp(state.distance * Math.exp(e.deltaY * 0.001), 5, 200);
  scheduleDraw();
}, { passive: false });

window.addEventListener('keydown', e => {
  if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || $('helpDialog').open) return;
  if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
  else if (e.key === 'ArrowLeft') { e.preventDefault(); setFrame(state.requested - 1); }
  else if (e.key === 'ArrowRight') { e.preventDefault(); setFrame(state.requested + 1); }
  else if ((e.key === 'c' || e.key === 'C') && !e.ctrlKey && !e.metaKey && !e.altKey) {
    if (!state.peekHold) { state.peekHold = true; syncPeekOverlay(); }
  }
});
window.addEventListener('keyup', e => {
  if (e.key === 'c' || e.key === 'C') {
    if (state.peekHold) { state.peekHold = false; syncPeekOverlay(); }
  }
});
window.addEventListener('blur', () => {
  if (state.peekHold) { state.peekHold = false; syncPeekOverlay(); }
});

$('helpButton').addEventListener('click', () => { $('helpDialog').showModal(); setPlaying(false); });
$('closeHelp').addEventListener('click', () => $('helpDialog').close());
$('helpDialog').addEventListener('click', e => {
  if (e.target === $('helpDialog')) {
    const r = e.target.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) e.target.close();
  }
});

$('copyFrame').addEventListener('click', async () => {
  const f = current();
  const text = JSON.stringify({
    frameId: f.frameId,
    time_s: f.time,
    mode: state.mode,
    xyz_m: position(),
    cameraSource: sourceName(f),
    reprojectionErrorPx: f.reprojectionError,
    depthWarnings: f.depthWarnings || [],
    note: resultNote(f),
  }, null, 2);
  try {
    await navigator.clipboard.writeText(text);
    notify('当前帧 3D 坐标已复制');
  } catch {
    notify('剪贴板受限，请使用顶部“下载球坐标 JSON”');
  }
});

// Direct links work on HTTP. A standalone replay has no sibling files, so
// decode its embedded payload on demand and release the temporary download URL.
async function downloadAsset(path, suffix) {
  if (!state.data) return;
  const embedded = window.__OFFLINE_ASSETS__;
  if (path === 'scene.glb' && state.data.meta.hasGlb === false) return;
  if (embedded && !embedded[path]) { notify('离线文件缺少 ' + path); return; }
  const a = document.createElement('a');
  const url = `${path}?v=${ASSET_VER}`;
  a.download = (state.data.meta.sequenceId || 'soccer') + suffix;
  if (embedded) {
    const response = await fetch(url);
    a.href = URL.createObjectURL(await response.blob());
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
  } else {
    a.href = url;
  }
  a.click();
}

const downloads = [
  ['download', 'data.json', '.json'],
  ['downloadCsv', 'trajectory.csv', '.csv'],
  ['downloadTracksCsv', 'tracks.csv', '_tracks.csv'],
  ['downloadCamera', 'camera.json', '_camera.json'],
  ['downloadGlb', 'scene.glb', '_scene.glb'],
  ['downloadMotion', 'motion.json', '-motion.json'],
];
for (const [id, path, suffix] of downloads) {
  $(id)?.addEventListener('click', () => downloadAsset(path, suffix).catch(() => notify('下载失败 ' + path)));
}

new ResizeObserver(scheduleDraw).observe(document.querySelector('main'));
window.addEventListener('resize', scheduleDraw);

// Keep tools outside both calibrated images. A high pass can touch the top edge.
function layoutReviewPanels() {
  document.body.classList.add('review-layout');
  const video = document.querySelector('.image-stage');
  const world = document.querySelector('.world-stage');
  const row = (...selectors) => {
    const bar = document.createElement('div');
    bar.className = 'review-bar';
    for (const sel of selectors) bar.append(document.querySelector(sel));
    return bar;
  };
  video.before(row('.frame-badge', '.image-legend'));
  video.after(document.querySelector('.result-summary'));
  world.before(row('.view-buttons', '.world-caption'));
  world.after(document.querySelector('.world-controls'));
  $('showBall').parentElement.lastChild.textContent = '球心标记';
}

async function init() {
  try {
    // Acquire WebGL2 context and start loading PBR 3D assets IMMEDIATELY before any 2D draw can race!
    const worldReady = initWebGLWorld();
    const response = await fetch('data.json?v=issia3');
    if (!response.ok) throw new Error(`数据加载失败 (${response.status})`);
    const data = await response.json();
    if (!Array.isArray(data.frames) || !data.frames.length) throw new Error('轨迹数据为空');
    // The CSV retains the full numerical solve. Mask unsupported spans on all
    // viewer layers, including Fit-g alternatives, projected points and chart.
    const fs = data.frames;
    for (const [i, f] of fs.entries()) {
      state.frameIndex.set(f.frameId, i);
      if (f.ballVisible !== false) continue;
      for (const key of ['ball', 'visualUv', 'heightPrior', 'reprojection', 'reprojectionError',
        'xyz', 'rawXyz', 'noFitgXyz', 'noFitgEvXyz', 'fitgXyz', 'fitgReprojection',
        'noFitgReprojection', 'noFitgEvReprojection', 'uncertainty']) f[key] = null;
    }
    state.data = data;
    for (const [id, path] of downloads) {
      const btn = $(id);
      if (btn) btn.hidden = (path === 'scene.glb' && data.meta.hasGlb === false)
        || (!!window.__OFFLINE_ASSETS__ && !window.__OFFLINE_ASSETS__[path]);
    }
    for (const k of data.meta.keyframes || []) k.frameId ??= k.frame_id;
    const hasGt = fs.some(f => validPoint(f.gtXyz));
    $('showGt').checked = hasGt;
    document.querySelectorAll('.gtOnly').forEach(el => { el.hidden = !hasGt; });
    $('showNoFitgEv').parentElement.hidden = !fs.some(f => validPoint(f.noFitgEvXyz));
    if (hasGt) $('resultMethod').innerHTML = '逐帧 3D 误差 <span id="liveGtErr"></span>';
    state.heightMax = {};
    for (const mode of ['estimate', 'raw', 'fitg', 'nofitg', 'nofitgev', 'gt']) {
      const zs = fs.map(f => mode === 'raw' ? f.heightPrior : position(f, mode)?.[2]).filter(Number.isFinite);
      state.heightMax[mode] = zs.length ? Math.max(...zs) : null;
    }
    $('clipTitle').textContent = data.meta.title || data.meta.sequenceId || '';
    document.title = '足球场景 3D 重建 · ' + $('clipTitle').textContent;
    const fps = data.meta.fps;
    $('showPath').checked = data.meta.showPath !== false;
    const togglePath = () => {
      state.trailRadius = $('showPath').checked ? Math.round(3 * fps) : 0;
      scheduleDraw();
    };
    $('showPath').addEventListener('change', togglePath);
    togglePath();
    const duration = (fs.at(-1).frameId - fs[0].frameId + 1) / fps;
    $('statDuration').innerHTML = `${fmt(duration)}<small>s</small>`;
    $('statCameras').innerHTML = `${fs.filter(f => f.camera?.originalValid).length}<small>/ ${fs.length} 帧</small>`;
    $('statDetections').innerHTML = `${fs.filter(f => f.ball).length}<small>/ ${fs.length} 帧</small>`;
    if (data.meta.visualReview) {
      layoutReviewPanels();
      const control = $('enableEstimate').parentElement;
      control.querySelector('span').textContent = '视觉复核';
      control.title = '关闭以对比原始模型的球心与高度';
      $('enableEstimate').setAttribute('aria-label', control.title);
      $('confidenceLabel').textContent = '球心来源';
      $('detCountLabel').textContent = '可定位的球心';
      $('statDetections').innerHTML = `${data.meta.reprojectionFrameCount}<small>/ ${fs.length} 帧</small>`;
    }
    $('reprojBadge').textContent = `中位重投影 ${fmt(data.meta.medianReprojectionPx, 2)} px`;
    $('spanInfo').textContent = `${fs[0].frameId}–${fs.at(-1).frameId} · ${fs.length} 帧 · ${fps} fps`;
    $('startLabel').textContent = `${fs[0].frameId} / 0.00 s`;
    $('endLabel').textContent = `${fs.at(-1).frameId} / ${fmt(fs.at(-1).time)} s`;
    $('scrubber').max = fs.length - 1;
    $('frameInput').min = fs[0].frameId;
    $('frameInput').max = fs.at(-1).frameId;

    $('calibrationTrack').classList.toggle('dense', fs.length > 400);
    $('calibrationTrack').replaceChildren(...fs.map((f, i) => {
      const b = document.createElement('button');
      if (f.camera?.originalValid) b.className = 'trusted';
      b.title = `${f.frameId} · 原始 PnL: ${f.camera?.originalStatus} · 逐帧标定`;
      b.setAttribute('aria-label', b.title);
      b.addEventListener('click', () => setFrame(i));
      return b;
    }));

    const methods = Array.isArray(data.meta.method) ? data.meta.method : [];
    $('methodText').replaceChildren(...methods.map(s => {
      const p = document.createElement('p');
      p.textContent = s;
      return p;
    }));

    const chunks = data.meta.chunks || [];
    if (chunks.length) {
      $('chunkNav').hidden = false;
      $('chunkStart').hidden = false;
      $('chunkStart').addEventListener('click', () => setFrame(state.frameIndex.get(Number($('chunkSelect').value))));
      for (const c of chunks) {
        const t = (c.firstFrame - fs[0].frameId) / fps;
        const label = `${String(c.id).padStart(2, '0')} · ${fmt(t)} s · 帧 ${c.firstFrame}–${c.lastFrame}`;
        $('chunkSelect').add(new Option(label, c.firstFrame));
      }
      const first = chunks[0], next = chunks[1];
      const overlap = next ? (first.lastFrame - next.firstFrame + 1) / fps : 0;
      $('chunkSummary').textContent = `${chunks.length} 个片段 · 每段最长 ${fmt(Math.max(...chunks.map(c => c.lastFrame - c.firstFrame + 1)) / fps)} s · 重叠 ${fmt(overlap)} s`;
    }
    const keys = data.meta.keyframes || [];
    if (keys.length) {
      $('eventNav').hidden = false;
      $('eventSelect').add(new Option('选择事件', ''));
      for (const k of keys) $('eventSelect').add(new Option(`${k.frameId} · ${k.label}`, k.frameId));
    }
    for (const id of ['chunkSelect', 'eventSelect']) {
      $(id).addEventListener('change', e => {
        if (e.target.value !== '') setFrame(state.frameIndex.get(Number(e.target.value)));
      });
    }

    const hash = new URLSearchParams(location.hash.slice(1));
    state.mode = hash.get('mode') === 'raw' ? 'raw' : 'estimate';
    const start = hash.has('frame') ? Number(hash.get('frame')) : fs[0].frameId;
    state.index = state.requested = state.frameIndex.get(start) ?? 0;
    loadImage(current());
    await Promise.all([worldReady, setupMotion()]);
    if (glState.failed && glState.gl) throw new Error('3D 资源初始化失败');
    if (glState.anim && glState.anim.N !== fs.length) throw new Error('动画与原始帧数量不匹配');
    if (motionState.data && fs.some(f => !motionState.byFrame.has(f.frameId))) throw new Error('动作帧号与原始帧不匹配');
    state.ready = true;
    if (data.meta.defaultView) setView(data.meta.defaultView);
    setFrame(state.index);
    requestAnimationFrame(tick);

    window.viewer = {
      get state() { return { index: state.index, frame: current(), mode: state.mode, playing: state.playing, view: state.view, follow: state.follow }; },
      get data() { return state.data; },
      setFrame, seek: setFrame, setView, setMode, togglePlay, setActor: motionSetActor,
      get motion() { return { loaded: !!motionState.data, actorId: motionState.actorId, style: motionState.style, enabled: motionState.enabled, players: motionPlayers(), actor: motionActor() }; },
    };
  } catch (error) {
    console.error(error);
    $('loadingText').textContent = `${error.message}。请通过 HTTP 地址打开此页面。`;
  }
}

window.addEventListener('hashchange', () => {
  if (!state.data) return;
  const params = new URLSearchParams(location.hash.slice(1));
  const fid = params.has('frame') ? Number(params.get('frame')) : current().frameId;
  const i = state.data.frames.findIndex(f => f.frameId === fid);
  const actor = params.get('actor') || 'ball';
  if (params.has('mode')) {
    state.mode = params.get('mode') === 'raw' ? 'raw' : 'estimate';
    $('enableEstimate').checked = state.mode === 'estimate';
  }
  if (i >= 0) setFrame(i);
  if (actor === 'ball' || (motionState.data?.meta?.actors || []).some(a => String(a.id) === actor)) {
    motionSetActor(actor, { seek: false });
  }
});

init();
