'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const buttons = selector => [...document.querySelectorAll(selector)];
  const field = $('field'), seek = $('seek'), chart = $('chart');
  const pitch = createPitch(field);
  const fps = 50, last = samples.length - 1;
  const events = buttons('[data-frame]'), cameras = buttons('[data-view]');
  let language = 'en', playing = false, loop = true, trails = true;
  let frame = 34, start = 0, baseFrame = 0, raf = 0, view = 'reverse';

  const coords = samples.map(([ball], n) => [25 + 270*n/last, 73 - 32*ball[2]]);
  const shape = 'M' + coords.map(p => p.join(',')).join(' L');
  $('curve').setAttribute('d',shape);
  $('area').setAttribute('d',shape + ' V73 H25 Z');

  function render(n) {
    frame = Math.max(0,Math.min(last,Math.round(n)));
    pitch.show(frame,language);
    seek.value = frame;
    seek.style.setProperty('--pct',100*frame/last+'%');
    const id = String(frame+62).padStart(3,'0');
    $('frame-hud').textContent = 'F 318'+id+' / 318104';
    const time = (frame/fps).toFixed(2)+' / '+(last/fps).toFixed(2)+' s';
    $('time').textContent = time;
    seek.setAttribute('aria-valuetext',id+' · '+time);
    $('height').textContent = samples[frame][0][2].toFixed(2)+' m';
    const [x,y] = coords[frame];
    $('guide').setAttribute('d','M'+x+','+y+'V73');
    $('dot').setAttribute('cx',x);
    $('dot').setAttribute('cy',y);
    events.forEach(el => el.setAttribute('aria-pressed',Number(el.dataset.frame)===frame));
  }

  function label(el,text) {
    el.title=text.split('|')[language==='zh'?1:0];
    el.setAttribute('aria-label',el.title);
  }
  function playState() {
    label($('play'),playing?'Pause|暂停':'Play|播放');
    $('play-icon').setAttribute('d',playing?'M6 5h3.5v14H6zM14.5 5H18v14h-3.5z':'M7 4 20 12 7 20Z');
  }
  function pause() {
    playing=false; cancelAnimationFrame(raf); playState();
  }
  function tick(now) {
    if (!playing) return;
    const n = baseFrame + Math.floor(Math.max(0,now-start)*fps*Number($('speed').value)/1000);
    if (n>last && !loop) { render(last); pause(); return; }
    const next = n%samples.length;
    if (next!==frame) render(next);
    raf=requestAnimationFrame(tick);
  }
  function rebase() {
    start=performance.now(); baseFrame=frame;
  }
  function toggle() {
    if (playing) return pause();
    if (frame===last) render(0);
    playing=true; playState(); rebase(); raf=requestAnimationFrame(tick);
  }
  function go(n) { pause(); render(n); }
  $('play').onclick=toggle;
  $('speed').onchange=rebase;
  $('prev').onclick=()=>go(frame-1);
  $('next').onclick=()=>go(frame+1);
  seek.oninput=()=>go(Number(seek.value));
  events.forEach(el => el.onclick=()=>go(Number(el.dataset.frame)));
  $('loop').onclick=()=>{loop=!loop; $('loop').setAttribute('aria-pressed',loop);};
  $('trail').onclick=()=>{trails=!trails; $('trail').setAttribute('aria-pressed',trails);pitch.trails(trails);};
  document.addEventListener('visibilitychange',()=>{ if (document.hidden) pause(); });

  function atChart(event) {
    const box=chart.getBoundingClientRect();
    go(((event.clientX-box.left)*304/box.width-25)/270*last);
  }
  chart.onpointerdown=e=>{chart.setPointerCapture(e.pointerId);atChart(e);};
  chart.onpointermove=e=>{if(chart.hasPointerCapture(e.pointerId)) atChart(e);};

  function markCamera(key) {
    cameras.forEach(el=>el.setAttribute('aria-pressed',el.dataset.view===key));
  }
  function setCamera(key) {
    view=key; pitch.view(key); markCamera(key);
  }
  cameras.forEach(el=>el.onclick=()=>setCamera(el.dataset.view));
  $('reset').onclick=()=>setCamera(view);
  let pointer;
  field.onpointerdown=e=>{
    if (!e.isPrimary || e.button!==0) return;
    field.setPointerCapture(e.pointerId);
    pointer=[e.clientX,e.clientY];
  };
  field.onpointermove=e=>{
    if (!field.hasPointerCapture(e.pointerId) || !pointer) return;
    pitch.orbit((e.clientX-pointer[0])*.32,(e.clientY-pointer[1])*.24);
    pointer=[e.clientX,e.clientY]; markCamera('');
  };
  field.onlostpointercapture=()=>{pointer=null;};
  field.addEventListener('wheel',e=>{
    if (e.ctrlKey || e.metaKey) return;
    e.preventDefault(); pitch.zoom(-e.deltaY*.0012);
  },{passive:false});
  field.onkeydown=e=>{
    const delta={ArrowLeft:[-5,0],ArrowRight:[5,0],ArrowUp:[0,4],ArrowDown:[0,-4]}[e.key];
    if (delta) { pitch.orbit(...delta); markCamera(''); }
    else if (e.key==='+' || e.key==='=') pitch.zoom(.1);
    else if (e.key==='-') pitch.zoom(-.1);
    else if (e.key===' ') toggle();
    else return;
    e.preventDefault();
  };
  const wrap=$('experience');
  function fullLabel() {
    const full=document.fullscreenElement || wrap.classList.contains('expanded');
    label($('fullscreen'),full?'Exit full screen|退出全屏':'Full screen|全屏');
  }
  $('fullscreen').onclick=async()=>{
    if (document.fullscreenElement) await document.exitFullscreen();
    else if (wrap.classList.contains('expanded')) wrap.classList.remove('expanded');
    else {
      try { await wrap.requestFullscreen(); }
      catch { wrap.classList.add('expanded'); }
    }
    fullLabel();
  };
  document.addEventListener('fullscreenchange',fullLabel);
  document.addEventListener('keydown',e=>{
    if (e.key==='Escape') { wrap.classList.remove('expanded'); fullLabel(); }
  });

  function translate(lang) {
    language=lang;
    document.documentElement.lang=lang==='zh'?'zh-CN':'en';
    buttons('[data-zh]').forEach(el=>{
      el.dataset.en ??= el.textContent;
      el.textContent=el.dataset[lang];
    });
    buttons('[data-label]').forEach(el=>label(el,el.dataset.label));
    $('lang').querySelector('span').textContent=lang==='zh'?'EN':'中文';
    label($('lang'),'切换至中文|Switch to English');
    label(seek,'Playback frame|播放帧');
    label($('speed'),'Playback speed|播放速度');
    label(field,'Drag to orbit · Scroll to zoom · Arrow keys to rotate|拖动旋转 · 滚轮缩放 · 方向键调整视角');
    label(chart,'Seek by ball height|沿球高曲线定位画面');
    playState(); fullLabel(); render(frame);
  }
  $('lang').onclick=()=>{
    translate(language==='zh'?'en':'zh');
    try {localStorage.setItem('soccer4d.lang',language);} catch {}
  };
  const params=new URLSearchParams(location.search);
  if (params.has('frame') && /^\d+$/.test(params.get('frame'))) frame=Number(params.get('frame'))-62;
  if (cameras.some(b=>b.dataset.view===params.get('camera'))) setCamera(params.get('camera'));
  let preferred;
  try {preferred=localStorage.getItem('soccer4d.lang');} catch {}
  const locale=params.get('lang')||preferred||navigator.language;
  translate(locale.startsWith('zh')?'zh':'en');
})();
