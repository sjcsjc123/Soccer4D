'use strict';

const clips = [
  {
    "id": "01",
    "name": "迪马利亚破门|Di María’s finish",
    "match": "阿根廷 vs 法国|Argentina vs France",
    "yaw": -1.09,
    "dist": 19,
    "moment": 116,
    "first": 0,
    "frames": 158,
    "fps": 25.0,
    "sha256": "42be9e4d94cf616269665936279c6f6edb82a0b68dab77778a0dd6634c191518",
    "estimated": [
      77,
      78,
      111,
      119,
      120,
      131,
      132,
      152
    ]
  },
  {
    "id": "02",
    "name": "姆巴佩凌空抽射|Mbappé’s volley",
    "match": "阿根廷 vs 法国|Argentina vs France",
    "yaw": -1.2,
    "dist": 18,
    "moment": 114,
    "first": 0,
    "frames": 167,
    "fps": 25.0,
    "sha256": "4240bf65e2c46a023fa7345b9a078a01c0bb597ca68b90ef5f70174bef66abcd",
    "estimated": [
      9,
      10,
      53,
      54,
      116,
      133,
      144,
      146,
      151,
      152,
      164,
      165,
      166
    ]
  },
  {
    "id": "03",
    "name": "马丁内斯扑救|Martínez’s save",
    "match": "阿根廷 vs 法国|Argentina vs France",
    "yaw": -1.18,
    "dist": 19,
    "moment": 137,
    "first": 0,
    "frames": 192,
    "fps": 25.0,
    "sha256": "9a8254a8301c5087d53b2dec7a2755c599bf2b994ef0ce5b745a0f9a8106701a",
    "estimated": [
      137
    ]
  },
  {
    "id": "09",
    "name": "高球反击|Counterattack",
    "match": "阿根廷 vs 法国|Argentina vs France",
    "yaw": -1.16,
    "dist": 20,
    "moment": 234,
    "first": 0,
    "frames": 274,
    "fps": 25.0,
    "sha256": "32505250ba90c1643be501972f3b94e1ab7d58edeaed8c61de38d3241186e2ae",
    "estimated": [
      159,
      257,
      258,
      259,
      260,
      261,
      262,
      263,
      264,
      265,
      266
    ]
  },
  {
    "id": "10",
    "name": "中场凌空对传|Midfield volleys",
    "match": "拜仁 vs 切尔西|Bayern vs Chelsea",
    "yaw": -1.85,
    "dist": 15,
    "moment": 83,
    "first": 318033,
    "frames": 120,
    "fps": 50.0,
    "sha256": "e46f5086a06f408a70c72c9aac96c220ac6af342d3a4ef98112a004f66cf8406",
    "estimated": [
      318136
    ]
  }
];
const $ = id => document.getElementById(id);
let fps = 25;
const source = $('source'), movie = $('movie'), player = $('player');
const layout = $('layout'), camera = $('camera');
const preference = localStorage.getItem('soccer4d.lang') || navigator.language;
let lang = preference.startsWith('zh') ? 0 : 1;
const t = (s) => s.split('|')[lang] || s;
const icons = {
  demo:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M10 8l6 4-6 4Z',
  up:'M12 20V4M5 11l7-7 7 7',
  moment:'M3 6h4V3M17 3v3h4M3 18h4v3M17 21v-3h4M12 8a4 4 0 1 1 0 8 4 4 0 0 1 0-8',
  language:'M2 12h20M12 2a10 10 0 1 0 0 20 10 10 0 1 0 0-20M12 2c-6 6-6 14 0 20 6-6 6-14 0-20',
  play:'M6 3 21 12 6 21Z', pause:'M5 4h5v16H5zM14 4h5v16h-5z',
  back:'M5 5v14M19 5 9 12l10 7Z',next:'M19 5v14M5 5l10 7-10 7Z',
  reset:'M3 10a9 9 0 1 1 2 8M3 4v6h6',
  full:'M3 9V4h6M15 4h6v5M3 15v5h6M15 20h6v-5',
  exit:'M4 9h5V4M15 4v5h5M4 15h5v5M15 20v-5h5',
  split:'M8 7l-5 5 5 5m8-10 5 5-5 5'
};
function icon(name) {
  return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+icons[name]+'"/></svg>';
}
function label(el,s) {
  el.title = t(s);
  el.setAttribute('aria-label',t(s));
}
document.querySelectorAll('[data-icon]').forEach(el => el.insertAdjacentHTML('afterbegin',icon(el.dataset.icon)));
let index = 0, scene, scenePath, activeMovie, autoWipe = !matchMedia('(prefers-reduced-motion: reduce)').matches, playing = false;
let sceneFailed = false, currentFrame = 0, pendingSeek = null;
// Keep the match clock running, but avoid rasterizing an offscreen stadium.
let viewerVisible = false;
new IntersectionObserver(([entry])=>{
  viewerVisible=entry.isIntersecting;
  if (scene) scene.visible=viewerVisible;
},{rootMargin:'110px 0px'}).observe($('viewport'));
let masterUrl, starting=false;
const clip = () => clips[index];
const assets = 'assets/clips/';
const root = () => assets+clip().id;
const useMovie = () => layout.value==='wipe';
const format = f => '0:'+String(Math.floor(f/fps)).padStart(2,'0');
function updateEstimate() {
  const badge=$('estimate');
  const frame=clip().first+currentFrame;
  const notes=[];
  if (clip().estimated.includes(frame)) notes.push(t('球位为估计值|Estimated ball position'));
  if (clip().id==='02' && frame>=163) notes.push(t('门将模型缺失|Goalkeeper missing'));
  const note=notes.join(' · ');
  badge.hidden=!note;
  if (badge.textContent!==note) badge.textContent=note;
}
function integrityLabel(status,words,hash='') {
  const el=$('checksum');
  el.dataset.status=status;
  el.dataset.t=words;
  el.textContent=t(words);
  el.title=hash;
}
async function checkMotion(active) {
  const ref=clip();
  if (!crypto.subtle) {
    integrityLabel('off','当前页面无法校验动画，请使用本机链接|Use localhost to verify motion');
    return;
  }
  try {
    const digest=await crypto.subtle.digest('SHA-256',active.anim.mats.buffer);
    if (active!==scene) return;
    const actual=Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,'0')).join('');
    if (actual!==ref.sha256 || active.anim.N!==ref.frames || active.data.frames.length!==ref.frames ||
        !active.data.frames.every((f,i)=>f.frameId===ref.first+i && Math.abs(f.time-i/fps)<1e-5)) {
      setPlaying(false);
      integrityLabel('error','动画与复核记录不一致|Motion verification failed',actual);
      return;
    }
    integrityLabel('ok','动画已校验|Motion verified',actual);
  } catch {
    if (active===scene) integrityLabel('error','无法核验动画|Could not verify motion');
  }
}
function updateTitle() {
  updateEstimate();
  $('num').textContent = String(index + 1);
  $('name').textContent = t(clip().name);
  $('match').textContent = t(clip().match);
  $('clip-info').textContent = clip().frames+t(' 帧| frames')+'  ·  '+clip().fps+' fps';
  $('film').textContent = t(sceneFailed?'渲染录像|Recorded render':'WebGL · 复核版|WebGL · Revised');
  $('leftTag').textContent = t('转播原片|Broadcast');
  $('caveat').textContent = clip().id==='02' ? t('第 163–166 帧缺少门将模型。|Goalkeeper model missing in frames 163–166.') : '';
  [...$('gallery').children].forEach((card,i) => card.setAttribute('aria-pressed', i===index));
}
function showPlayState() {
  $('play').innerHTML = icon(playing?'pause':'play');
  label($('play'),playing?'暂停|Pause':'播放|Play');
}
function fullState() {
  const expanded = document.fullscreenElement || player.classList.contains('expanded');
  $('full').innerHTML = icon(expanded?'exit':'full');
  label($('full'),expanded?'退出全屏|Exit full screen':'全屏|Full screen');
}
function localize() {
  document.documentElement.lang = lang?'en':'zh-CN';
  document.querySelectorAll('[data-t]').forEach(el => el.textContent=t(el.dataset.t));
  document.querySelectorAll('[data-label]').forEach(el => label(el,el.dataset.label));
  updateTitle();
  showPlayState();
  updateAutoLabel();
  fullState();
  updateStatus();
}
$('lang').onclick = () => {
  lang = 1-lang;
  localStorage.setItem('soccer4d.lang',lang?'en':'zh');
  localize();
};
const links=[...document.querySelectorAll('nav a')];
const sections=links.map(link=>document.querySelector(link.hash));
const header=document.querySelector('header');
function updateNavigation() {
  const atEnd=window.scrollY+innerHeight>=document.documentElement.scrollHeight-2;
  const threshold=header.offsetHeight+24;
  const active=atEnd ? links.length-1 : sections.reduce((i,section,j)=>
    section.getBoundingClientRect().top<=threshold ? j : i, 0);
  links.forEach((link,i)=>{
    if (i===active && !link.hasAttribute('aria-current')) link.setAttribute('aria-current','location');
    if (i!==active) link.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll',updateNavigation,{passive:true});
window.addEventListener('resize',updateNavigation);
window.addEventListener('load',updateNavigation);
clips.forEach((c,i)=>{
  const b=document.createElement('button');
  b.className='card';
  b.innerHTML='<img alt=""><span></span>';
  b.firstChild.src=assets+'thumbs/'+c.id+'.jpg?v=masked1';
  b.lastChild.dataset.t=c.name;
  b.onclick=()=>selectClip(i);
  $('gallery').append(b);
});

const comparisonOption=layout.querySelector('[value=wipe]');
const comparisonText=comparisonOption.dataset.t;
let liveLayout;
function updateStatus() {
  const panel=$('loading');
  panel.classList.toggle('busy',!sceneFailed);
  $('screens').toggleAttribute('data-recorded',!!sceneFailed);
  for (const option of layout.options) {
    if (['duo','three'].includes(option.value)) option.disabled=!!sceneFailed;
  }
  comparisonOption.textContent=t(sceneFailed?'原片与录像|Broadcast + recording':comparisonText);
  if (sceneFailed) {
    const message={
      file:'请用浏览器访问网站以启用三维视图。|Open the site over HTTP or HTTPS for the interactive view.',
      webgl:'当前浏览器无法运行 WebGL 2。请使用支持硬件加速的浏览器。|WebGL 2 is unavailable. Try a browser with hardware acceleration.',
      assets:'三维场景加载失败，请检查演示素材和网络连接。|Could not load the 3D scene. Check the demo assets and connection.'
    };
    panel.textContent=t(message[sceneFailed]);
    if (sceneFailed!=='file') {
      const retry=document.createElement('button');
      retry.textContent=t('重试 3D|Retry 3D');
      retry.onclick=()=>{
        if (layout.value==='wipe') layout.value=liveLayout;
        scenePath=null;
        applyView();
      };
      panel.append(retry);
    }
  } else {
    panel.textContent=t('正在载入三维场景…|Loading 3D scene…');
  }
  $('error').hidden = !(source.error || (useMovie() && movie.error));
  $('error').textContent = t('视频无法打开。请检查网络连接后重试。|Video unavailable. Check your connection and try again.');
}
function loadScene() {
  const path=root()+'/reviewed';
  if (path===scenePath) return;
  releaseScene();
  scenePath=path;
  integrityLabel('loading','正在读取动画…|Loading motion…');
  sceneFailed=false;
  $('loading').hidden=false;
  updateStatus();
  const canvas=document.createElement('canvas');
  $('viewport').replaceChildren(canvas);
  function failed(error) {
    if (canvas.parentNode!==$('viewport')) return;
    scene?.destroy({loseContext:true});
    scene=null;
    if (error) console.warn('Soccer4D scene unavailable',path,error);
    sceneFailed=location.protocol==='file:'?'file':
      /WebGL|shader|program link/i.test(error?.message)?'webgl':'assets';
    liveLayout=layout.value;
    if (!useMovie()) layout.value='wipe';
    $('loading').hidden=false;
    integrityLabel('off','录像对照 · 未核验三维动画|Recorded comparison · 3D motion not verified');
    applyView();
  }
  // Browsers block fetch() of neighboring scene files from a file URL.
  if (location.protocol==='file:') return queueMicrotask(()=>failed());
  try {
    scene=new SoccerScene3D(canvas,{
      web3dDir:path, ledUrl:clip().id==='10'?'':assets+'stadium/lusail_led.png',
      fps, mood:1, standsUrl:assets+'stadium/stands.png', defaultCam:{target:[0,0,1],yaw:clip().yaw,pitch:.32,dist:clip().dist},
      onReady() {
        if (scenePath!==path) return;
        scene.visible=viewerVisible;
        checkMotion(scene);
        $('loading').hidden=true;
        scene.setFrame(currentFrame);
        resumeWhenReady();
      },
      onInteract(mode) { camera.value=mode; },
      onError:failed
    });
    scene.setFrame(currentFrame);
    if (camera.value!=='follow') selectCamera();
  } catch (error) { queueMicrotask(()=>failed(error)); }
}
function releaseScene() {
  scene?.destroy({loseContext:true});
  scene=null;
  scenePath=null;
}
function selectCamera() {
  if (!scene) return;
  if (camera.value!=='close') return scene.setViewMode(camera.value);
  scene.setViewMode('follow');
  Object.assign(scene.cam, {yaw:clip().id==='10' ? .2 : clip().yaw, pitch:.30, dist:4.6});
}
camera.onchange=selectCamera;
$('reset').onclick=()=>{
  camera.value='follow';
  if (sceneFailed) { scenePath=null; applyView(); }
  else scene?.setViewMode('reset');
};

// The broadcast is the sole clock. Only load a second decoder for video comparisons.
function reflectFrame(frame) {
  currentFrame=Math.max(0,Math.min(clip().frames-1,frame));
  updateEstimate();
  $('seek').value=currentFrame;
  $('seek').style.setProperty('--pct',100*currentFrame/(clip().frames-1)+'%');
  $('time').textContent=format(currentFrame)+' / '+format(clip().frames);
  const start=clip().first;
  $('counter').textContent='F '+(start+currentFrame)+' / '+(start+clip().frames-1);
  scene?.setFrame(currentFrame);
}
function syncMovie(force=false) {
  if (!useMovie() || !movie.readyState || !activeMovie || pendingSeek!==null) return;
  const drift=source.currentTime-movie.currentTime;
  const speed=Number($('rate').value);
  if ((force && Math.abs(drift)>.001) || Math.abs(drift)>.085) {
    if (!movie.seeking || force) movie.currentTime=source.currentTime;
    movie.playbackRate=speed;
  } else {
    const correction=Math.abs(drift)>.018?Math.sign(drift)*.06:0;
    if (Math.abs(movie.playbackRate-speed*(1+correction))>.001) movie.playbackRate=speed*(1+correction);
  }
}
function hold() {
  // Preserve intent across loads, seeks and stalls. Never chase a moving decoder with repeated seeks.
  source.pause();
  movie.pause();
}
function resumeWhenReady() {
  if (!playing || starting || source.seeking || source.readyState<2 || pendingSeek!==null) return;
  if (!scene?.ready && !sceneFailed) return;
  if (useMovie()) {
    if (movie.seeking || movie.readyState<2) return;
    if (Math.abs(source.currentTime-movie.currentTime)>.04) {
      hold();
      syncMovie(true);
      return;
    }
  }
  if (!source.paused && (!useMovie() || !movie.paused)) return;
  starting=true;
  const starts=[source.play()];
  if (useMovie()) starts.push(movie.play());
  Promise.all(starts).catch(e=>{
    if (e.name!=='AbortError') { setPlaying(false); updateStatus(); }
  }).finally(()=>{ starting=false; });
}
function setPlaying(value) {
  playing=value;
  if (value) resumeWhenReady();
  else {
    hold();
    if (!source.seeking && source.readyState>=2 && pendingSeek===null) reflectFrame(Math.floor(source.currentTime*fps+1e-4));
    syncMovie(true);
  }
  showPlayState();
}
function seek(frame) {
  hold();
  reflectFrame(frame);
  if (!source.readyState) { pendingSeek=currentFrame; return; }
  source.currentTime=(currentFrame+.1)/fps;
  syncMovie(true);
}
$('moment').onclick=()=>{ setPlaying(false); seek(clip().moment); };
function stepBy(delta) {
  if (playing) setPlaying(false);
  const target=currentFrame+delta;
  if (target>=0 && target<clip().frames) seek(target);
}
$('play').onclick=()=>setPlaying(!playing);
$('prev').onclick=()=>stepBy(-1);
$('next').onclick=()=>stepBy(1);
$('seek').oninput=()=>seek(Number($('seek').value));
function applyRate() {
  const speed=Number($('rate').value);
  for (const video of [source,movie]) {
    video.defaultPlaybackRate=speed;
    video.playbackRate=speed;
  }
}
$('rate').onchange=()=>{ applyRate(); syncMovie(true); };
source.onloadedmetadata=()=>{
  if (pendingSeek!==null) {
    const frame=pendingSeek;
    pendingSeek=null;
    seek(frame);
  }
};
source.oncanplay=movie.oncanplay=resumeWhenReady;
// Loop only while playing. Native looping can wrap a paused seek on the final frame.
source.onended=()=>{ if (playing) seek(0); };
source.onseeking=()=>{
  if (playing && useMovie() && !source.paused) hold();
};
source.onseeked=()=>{
  reflectFrame(Math.floor(source.currentTime*fps+1e-4));
  syncMovie(true);
  resumeWhenReady();
};
movie.onloadedmetadata=()=>syncMovie(true);
movie.onseeked=resumeWhenReady;
source.onerror=movie.onerror=updateStatus;
source.onclick=movie.onclick=$('play').onclick;
let wipeTime=1.2;
let lastTick;
function updatePlayback(now) {
  const dt=lastTick==null ? 0 : Math.min(.1,Math.max(0,(now-lastTick)/1000));
  lastTick=now;
  if (playing && (source.paused || (useMovie() && movie.paused))) resumeWhenReady();
  if (playing && !source.paused && !source.seeking && source.readyState>=2) {
    const frame=Math.floor(source.currentTime*fps+1e-4);
    if (frame!==currentFrame) {
      reflectFrame(frame);
      // We are already in the animation callback. Avoid an extra refresh of latency.
      scene?.present();
      if (useMovie() && !movie.ended && (movie.paused || movie.readyState<2 || Math.abs(movie.currentTime-source.currentTime)>.055)) {
        hold();
        syncMovie(true);
      } else syncMovie();
    }
    if (!sceneFailed && autoWipe && useMovie() && !movie.paused && !movie.seeking) {
      wipeTime=(wipeTime+dt)%4.8;
      setWipe(wipePosition(wipeTime));
    }
  }
  requestAnimationFrame(updatePlayback);
}
// The wipe clock is independent of the clip duration,
// so crossing the loop boundary never jumps the handle back to an edge.
function wipePosition(seconds) {
  const phase=(seconds%4.8)/4.8;
  const tri=2*Math.min(phase,1-phase);
  const u=Math.max(0,Math.min(1,(tri-.08)/.84));
  return 50-50*Math.cos(Math.PI*u);
}
// Fade a label before the moving divider starts clipping its text.
let panelWidth=0, leftRoom=0, rightRoom=0;
function labelOpacity(percent) {
  const edge=panelWidth*percent/100;
  const style=$('comparison').style;
  const fade=room=>Math.min(1,Math.max(0,room/22));
  style.setProperty('--left-label',fade(edge-leftRoom));
  style.setProperty('--right-label',fade(panelWidth-edge-rightRoom));
}
const labelObserver=new ResizeObserver(()=>{
  panelWidth=$('comparison').clientWidth;
  leftRoom=$('leftTag').offsetWidth+17;
  rightRoom=$('film').offsetWidth+17;
  labelOpacity(+$('wipe').value);
});
['comparison','leftTag','film'].forEach(id=>labelObserver.observe($(id)));
function setWipe(percent) {
  const style=$('comparison').style;
  $('wipe').value=percent;
  style.setProperty('--cut',percent+'%');
  labelOpacity(percent);
  style.setProperty('--grip',Math.min(1,Math.min(percent,100-percent)/4));
}
function updateAutoLabel() {
  const btn=$('auto');
  btn.setAttribute('aria-pressed',autoWipe);
  btn.firstElementChild.textContent=t(autoWipe?'自动扫幕 · 开|Auto wipe · On':'自动扫幕 · 关|Auto wipe · Off');
  label(btn,autoWipe?'关闭自动扫幕|Disable auto wipe':'开启自动扫幕|Enable auto wipe');
}
function setAuto(value) {
  if (value && !autoWipe) {
    // Resume in the same direction from the user's chosen position.
    const u=Math.acos(1-Number($('wipe').value)/50)/Math.PI;
    const seconds=2.4*(.08+.84*u);
    wipeTime=wipeTime>2.4 ? 4.8-seconds : seconds;
  }
  autoWipe=value;
  updateAutoLabel();
}
$('auto').onclick=()=>setAuto(!autoWipe);
$('wipe').onpointerdown=()=>setAuto(false);
$('wipe').oninput=()=>{ setAuto(false); setWipe(+$('wipe').value); };
$('wipe').onkeydown=e=>{
  if (!['ArrowRight','ArrowLeft'].includes(e.key)) return;
  e.preventDefault();
  setAuto(false);
  $('wipe').value=Number($('wipe').value)+(e.key==='ArrowRight'?1:-1)*(e.shiftKey?10:1);
  setWipe(+$('wipe').value);
};

function applyView() {
  hold();
  const url=root()+'/videos/source.mp4?v=masked1';
  if (url!==masterUrl) {
    masterUrl=url;
    pendingSeek=currentFrame;
    source.src=url;
    source.load();
  }
  updateEstimate();
  $('screens').dataset.layout=layout.value;
  // A failed live view switches to a synchronized pair of recordings.
  loadScene();
  scene?.setFrame(currentFrame);
  if (useMovie()) {
    const url=root()+'/videos/reviewed.mp4';
    if (activeMovie!==url) {
      activeMovie=url;
      movie.src=url;
      movie.load();
    } else {
      syncMovie(true);
      resumeWhenReady();
    }
  } else {
    setWipe(50);
  }
  updateTitle();
  updateStatus();
  resumeWhenReady();
}
layout.onchange=()=>{
  if (useMovie() && autoWipe) setWipe(wipePosition(wipeTime));
  applyView();
};
function selectClip(i) {
  releaseScene();
  movie.pause();
  movie.removeAttribute('src');
  movie.load();
  activeMovie=null;
  index=i;
  fps=clip().fps || 25;
  wipeTime=1.2;
  setWipe(50);
  $('seek').max=clip().frames-1;
  reflectFrame(0);
  masterUrl=null;
  playing=false;
  applyView();
  setPlaying(true);
}
$('full').onclick=async()=>{
  if (document.fullscreenElement) return document.exitFullscreen();
  if (player.classList.contains('expanded')) player.classList.remove('expanded');
  else {
    try { await player.requestFullscreen(); }
    catch { player.classList.add('expanded'); }
  }
  fullState();
};
document.addEventListener('fullscreenchange',fullState);
player.onkeydown=e=>{
  if (e.key==='Escape') { player.classList.remove('expanded'); fullState(); }
  if (e.target!==player) return;
  if (e.key===' ') setPlaying(!playing);
  else if (e.key==='ArrowLeft') stepBy(-1);
  else if (e.key==='ArrowRight') stepBy(1);
  else return;
  e.preventDefault();
};
// Stable review links use zero-based offsets within each clip, independent of source timecode.
const params=new URLSearchParams(location.search);
const sceneParam=String(params.get('scene') || '1');
const requested=clips[Number(sceneParam)-1]?.id || sceneParam.padStart(2,'0');
const view=params.get('view');
if ([...layout.options].some(o=>o.value===view)) layout.value=view;
applyRate();
selectClip(Math.max(0,clips.findIndex(c=>c.id===requested)));
if (['orig','follow','close','top','orbit'].includes(params.get('camera'))) {
  camera.value=params.get('camera');
  camera.onchange();
}
if (params.has('frame') && Number.isInteger(Number(params.get('frame')))) {
  setPlaying(false);
  seek(Number(params.get('frame')));
}
if (params.has('cut') && Number.isFinite(Number(params.get('cut')))) {
  setAuto(false);
  setWipe(Math.min(100,Math.max(0,Number(params.get('cut')))));
}
localize();
requestAnimationFrame(updatePlayback);
