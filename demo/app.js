'use strict';

const clips = [
  { id:'clip2_arg_goal', name:'迪马利亚破门|Di María’s finish', frames:158, yaw:-1.09, dist:19, revised:true },
  { id:'wc22_mbappe_volley', name:'姆巴佩凌空抽射|Mbappé’s volley', frames:167, yaw:-1.2, dist:18, revised:true },
  { id:'wc22_martinez_save', name:'马丁内斯扑救|Martínez’s save', frames:192, yaw:-1.18, dist:19, revised:true },
  { id:'clip3_ucl_s0043', name:'门将组织进攻|Goalkeeper build-up', frames:200, yaw:-1.87, dist:21, revised:true },
  { id:'ucl_s0077_attack', name:'边路短传|Wide passing', frames:200, yaw:-1.88, dist:19, revised:true },
  { id:'ucl_s0074_counter', name:'后场转移|Switching play', frames:180, yaw:-1.78, dist:19, revised:true }
];
const versions = {
  reviewed: 'WebGL · 复核版|WebGL · Revised',
  style3_webgl: 'WebGL · 初版|WebGL · Original',
  style5_blender_v1: 'Blender · 棚拍|Blender · Studio',
  style6_blender_raytrace: 'Blender · 光追|Blender · Cycles'
};
const steps = [
  ['pipeline_flow','重建流程|Reconstruction','从转播画面提取球、球员和场地信息，在同一个三维坐标系中对齐。|Detect the ball, players and field, then align them in one 3D coordinate system.'],
  ['camera_calib','相机标定|Camera calibration','用球场线条和交点估计焦距、姿态与位置，随镜头移动逐帧更新。|Use pitch lines and intersections to estimate focal length and camera pose as the shot moves.'],
  ['ball_physics','球路求解|Ball flight','结合可见球心、触球时刻、重力与落地反弹，估计球在每一帧的高度。|Combine ball observations and touches with gravity and bounces to estimate height in each frame.'],
  ['uv_appearance','球员外观|Player appearance','将球衣纹理和背号映射到人体网格上，沿用已求解的关节动作。|Map kits and shirt numbers to the mesh while keeping the estimated joint rotations.']
];
const $ = id => document.getElementById(id);
const fps = 25;
const moments = [116,114,137,55,109,149];
const source = $('source'), movie = $('movie'), player = $('player');
const layout = $('layout'), version = $('version'), camera = $('camera');
let lang = localStorage.getItem('soccer4d.lang') === 'en' ? 1 : 0;
const t = (s) => s.split('|')[lang] || s;
const icons = {
  moment:'M3 6h4V3M17 3v3h4M3 18h4v3M17 21v-3h4M12 8a4 4 0 1 1 0 8 4 4 0 0 1 0-8',
  language:'M2 12h20M12 2a10 10 0 1 0 0 20 10 10 0 1 0 0-20M12 2c-6 6-6 14 0 20 6-6 6-14 0-20',
  play:'M6 3 21 12 6 21Z', pause:'M5 4h5v16H5zM14 4h5v16h-5z',
  back:'M5 5v14M19 5 9 12l10 7Z',next:'M19 5v14M5 5l10 7-10 7Z',
  reset:'M3 10a9 9 0 1 1 2 8M3 4v6h6',
  full:'M3 9V4h6M15 4h6v5M3 15v5h6M15 20h6v-5',
  exit:'M4 9h5V4M15 4v5h5M4 15h5v5M15 20v-5h5',
  copy:'M9 9h12v12H9zM5 15H3V3h12v2',split:'M8 7l-5 5 5 5m8-10 5 5-5 5'
};
function icon(name) {
  return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+icons[name]+'"/></svg>';
}
function label(el,s) {
  el.title = t(s);
  el.setAttribute('aria-label',t(s));
}
document.querySelectorAll('[data-icon]').forEach(el => el.insertAdjacentHTML('afterbegin',icon(el.dataset.icon)));
let index = 0, step = 0, scene, scenePath, activeMovie, autoWipe = !matchMedia('(prefers-reduced-motion: reduce)').matches, playing = false;
let sceneFailed = false, currentFrame = 0, pendingSeek = null;
let masterUrl, starting=false, preferredRenderer;
const clip = () => clips[index];
const root = () => 'assets/clips/'+clip().id;
const useMovie = () => ['wipe','revision'].includes(layout.value);
const nameFor = key => key === 'style3_webgl' && !clip().revised ? 'WebGL' : versions[key];
const format = f => '0:'+String(Math.floor(f/fps)).padStart(2,'0');
function updateEstimate() {
  const badge=$('estimate');
  const frame=(reviewIndex[clip().id]?.first || 0)+currentFrame;
  const note=version.value==='reviewed' && reviewIndex[clip().id]?.estimates.find(([a,b])=>frame>=a && frame<=b);
  badge.hidden=!note;
  if (note && badge.textContent!==t(note[2])) badge.textContent=t(note[2]);
}
function integrityLabel(status,words,hash='') {
  const el=$('checksum');
  el.dataset.status=status;
  el.dataset.t=words;
  el.textContent=t(words);
  el.title=hash;
}
async function checkMotion(active) {
  if (version.value!=='reviewed') {
    integrityLabel('base','当前使用初版动作|Original animation selected');
    return;
  }
  const ref=reviewIndex[clip().id];
  if (!ref || !crypto.subtle) {
    integrityLabel('off','当前页面无法校验动画，请使用本机链接|Use localhost to verify motion');
    return;
  }
  try {
    const digest=await crypto.subtle.digest('SHA-256',active.anim.mats.buffer);
    if (active!==scene) return;
    const actual=Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,'0')).join('');
    if (actual!==ref.sha256 || active.anim.N!==clip().frames ||
        !active.data.frames.every((f,i)=>f.frameId===ref.first+i && Math.abs(f.time-i/fps)<1e-5)) {
      setPlaying(false);
      integrityLabel('error','动画与复核记录不一致|Motion verification failed',actual);
      return;
    }
    const tag=actual.slice(0,12);
    integrityLabel('ok','动画已核验 · SHA256 '+tag+'|Motion verified · SHA256 '+tag,actual);
  } catch {
    if (active===scene) integrityLabel('error','无法核验动画|Could not verify motion');
  }
}
function updateTitle() {
  updateEstimate();
  $('num').textContent = String(index+1).padStart(2,'0');
  $('name').textContent = t(clip().name);
  $('match').textContent = t(index<3 ? '阿根廷 vs 法国|Argentina vs France' : '曼城 vs 那不勒斯|Man City vs Napoli');
  $('film').textContent = t(nameFor(version.value))+(sceneFailed?t(' · 录像| · Recording'):'');
  $('leftTag').textContent = t(layout.value==='revision' ? versions.style3_webgl : '转播原片|Broadcast');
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
  $('diagram').alt = t(steps[step][1]);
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
function selectStep(i) {
  step=i;
  $('diagram').src='assets/principles/principle_'+steps[i][0]+'.gif';
  $('diagram').alt=t(steps[i][1]);
  [...$('steps').children].forEach((b,j) => b.setAttribute('aria-pressed',i===j));
}
steps.forEach(([,title,desc],i) => {
  const b = document.createElement('button');
  b.className='step';
  b.innerHTML='<strong></strong><span></span>';
  b.firstChild.dataset.t=title;
  b.lastChild.dataset.t=desc;
  b.onclick=()=>selectStep(i);
  $('steps').append(b);
});
function card(group, file, title, action) {
  const b = document.createElement('button');
  b.className='card';
  b.innerHTML='<img alt=""><span></span>';
  b.firstChild.src='assets/clips/thumbs/'+file+'.jpg';
  b.lastChild.dataset.t=title;
  b.onclick=action;
  $(group).append(b);
}
clips.forEach((c,i)=>card('gallery',c.id,c.name,()=>selectClip(i)));
Object.keys(versions).slice(1).forEach(key=>card('styles',key,key==='style3_webgl'?'WebGL':versions[key],()=>{
  layout.value='wipe';
  preferredRenderer=key;
  selectClip(0,key);
  player.scrollIntoView({block:'center'});
}));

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
      file:'在项目根目录运行 python demo/serve.py --local 启动交互预览。|Run python demo/serve.py --local from the project root for interactive 3D.',
      webgl:'当前浏览器无法运行 WebGL 2。请使用支持硬件加速的浏览器。|WebGL 2 is unavailable. Try a browser with hardware acceleration.',
      assets:'三维场景加载失败，请检查演示素材和网络连接。|Could not load the 3D scene. Check the demo assets and connection.'
    };
    panel.textContent=t(message[sceneFailed]);
    if (sceneFailed!=='file') {
      const retry=document.createElement('button');
      retry.textContent=t('重试 3D|Retry 3D');
      retry.onclick=()=>{
        if (layout.value==='wipe' && !version.value.includes('blender')) layout.value=liveLayout;
        scenePath=null;
        applyView();
      };
      panel.append(retry);
    }
  } else {
    panel.textContent=t('正在载入三维场景…|Loading 3D scene…');
  }
  $('error').hidden = !(source.error || (useMovie() && movie.error));
  $('error').textContent = t('视频无法打开。请检查演示素材，并通过 serve.py 访问。|Video unavailable. Check the demo assets and use serve.py.');
}
function loadScene() {
  const path=root()+'/'+(version.value==='reviewed'?'reviewed':'web3d');
  if (path===scenePath) return;
  // Retain the user's orbit when comparing consecutive solutions of the same shot.
  const pose=scene?.ready ? {...scene.cam, target:[...scene.cam.target]} : null;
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
      web3dDir:path, ledUrl:'assets/clips/stadium/'+(index<3?'lusail':'ucl')+'_led.png',
      fps, mood:1, standsUrl:'assets/clips/stadium/stands.png', defaultCam:{target:[0,0,1],yaw:clip().yaw,pitch:.32,dist:clip().dist},
      onReady() {
        if (scenePath!==path) return;
        checkMotion(scene);
        $('loading').hidden=true;
        scene.setFrame(currentFrame);
        resumeWhenReady();
      },
      onInteract(mode) { camera.value=mode; },
      onError:failed
    });
    scene.setFrame(currentFrame);
    if (camera.value!=='follow') scene.setViewMode(camera.value);
    if (pose) scene.cam=pose;
  } catch (error) { queueMicrotask(()=>failed(error)); }
}
function releaseScene() {
  scene?.destroy({loseContext:true});
  scene=null;
  scenePath=null;
}
camera.onchange=()=>scene?.setViewMode(camera.value);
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
  const start=reviewIndex[clip().id]?.first || 0;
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
  // Resume both decoders from the same loop boundary after inspecting the end.
  if (source.paused && source.currentTime===source.duration && source.duration>0) {
    seek(0);
    return;
  }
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
    if (!source.seeking && source.readyState>=2 && pendingSeek===null) {
      reflectFrame(Math.floor(source.currentTime*fps+1e-4));
      if (currentFrame===clip().frames-1 && source.currentTime<source.duration) seek(currentFrame);
    }
    syncMovie(true);
  }
  showPlayState();
}
function seek(frame) {
  hold();
  reflectFrame(frame);
  if (!source.readyState) { pendingSeek=currentFrame; return; }
  // Some B-frame streams present the last sample exactly at the MP4 end.
  // Seeking even slightly before that boundary shows the penultimate frame.
  source.currentTime=currentFrame===clip().frames-1 && Number.isFinite(source.duration)
    ? source.duration : (currentFrame+.1)/fps;
  syncMovie(true);
}
$('moment').onclick=()=>{ setPlaying(false); seek(moments[index]); };
function stepBy(delta) { setPlaying(false); seek(currentFrame+delta); }
$('play').onclick=()=>setPlaying(!playing);
$('prev').onclick=()=>stepBy(-1);
$('next').onclick=()=>stepBy(1);
$('seek').oninput=()=>seek(Number($('seek').value));
$('rate').onchange=()=>{ source.playbackRate=Number($('rate').value); syncMovie(true); };
source.onloadedmetadata=()=>{
  if (pendingSeek!==null) {
    const frame=pendingSeek;
    pendingSeek=null;
    seek(frame);
  }
};
source.oncanplay=movie.oncanplay=resumeWhenReady;
// Browsers loop the two decoders independently. Pause their clocks for the
// broadcast's implicit seek, then start the pair again from the same timestamp.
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
      if (useMovie() && (movie.paused || movie.readyState<2 || Math.abs(movie.currentTime-source.currentTime)>.055)) {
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
// Match the 7bddc67 sweep. Its clock is independent of the clip duration,
// so crossing the loop boundary never jumps the handle back to an edge.
function wipePosition(seconds) {
  const phase=(seconds%4.8)/4.8;
  const tri=2*Math.min(phase,1-phase);
  const u=Math.max(0,Math.min(1,(tri-.08)/.84));
  return 50-50*Math.cos(Math.PI*u);
}
function setWipe(percent) {
  const style=$('comparison').style;
  $('wipe').value=percent;
  style.setProperty('--cut',percent+'%');
  style.setProperty('--left-label',Math.min(1,percent/17));
  style.setProperty('--right-label',Math.min(1,(100-percent)/24));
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
  const revision=layout.value==='revision';
  const url=root()+'/videos/'+(revision?'style3_webgl':'source')+'.mp4';
  if (url!==masterUrl) {
    masterUrl=url;
    pendingSeek=currentFrame;
    source.src=url;
    source.load();
    source.playbackRate=Number($('rate').value);
  }
  if (revision) version.value='reviewed';
  version.hidden=revision;
  updateEstimate();
  $('screens').dataset.layout=layout.value;
  // A failed live view switches to a synchronized pair of recordings.
  loadScene();
  scene?.setFrame(currentFrame);
  if (useMovie()) {
    const url=root()+'/videos/'+version.value+'.mp4';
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
version.onchange=()=>{
  preferredRenderer=version.value;
  if (!useMovie() && version.value.includes('blender')) layout.value='wipe';
  applyView();
};
layout.onchange=()=>{
  if (!useMovie() && version.value.includes('blender')) version.value='reviewed';
  if (layout.value==='wipe' && preferredRenderer && (preferredRenderer!=='reviewed' || clip().revised)) {
    version.value=preferredRenderer;
  }
  if (useMovie() && autoWipe) setWipe(wipePosition(wipeTime));
  applyView();
};
function selectClip(i, key) {
  releaseScene();
  movie.pause();
  movie.removeAttribute('src');
  movie.load();
  activeMovie=null;
  index=i;
  version.replaceChildren();
  for (const k of Object.keys(versions)) {
    if (k==='reviewed' && !clip().revised) continue;
    const option=new Option(t(nameFor(k)),k);
    option.dataset.t=nameFor(k);
    version.add(option);
  }
  if (layout.value==='revision' && !clip().revised) layout.value='wipe';
  const initialStyle=useMovie()?'style6_blender_raytrace':'style3_webgl';
  const preferred=preferredRenderer==='reviewed' && !clip().revised ? 'style3_webgl' : preferredRenderer;
  version.value=key || (useMovie() && preferred) || (clip().revised?'reviewed':initialStyle);
  wipeTime=1.2;
  setWipe(50);
  $('seek').max=clip().frames-1;
  reflectFrame(0);
  $('revision').hidden=!clip().revised;
  masterUrl=null;
  playing=false;
  applyView();
  setPlaying(!matchMedia('(prefers-reduced-motion: reduce)').matches || !!key);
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
$('copy').onclick=async()=>{
  const el=$('copy').lastElementChild;
  try {
    await navigator.clipboard.writeText($('commands').textContent);
    el.textContent=t('已复制|Copied');
  } catch {
    getSelection().selectAllChildren($('commands'));
    el.textContent=t('已选中，请复制|Selected — copy now');
  }
  setTimeout(()=>el.textContent=t(el.dataset.t),2100);
};
// Stable review links use zero-based offsets within each clip, independent of source timecode.
const params=new URLSearchParams(location.search);
const initial=Number(params.get('scene'))-1;
const view=params.get('view')==='compare' ? 'wipe' : params.get('view');
if ([...layout.options].some(o=>o.value===view)) layout.value=view;
selectStep(0);
selectClip(clips[initial]?initial:0);
if (['orig','follow','top','orbit'].includes(params.get('camera'))) {
  camera.value=params.get('camera');
  camera.onchange();
}
if (params.has('frame') && Number.isInteger(Number(params.get('frame')))) {
  setPlaying(false);
  seek(Number(params.get('frame')));
}
localize();
requestAnimationFrame(updatePlayback);
