'use strict';
(() => {
  const all = q => Array.from(document.querySelectorAll(q));
  const clamp = (x,a,b) => Math.max(a,Math.min(b,x));
  const mix = (a,b,s) => a+(b-a)*s;
  const tau = 2*Math.PI;
  const menu=$('menu'), nav=$('site-nav');
  function toggleMenu(open) {
    nav.classList.toggle('open',open);
    menu.setAttribute('aria-expanded',String(open));
  }
  menu.onclick=()=>toggleMenu(!nav.classList.contains('open'));
  document.addEventListener('click',e=>{ if (!menu.contains(e.target)) toggleMenu(false); });
  document.addEventListener('keydown',e=>{ if(e.key==='Escape') toggleMenu(false); });

  // Only decode the short films that can be seen.
  const cinema=$('cinema'), feature=$('feature'), reels=all('.reel');
  const inView=new Set();
  const observe=new IntersectionObserver(entries=>{
    for(const entry of entries) {
      if(entry.isIntersecting) inView.add(entry.target);
      else inView.delete(entry.target);
    }
    scheduleMovies();
  },{threshold:0});
  function playVideo(v) {
    if (v.paused) v.play().catch(()=>{});
  }
  function scheduleMovies() {
    if (inView.has($('teaser')) && !cinema.open && !document.hidden) playVideo($('teaser'));
    else $('teaser').pause();
    for (const reel of reels) {
      const v=reel.querySelector('video');
      if (!document.hidden && !cinema.open && inView.has(reel)) {
        if (!v.hasAttribute('src')) v.src=v.dataset.src;
        playVideo(v);
      } else v.pause();
    }
    if (cinema.open && !document.hidden) playVideo(feature);
    else feature.pause();
    if (!cinema.open && !document.hidden && inView.has($('lab'))) {
      if (!started) loadTrajectory(selected);
      else if (running && frames) playVideo(feed);
    } else feed.pause();
  }
  document.addEventListener('visibilitychange',scheduleMovies);
  let shown=0;
  function openFilm(n) {
    shown=(n+reels.length)%reels.length;
    const el=reels[shown], v=el.querySelector('video');
    $('cinema-title').dataset.t=el.querySelector('strong span').dataset.t;
    $('cinema-title').textContent=t($('cinema-title').dataset.t);
    $('reel-count').textContent='0'+(shown+1)+' / 03';
    feature.poster=v.poster;
    feature.src=v.dataset.src;
    if(!cinema.open) cinema.showModal();
    scheduleMovies();
  }
  reels.forEach((el,n)=>{el.onclick=()=>openFilm(n);});
  $('cinema-close').onclick=()=>cinema.close();
  $('reel-prev').onclick=()=>openFilm(shown-1);
  $('reel-next').onclick=()=>openFilm(shown+1);
  cinema.onkeydown=e=>{
    if(e.key==='ArrowLeft'||e.key==='ArrowRight') {
      e.preventDefault(); openFilm(shown+(e.key==='ArrowLeft'?-1:1));
    }
  };
  cinema.onclick=e=>{
    if (e.target!==cinema) return;
    const rect=cinema.getBoundingClientRect();
    if(e.clientX<rect.left||e.clientX>rect.right||e.clientY<rect.top||e.clientY>rect.bottom) cinema.close();
  };
  cinema.onclose=()=>{
    feature.removeAttribute('src');
    feature.load();
    scheduleMovies();
  };
  $('reel-demo').onclick=()=>{
    cinema.close();
    const id=['02','09','03'][shown];
    if(clip().id!==id) selectClip(clips.findIndex(c=>c.id===id));
  };

  // The source, trajectory, filmstrip and graph share one presentation clock.
  const feed=$('field-feed'), selectors=all('.lab-select'), sliders=all('#lab .sync-time');
  const playButtons=all('#lab .sync-play'), outputs=all('.sync-frame');
  const mini=$('thumb-live');
  let selected=clips.find(c=>c.id==='09'), frames=null, started=false, running=true;
  let token=0, frame=0, videoTick=0;
  for(const select of selectors) {
    for(const [order,c] of clips.entries()) {
      const prefix=(order+1)+' · ';
      const op=new Option(prefix+t(c.name),c.id);
      op.dataset.t=c.name.split('|').map(n=>prefix+n).join('|');
      select.append(op);
    }
    select.value=selected.id;
    select.onchange=()=>loadTrajectory(clips.find(c=>c.id===select.value));
  }
  async function loadTrajectory(c) {
    const key=++token;
    started=true;
    selected=c;
    cancelTick();
    feed.pause();
    frames=null;
    frame=0;
    running=true;
    for (const el of selectors) el.value=c.id;
    for (const el of sliders) { el.max=c.frames-1; el.value=0; }
    $('lab-error').hidden=true;
    $('lab').setAttribute('aria-busy','true');
    feed.onerror=()=>{ if(key===token) fail(); };
    feed.src=assets+c.id+'/videos/source.mp4?v=masked1';
    feed.playbackRate=.25;
    feed.preload='auto';
    feed.load();
    try {
      const res=await fetch(assets+c.id+'/reviewed/data.json');
      if(!res.ok) throw Error('Missing reviewed frames');
      const data=await res.json();
      if(key!==token) return;
      if(data.frames.length!==c.frames) throw Error('Frame count mismatch');
      frames=data.frames;
      buildStrip();
      initField();
      refreshLabels();
      if (feed.readyState>=2) showFrame(0);
      scheduleMovies();
    } catch(e) { if(key===token) fail(); }
  }
  function fail() {
    $('lab-error').hidden=false;
    $('lab').removeAttribute('aria-busy');
    feed.pause();
  }
  function refreshLabels() {
    for(const b of playButtons) {
      b.innerHTML=icon(running?'pause':'play');
      label(b,running?'暂停|Pause':'播放|Play');
    }
    const teams=selected.id==='10'?['拜仁|Bayern','切尔西|Chelsea']:['阿根廷|Argentina','法国|France'];
    $('team-a').textContent=t(teams[0]); $('team-b').textContent=t(teams[1]);
    if(frames) showFrame(frame);
  }
  new MutationObserver(refreshLabels).observe(document.documentElement,{attributes:true,attributeFilter:['lang']});
  function cancelTick() {
    if(feed.cancelVideoFrameCallback) feed.cancelVideoFrameCallback(videoTick);
    else cancelAnimationFrame(videoTick);
  }
  function tick() {
    cancelTick();
    if(!running||feed.paused) return;
    if(feed.requestVideoFrameCallback) videoTick=feed.requestVideoFrameCallback((now,meta)=>{
      if(!feed.seeking && running) showFrame(Math.round(meta.mediaTime*selected.fps));
      tick();
    });
    else videoTick=requestAnimationFrame(()=>{
      const n=Math.floor(feed.currentTime*selected.fps);
      if(n!==frame && !feed.seeking) showFrame(n);
      tick();
    });
  }
  feed.onplaying=tick;
  feed.onpause=cancelTick;
  feed.onloadeddata=()=>{ if(frames) { showFrame(0); scheduleMovies(); } };
  feed.onseeked=()=>{
    if(frames && !feed.seeking) showFrame(Math.floor(feed.currentTime*selected.fps+1e-4));
    if(running) tick();
  };
  function showFrame(n) {
    if(!frames) return;
    frame=clamp(n,0,frames.length-1);
    const f=frames[frame];
    for(const el of sliders) {
      el.value=frame;
      el.style.setProperty('--progress',100*frame/(frames.length-1)+'%');
    }
    for(const out of outputs) out.textContent='F '+f.frameId+' / '+frames[frames.length-1].frameId;
    $('altitude').textContent=f.xyz[2].toFixed(2);
    $('lab-note').textContent=t(f.ballObservation==='estimated'?'球位为估计值|Position estimated':'重建估计值|Reconstruction estimate');
    if(feed.readyState>=2 && !feed.seeking) {
      $('lab').removeAttribute('aria-busy');
      drawBroadcast(f);
    }
    showStrip();
    drawField();
    drawChart();
  }
  for(const b of playButtons) b.onclick=()=>{
    running=!running;
    if(!running) feed.pause(); else scheduleMovies();
    refreshLabels();
  };
  for(const el of sliders) el.oninput=()=>{
    if(!frames) return;
    const n=+el.value;
    if(running) { running=false; feed.pause(); refreshLabels(); }
    feed.currentTime=(n+.1)/selected.fps;
    showFrame(n);
  };

  // Nine anchor frames, sampled from the exact same redacted MP4 as the replay.
  const strip=$('sample-strip'), arcs=$('connections');
  function buildStrip() {
    strip.replaceChildren();
    for(let i=0;i<9;i++) {
      const n=Math.round((frames.length-1)*i/8), b=document.createElement('button');
      const pic=document.createElement('img'), name=document.createElement('span');
      b.type='button';
      b.dataset.offset=n;
      pic.src=assets+selected.id+'/strip/'+i+'.jpg';
      pic.alt='';
      name.textContent='F '+frames[n].frameId;
      b.append(pic,name);
      b.onclick=()=>{ sliders[0].value=n; sliders[0].dispatchEvent(new Event('input')); };
      strip.append(b);
    }
  }
  function showStrip() {
    if (!frames) return;
    const [w,h,u]=sizeCanvas(arcs), g=arcs.getContext('2d');
    const mobile=matchMedia('(max-width:680px)').matches;
    const slots=mobile?5:9;
    const f=frame/(frames.length-1);
    const index=Math.round(f*(slots-1))*(mobile?2:1);
    const dx=w/slots;
    const tx=dx*.5+f*(w-dx);
    g.clearRect(0,0,w,h);
    for (const [i,b] of [...strip.children].entries()) {
      const active=i===index;
      b.setAttribute('aria-pressed',String(active));
      if(mobile&&i%2) continue;
      const x=(i/8*(slots-1)+.5)*dx;
      const peak=(h-6*u)*(.21+.77*Math.pow(Math.abs(tx-x)/w,.55));
      const grad=g.createLinearGradient(x,0,tx+1,0);
      grad.addColorStop(0,x<tx?'#54e2d4dd':'#79acffbb');
      grad.addColorStop(1,'#d6fb54bb');
      g.strokeStyle=grad;
      g.lineWidth=u*1.3;
      g.beginPath();g.moveTo(x,h-4*u);
      g.bezierCurveTo(x,h-peak*1.24,tx,h-peak*1.24,tx,h-4*u);
      g.stroke();
      circle(g,x,h-4*u,2.4*u,x<tx?mint:'#79acff');
    }
    circle(g,tx,h-4*u,4*u,green);
  }
  new ResizeObserver(showStrip).observe(arcs);
  // Project the history into the calibrated view of the playing frame.
  function drawBroadcast(f) {
    const g=mini.getContext('2d',{alpha:false});
    g.drawImage(feed,0,0,960,540);
    const [sw,sh]=f.imageSize;
    const marks=[];
    for(let i=Math.max(0,frame-Math.round(.48*selected.fps));i<=frame;i++){
      const p=frames[i].reprojection;
      if(p) marks.push([960*p[0]/sw,540*p[1]/sh]);
    }
    g.lineCap='round';
    for(let i=1;i<marks.length;i++){
      g.globalAlpha=.8*i/marks.length;
      line(g,[marks[i-1],marks[i]],'#163539',6);
      line(g,[marks[i-1],marks[i]],'#dcff53',3);
    }
    g.globalAlpha=1;
    if (marks.length) {
      const [x,y]=marks[marks.length-1];
      circle(g,x,y,19,null,'#05121c88',6);
      circle(g,x,y,19,null,green,3);
    }
  }
  // Pitch coordinates are in metres. Project the players, the ball and the
  // pitch markings from the same continuously adjustable camera.
  const map=$('map'), chart=$('alt-plot');
  const green='#d6fb54', mint='#60eeea', coral='#ff8d66';
  const ground=document.createElement('canvas');
  let project, path, heightMax, bearing=-.22, elevation=.77, grab;
  function initField() {
    path=frames.map(f=>f.xyz);
    heightMax=Math.max(1,Math.ceil(Math.max(...path.map(p=>p[2]))));
    resetView();
  }
  function resetView() {
    bearing=selected.id==='09'?-.19:.19;
    elevation=.77;
    rebuildField();
  }
  // The camera has its own clock, so a frozen play can still be inspected in 3D.
  const orbitButton=$('orbit-auto');
  let orbitEnabled=true, mapVisible=false, orbitRequest=0, resumeAt=0, orbitTime=0;
  function orbit(now) {
    if(!mapVisible || !orbitEnabled || document.hidden) return;
    if (!frames || grab || now<resumeAt) orbitTime=now;
    else if(now-orbitTime>=1000/30-1) {
      const step=Math.min(80,now-orbitTime)/1000;
      orbitTime=now;
      bearing=(bearing+step*tau/42)%tau;
      rebuildField();
    }
    orbitRequest=requestAnimationFrame(orbit);
  }
  function syncOrbit() {
    cancelAnimationFrame(orbitRequest);
    orbitTime=performance.now();
    if(mapVisible && orbitEnabled && !document.hidden) orbitRequest=requestAnimationFrame(orbit);
  }
  new IntersectionObserver(([entry])=>{
    mapVisible=entry.isIntersecting;
    syncOrbit();
  }).observe(map);
  document.addEventListener('visibilitychange',syncOrbit);
  orbitButton.onclick=()=>{
    orbitEnabled=!orbitEnabled;
    orbitButton.setAttribute('aria-pressed',String(orbitEnabled));
    resumeAt=0;
    syncOrbit();
  };
  $('map-reset').onclick=()=>{ resetView(); resumeAt=performance.now()+3500; };
  function line(g,points,stroke,width=1,closed=false,fill=null) {
    if(!points.length) return;
    g.beginPath();
    g.moveTo(...points[0]);
    for(let i=1;i<points.length;i++) g.lineTo(...points[i]);
    if(closed) g.closePath();
    if(fill) { g.fillStyle=fill; g.fill(); }
    if(stroke) { g.lineWidth=width; g.strokeStyle=stroke; g.stroke(); }
  }
  function circle(g,x,y,r,color,stroke,width=1) {
    g.beginPath();g.arc(x,y,r,0,tau);
    if(color) { g.fillStyle=color; g.fill(); }
    if(stroke) { g.strokeStyle=stroke;g.lineWidth=width;g.stroke(); }
  }
  function sizeCanvas(el) {
    const box=el.getBoundingClientRect(), ratio=Math.min(2.25,Math.max(devicePixelRatio,1.6));
    const w=Math.max(1,Math.round(box.width*ratio)),h=Math.max(1,Math.round(box.height*ratio));
    if(el.width!==w) el.width=w;
    if(el.height!==h) el.height=h;
    return [w,h,ratio];
  }
  function rebuildField() {
    if(!frames) return;
    const [w,h]=sizeCanvas(map);
    ground.width=w; ground.height=h;
    const g=ground.getContext('2d');
    g.lineJoin='round';
    const c=Math.cos(bearing),s=Math.sin(bearing),a=Math.sin(elevation),b=Math.cos(elevation);
    const view=(x,y,z=0)=>{
      const depth=-x*s+y*c, lens=215/(215-b*depth-a*z);
      return [lens*(x*c+y*s),lens*(a*depth-b*z)];
    };
    const bounds=[[-56,-36],[56,-36],[56,36],[-56,36],...path].map(p=>view(...p));
    const xx=bounds.map(v=>v[0]),yy=bounds.map(v=>v[1]);
    const x0=Math.min(...xx),x1=Math.max(...xx),y0=Math.min(...yy),y1=Math.max(...yy);
    const scale=Math.min(.98*w/(x1-x0),.87*h/(y1-y0));
    project=(x,y,z=0)=>{
      const [u,v]=view(x,y,z);
      return [w*.5+scale*(u-(x0+x1)/2),h*.54+scale*(v-(y0+y1)/2)];
    };
    const pts=ps=>ps.map(p=>project(...p));
    const lw=Math.max(1,scale*.19);
    const rect=(x,y,u,v,z=0)=>pts([[x,y,z],[u,y,z],[u,v,z],[x,v,z]]);
    const stripe=(ps,col='#89e3cf9c',r=lw)=>line(g,pts(ps),col,r);
    const arc=(x,y,r,start=0,stop=tau)=>stripe(Array.from({length:80},(_,i)=>{
      const d=mix(start,stop,i/79);
      return [x+Math.cos(d)*r,y+Math.sin(d)*r];
    }));
    // An illuminated lower rim gives the whole plane a readable silhouette.
    line(g,rect(-53,-34.5,53,34.5,-1.6),'#54d3bd55',lw,true,'#082426');
    const tint=g.createLinearGradient(0,0,w,h);
    tint.addColorStop(0,'#0d4643');tint.addColorStop(.55,'#0c3735');tint.addColorStop(1,'#0d282b');
    line(g,rect(-53,-34.5,53,34.5),'#47dbbb88',lw,true,tint);
    for(let k=-50;k<=50;k+=2.5) stripe([[k,-34],[k,34]],'#7ff6de16',lw*.48);
    for(let k=-32.5;k<=32.5;k+=2.5) stripe([[-52.5,k],[52.5,k]],'#7ff6de16',lw*.48);
    for(let k=-50;k<=50;k+=5)for(let j=-30;j<=30;j+=5) circle(g,...project(k,j),lw*.5,'#9ee5cf66');
    line(g,rect(-52.5,-34,52.5,34),'#a2f5dcba',lw,true);
    stripe([[0,-34],[0,34]]);arc(0,0,9.15);circle(g,...project(0,0),lw*1.6,'#a4ecdb');
    for(const d of [-1,1]) {
      for(const [width,depth] of [[20.16,16.5],[9.16,5.5]]) line(g,rect(d*52.5,-width,d*(52.5-depth),width),'#a2eeda99',lw,true);
      circle(g,...project(41.5*d,0),lw*1.35,'#acf4e1');
      arc(41.5*d,0,9.15,(d>0?Math.PI:0)-.927,(d>0?Math.PI:0)+.927);
      stripe([[d*52.5,-3.66],[d*52.5,-3.66,2.44],[d*52.5,3.66,2.44],[d*52.5,3.66]],'#d8fff4',lw*1.45);
      line(g,rect(d*52.5,-3.66,d*54.5,3.66,2.44),'#c2ffecaa',lw,true,'#a4fbe92b');
    }
    // A faint track and a vertical curtain keep airborne passes legible.
    const footprint=path.map(([x,y])=>project(x,y));
    const flight=pts(path);
    line(g,footprint,'#040f16bd',lw*1.9);
    for(let i=0;i<flight.length-1;i++){
      line(g,[footprint[i],flight[i],flight[i+1],footprint[i+1]],null,0,true,'#ddff5c20');
      if(i%6===0 && path[i][2]>1.15) line(g,[footprint[i],flight[i]],'#e0ff7b52',lw*.6);
    }
    g.setLineDash([scale*.58,scale*.6]);line(g,flight,'#edffc79e',lw*1.5);
    g.setLineDash([]);
    drawField();
  }
  function drawField() {
    if(!frames||!project) return;
    const g=map.getContext('2d'), w=map.width, r=Math.max(4,w*.0067);
    g.clearRect(0,0,w,map.height);
    g.drawImage(ground,0,0);
    g.lineJoin='round';g.lineCap='round';
    const f=frames[frame], past=frames.slice(Math.max(0,frame-Math.round(.52*selected.fps)),frame+1);
    for(const player of f.players) {
      if(!['home','away','gk'].includes(player.team)) continue;
      const col=player.team==='home'?mint:player.team==='away'?coral:'#f3f8e6';
      const trail=past.map(s=>s.players.find(p=>p.id===player.id)).filter(Boolean).map(p=>project(...p.xy));
      const [cx,cy]=project(...player.xy);
      for(let j=1;j<trail.length;j++) {
        g.globalAlpha=.7*j/trail.length;
        line(g,[trail[j-1],trail[j]],col,r*.65);
      }
      g.globalAlpha=1;
      circle(g,cx,cy+r*.5,r*1.17,'#00110e80');
      circle(g,cx,cy,r,col,'#062425',r*.23);
      circle(g,cx-r*.23,cy-r*.26,r*.25,'#ffffff88');
    }
    const [x,y,z]=f.xyz, ball=project(x,y,z), base=project(x,y);
    circle(g,...base,r*1.6,'#091b1877','#e8ff75ce',r*.17);
    line(g,[base,ball],'#efffafba',Math.max(1,r*.18));
    g.shadowColor='#cafd48'; g.shadowBlur=1.6*r;
    line(g,path.slice(0,frame+1).map(p=>project(...p)),green,r*.48);
    circle(g,...ball,r*1.12,'#fcffe5',green,r*.43);
    g.shadowBlur=0;
    circle(g,...ball,r*2.16,null,'#efff924f',r*.2);
  }
  map.onpointerdown=e=>{
    grab={x:e.clientX,y:e.clientY,a:bearing,b:elevation};
    map.setPointerCapture(e.pointerId);
  };
  map.onpointermove=e=>{
    if(!grab) return;
    bearing=grab.a+(e.clientX-grab.x)*4.3/map.clientWidth;
    elevation=clamp(grab.b+(e.clientY-grab.y)*2/map.clientHeight,.23,1.52);
    rebuildField();
  };
  map.onlostpointercapture=()=>{grab=null;resumeAt=performance.now()+3500;};
  map.onkeydown=e=>{
    const d={ArrowLeft:[-.11,0],ArrowRight:[.11,0],ArrowDown:[0,.07],ArrowUp:[0,-.07]}[e.key];
    if(!d) return;
    e.preventDefault();resumeAt=performance.now()+3500;
    bearing+=d[0]; elevation=clamp(elevation+d[1],.23,1.52);rebuildField();
  };
  function drawChart() {
    if(!frames)return;
    const g=chart.getContext('2d'),[w,h,u]=sizeCanvas(chart);
    const bottom=h-24*u, top=18*u;
    const pos=(i,z)=>[6*u+(w-12*u)*i/(path.length-1),bottom-(bottom-top)*z/heightMax];
    const points=path.map((p,i)=>pos(i,p[2]));
    const [x,y]=points[frame];
    g.clearRect(0,0,w,h);
    g.font=(11*u)+'px Inter, sans-serif';
    for(let i=0;i<=3;i++) {
      const y=mix(top,bottom,i/3);
      line(g,[[0,y],[w,y]],'#8cd2c52c',u*.8);
    }
    g.fillStyle='#b9d0c9';
    g.textAlign='left';g.fillText(heightMax+' m',0,11*u);
    g.fillText('0 s',0,h-5*u);g.textAlign='right';
    g.fillText(frames[frames.length-1].time.toFixed(2)+' s',w,h-5*u);
    const fill=g.createLinearGradient(0,top,0,bottom);
    fill.addColorStop(0,'#c7f44f55');fill.addColorStop(1,'#c7f44f05');
    line(g,[[6*u,bottom],...points.slice(0,frame+1),[x,bottom]],null,0,true,fill);
    g.lineJoin='round';
    line(g,points,'#668a86',1.6*u);
    line(g,points.slice(0,frame+1),green,2.1*u);
    line(g,[[x,top],[x,bottom]],'#d7f99177',u);
    circle(g,x,y,u*4.5,green,'#194d40',1.8*u);
  }
  new ResizeObserver(()=>{ rebuildField(); drawChart(); }).observe(map);
  new ResizeObserver(drawChart).observe(chart);
  for (const el of [...reels,$('lab'),$('teaser')]) observe.observe(el);
})();
