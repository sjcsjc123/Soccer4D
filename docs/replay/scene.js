'use strict';

// A lightweight perspective renderer for the paper's four foreground actors.
// Use only world-space joints and the ball track, including on machines without WebGL.
function createPitch(canvas) {
  const ctx = canvas.getContext('2d', {alpha:false});
  const ground = document.createElement('canvas');
  const ghost = document.createElement('canvas');
  const TAU = Math.PI * 2;
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const add = (a, b, k=1) => a.map((v,i) => v + k*b[i]);
  const sub = (a,b) => add(a,b,-1);
  const mix = (a,b,t) => add(a,sub(b,a),t);
  const dot = (a,b) => a.reduce((s,v,i) => s+v*b[i],0);
  const unit = a => a.map(x => x / (Math.hypot(...a)||1));
  const target = [13.2,-2,.93];
  const views = {reverse:[-110,25.5], side:[-150,13], top:[-150,89]};
  let yaw, pitch, zoom, project, w, h, dpr;
  let pen=ctx, frame=34, trails=true, lang='en';

  function camera() {
    const a=yaw*Math.PI/180, b=pitch*Math.PI/180;
    const right=[Math.cos(a),Math.sin(a),0];
    const fwd=[-right[1]*Math.cos(b),right[0]*Math.cos(b),-Math.sin(b)];
    const down=[right[1]*Math.sin(b),-right[0]*Math.sin(b),-Math.cos(b)];
    const lens=18.5*Math.min(w/9.35,h/5.05)*zoom;
    project = p => {
      const d=sub(p,target);
      const z=18.5+dot(fwd,d);
      const k=lens/Math.max(.1,z);
      return [w*.51+k*dot(d,right),h*.51+k*dot(d,down),k,z];
    };
  }

  function path(points, color, width=1, fill=false) {
    pen.beginPath();
    for (const p of points) pen.lineTo(p[0],p[1]);
    if (fill) {
      pen.closePath();
      pen.fillStyle=color;
      pen.fill();
    } else {
      pen.strokeStyle=color;
      pen.lineWidth=width;
      pen.lineJoin=pen.lineCap='round';
      pen.stroke();
    }
  }
  function ellipse(p, rx, ry, color, rotation=0) {
    pen.beginPath();
    pen.ellipse(p[0],p[1],rx,ry,rotation,0,TAU);
    pen.fillStyle=color;
    pen.fill();
  }
  const disc = (p,r,c) => ellipse(p,r,r,c);
  function field() {
    pen=ground.getContext('2d');
    pen.setTransform(dpr,0,0,dpr,0,0);
    const g=pen.createLinearGradient(w*.2,0,w*.85,h);
    g.addColorStop(0,'#08765d');
    g.addColorStop(.54,'#076047');
    g.addColorStop(1,'#034334');
    pen.fillStyle=g; pen.fillRect(0,0,w,h);
    const point=(x,y)=>project([x,y,0]);
    // Cut the grid into short sections to clip stripes behind the observer.
    const grid=(x,y,dx,dy,c,l)=>{
      const a=point(x,y), b=point(x+dx,y+dy);
      if (a[3]>1 && b[3]>1) path([a,b],c,l);
    };
    for(let x=-6;x<34;x++) for(let y=-22;y<18;y++) {
      if (Math.floor(x/3)%2===0) {
        const q=[point(x,y),point(x+1,y),point(x+1,y+1),point(x,y+1)];
        if (q.every(p=>p[3]>1)) path(q,'#c1ffb90b',1,true);
      }
      grid(x,y,1,0,'#caffdf18',.8);
      grid(x,y,0,1,'#caffdf18',.8);
    }
    // The midfield circle and halfway line are in pitch coordinates.
    for(let i=0;i<144;i++) {
      const pos=j=>point(9.15*Math.cos(TAU*j/144),9.15*Math.sin(TAU*j/144));
      const p=pos(i),q=pos(i+1);
      if (p[3]>1 && q[3]>1) path([p,q],'#d6ffe066',Math.min(10,p[2]*.065));
    }
    for(let i=-24;i<24;i++) grid(0,i,0,1,'#d6ffe060',3);
    const vignette=pen.createRadialGradient(w*.5,h*.5,w*.09,w*.5,h*.5,w*.7);
    vignette.addColorStop(0,'#20d3a318');vignette.addColorStop(1,'#021e24aa');
    pen.fillStyle=vignette;pen.fillRect(0,0,w,h);
    const grain=document.createElement('canvas');
    grain.width=grain.height=160;
    const gctx=grain.getContext('2d'), pixels=gctx.createImageData(160,160);
    let seed=4;
    for (let i=0;i<pixels.data.length;i+=4) {
      seed=(Math.imul(1664525,seed)+1013904223)>>>0;
      pixels.data[i]=pixels.data[i+1]=pixels.data[i+2]=seed>>>24;
      pixels.data[i+3]=13;
    }
    gctx.putImageData(pixels,0,0);
    pen.fillStyle=pen.createPattern(grain,'repeat');pen.fillRect(0,0,w,h);
    pen=ctx;
  }

  // Tapered round sections with a continuous light-to-shadow falloff.
  function limb(a,b,r,s,colors) {
    const p=project(a), q=project(b), u=p[2]*r, v=q[2]*s;
    const t=Math.atan2(q[1]-p[1],q[0]-p[0]);
    const nx=-Math.sin(t), ny=Math.cos(t);
    const r0=Math.max(u,v);
    const shade=pen.createLinearGradient(p[0]-nx*r0,p[1]-ny*r0,p[0]+nx*r0,p[1]+ny*r0);
    const reverse=nx*.78+ny*.55<0;
    const tones=reverse?[...colors].reverse():colors;
    tones.forEach((c,i)=>shade.addColorStop(i/(tones.length-1),c));
    pen.beginPath();
    pen.arc(p[0],p[1],u,t+Math.PI/2,t+Math.PI*1.5);
    pen.arc(q[0],q[1],v,t-Math.PI/2,t+Math.PI/2);
    pen.closePath();pen.fillStyle=shade;pen.fill();
  }
  const navy=['#49709d','#1d3552','#0b1426','#091327'];
  const white=['#fff','#f6f8f7','#c2d6dd','#8499a8'];
  const blue=['#82baff','#367bf6','#1746c4','#102875'];
  const red=['#ff9994','#ff4c53','#de1735','#911431'];
  const yellow=['#fffda8','#ffe250','#ffb920','#d48e1c'];
  const skin=['#f2c6a1','#de9267','#bc714b','#824836'];
  const hair=['#5b443b','#3a292a','#211924','#17161c'];
  const uniforms=[[blue,blue,white],[red,red,red],[red,red,red],[yellow,navy,navy]];

  function actor(j,i) {
    const [shirt,shorts,socks]=uniforms[i];
    const parts=[];
    const section=(a,b,r,s,c,layer=0)=>{
      const depth=project(mix(a,b,.5))[3]+layer;
      parts.push({depth,draw:()=>limb(a,b,r,s,c)});
    };
    const axis=unit(sub(j[12],j[0]));
    const lr=unit(sub(j[16],j[17]));
    const front=unit([lr[1],-lr[0],0]);
    const hips=mix(j[1],j[2],.5);
    const waist=mix(j[0],j[6],.19);
    const chest=mix(j[16],j[17],.5);
    section(hips,waist,.137,.135,shorts);
    section(waist,mix(chest,waist,.26),.138,.16,shirt,-.016);
    section(mix(j[16],j[17],.24),mix(j[16],j[17],.76),.116,.116,shirt);
    section(waist,add(waist,axis,.016),.14,.141,shirt,-.026);
    section(j[12],j[15],.074,.073,skin,.02);
    section(add(j[12],axis,-.02),j[12],.087,.084,i===3?navy:shirt,-.025);
    const head=add(j[15],axis,.045);
    section(add(head,axis,-.06),add(head,axis,.042),.088,.106,skin,-.027);
    section(add(head,front,.088),add(add(head,front,.109),axis,-.017),.019,.015,skin,-.008);
    section(add(add(head,axis,.034),front,-.017),add(add(head,axis,.068),front,-.006),.111,.099,hair,-.04);
    for(let side=0;side<2;side++) {
      const hip=add(j[side+1],lr,side?-.023:.023);
      const knee=j[side+4],ankle=j[side+7],toe=j[side+10];
      const shoulder=j[16+side],elbow=j[18+side],wrist=j[20+side];
      const thigh=mix(hip,knee,.53), shin=mix(knee,ankle,.22);
      section(thigh,knee,.076,.061,skin);
      section(hip,thigh,.101,.085,shorts,-.025);
      section(mix(hip,thigh,.91),thigh,.086,.084,i===3?navy:shirt,-.034);
      section(knee,shin,.06,.057,skin);
      section(shin,mix(knee,ankle,.48),.064,.066,socks);
      section(mix(knee,ankle,.46),ankle,.063,.041,socks);
      section(shin,mix(shin,ankle,.05),.065,.064,i===0?blue:white,-.012);
      const foot=unit(sub(toe,ankle));
      const heel=add(ankle,foot,-.042);
      heel[2]=Math.max(.062,heel[2]-.045);
      const tip=add(toe,foot,.045);
      tip[2]=Math.max(.052,tip[2]-.018);
      section(heel,tip,.061,.052,i===1?yellow:white,-.04);
      section(add(heel,[0,0,-.041]),add(tip,[0,0,-.036]),.029,.027,navy,-.032);
      const cuff=mix(shoulder,elbow,.51);
      section(cuff,elbow,.052,.045,skin);
      section(shoulder,cuff,.083,.068,shirt,-.023);
      section(mix(shoulder,cuff,.9),cuff,.069,.068,i===3?navy:white,-.033);
      section(elbow,wrist,.049,.031,skin);
      const hand=add(wrist,unit(sub(wrist,elbow)),.088);
      section(wrist,hand,.031,.038,skin);
      section(mix(wrist,hand,.45),add(hand,front,.036),.023,.021,skin);
    }
    parts.sort((a,b)=>b.depth-a.depth).forEach(s=>s.draw());
  }
  function shadows(players) {
    pen=ghost.getContext('2d');
    pen.setTransform(dpr,0,0,dpr,0,0);
    pen.clearRect(0,0,w,h);
    const links=[[0,12,.25],[12,15,.17],[1,4,.14],[4,7,.105],[2,5,.14],[5,8,.105],
      [7,10,.1],[8,11,.1],[0,1,.14],[0,2,.14],[12,16,.12],[12,17,.12],
      [16,18,.09],[17,19,.09],[18,20,.07],[19,21,.07]];
    for (const j of players) {
      const shade=j.map(([x,y,z])=>project([x-.57*z,y+.14*z,0]));
      for (const [a,b,r] of links) path([shade[a],shade[b]],'#00221e',shade[a][2]*r);
      for(const f of [10,11]) {
        const p=project([j[f][0],j[f][1],0]);
        const k=p[2]*.19;
        ellipse(p,k,k*.42,'rgba(1,22,23,'+(.38/(1+j[f][2]*6))+')');
      }
    }
    pen=ctx;
    ctx.globalAlpha=.38;
    ctx.drawImage(ghost,0,0,w,h);
    ctx.globalAlpha=1;
  }
  const track=samples.map(f=>f[0]);
  function drawTrail() {
    const stages=[0,14,28,42].filter(n=>Math.abs(n-frame)>8);
    const ghostPen=ghost.getContext('2d');
    pen=ghostPen;
    for (let n of stages) {
      pen.setTransform(dpr,0,0,dpr,0,0);
      pen.clearRect(0,0,w,h);
      for (let i=0;i<4;i++) actor(samples[n][i+1],i);
      ctx.globalAlpha=.115;
      ctx.drawImage(ghost,0,0,w,h);
    }
    pen=ctx; ctx.globalAlpha=1;
  }
  function flight() {
    const pts=track.map(project);
    const a=pts[0], b=pts[42];
    const g=pen.createLinearGradient(a[0],a[1],b[0],b[1]);
    g.addColorStop(0,'#3bead7');g.addColorStop(.55,'#afffa3');g.addColorStop(1,'#ffcc42');
    path(pts,'#092c286e',5);
    pen.shadowBlur=9;pen.shadowColor='#74ffd9';
    path(pts,g,2.8);pen.shadowBlur=0;
    for (let n of [0,8,16,24,34,42]) {
      disc(pts[n],n===34?4:3,'#fff9cf');
      disc(pts[n],n===34?2.5:1.5,n<22?'#2cbaa0':'#e7b830');
    }
  }
  function groundMarker() {
    const [x,y]=track[frame];
    const p=project(track[frame]), s=project([x,y,0]);
    const r=Math.max(4,s[2]*.105);
    ellipse(s,r*1.12,r*.41,'#00252175');
    pen.setLineDash([3,4]);
    path([s,p],'#fffffd82',1);
    pen.setLineDash([]);
  }
  function football() {
    const p=project(track[frame]), r=Math.max(5,p[2]*.11);
    pen.save();
    const g=pen.createRadialGradient(p[0]-r*.38,p[1]-r*.45,1,p[0],p[1],r);
    g.addColorStop(0,'white');g.addColorStop(.6,'#f0f5f5');g.addColorStop(1,'#9eb2b7');
    pen.shadowColor='#021b24ad';pen.shadowBlur=5;disc(p,r,g);pen.shadowBlur=0;
    pen.translate(p[0],p[1]);pen.rotate(frame*.24);
    const pentagon=(x,y,size)=>path(Array.from({length:5},(_,k)=>[x+size*Math.cos(k*TAU/5),y+size*Math.sin(k*TAU/5)]),'#17293b',0,true);
    pentagon(-r*.08,0,r*.38);
    for(let k=0;k<5;k++) {
      pen.rotate(TAU/5);pentagon(.8*r,0,.19*r);
    }
    pen.restore();
    pen.beginPath();pen.arc(p[0],p[1],r+4,0,TAU);
    pen.strokeStyle='#fffbd7';pen.lineWidth=1.6;pen.stroke();
    const name={0:['Release','出球'],34:['No touch','没有触球'],42:['Volley','凌空回传']}[frame];
    if (!name) return;
    const label=String(62+frame).padStart(3,'0')+'  '+name[lang==='zh'?1:0];
    pen.font='650 '+(w>540?14:11)+'px "Segoe UI", sans-serif';
    const width=pen.measureText(label).width+22;
    // Keep the label out of the path of the players' heads.
    const lift=w>540?75:53;
    const heads=samples[frame].slice(1).map(j=>project(j[15]));
    const x0=clamp(p[0]-width/2,8,w-width-8);
    let y0=clamp(p[1]-r-lift,60,h-52);
    for (const [x,y,scale] of heads) {
      const margin=.18*scale;
      if (x>x0-margin && x<x0+width+margin && Math.abs(y-y0-15)<margin+18) {
        y0=Math.max(60,y-margin-36);
      }
    }
    const above=y0+29<p[1]-r-5;
    const top=above?y0:Math.min(h-45,p[1]+r+25);
    path([[p[0],p[1]+(above?-1:1)*(r+4)],[p[0],above?top+29:top]],'#fffbd7cf',1.3);
    pen.beginPath();pen.roundRect(x0,top,width,29,7);pen.fillStyle='#08292ee8';pen.fill();
    pen.fillStyle='#fff';pen.textAlign='center';pen.textBaseline='middle';pen.fillText(label,x0+width/2,top+14.5);
  }

  function draw() {
    ctx.drawImage(ground,0,0,w,h);
    const players=samples[frame].slice(1);
    shadows(players);
    groundMarker();
    if (trails) drawTrail();
    const actors=players.map((j,i)=>({j,i,z:project(j[0])[3]}));
    actors.sort((a,b)=>b.z-a.z).forEach(({j,i})=>actor(j,i));
    flight();football();
  }
  function refresh() {
    camera();field();draw();
  }
  function resize() {
    const rect=canvas.getBoundingClientRect();
    w=rect.width;h=rect.height;
    if (!w || !h) return;
    dpr=Math.min(window.devicePixelRatio||1,2);
    for (const c of [canvas,ground,ghost]) {
      c.width=Math.round(w*dpr); c.height=Math.round(h*dpr);
    }
    ctx.setTransform(dpr,0,0,dpr,0,0);refresh();
  }
  function view(mode) {
    [yaw,pitch]=views[mode];zoom=1;
    if (w) refresh();
  }
  view('reverse');resize();
  new ResizeObserver(resize).observe(canvas);
  return {
    view,
    orbit(dx,dy) { yaw+=dx; pitch=clamp(pitch+dy,7,89); refresh(); },
    zoom(delta) { zoom=clamp(zoom*Math.exp(delta),.68,1.95);refresh(); },
    trails(value) { trails=value;draw(); },
    show(n,locale) { frame=n;lang=locale;draw(); }
  };
}
