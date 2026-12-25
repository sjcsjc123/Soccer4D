'use strict';
(() => {
  const canvas=$('particles'), region=$('motion');
  const choices=Array.from(region.querySelectorAll('[data-motion]'));
  const paint=Array.from(region.querySelectorAll('[data-paint]'));
  const tau=2*Math.PI, clamp=(n,a,b)=>Math.min(b,Math.max(a,n));
  let sceneData, selected='02', view='speed', visible=false;
  let angle=0, pitch=.13, drag=null, request=0, raf=0, previous=0, time=0;
  const palette=['#5487ff','#1bc3fc','#37f0c3','#cafa4c','#ffab39','#ff5057'];
  let g=canvas.getContext('webgl2',{alpha:true,antialias:true,premultipliedAlpha:false,preserveDrawingBuffer:true});
  const flat=g?null:canvas.getContext('2d');
  const cache=new Map();
  // The same mesh samples are followed throughout a take. Subtract global
  // translation before differentiating, so the colors isolate the gesture.
  async function unpack(id) {
    async function read(ext) {
      const response=await fetch('replay/points/'+id+ext);
      if(!response.ok) throw Error('Motion data unavailable');
      return ext.endsWith('.json')?response.json():response.arrayBuffer();
    }
    const [data,buffer,rig,surface]=await Promise.all(
      ['.json','.bin','-rig.json','-mesh.bin'].map(read));
    data.rig=rig;
    data.mesh=new Int16Array(surface);
    if(rig.actor!==data.actor || data.mesh.length!==rig.mesh.count*3*data.frames.length ||
       !data.frames.every((f,i)=>f.frame===rig.frames[i].frame)) throw Error('Skeleton and mesh disagree');
    const raw=new Int16Array(buffer), n=data.count, frames=data.frames;
    if (raw.length!==frames.length*n*3) throw Error('Motion length mismatch');
    const out=new Float32Array(frames.length*n*4);
    for(let i=0;i<frames.length;i++) {
      const lo=Math.max(0,i-2),hi=Math.min(frames.length-1,i+2), gain=data.fps/(hi-lo);
      for(let k=0;k<n;k++){
        const p=(i*n+k)*4;
        let v2=0;
        for(let axis=0;axis<3;axis++){
          const pos=j=>raw[(j*n+k)*3+axis]*.001-frames[j].center[axis];
          const speed=(pos(hi)-pos(lo))*gain;
          v2+=speed*speed;
          out[p+axis]=pos(i)+(axis===2?frames[i].center[2]:0);
        }
        out[p+3]=Math.sqrt(v2);
      }
    }
    data.points=out;
    return data;
  }
  function initGL() {
    const p=g.createProgram();
    function compile(kind,src) {
      const shader=g.createShader(kind);
      g.shaderSource(shader,'#version 300 es\nprecision highp float;\n'+src);
      g.compileShader(shader);
      if(!g.getShaderParameter(shader,g.COMPILE_STATUS)) throw Error(g.getShaderInfoLog(shader));
      g.attachShader(p,shader);g.deleteShader(shader);
    }
    compile(g.VERTEX_SHADER,`
      layout(location=0) in vec4 point;
      uniform mat3 camera;
      uniform vec4 layoutInfo;
      uniform vec3 style;
      out vec4 tint;
      vec3 ramp(float v) {
        vec3 colors[6]=vec3[6](vec3(.33,.53,1.),vec3(.106,.765,.988),
          vec3(.216,.94,.765),vec3(.792,.98,.298),vec3(1.,.671,.224),vec3(1.,.314,.341));
        float j=clamp(v*5.,0.,4.999);int k=int(j);return mix(colors[k],colors[k+1],fract(j));
      }
      void main() {
        vec3 pos=point.xyz;
        bool shadow=style.y<0.;
        if(shadow) {pos.xy+=vec2(.28,.23)*pos.z;pos.z=0.;}
        pos.z-=.94;
        vec3 q=camera*pos;
        float zoom=6.5/(6.5-q.z);
        gl_Position=vec4((q.x*layoutInfo.x*zoom+layoutInfo.z)*layoutInfo.y,q.y*layoutInfo.x*zoom,clamp(-q.z*.19,-.97,.97),1.);
        gl_PointSize=max(1.15,layoutInfo.w*(shadow?1.9:zoom));
        vec3 rgb=ramp(style.x>.5 ? point.z/2. : point.w/5.);
        if(style.z>.5)rgb=vec3(.92,1.,.79);
        vec3 col=style.y<.8?mix(vec3(.28,.64,.61),rgb,.23):rgb;
        tint=shadow?vec4(.043,.35,.32,.012):vec4(col*(.96+.095*q.z),style.y);
      }`);
    compile(g.FRAGMENT_SHADER,`
      in vec4 tint;
      out vec4 frag;
      void main(){
        float r=length(gl_PointCoord-.5);
        if(r>.5) discard;
        frag=vec4(tint.rgb,tint.a*(1.-smoothstep(.32,.51,r)));
      }`);
    g.linkProgram(p);
    if(!g.getProgramParameter(p,g.LINK_STATUS)) throw Error(g.getProgramInfoLog(p));
    g.useProgram(p);
    const loc=name=>g.getUniformLocation(p,name);
    const viewLoc=loc('camera'),layoutLoc=loc('layoutInfo'),styleLoc=loc('style');
    const data=g.createBuffer(),ball=g.createBuffer();
    g.enableVertexAttribArray(0);
    g.enable(g.BLEND);g.blendFuncSeparate(g.SRC_ALPHA,g.ONE_MINUS_SRC_ALPHA,g.ONE,g.ONE_MINUS_SRC_ALPHA);
    g.clearColor(0,0,0,0);
    const globe=new Float32Array(700*4);
    const sphere=new Float32Array(globe.length);
    for(let i=0;i<700;i++){
      const z=1-2*(i+.5)/700, a=i*2.399963, r=.11*Math.sqrt(1-z*z);
      sphere.set([r*Math.cos(a),r*Math.sin(a),.11*z,0],i*4);
    }
    return {
      upload(values) {
        g.bindBuffer(g.ARRAY_BUFFER,data);g.bufferData(g.ARRAY_BUFFER,values,g.STATIC_DRAW);
      },
      start(mat) {
        g.viewport(0,0,canvas.width,canvas.height);
        g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT);
        g.uniformMatrix3fv(viewLoc,false,mat);
      },
      draw(index,sz,shift,opacity,diameter) {
        const row=sceneData.frames[index];
        g.disable(g.DEPTH_TEST);
        g.bindBuffer(g.ARRAY_BUFFER,data);g.vertexAttribPointer(0,4,g.FLOAT,false,0,0);
        g.uniform4f(layoutLoc,sz,canvas.height/canvas.width,shift,diameter);
        g.uniform3f(styleLoc,0,-1,0);
        g.drawArrays(g.POINTS,sceneData.count*index,sceneData.count);
        g.enable(g.DEPTH_TEST);g.clear(g.DEPTH_BUFFER_BIT);
        g.uniform3f(styleLoc,view==='height'?1:0,opacity,0);
        g.drawArrays(g.POINTS,sceneData.count*index,sceneData.count);
        if(shift!==0) return;
        const delta=row.ball.map((v,i)=>v-(i===2?0:row.center[i]));
        if(Math.hypot(...delta)>2.35)return;
        for(let j=0;j<globe.length;j+=4)for(let k=0;k<3;k++)globe[j+k]=sphere[j+k]+delta[k];
        g.bindBuffer(g.ARRAY_BUFFER,ball);g.bufferData(g.ARRAY_BUFFER,globe,g.DYNAMIC_DRAW);
        g.vertexAttribPointer(0,4,g.FLOAT,false,0,0);
        g.uniform3f(styleLoc,0,.99,1);
        g.drawArrays(g.POINTS,0,globe.length/4);
      }
    };
  }
  let renderer=g?initGL():null;
  const rigLayer=$('rig-lines'), rigButton=$('rig-toggle'), pen=rigLayer.getContext('2d');
  function drawRig(n,mat,zoom) {
    const {rig,mesh,frames}=sceneData;
    const w=canvas.width, h=canvas.height;
    pen.clearRect(0,0,w,h);
    if (rigButton.getAttribute('aria-pressed')==='false') return;
    const scale=clamp(h/495,.86,2.2), radius=3.9*scale;
    const {edges,count}=rig.mesh;
    function layer(i,sz,shift) {
      if(i<0||i>=frames.length) return;
      const center=frames[i].center;
      function project(x,y,z) {
        x-=center[0];y-=center[1];z-=.94;
        const depth=x*mat[2]+y*mat[5]+z*mat[8];
        const a=h*.5*sz*6.5/(6.5-depth);
        return [w*.5+shift*h*.5+a*(x*mat[0]+y*mat[3]),h*.5-a*(x*mat[1]+y*mat[4]+z*mat[7])];
      }
      const m=new Float32Array(count*2);
      for(let j=0;j<count;j++) {
        const k=(i*count+j)*3;
        const p=project(mesh[k]*.001,mesh[k+1]*.001,mesh[k+2]*.001);
        m[2*j]=p[0];m[2*j+1]=p[1];
      }
      pen.beginPath();
      for(let j=0;j<edges.length;j+=2) {
        const u=2*edges[j],v=2*edges[j+1];
        pen.moveTo(m[u],m[u+1]);pen.lineTo(m[v],m[v+1]);
      }
      pen.lineWidth=Math.max(.5,.58*scale);
      pen.strokeStyle=shift?'rgba(123,216,207,.26)':'rgba(210,252,255,.29)';
      pen.stroke();
      if(shift) return;
      const joints=rig.frames[i].joints.map(p=>project(...p));
      pen.save();pen.lineJoin='round';pen.lineCap='round';
      pen.beginPath();
      for(const [a,b] of rig.bones) {
        pen.moveTo(...joints[a]);pen.lineTo(...joints[b]);
      }
      pen.strokeStyle='#051519d9';pen.lineWidth=4.25*scale;pen.stroke();
      pen.strokeStyle='#e4fff5';pen.lineWidth=1.85*scale;pen.stroke();
      for (const j of [0,1,2,4,5,7,8,10,11,12,15,16,17,18,19,20,21]) {
        const [x,y]=joints[j];
        pen.beginPath();pen.arc(x,y,radius*((j===10 || j===11) ? .65 : 1),0,tau);
        pen.fillStyle='#e4ff69';pen.fill();
        pen.strokeStyle='#08251e';pen.lineWidth=1.4*scale;pen.stroke();
      }
      pen.restore();
    }
    if(w/h>1.4) {
      const offset=w/h*.63;
      layer(n-7,zoom*.88,-offset);layer(n+7,zoom*.88,offset);
    }
    layer(n,zoom,0);
  }
  rigButton.onclick=()=>{
    rigButton.setAttribute('aria-pressed',String(rigButton.getAttribute('aria-pressed')!=='true'));
    draw();
  };
  function draw() {
    if(!sceneData) return;
    const {frames,count,points}=sceneData;
    const n=clamp(Math.round(time),0,frames.length-1), w=canvas.width,h=canvas.height;
    const c=Math.cos(angle),s=Math.sin(angle),u=Math.sin(pitch),v=Math.cos(pitch);
    const rotation=[-s,-c*u,c*v,c,-s*u,s*v,0,v,u];
    const zoom=Math.min(.83,.64*w/h), dot=Math.max(1.75,h*zoom*.0068);
    if(renderer) renderer.start(rotation);
    else flat.clearRect(0,0,w,h);
    const render=(i,scale,dx,opacity,size)=>{
      if(i<0||i>=frames.length)return;
      if(renderer)return renderer.draw(i,scale,dx,opacity,size);
      flat.globalAlpha=opacity;
      for(let k=i*count*4;k<(i+1)*count*4;k+=4){
        const x=points[k],y=points[k+1],z=points[k+2]-.94;
        const lum=view==='speed'?points[k+3]/5:points[k+2]/2;
        flat.fillStyle=dx?'#507272':palette[clamp(Math.floor(lum*6),0,5)];
        flat.fillRect(w*.5+((-s*x+c*y)*scale+dx)*h*.5,h*.5-((-c*x-s*y)*u+v*z)*scale*h*.5,size,size);
      }
    };
    if(w/h>1.4) {
      const offset=w/h*.63;
      render(n-7,zoom*.88,-offset,.26,dot*.82);
      render(n+7,zoom*.88,offset,.26,dot*.82);
    }
    render(n,zoom,0,.98,dot);
    drawRig(n,rotation,zoom);
    canvas.dataset.frame=String(frames[n].frame);
  }
  function ui() {
    $('colour-title').textContent=t(view==='speed'?'相对身体中心的速度|Speed relative to body':'距地高度|Height above pitch');
    $('upper-limit').textContent=view==='speed'?'5+ m/s':'2+ m';
    for(const b of paint)b.setAttribute('aria-pressed',String(b.dataset.paint===view));
    for(const b of choices)b.setAttribute('aria-pressed',String(b.dataset.motion===selected));
  }
  function tick(now) {
    if(!visible||!sceneData||document.hidden)return;
    const dt=previous?Math.min(.1,(now-previous)/1000):0;
    if(dt>.032||!previous) {
      previous=now;
      const range=sceneData.frames.length;
      const contact=sceneData.moment-sceneData.first;
      const gain=.33-.215*Math.exp(-Math.pow((time-contact)/3.1,2));
      time=(time+dt*sceneData.fps*gain)%range;
      if(!drag)angle+=dt*.23;
      draw();
    }
    raf=requestAnimationFrame(tick);
  }
  function resume() {
    cancelAnimationFrame(raf);previous=0;
    ui();draw();
    if(visible && !document.hidden)raf=requestAnimationFrame(tick);
  }
  function reset() {
    angle=selected==='02'?-1.05:-2.75;
    pitch=.13;
    draw();
  }
  async function load(id) {
    const key=++request;
    selected=id; sceneData=null;
    region.setAttribute('aria-busy','true');
    $('mc-error').hidden=true;
    ui();
    try {
      if(!cache.has(id)) cache.set(id,unpack(id));
      const result=await cache.get(id);
      if(key!==request)return;
      sceneData=result;
      if(renderer)renderer.upload(result.points);
      time=result.moment-result.first-1;
      reset();resume();
    }catch(err){
      cache.delete(id);
      if(key===request)$('mc-error').hidden=false;
    } finally {
      if(key===request) region.removeAttribute('aria-busy');
    }
  }
  for(const b of choices)b.onclick=()=>load(b.dataset.motion);
  for(const b of paint)b.onclick=()=>{view=b.dataset.paint;ui();draw();};
  $('mc-reset').onclick=reset;
  canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY,angle,pitch];canvas.setPointerCapture(e.pointerId);};
  canvas.onpointermove=e=>{
    if(!drag)return;
    angle=drag[2]+(e.clientX-drag[0])*tau/canvas.clientWidth;
    pitch=clamp(drag[3]+(e.clientY-drag[1])*2/canvas.clientHeight,-.32,1.28);
    draw();
  };
  canvas.onlostpointercapture=()=>{drag=null;};
  canvas.onkeydown=e=>{
    const d={ArrowLeft:[-.16,0],ArrowRight:[.16,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[e.key];
    if(!d)return;
    e.preventDefault();angle+=d[0];pitch=clamp(pitch+d[1],-.32,1.28);draw();
  };
  new MutationObserver(ui).observe(document.documentElement,{attributes:true,attributeFilter:['lang']});
  new ResizeObserver(()=>{
    const scale=Math.max(1.25,Math.min(2,devicePixelRatio));
    canvas.width=Math.round(canvas.clientWidth*scale);
    canvas.height=Math.round(canvas.clientHeight*scale);
    rigLayer.width=canvas.width;rigLayer.height=canvas.height;
    draw();
  }).observe(canvas);
  new IntersectionObserver(([entry])=>{
    visible=entry.isIntersecting;
    if(visible&&!sceneData&&!request)load(selected);
    else resume();
  }).observe(region);
  document.addEventListener('visibilitychange',resume);
  ui();
})();
