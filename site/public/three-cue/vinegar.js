const el = id => document.getElementById(id);
const mean = rows => rows[0].map((_, i) => rows.reduce((s, row) => s + row[i], 0) / rows.length);
let data, frames, arena, playing = false, started;

function surface(canvas) {
  const {width, height} = canvas.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = canvas.getContext('2d');
  ctx.scale(scale, scale);
  return {ctx, width, height};
}

function chart(id, rows, blank, seconds) {
  const {ctx, width, height} = surface(el(id));
  const left = 47, top = 12, bottom = height - 24;
  const low = Math.min(0, ...rows.flat(), ...(blank || []));
  const high = Math.max(low + 0.001, 0, ...rows.flat(), ...(blank || []));
  const x = t => left + (width-left-10)*(t+2)/8;
  const y = v => bottom-(bottom-top)*(v-low)/(high-low);
  ctx.fillStyle = '#ede6cc'; ctx.fillRect(x(0), top, x(3)-x(0), bottom-top);
  ctx.font = '12px system-ui'; ctx.fillStyle = '#485349';
  for (const t of [-2,0,1,3,6]) ctx.fillText(t+' s',x(t)-9,height-4);
  for (const v of [low,high]) ctx.fillText(v.toFixed(2),0,y(v)+3);
  function path(values, color, weight) {
    ctx.beginPath();
    values.forEach((v,i)=>i ? ctx.lineTo(x(data.seconds[i]),y(v)) : ctx.moveTo(x(data.seconds[i]),y(v)));
    ctx.strokeStyle=color; ctx.lineWidth=weight; ctx.stroke();
  }
  path(rows[0].map(()=>0),'#999',0.7);
  if (blank) {
    ctx.fillStyle='#abd4ba'; ctx.beginPath();
    data.seconds.forEach((t,i)=>ctx.lineTo(x(t),y(Math.max(...rows.map(row=>row[i])))));
    for(let i=data.seconds.length-1;i>=0;i--) ctx.lineTo(x(data.seconds[i]),y(Math.min(...rows.map(row=>row[i]))));
    ctx.closePath(); ctx.fill();
    ctx.setLineDash([5,3]); path(blank,'#765383',1.5); ctx.setLineDash([]);
  } else rows.forEach((row,i)=>path(row,['#91a5c0','#d29573','#abab8b'][i],1.2));
  path(mean(rows),blank?'#175436':'#263747',2.5);
  ctx.fillStyle='#313b33'; ctx.fillRect(x(seconds),top,1,bottom-top);
}

function show() {
  if (!frames || !data) return;
  const i=Number(el('time').value), frame=frames[i], s=frame.ms/1000;
  el('clock').textContent=s.toFixed(2)+' s';
  el('phase').textContent=s<0?'Baseline · clean air':s<3?'Vinegar on · both antennae':'Recovery · clean air';
  if (arena) arena.draw(frame);
  else {
    const {ctx,width,height}=surface(el('overhead'));
    const r=Math.min(width,height)*0.46;
    ctx.strokeStyle='#aac8b4';ctx.beginPath();ctx.arc(width/2,height/2,r,0,2*Math.PI);ctx.stroke();
    ctx.beginPath();
    for(const f of frames.slice(0,i+1)) ctx.lineTo(width/2+f.center[0]*r/6,height/2-f.center[1]*r/6);
    ctx.stroke();
    ctx.fillStyle='#ffd390';ctx.beginPath();ctx.arc(width/2+frame.center[0]*r/6,height/2-frame.center[1]*r/6,4,0,2*Math.PI);ctx.fill();
  }
  chart('real',data.flies,null,s); chart('model',data.pulses,mean(data.blanks),s);
}

function stop() { playing=false; el('play').textContent='Play'; }
function tick(now) {
  if (!playing) return;
  el('time').value=Math.min(frames.length-1,Math.floor((now-started)/50));
  show();
  if (Number(el('time').value)===frames.length-1) stop();
  else requestAnimationFrame(tick);
}
async function load(url) {
  const response=await fetch(url);
  if(!response.ok) throw Error('Unable to load '+url);
  return response.json();
}
try {
  [data,frames]=await Promise.all([load('./vinegar-data.json'),load('./vinegar-poses.json')]);
  el('time').max=frames.length-1; el('time').disabled=el('play').disabled=false;
  el('time').oninput=()=>{stop();show();};
  el('play').onclick=()=>{
    if(playing){stop();return;}
    if(Number(el('time').value)===frames.length-1) el('time').value=0;
    playing=true; el('play').textContent='Pause';started=performance.now()-Number(el('time').value)*50;tick(performance.now());
  };
  el('scores').textContent='Response-shape correlation, onset to +6 s: '+data.pearson.toFixed(3)+
    '. First-second mean: living flies '+data.realEarly.toFixed(3)+' ΔF/F₀; model '+data.modelEarly.toFixed(2)+' filtered spikes/s per cell.';
  el('mode').textContent='Top-down arena · recorded fly position';show();window.addEventListener('resize',show);
  try {
    el('arena').hidden=false;
    const {createArena}=await import('./arena-renderer/arena.js');
    arena=await createArena(el('arena'),location.pathname.includes('/three-cue/')?'../':'./');
    el('overhead').hidden=true;el('mode').textContent='Drag to orbit · scroll to zoom';show();
  } catch { el('arena').hidden=true; }
} catch(error) { el('mode').textContent=error.message; }
