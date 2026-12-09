const el = id => document.getElementById(id);
const sources = {
  looming: ['LPLC2 · 185 neurons', 'Klapoetke et al., Figure 2d–e · 8 flies · peak ΔF/F (%)', 'https://doi.org/10.1038/nature24626'],
  pursuit: ['LC10a · 275 neurons', 'Hindmarsh Sten et al., Figure 2d · 6 flies · ΔF/F₀', 'https://doi.org/10.1038/s41586-021-03714-w'],
  vinegar: ['γ Kenyon cells · 1,557 neurons', 'Aragon et al., Figure 6 · 3 flies · ΔF/F₀', './vinegar.html']
};
let rows, row, timer, references;
const arm = r => r.arm + ' · ' + r.state;
function menu(id, values) {
  const s = el(id), prior = s.value;
  s.replaceChildren(...[...new Set(values)].map(v => new Option(v, v)));
  if ([...s.options].some(o => o.value === prior)) s.value = prior;
  return s.value;
}
function stop() { clearInterval(timer); timer = null; el('play').textContent = 'Play'; }
function choose() {
  stop();
  let pool = rows;
  for (const [id,field] of [['benchmark',r=>r.benchmark],['wiring',r=>r.wiring],['intervention',arm],['trial',r=>r.cue+' · seed '+r.seed]]) {
    const value=menu(id,pool.map(field));
    pool=pool.filter(r=>field(r)===value);
  }
  row=pool[0];
  el('scrub').max=row.times.length-1;
  el('scrub').value=Math.max(0,row.times.indexOf(0));
  const [name,source,url]=sources[row.benchmark];
  el('population').textContent=name;
  const link=document.createElement('a');link.href=url;link.textContent=source;
  el('reference').replaceChildren(link);
  el('estimate').textContent=references[row.benchmark]+(row.adjusted ?
    ' This trial’s stimulus-minus-blank mean was '+row.adjusted.primary.toFixed(3)+' spikes/s per cell.' : ' This recording is the matched blank.');
  draw();
}
function context(id) {
  const c=el(id), ctx=c.getContext('2d');ctx.clearRect(0,0,c.width,c.height);return ctx;
}
function line(ctx,points,color,width=2) {
  ctx.beginPath();points.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));
  ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();
}
function draw() {
  const i=Number(el('scrub').value), t=row.times[i], pose=row.poses[i+1];
  el('clock').textContent=(t/1000).toFixed(2)+' s';
  const stim=context('stim');
  if (row.retina) {
    const f=row.retina.findLast(r=>r.ms<=t);
    stim.fillStyle='#bcbcbc';stim.fillRect(0,0,480,240);
    if(f.visible) {
      const grey=Math.round(255*Math.sqrt(f.foreground));
      stim.fillStyle='rgb('+[grey,grey,grey].join(',')+')';
      stim.beginPath();stim.arc(240-2*f.bearing,120,(row.cue==='luminance'?60:f.diameter),0,2*Math.PI);stim.fill();
    }
    el('exposure').textContent=f.visible ? f.darkColumns+' retinal columns · '+f.diameter.toFixed(1)+'° diameter · '+f.bearing.toFixed(1)+'° bearing · '+f.speed+'°/s azimuth' : 'Uniform background · blank or stimulus off';
  } else {
    const strength=row.drive[i].strength;
    stim.font='22px system-ui';stim.fillStyle='#185642';stim.fillText(strength?'Bilateral vinegar pulse':'Clean air',28,115);
    el('exposure').textContent='Delivered strength '+strength+' · left and right antennae';
  }
  const ctx=context('pose'), yaw=pose.yaw_rad, center=pose.xyz_cm;
  const segments=row.legs?.[i];
  ctx.save();ctx.translate(240,120);
  if(segments) {
    for(const leg of segments) line(ctx,leg.map(p=>[(p[0]-center[0])*340,-(p[1]-center[1])*340]),'#3a4738',3);
  }
  ctx.rotate(-yaw);ctx.fillStyle='#594637';ctx.beginPath();ctx.ellipse(0,0,26,10,0,0,2*Math.PI);ctx.fill();
  ctx.beginPath();ctx.arc(25,0,8,0,2*Math.PI);ctx.fill();ctx.restore();
  el('behavior').textContent=pose.behavior+' · position '+center.map(x=>x.toFixed(2)).join(', ')+' cm · yaw '+(yaw*180/Math.PI).toFixed(0)+'°';
  const blank=rows.find(r=>r.benchmark===row.benchmark&&r.wiring===row.wiring&&r.seed===row.seed&&arm(r)===arm(row)&&r.cue.endsWith('Blank'));
  const curves=row.benchmark==='pursuit' ? [row.traces.left,row.traces.right] : [row.traces.primary];
  curves.push(blank.traces.primary);
  const tr=context('trace'), max=Math.max(1,...curves.flat());
  const x=j=>48+935*j/(row.times.length-1), y=v=>173-154*v/max;
  curves.forEach((curve,k)=>line(tr,curve.map((v,j)=>[x(j),y(v)]),['#12664d','#97511e','#73809a'][k===curves.length-1?2:k]));
  line(tr,[[x(i),8],[x(i),174]],'#262b30',1);
  tr.fillStyle='#333';tr.font='14px system-ui';tr.fillText(max.toFixed(1),3,21);tr.fillText('0',22,174);
  for(const j of [0,row.times.indexOf(0),row.times.length-1]) tr.fillText((row.times[j]/1000).toFixed(2)+' s',x(j)-14,195);
  el('legend').textContent=(row.benchmark==='pursuit'?'Left LC10a in green, right in orange':'Recorded trial in green')+' · matched pooled blank in grey · spikes/s per cell · '+row.cutEdges+' effective outgoing edges cut';
}
try {
  const get=async name=>{const r=await fetch('./'+name+'.json');if(!r.ok)throw Error('Missing '+name);return r.json();};
  [rows,references]=await Promise.all([get('benchmark-replays'),get('benchmark-references')]);
  for(const id of ['benchmark','wiring','intervention','trial']) el(id).onchange=choose;
  el('scrub').oninput=()=>{stop();draw();};
  el('play').onclick=()=>{if(timer){stop();return;}if(+el('scrub').value===+el('scrub').max)el('scrub').value=0;
    el('play').textContent='Pause';timer=setInterval(()=>{el('scrub').stepUp();draw();if(+el('scrub').value===+el('scrub').max)stop();},50);};
  choose();
} catch(e) {el('status').textContent=e.message;}
