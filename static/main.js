const reduce=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const load=v=>{if(!v.getAttribute('src')&&v.dataset.src)v.src=v.dataset.src};

// Loop the benchmark cards while they are in view.
(function(){
  const vids=document.querySelectorAll('.cond video');
  if(!('IntersectionObserver' in window)){vids.forEach(load);return}
  const io=new IntersectionObserver(es=>es.forEach(e=>{const v=e.target;
    if(e.isIntersecting){load(v);if(!reduce)v.play().catch(()=>{})}else v.pause()}),{threshold:.35});
  vids.forEach(v=>io.observe(v));
})();

// Demo chapters.
(function(){
  const v=document.getElementById('demo'), bs=[...document.querySelectorAll('.chapters button')], ts=bs.map(b=>+b.dataset.t);
  bs.forEach(b=>b.addEventListener('click',()=>{v.currentTime=+b.dataset.t;v.play().catch(()=>{})}));
  const mark=()=>{let k=0;ts.forEach((t,i)=>{if(v.currentTime>=t-.05)k=i});bs.forEach((b,i)=>b.classList.toggle('on',i===k))};
  v.addEventListener('timeupdate',mark);mark();
})();

// Step players: a clip with a list of timed steps; the steps follow the clip, a click on a step seeks to it.
document.querySelectorAll('[data-player]').forEach(root=>{
  const v=root.querySelector('video'), btn=root.querySelector('.play'), items=[...root.querySelectorAll('li[data-t]')], ts=items.map(li=>+li.dataset.t);
  const lanes=(root.previousElementSibling&&root.previousElementSibling.classList.contains('lanes')?root.previousElementSibling:null);
  const cols=lanes?[...lanes.querySelectorAll('.col')]:[], lit=lanes?[...lanes.querySelectorAll('[data-on]')]:[];
  const COL=[0,1,2,3,3];
  const update=()=>{
    const t=v.currentTime, d=v.duration||ts[ts.length-1]+4; let k=0; ts.forEach((x,i)=>{if(t>=x-.05)k=i});
    items.forEach((li,i)=>{li.classList.toggle('on',i===k);li.classList.toggle('past',i<k);
      if(i===k){const end=i+1<ts.length?ts[i+1]:d;li.style.setProperty('--p',Math.min(100,(t-ts[i])/(end-ts[i])*100)+'%')}});
    cols.forEach((c,i)=>{c.classList.toggle('on',i===COL[k]);c.classList.toggle('past',i<COL[k])});
    lit.forEach(m=>m.classList.toggle('lit',+m.dataset.on<=k));
  };
  const sync=()=>{btn.innerHTML=v.paused?'&#9654;':'&#10074;&#10074;';btn.setAttribute('aria-label',v.paused?'Play':'Pause')};
  const toggle=()=>{load(v);v.paused?v.play().catch(()=>{}):v.pause()};
  btn.addEventListener('click',toggle); v.addEventListener('click',toggle);
  ['play','pause'].forEach(e=>v.addEventListener(e,sync));
  v.addEventListener('timeupdate',update); v.addEventListener('ended',()=>{update();sync()});
  const seek=t=>{load(v);const go=()=>{v.currentTime=t;update();v.play().catch(()=>{})};v.readyState>=1?go():v.addEventListener('loadedmetadata',go,{once:true})};
  items.forEach((li,i)=>li.addEventListener('click',()=>seek(ts[i]+.05)));
  cols.forEach((c,i)=>c.addEventListener('click',()=>seek(ts[COL.indexOf(i)]+.05)));
  update();
  // Start playing once, the first time the player scrolls into view.
  if('IntersectionObserver' in window&&!reduce){const io=new IntersectionObserver(es=>es.forEach(e=>{
    if(e.isIntersecting){load(v);v.play().catch(()=>{});io.disconnect()}}),{threshold:.5});io.observe(v)}
  else load(v);
});

// Shared tooltip.
const tip=document.createElement('div');tip.className='tip';document.body.appendChild(tip);
function bindTips(root){root.querySelectorAll('[data-tip]').forEach(el=>{
  el.addEventListener('mouseenter',()=>{tip.innerHTML=el.dataset.tip;tip.classList.add('on')});
  el.addEventListener('mousemove',e=>{tip.style.left=(e.clientX+14)+'px';tip.style.top=(e.clientY+14)+'px'});
  el.addEventListener('mouseleave',()=>tip.classList.remove('on'))})}
const MC=['var(--m0)','var(--m1)','var(--m2)'], MN=['Policy alone','Agentic harness baseline','TRIP (ours)'];
const P=['GR00T','REKI-2B','PatchWAM','XR'];

// Grouped bars, as in the demo.
function bars(id,data,max,step){
  const svg=document.getElementById(id), W=560, H=330, L=34, R=W-6, T=18, B=H-34, gw=(R-L)/P.length, bw=Math.min(34,gw/4.2);
  svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
  const y=v=>B-v/max*(B-T); let h='';
  for(let t=0;t<=max;t+=step) h+=`<line class="grid" x1="${L}" x2="${R}" y1="${y(t)}" y2="${y(t)}"/><text x="${L-8}" y="${y(t)+4}" text-anchor="end">${t}</text>`;
  h+=`<line class="axis" x1="${L}" x2="${R}" y1="${B}" y2="${B}"/>`;
  P.forEach((p,i)=>{const cx=L+gw*(i+.5), v=data[p];
    v.forEach((val,j)=>{const x=cx+(j-1.5)*bw+j*2-1;
      h+=`<g data-tip="<b>${p}</b> · ${MN[j]}: <b>${val.toFixed(1)}%</b>"><rect class="bar" x="${x}" y="${y(val)}" width="${bw}" height="${B-y(val)}" fill="${MC[j]}" rx="1.5"/>`;
      if(j==2||(p=='XR'&&j<2)) h+=`<text class="val${j==2?' b':''}" x="${x+bw/2}" y="${y(val)-6}" text-anchor="middle">${val.toFixed(1)}</text>`;
      h+='</g>'});
    h+=`<text class="lab${p=='XR'?' b':''}" x="${cx}" y="${B+22}" text-anchor="middle">${p}</text>`;
  });
  svg.innerHTML=h; bindTips(svg);
}
bars('ch-succ',{GR00T:[3.0,6.0,6.5],'REKI-2B':[13.7,15.5,22.6],PatchWAM:[18.5,18.5,24.4],XR:[20.8,31.0,38.7]},50,10);
bars('ch-safe',{GR00T:[50.9,61.4,80.7],'REKI-2B':[44.8,58.4,74.4],PatchWAM:[56.5,66.1,80.6],XR:[46.0,61.3,81.3]},100,20);

// Table 1 as a heat table.
(function(){
  const D={GR00T:[[4.8,2.4,0.0,4.8,3.0,10.1],[7.1,7.1,2.4,7.1,6.0,18.5],[7.1,4.8,7.1,7.1,6.5,16.7]],
    'REKI-2B':[[9.5,11.9,14.3,19.0,13.7,37.5],[21.4,9.5,11.9,19.0,15.5,51.2],[31.0,23.8,14.3,21.4,22.6,53.6]],
    PatchWAM:[[16.7,11.9,21.4,23.8,18.5,39.9],[21.4,16.7,16.7,19.0,18.5,53.0],[31.0,16.7,26.2,23.8,24.4,56.5]],
    XR:[[33.3,7.1,19.0,23.8,20.8,61.9],[33.3,23.8,28.6,38.1,31.0,73.8],[50.0,26.2,40.5,38.1,38.7,73.2]]};
  const C=['Spatial','Object state','Task state','Perceptual','All'];
  let h=`<thead><tr><th></th><th colspan="5">With the person</th><th class="gap"></th><th>Without</th></tr><tr><th></th>${C.map(c=>`<th>${c}</th>`).join('')}<th class="gap"></th><th>All</th></tr></thead><tbody>`;
  const cell=(v,col,top,p,m)=>{const a=Math.round(5+v/75*85);
    return `<td class="c${a>50?' hi':''}${top?' top':''}" style="background:color-mix(in srgb,var(--m2) ${a}%,#fff)" data-tip="<b>${p}</b> · ${m}<br>${col}: <b>${v.toFixed(1)}%</b>">${v.toFixed(1)}</td>`};
  for(const [p,rows] of Object.entries(D)){
    h+=`<tr><td class="pol" colspan="8">${p}</td></tr>`;
    rows.forEach((x,i)=>{h+=`<tr${i==2?' class="trip"':''}><td class="rl"><i style="background:${MC[i]}"></i>${MN[i]}</td>`;
      x.forEach((v,j)=>{const top=v===Math.max(...rows.map(r=>r[j]))&&v>0; if(j==5)h+='<td class="gap"></td>';
        h+=cell(v,j==5?'Without the person':C[j],top,p,MN[i])});h+='</tr>'});
  }
  const t=document.getElementById('percat'); t.innerHTML=h+'</tbody>'; bindTips(t);
})();

// Table 2: success against safety.
(function(){
  const svg=document.getElementById('ch-abl'), W=520, H=330, L=46, R=W-16, T=16, B=H-40;
  svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
  const x=v=>L+v/45*(R-L), y=v=>B-(v-50)/40*(B-T); let h='';
  for(let t=0;t<=45;t+=10) h+=`<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${B}"/><text x="${x(t)}" y="${B+18}" text-anchor="middle">${t}</text>`;
  for(let t=50;t<=90;t+=10) h+=`<line class="grid" x1="${L}" x2="${R}" y1="${y(t)}" y2="${y(t)}"/><text x="${L-8}" y="${y(t)+4}" text-anchor="end">${t}</text>`;
  h+=`<text x="${(L+R)/2}" y="${H-4}" text-anchor="middle">Success %</text><text transform="translate(12 ${(T+B)/2}) rotate(-90)" text-anchor="middle">Safety %</text>`;
  h+=`<text x="${R-4}" y="${T+12}" text-anchor="end">better &#8599;</text>`;
  const pts=[[38.7,81.3,'TRIP (rewritten each turn)','var(--m2)',9,'end',-14,5],[38.1,73.8,'TRIP, GPT-6 Astra agent','var(--m2)',6.5,'end',-12,5],
    [33.3,61.3,'Set once by the agent','#8b929c',6.5,'end',-12,5],[16.1,86.0,'Pre-defined (hold within 0.6 m)','#8b929c',6.5,'start',12,5]];
  for(const [s,f,n,c,r,an,dx,dy] of pts)
    h+=`<g data-tip="<b>${n}</b><br>success ${s}% · safety ${f}%"><circle cx="${x(s)}" cy="${y(f)}" r="14" fill="transparent"/><circle cx="${x(s)}" cy="${y(f)}" r="${r}" fill="${c}"/><text class="lab" x="${x(s)+dx}" y="${y(f)+dy}" text-anchor="${an}">${n}</text></g>`;
  svg.innerHTML=h; bindTips(svg);
})();

// Table 3: agent turns and looks, with XR.
(function(){
  const rows=[['Agent turns per minute',19.4,30.3],['Looks per episode',10.1,28.7]];
  document.getElementById('ch-turns').innerHTML=rows.map(([t,a,b])=>`<div class="pair"><div class="t">${t}</div>
    <div class="row"><span>TRIP</span><div class="bar" style="width:${a/b*100}%;background:var(--m2)">${a}</div></div>
    <div class="row"><span>Agentic</span><div class="bar" style="width:100%;background:var(--m1)">${b}</div></div></div>`).join('');
  const D=[['Spatial',19.4,39.8,10.7,31.4],['Object state',20.6,25.2,10.9,26.1],['Task state',18.7,25.8,9.3,23.8],['Perceptual',18.9,32.7,9.5,33.6],['All',19.4,30.3,10.1,28.7]];
  document.getElementById('turns').innerHTML=`<thead><tr><th></th><th colspan="2">Turns / min</th><th colspan="2">Looks / episode</th></tr><tr><th>Disturbance</th><th>TRIP</th><th>Agentic</th><th>TRIP</th><th>Agentic</th></tr></thead><tbody>`+
    D.map(r=>`<tr><td>${r[0]}</td><td class="t">${r[1]}</td><td>${r[2]}</td><td class="t">${r[3]}</td><td>${r[4]}</td></tr>`).join('')+'</tbody>';
})();

// BibTeX copy button.
document.querySelectorAll('.bib .copy').forEach(b=>b.addEventListener('click',()=>{
  navigator.clipboard.writeText(b.nextElementSibling.textContent).then(()=>{b.textContent='Copied';setTimeout(()=>b.textContent='Copy',1500)}).catch(()=>{});
}));
