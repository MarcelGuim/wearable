(() => {
  'use strict';
  const el = id => document.getElementById(id);
  const palette = ['#72e2cd','#ffc284','#fea7be'];
  const elapsed = s => Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0');
  const num = (v, digits=0) => Number(v).toLocaleString(undefined,{maximumFractionDigits:digits});
  const magnitude = row => Math.hypot(...row.slice(1));
  function tile(parent, name) {
    const box = document.createElement('article'), title=document.createElement('h4');
    const value=document.createElement('output'), chart=document.createElement('canvas'), note=document.createElement('small');
    box.className='sensor-tile'; title.textContent=name;
    chart.setAttribute('role','img'); chart.setAttribute('aria-label',name+' over time');
    box.append(title,value,chart,note);parent.append(box);
    return {value,chart,note};
  }
  function plot(canvas, lines, from, to, gap, cursor, axisColor=palette) {
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if (!w || !h) return;
    const dpr=window.devicePixelRatio || 1;
    canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
    const c=canvas.getContext('2d');c.scale(dpr,dpr);
    const left=38,right=w-5,top=8,base=h-18;
    const x=t=>left+(right-left)*(t-from)/Math.max(.001,to-from);
    c.strokeStyle='#324859';c.lineWidth=1;
    for (const f of [0,.5,1]) {
      const y=top+(base-top)*f;c.beginPath();c.moveTo(left,y);c.lineTo(right,y);c.stroke();
    }
    let lo=Infinity,hi=-Infinity;
    for (const line of lines) for(const [,v] of line){lo=Math.min(lo,v);hi=Math.max(hi,v);}
    if(lo===hi){lo-=1;hi+=1;}
    if(Number.isFinite(lo)){
      c.fillStyle='#adbfce';c.font='10px system-ui';c.textAlign='right';
      c.fillText(num(hi,Math.abs(hi)<5?2:0),left-5,top+6);
      c.fillText(num(lo,Math.abs(lo)<5?2:0),left-5,base);
      c.textAlign='left';
    }
    lines.forEach((line,i)=>{
      c.beginPath();c.strokeStyle=c.fillStyle=axisColor[i];c.lineWidth=1.5;
      let last=-Infinity;
      for(const [t,v] of line){
        const px=x(t),py=base-3-(base-top-6)*(v-lo)/(hi-lo);
        if(t-last>gap){c.moveTo(px,py);c.fillRect(px,py,1.5,1.5);}else c.lineTo(px,py);
        last=t;
      }
      c.stroke();
    });
    if(cursor!=null){c.strokeStyle='#e1edf3';c.setLineDash([2,3]);c.beginPath();c.moveTo(x(cursor),top);c.lineTo(x(cursor),base);c.stroke();c.setLineDash([]);}
    c.fillStyle='#aebfce';c.font='10px system-ui';c.fillText(from<0?'−5 s':'0:00',left,h-2);
    c.textAlign='right';c.fillText(from<0?'Now':elapsed(to),right,h-2);
  }
  const liveCards=['Head rotation','Acceleration','Optical pulse'].map(n=>tile(el('sensor-live-cards'),n));
  let lastMuse=null;
  function live(muse){
    for(const [id,key] of [['gyro-link','turn_control'],['pulse-link','pulse_control']]){
      el(id).disabled=Boolean(muse?.physical);
      if(muse?.physical)el(id).checked=Boolean(muse[key]);
    }
    lastMuse=muse;
    for(const [id,prop] of [['gyro-link','turn_control'],['pulse-link','pulse_control']]){
      const box=el(id);box.disabled=Boolean(muse?.physical);
      if(box.disabled)box.checked=Boolean(muse[prop]);
    }
    const traces=muse?.motion?.traces || {};
    liveCards.forEach((card,i)=>{
      let lines=[],v=null,note;
      if(i<2){
        const rows=traces[i===0?'gyro':'accel'] || [];
        lines=[1,2,3].map(k=>rows.map(r=>[r[0],r[k]]));
        if(rows.length && rows.at(-1)[0]>-.5)v=magnitude(rows.at(-1));
        card.value.value=v==null?'—':num(v,i===0?1:2)+(i===0?' °/s':' g');
        note='X · mint   Y · amber   Z · rose';
      }else{
        lines=['ppg1','ppg2','ppg3'].map(k=>{
          const rows=traces[k] || [];
          if(!rows.length)return [];
          const vals=rows.map(r=>r[1]).sort((a,b)=>a-b),center=vals[Math.floor(vals.length/2)];
          const span=Math.max(1,vals.at(-1)-center,center-vals[0]);
          return rows.map(([t,x])=>[t,(x-center)/span]);
        });
        v=muse?.motion?.bpm;
        card.value.value=v==null?'— BPM':num(v)+' BPM';
        note='Optical channels 1–3 · individually scaled';
        if(v==null && lines.some(l=>l.length))note+=' · waiting for a steady pulse';
      }
      card.note.textContent=lines.some(l=>l.length)?note:'Waiting for samples';
      plot(card.chart,lines,-5,0,.35,null);
    });
  }
  new ResizeObserver(()=>live(lastMuse)).observe(el('sensor-live-cards'));
  window.museSensors={live};
})();
