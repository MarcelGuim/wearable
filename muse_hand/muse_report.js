(() => {
  'use strict';
  const el = id => document.getElementById(id);
  const history = el('report-history'), electrode = el('report-electrode'), wave = el('report-wave');
  const colors = ['#7edfc4', '#89cafa', '#edae86', '#c5aafa'];
  const fmt = value => Number(value || 0).toLocaleString(undefined, {maximumFractionDigits:1});
  const clock = value => Math.floor(value/60) + ':' + String(Math.floor(value%60)).padStart(2,'0');
  let newest = '', selection = '', reports = [], envelope = null;
  const electrodes = ['TP9','AF7','AF8','TP10'];
  const fingerBands = ['Delta','Theta','Alpha','Beta','Gamma'];
  const fingers = ['Thumb','Index','Middle','Ring','Little'];
  const ink = [...colors, '#efb4cb'];

  // Points contain a time in seconds followed by the channels. A null point
  // breaks the line, so gaps never look like measured signal.
  function drawLanes(canvas, points, labels, duration, options = {}) {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const c = canvas.getContext('2d');
    c.scale(ratio, ratio);
    const left = 66, right = width - 12, top = 6, bottom = height - 21;
    const lane = (bottom - top) / labels.length;
    const x = time => left + time / duration * (right - left);
    const values = points.filter(Boolean);
    const scale = options.decibels
      ? Math.max(3, ...values.flatMap(p => p.slice(1).map(Math.abs))) : null;
    c.font = '11px system-ui';
    for (let index = 0; index <= 4; index++) {
      const time = duration * index / 4;
      c.strokeStyle = '#26394c'; c.beginPath();
      c.moveTo(x(time), top); c.lineTo(x(time), bottom); c.stroke();
      c.fillStyle = '#aabfd0'; c.textAlign = index === 4 ? 'right' : index === 0 ? 'left' : 'center';
      const seconds = options.live ? time - duration : time + (options.start || 0);
      c.fillText(options.live && index === 4 ? 'Now' : seconds + ' s', x(time), height-4);
    }
    labels.forEach((label, i) => {
      const mid = top + lane * (i + .5), column = i + 1;
      const center = options.decibels || !values.length ? 0 : values.reduce((sum, p) => sum+p[column], 0)/values.length;
      const span = scale || Math.max(8,...values.map(p => Math.abs(p[column]-center)));
      c.strokeStyle = '#385063'; c.beginPath(); c.moveTo(left, mid); c.lineTo(right, mid); c.stroke();
      c.textAlign = 'left'; c.fillStyle = ink[i]; c.font='600 12px system-ui'; c.fillText(label,2,mid-1);
      c.fillStyle='#aabfd0'; c.font='10px system-ui';
      c.fillText(options.decibels ? fingers[i] : values.length ? '±'+Math.ceil(span) : 'counts',2,mid+12);
      c.strokeStyle = ink[i]; c.fillStyle = ink[i]; c.lineWidth = 1.5; c.beginPath();
      let previous = false;
      for (const p of points) {
        if (!p) {previous=false; continue;}
        const px = x(p[0]), py = mid - (p[column]-center) / span * lane * .42;
        if (previous) c.lineTo(px,py);
        else { c.moveTo(px,py); c.fillRect(px-1,py-1,2,2); }
        previous = true;
      }
      c.stroke(); c.lineWidth=1;
    });
    return scale;
  }

  let trend = [], lastSample = -1, lastTime = null, sequence = '';
  window.museWaves = {live(muse, visible) {
    if (!visible || !muse) {trend=[]; lastSample=-1; lastTime=null; sequence='';}
    if (!visible) return;
    window.museSensors?.live(muse);
    const engagement=muse?.bands?.engagement;
    el('engagement-value').textContent=Number.isFinite(engagement)?engagement.toFixed(2)+'×':'—';
    const ratio=muse?.bands?.slow_fast_ratio;
    el('slow-fast-value').textContent=Number.isFinite(ratio)?ratio.toLocaleString(undefined,{maximumSignificantDigits:3}):'—';
    el('slow-fast-note').textContent=Number.isFinite(ratio)
      ? 'Two-second window · linear power across usable electrodes.'
      : muse?.connection_status==='connected' || muse?.connection_status==='partial'
        ? 'Waiting for measurable beta and gamma power.'
        : muse?.connection_detail || 'Connect the Muse to see the ratio.';
    const rows = muse?.trace || [];
    drawLanes(el('live-wave'),rows.map((row,i)=>[2-(rows.length-1-i)/128,...row]),electrodes,2,{live:true});
    el('live-wave-note').textContent = rows.length
      ? 'Last 2 seconds · signal counts · each electrode has its own scale.'
      : muse?.connection_detail || 'Connect the Muse to see all four electrode waves.';
    const now = performance.now()/1000, changes = muse?.bands?.change_db;
    const segment = muse ? muse.retries+'/'+muse.packet_gaps : '';
    if (lastTime !== null && (!changes || now-lastTime > 1.6 || segment !== sequence || muse.samples < lastSample)) {
      if (trend.length && trend[trend.length-1] !== null) trend.push(null);
    }
    if (changes && muse.samples !== lastSample) {
      trend.push([now,...changes]); lastSample=muse.samples; lastTime=now;
    }
    sequence=segment;
    while (trend.length && (!trend[0] || trend[0][0]<now-20)) trend.shift();
    const points = trend.map(p=>p && [p[0]-now+20,...p.slice(1)]);
    const scale = drawLanes(el('band-trend'),points,fingerBands,20,{decibels:true,live:true});
    el('band-trend-note').textContent = changes
      ? 'Last 20 seconds · power relative to rest · shared scale ±'+Math.ceil(scale || 3)+' dB.'
      : muse?.connection_detail || 'Keep still for six seconds after connecting to measure resting power.';
  }};

  const seek = el('report-seek'), detail = el('report-detail');
  let detailPoints = [], detailRequest;
  function drawDetail() {
    drawLanes(detail,detailPoints,electrodes,2,{start:Number(seek.value)});
  }
  async function loadDetail() {
    detailRequest?.abort();
    const request = detailRequest = new AbortController();
    const second = Number(seek.value);
    detailPoints=[]; drawDetail();
    el('report-offset').value = clock(second);
    el('report-detail-note').textContent = 'Loading electrode samples…';
    try {
      const response = await fetch('/api/muse-recordings/'+encodeURIComponent(selection)+'/detail/'+second,{signal:request.signal});
      if (!response.ok) throw new Error();
      const data = await response.json();
      if (request !== detailRequest) return;
      detailPoints=data.points; drawDetail();
      el('report-detail-note').textContent = detailPoints.length
        ? '256 samples per second · signal counts · each electrode has its own scale.'
        : 'No samples recorded in this interval.';
    } catch {
      if (!request.signal.aborted) el('report-detail-note').textContent='Could not load these electrode samples.';
    }
  }
  seek.addEventListener('input', loadDetail);
  new ResizeObserver(drawDetail).observe(detail);

  function node(tag, text) {
    const item = document.createElement(tag);
    if (text != null) item.textContent = text;
    return item;
  }

  function quality(r) {
    const rate = r.sample_rate_hz || 256, partial = r.partial_samples || 0;
    const groups = [
      ['Four electrodes', (r.usable_samples-partial)/rate, colors[0]],
      ['Reduced electrodes', partial/rate, colors[1]],
      ['Recalibrating', r.calibrating_samples/rate, colors[3]],
      ['Poor contact', r.poor_contact_samples/rate, colors[2]],
      ['Missing', r.estimated_missing_seconds || 0, '#8695a6']
    ];
    const list = el('report-quality'), strip = el('report-strip');
    list.replaceChildren(); strip.replaceChildren();
    for (const [name,seconds,color] of groups) {
      if (!seconds && name === 'Reduced electrodes' && r.partial_samples == null) continue;
      const slice = node('span'), dot = node('i'), row = node('div');
      slice.style.flexGrow = String(seconds); slice.style.background = dot.style.background = color;
      slice.title = name + ' · ' + fmt(seconds) + ' s'; strip.append(slice);
      row.className='quality-row'; row.append(dot,node('span',name),node('output',fmt(seconds)+' s')); list.append(row);
    }
  }

  function power(r) {
    const values = Object.entries(r.mean_band_db || {});
    const extent = Math.max(1,...values.map(([,n])=>Math.abs(n || 0)));
    const list = el('report-power'); list.replaceChildren();
    for (const [name,value] of values) {
      const row = node('div'), track = node('div'), bar = node('i');
      row.className = 'power-row'; track.className = 'power-track';
      const width = 50*Math.abs(value || 0)/extent;
      bar.style.width = width+'%'; bar.style.left = (value < 0 ? 50-width : 50)+'%';
      bar.style.background = value < 0 ? '#91b9ed' : colors[0];
      track.append(bar);
      row.append(node('span',name[0].toUpperCase()+name.slice(1)),track,node('output',value == null ? '—' : (value>0?'+':'')+fmt(value)+' dB'));
      list.append(row);
    }
  }

  function draw() {
    const width = wave.clientWidth, height = wave.clientHeight;
    if (!width || !height) return;
    const dpr = window.devicePixelRatio || 1;
    wave.width = Math.round(width*dpr); wave.height = Math.round(height*dpr);
    if (!envelope) return;
    const ctx = wave.getContext('2d'); ctx.scale(dpr,dpr);
    const ix = electrode.selectedIndex, series = envelope.ranges.map(v=>v && v[ix]);
    const valid = series.filter(Boolean);
    if (!valid.length) return;
    const low = Math.min(...valid.map(v=>v[0])), high = Math.max(...valid.map(v=>v[1]));
    const pad = Math.max(1,(high-low)*.08), bottom=height-23, left=44, right=width-10;
    const y=v=>bottom-(v-low+pad)/(high-low+2*pad)*(bottom-10);
    const x=i=>left+i/series.length*(right-left);
    ctx.font='11px system-ui'; ctx.fillStyle='#adbfce'; ctx.strokeStyle='#2d4457';
    for (const v of new Set([low,Math.round((high+low)/2),high])) {
      ctx.beginPath();ctx.moveTo(left,y(v));ctx.lineTo(right,y(v));ctx.stroke();
      ctx.textAlign='right';ctx.fillText(String(v),left-5,y(v)+4);
    }
    ctx.textAlign='left';ctx.fillText('0:00',left,height-4);
    ctx.textAlign='center';ctx.fillText(clock(envelope.elapsed/2),(left+right)/2,height-4);
    ctx.textAlign='right';ctx.fillText(clock(envelope.elapsed),right,height-4);
    ctx.fillStyle=colors[ix];
    for (let i=0;i<series.length;i++) {
      const point=series[i];
      if (point) ctx.fillRect(x(i),y(point[1]),Math.max(1,x(i+1)-x(i)),Math.max(1,y(point[0])-y(point[1])));
    }
    el('report-wave-caption').textContent = electrode.value+' · '+fmt(low)+' to '+fmt(high)+' signal counts · minimum–maximum range in each time interval';
  }

  let passageData=[], performanceRequest;
  const passageChoice=el('passage-choice');
  const passageTime=p=>clock(p.start)+'–'+clock(p.end);
  const seconds=s=>Number(s.toFixed(1))+' s';
  const bandInk=['#f48da5','#7fdfaa','#ba9af7','#79b4ff','#ffbb78'];
  const bandHz=['1–4','4–8','8–13','13–30','30–45'];
  let overview=null, overviewRecord=null;
  fingerBands.forEach((name,i)=>{
    const label=node('span'),dot=node('i');dot.style.background=bandInk[i];
    label.append(dot,document.createTextNode(name+' '+bandHz[i]+' Hz'));el('band-legend').append(label);
  });
  function drawOverview(){
    const canvas=el('band-overview'), w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w || !h)return;
    const dpr=window.devicePixelRatio||1;
    canvas.width=w*dpr;canvas.height=h*dpr;
    const c=canvas.getContext('2d');c.scale(dpr,dpr);
    const points=overview?.band_timeline||[], duration=Math.max(.01,overviewRecord?.elapsed||0);
    const max=points.reduce((m,p)=>p?Math.max(m,...p.slice(1)):m,0);
    const ceiling=Math.min(100,Math.max(25,Math.ceil(max/25)*25));
    const left=35,right=w-10,top=10,bottom=h-22;
    const x=t=>left+t/duration*(right-left), y=v=>bottom-(bottom-top)*v/ceiling;
    c.font='11px system-ui';c.fillStyle='#bed0e0';
    for(let i=0;i<=4;i++){
      const v=ceiling*i/4,t=duration*i/4;
      c.strokeStyle='#35465c';c.beginPath();c.moveTo(left,y(v));c.lineTo(right,y(v));c.stroke();
      c.textAlign='right';c.fillText(Math.round(v)+'%',left-4,y(v)+3);
      c.textAlign=i===0?'left':i===4?'right':'center';c.fillText(clock(t),x(t),h-4);
    }
    bandInk.forEach((color,i)=>{
      c.strokeStyle=c.fillStyle=color;c.lineWidth=2;c.beginPath();let last=null;
      for(const p of points){
        if(!p){last=null;continue;}
        const px=x(p[0]),py=y(p[i+1]);
        if(last===null || p[0]-last>2.6){c.moveTo(px,py);c.fillRect(px-1,py-1,2,2);}else c.lineTo(px,py);
        last=p[0];
      }
      c.stroke();
    });
  }
  new ResizeObserver(drawOverview).observe(el('band-overview'));
  function fillOverview(r,data){
    overviewRecord=r;overview=data;drawOverview();
    const avg=data?.band_average, duration=r.elapsed;
    const has=Number.isFinite;
    const recordedRatio=has(r.mean_slow_fast_ratio);
    const ratio=recordedRatio?r.mean_slow_fast_ratio:
      (avg && avg[3]+avg[4]>.011?(avg[1]+avg[2])/(avg[3]+avg[4]):null);
    el('overview-ratio').textContent=has(ratio)?ratio.toFixed(2)+'×':'—';
    el('overview-ratio-note').textContent=recordedRatio?'Slow-to-fast EEG · live mean':has(ratio)?'Slow-to-fast EEG · from band shares':'Insufficient EEG data';
    el('overview-engagement').textContent=has(data?.engagement)?data.engagement.toFixed(2)+'×':'—';
    el('overview-band').textContent=avg?fingerBands[avg.indexOf(Math.max(...avg))]:'—';
    el('overview-note').textContent=data?(avg?fmt(data.band_seconds)+' seconds analyzed · gaps mark unavailable windows.':'No qualifying two-second EEG windows.'):'Loading recorded EEG…';
    const columns=el('band-columns');columns.replaceChildren();
    fingerBands.forEach((name,i)=>{
      const col=node('div'),bar=node('i');col.className='band-column';
      bar.style.height=avg?(140*avg[i]/Math.max(...avg,1))+'px':'0';bar.style.background=bandInk[i];
      col.append(node('strong',avg?fmt(avg[i])+'%':'—'),bar,node('span',name));columns.append(col);
    });
    const phases=el('phase-strip');phases.replaceChildren();
    ['Opening','Early middle','Late middle','Closing'].forEach((name,i)=>{
      const start=duration*i/4,b=node('button',name);b.type='button';b.disabled=!data || !duration;
      b.style.setProperty('--phase',bandInk[[3,1,2,4][i]]);b.append(node('small',clock(start)+'–'+clock(duration*(i+1)/4)));
      b.onclick=()=>{passageChoice.value=String(Math.min(passageData.length-1,Math.floor(start/30)));drawPassage();
        seek.value=String(Math.min(Number(seek.max),Math.floor(start)));loadDetail();el('performance').scrollIntoView({block:'start'});};
      phases.append(b);
    });
    const channels=el('channel-coverage');channels.replaceChildren();
    electrodes.forEach(name=>{
      const raw=data?.channel_seconds?.[name],v=has(raw)&&duration?Math.min(100,raw/duration*100):null;
      const row=node('div'),meter=node('meter');meter.max=100;meter.value=v??0;meter.setAttribute('aria-label',name+' usable coverage');
      row.append(node('dt',name),meter,node('dd',v==null?'—':fmt(v)+'%'));channels.append(row);
    });
    const list=el('session-insights');list.replaceChildren();
    if(avg){const i=avg.indexOf(Math.max(...avg));list.append(node('li',fingerBands[i]+' contributed the largest average share ('+fmt(avg[i])+'%) across the analyzed windows.'));}
    if(has(data?.engagement))list.append(node('li','The median engagement index was '+data.engagement.toFixed(2)+'× across '+fmt(data.engagement_seconds)+' seconds of usable EEG.'));
    if(!list.children.length && data)list.append(node('li','Usable EEG covered '+fmt(r.coverage_percent)+'% of the session.'));
  }
  // Passage summaries store the mean relative powers rounded to 0.1%.
  // Suppress a ratio if its denominator is within that rounding uncertainty.
  function passageRatio(p){
    if(!p.eeg_s || !p.bands)return null;
    const [,theta,alpha,beta,gamma]=p.bands;
    return beta+gamma>.100001?(theta+alpha)/(beta+gamma):null;
  }
  function drawPassageTrend(id,values,caption,color){
    const strip=el(id+'-strip'), scale=el(id+'-scale');
    strip.replaceChildren();
    const max=Math.max(0,...values.filter(Number.isFinite));
    values.forEach((value,i)=>{
      const bar=node('span');bar.style.background=color;
      bar.style.height=value==null?'0':Math.max(2,max?100*value/max:0)+'%';
      bar.title=passageTime(passageData[i])+' · '+(value==null?'Unavailable':value.toFixed(2)+'×');
      strip.append(bar);
    });
    scale.textContent=values.some(Number.isFinite)
      ? caption+' · scale 0–'+max.toFixed(2)+'× · one bar per passage.'
      : 'No usable estimates in this recording.';
  }
  function drawPassage(){
    const p=passageData[Number(passageChoice.value)];
    if(!p)return;
    const cards=el('passage-stats');cards.replaceChildren();
    const ratio=passageRatio(p);
    for(const [title,value,detail] of [
      ['Focus trend (experimental)',ratio==null?'—':'≈ '+ratio.toFixed(2)+'×','From mean band shares · '+seconds(p.eeg_s)+' of EEG'],
      ['EEG engagement index',p.engagement==null?'—':p.engagement.toFixed(2)+'×','Median of two-second window estimates']
    ]){
      const box=node('div'); box.append(node('span',title),node('strong',value),node('small',detail));cards.append(box);
    }
    const bars=el('passage-bands'),legend=el('passage-key');bars.replaceChildren();legend.replaceChildren();
    if(!p.bands){legend.textContent='No qualifying two-second EEG windows.';return;}
    p.bands.forEach((share,i)=>{
      const band=node('span'),label=node('span'),dot=node('i');
      band.style.flexGrow=String(share);band.style.background=dot.style.background=bandInk[i];
      bars.append(band);label.append(dot,document.createTextNode(fingerBands[i]+' '+fmt(share)+'%'));legend.append(label);
    });
  }
  passageChoice.addEventListener('change',()=>{
    drawPassage();
    const p=passageData[Number(passageChoice.value)];
    if(p){seek.value=String(Math.min(Number(seek.max),p.start));loadDetail();}
  });
  async function loadPerformance(r){
    performanceRequest?.abort();
    const request=performanceRequest=new AbortController();
    const story=el('performance-story');el('performance-data').hidden=true;passageData=[];
    story.textContent='Reading the recorded passages…';
    fillOverview(r,null);
    try{
      const res=await fetch('/api/muse-recordings/'+encodeURIComponent(r.id)+'/performance',{signal:request.signal});
      if(!res.ok)throw Error();
      const data=await res.json();if(request!==performanceRequest)return;
      passageData=data.passages;
      fillOverview(r,data);
      story.textContent='Compare the two EEG ratios across successive 30-second passages.';
      passageChoice.replaceChildren();
      passageData.forEach((p,i)=>{
        const option=node('option',passageTime(p));option.value=String(i);passageChoice.append(option);
      });
      drawPassageTrend('engagement',passageData.map(p=>p.engagement),'Beta / (theta + alpha)','#82d8c1');
      drawPassageTrend('focus',passageData.map(passageRatio),'(Theta + alpha) / (beta + gamma)','#c5aafa');
      el('performance-screen').textContent=data.motion_screened?'The analysis skips signal gaps, poor contact and windows with excessive or missing motion readings.':'No motion screening was available for this recording.';
      passageChoice.value='0';
      el('performance-data').hidden=false;drawPassage();
    }catch{if(!request.signal.aborted){story.textContent='Could not read performance data for this recording.';el('overview-note').textContent='Recorded band data unavailable.';}}
  }

  async function show(r) {
    detailRequest?.abort();
    selection = r.id; envelope = null;
    const saved = ['completed','ended_early'].includes(r.phase);
    el('report-body').hidden = !saved;
    el('report-note').textContent = saved ? (r.phase==='completed'?'Completed':'Ended early')+' · '+new Date(r.started_utc).toLocaleString() : r.reason;
    if (!saved) {performanceRequest?.abort();return;}
    loadPerformance(r);
    el('report-ratio-card').hidden=!Object.hasOwn(r,'mean_slow_fast_ratio');
    el('report-ratio').textContent=Number.isFinite(r.mean_slow_fast_ratio)?r.mean_slow_fast_ratio.toLocaleString(undefined,{maximumSignificantDigits:3}):'—';
    el('report-ratio-note').textContent=Number.isFinite(r.mean_slow_fast_ratio)
      ? 'Mean of the live ratio over '+fmt(r.ratio_seconds)+' seconds of usable EEG.'
      : 'No usable ratio estimates in this recording.';
    seek.max = String(Math.max(0,Math.ceil(r.elapsed)-2));
    seek.value = '0';
    loadDetail();
    el('report-coverage').textContent=fmt(r.coverage_percent)+'%';
    el('report-time').textContent=clock(r.elapsed);
    el('report-stops').textContent=fmt(r.interruptions);
    el('report-retries').textContent=fmt(r.bluetooth_retries);
    el('report-counts').textContent=fmt(r.samples)+' samples per channel · '+fmt(r.sample_rate_hz)+' Hz · '+fmt(r.packet_gaps)+' packet gaps';
    if (r.hand_holds != null) el('report-counts').textContent += ' · Finger target changes '+fmt(r.target_changes)+' · Movement holds '+fmt(r.hand_holds)+' · Automatic resumes '+fmt(r.hand_resumes);
    quality(r); power(r); draw();
    el('report-wave-caption').textContent='Loading recorded waveform…';
    try {
      const response=await fetch('/api/muse-recordings/'+encodeURIComponent(r.id)+'/waveform');
      if (!response.ok) throw new Error();
      const data=await response.json();
      if (selection !== r.id) return;
      envelope=data;
      el('report-wave-caption').textContent='No waveform samples in this session.';
      draw();
    } catch {
      if (selection===r.id) el('report-wave-caption').textContent='The waveform file could not be read.';
    }
  }

  function options(current) {
    history.replaceChildren();
    for (const r of reports) {
      const label = r.started_utc ? new Date(r.started_utc).toLocaleString() : 'Latest connection check';
      const opt=node('option',label); opt.value=r.id; history.append(opt);
    }
    history.value=current;
  }
  history.addEventListener('change',()=>{const r=reports.find(v=>v.id===history.value);if(r)show(r);});
  electrode.addEventListener('change',draw);
  new ResizeObserver(draw).observe(wave);
  window.museReport = {async update(r) {
    if (newest===r.id) return;
    newest=r.id; reports=[r]; options(r.id); show(r);
    try {
      const response=await fetch('/api/muse-recordings');
      if (!response.ok) return;
      const archive=await response.json();
      if (newest!==r.id) return;
      reports=[r,...archive.filter(item=>item.id!==r.id)]; options(selection);
    } catch { /* The current session is already visible. */ }
  }};
})();
