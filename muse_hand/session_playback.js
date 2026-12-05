/* Recorded EEG demonstration. This view never sends servo commands. */
(() => {
  const get = id => document.getElementById(id);
  const colors = ['#70d9ff', '#ffc857', '#f883a9', '#77df9c', '#c5a5ff'];
  let dataset = null, pending = null, seconds = 0;
  let state = {mode:'preview'}, connected = false, busy = false, confirmed = false;
  let cells = [];
  let sourceRows = [];
  let mappedKey = '';

  function remap() {
    if (!dataset) return;
    const physical = state.mode === 'session' && state.session_physical;
    const amplified = get('session-mapping').value === 'amplified' && !physical;
    const gain = Number(get('session-gain').value);
    const key = `${physical}:${amplified}:${gain}`;
    if (key === mappedKey) return;
    mappedKey = key;
    dataset.rows = physical ? sourceRows.map(row => ({...row, finger_curls: row.normalized.map((value,i) => {
      const bound = dataset.physical_limits.bounds[i];
      return bound ? bound[0] + value * (bound[1] - bound[0]) : 0;
    })})) : amplified ? window.sessionMapping.mapRows(sourceRows, gain) : sourceRows;
    get('session-gain-value').value = `${gain.toFixed(1)}×`;
    get('session-map-note').textContent = physical
      ? 'Physical requested targets: normalized recording mapped into your configured travel limits. Actual fingers may lag; speed and quality limits still apply.'
      : amplified
      ? 'Amplified illustration: per-band 10th–90th percentiles of clean samples from this whole recording; 15–65% bend, limited to 10 percentage points/second. Flat bands stay still. This does not change motor targets.'
      : 'Conservative visualization: 15% + 30% × band value. Physical playback instead normalizes each band into your configured travel limits.';
  }

  function sampleAt(time) {
    // Previous sample, never a future value across a quality boundary.
    let low = 0, high = dataset.rows.length - 1;
    while (low < high) {
      const middle = Math.ceil((low + high) / 2);
      if (dataset.rows[middle].time_s <= time) low = middle;
      else high = middle - 1;
    }
    return dataset.rows[low];
  }

  function canvasFor(id, height) {
    const canvas = get(id), width = canvas.clientWidth || 500;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
    const context = canvas.getContext('2d');
    context.scale(ratio, ratio);
    return {context, width, height};
  }

  function drawHand(row) {
    const {context:c, width, height} = canvasFor('session-hand', 250);
    // A flat palm with schematic hinged fingers. No anatomical or servo model.
    const scale = Math.min(width / 340, 1);
    c.save(); c.translate((width - 340 * scale) / 2, 0); c.scale(scale, 1);
    c.fillStyle = '#20324b'; c.strokeStyle = '#536985'; c.lineWidth = 2;
    c.beginPath(); c.roundRect(105, 140, 150, 82, 20); c.fill(); c.stroke();
    c.fillStyle = '#30415b'; c.fillRect(145, 221, 72, 16);
    const bases = [[112,184], [124,146], [161,141], [199,145], [236,154]];
    const lengths = [28, 34, 39, 35, 27];
    row.finger_curls.forEach((curl, i) => {
      let [x,y] = bases[i];
      let angle = i === 0 ? -2.5 : -Math.PI / 2;
      c.strokeStyle = colors[i]; c.fillStyle = colors[i]; c.lineWidth = 13; c.lineCap = 'round';
      c.beginPath(); c.moveTo(x,y);
      for (let joint = 0; joint < 3; joint++) {
        angle += curl * 1.05;
        x += Math.cos(angle) * lengths[i]; y += Math.sin(angle) * lengths[i];
        c.lineTo(x,y);
      }
      c.stroke();
      c.font = '12px system-ui'; c.textAlign = 'center';
      c.fillText(`${Math.round(curl * 100)}%`, x, y - 14);
    });
    c.restore();
  }

  function drawChart(row, canvasId, field) {
    const {context:c, width, height} = canvasFor(canvasId, 180);
    const left = 40, right = width - 12, top = 12, bottom = height - 28;
    const x = time => left + time / dataset.duration_seconds * (right - left);
    const y = curl => bottom - curl * (bottom - top);
    c.fillStyle = '#ffcb8615';
    dataset.rows.forEach((r, i) => {
      if (!r.quality_ok) {
        const end = dataset.rows[i+1]?.time_s ?? dataset.duration_seconds;
        c.fillRect(x(r.time_s), top, Math.max(1, x(end)-x(r.time_s)), bottom-top);
      }
    });
    c.font = '12px system-ui'; c.textAlign = 'right';
    for (let percentage = 0; percentage <= 100; percentage += 20) {
      const at = y(percentage / 100);
      c.strokeStyle = '#30415b'; c.lineWidth = 1;
      c.beginPath(); c.moveTo(left, at); c.lineTo(right, at); c.stroke();
      c.fillStyle = '#b7c8dd'; c.fillText(`${percentage}%`, left - 5, at+4);
    }
    c.textAlign = 'center';
    for (let tick=0; tick<=dataset.duration_seconds; tick+=10) c.fillText(`${tick}s`, x(tick), height-7);
    c.textAlign = 'right'; c.fillText(`${dataset.duration_seconds.toFixed(1)}s`, right, height-7);
    for (let finger=0; finger<5; finger++) {
      c.strokeStyle = colors[finger]; c.lineWidth = 2; c.beginPath();
      dataset.rows.forEach((r,i) => {
        if (!i || (field === 'features' && r.time_s-dataset.rows[i-1].time_s > .25)) c.moveTo(x(r.time_s), y(r[field][finger]));
        else c.lineTo(x(r.time_s), y(r[field][finger]));
      });
      c.stroke(); c.fillStyle=colors[finger]; c.beginPath();
      c.arc(x(seconds),y(row[field][finger]),3,0,Math.PI*2); c.fill();
    }
    c.strokeStyle='#ffffff'; c.lineWidth=1; c.beginPath();
    c.moveTo(x(seconds),top); c.lineTo(x(seconds),bottom); c.stroke();
  }

  function draw() {
    if (!dataset || get('session-controls').hidden) return;
    remap();
    const row = sampleAt(seconds);
    get('session-clock').value = `${seconds.toFixed(2)} / ${dataset.duration_seconds.toFixed(2)} s`;
    get('session-scrub').value = String(seconds);
    get('session-quality').textContent = row.quality_ok
      ? 'Recording quality accepted: all four channels clean for the preceding five seconds.'
      : `Target held: ${row.reason || 'waiting for five clean seconds or recording quality is noisy.'}`;
    get('session-quality').style.borderColor = row.quality_ok ? '#7ee2b8' : '#ffcb86';
    cells.forEach((cell, i) => {
      const mapping = dataset.mapping[i];
      cell.textContent = `${mapping.feature} → ${mapping.finger}: ${(row.finger_curls[i]*100).toFixed(1)}% bend · band power ${(row.average_5s[i]*100).toFixed(1)}%`;
    });
    drawHand(row);
    drawChart(row,'session-bands','features');
    drawChart(row,'session-target','finger_curls');
  }

  function controls() {
    const ready = Boolean(dataset) && connected && !busy && state.mode === 'preview';
    get('session-preview').disabled = !ready;
    get('session-run').disabled = !ready || !confirmed || !dataset?.physical_limits?.ready;
    get('session-mapping').disabled = get('session-gain').disabled = state.mode !== 'preview' || busy;
    get('session-scrub').disabled = !dataset || state.mode !== 'preview' || busy;
    if (!dataset) return;
    get('session-help').textContent = !connected ? 'Disconnected. Reconnect before starting playback.'
      : busy ? 'Waiting for request…'
      : state.mode === 'session' ? (state.session_physical
        ? 'Physical playback running once · motor speed capped at 1× · Stop movement ends new targets.'
        : 'Simulation running once · no motor connection · playhead follows the server.')
      : state.mode !== 'preview' ? 'Stop the current mode before starting this recording.'
      : !dataset.physical_limits?.ready ? 'Simulation ready. Physical CSV playback is locked until finger travel limits are verified.'
      : 'Ready. Simulate first. Physical playback is separate and requires clearance confirmation.';
  }

  async function load() {
    if (dataset) {controls(); draw(); return;}
    if (pending) return pending;
    pending = (async () => {
      try {
        const response = await fetch('/api/session-playback', {cache:'no-store', signal:AbortSignal.timeout(5000)});
        if (!response.ok) throw new Error('Recording unavailable');
        const value = await response.json();
        if (!value.rows?.length || value.mapping?.length !== 5 || !(value.duration_seconds > 0)) throw new Error('Invalid recording response');
        dataset = value;
        sourceRows = dataset.rows;
        get('session-limits').textContent = dataset.physical_limits?.ready
          ? `Physical CSV playback enabled: ${dataset.physical_limits.bounds.map((b,i) => b ? `${dataset.mapping[i].finger} ${Math.round(b[0]*100)}–${Math.round(b[1]*100)}%` : `${dataset.mapping[i].finger} excluded`).join(', ')}. Based on your manual verification.`
          : 'Physical CSV playback locked: finger travel has not been verified. Simulation is available. No automatic calibration movements will be performed.';
        get('session-scrub').max = String(dataset.duration_seconds);
        cells = dataset.mapping.map((mapping, i) => {
          const band = document.createElement('span');
          band.style.color = colors[i];
          band.textContent = mapping.feature + '  ';
          get('session-band-legend').append(band);
          const cell = document.createElement('p'); cell.style.color = colors[i];
          get('session-values').append(cell); return cell;
        });
        controls(); draw();
      } catch (error) {
        get('session-help').textContent = `${error.message}. Reselect this mode to retry.`;
      } finally {pending = null;}
    })();
    return pending;
  }

  function update(next, isConnected, isBusy, isConfirmed) {
    if (next.mode === 'session' || state.mode === 'session') seconds = next.session_elapsed || 0;
    state = next; connected = isConnected; busy = isBusy; confirmed = isConfirmed;
    controls(); draw();
  }
  document.addEventListener('DOMContentLoaded', () => {
    for (const id of ['session-mapping', 'session-gain']) get(id).addEventListener('input', () => {
      if (state.mode !== 'preview' || busy) return;
      remap(); draw();
    });
    get('session-scrub').addEventListener('input', () => {
      if (!dataset || state.mode !== 'preview' || busy) return;
      seconds = Math.max(0, Math.min(dataset.duration_seconds, Number(get('session-scrub').value)));
      draw();
    });
    window.addEventListener('resize', draw);
  });
  window.sessionPlayback = {load, update};
})();
