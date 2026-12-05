(() => {
  let dataset = null;
  let pending = null;
  let rows = [];
  let seconds = 0;
  let revision = -1;
  let lastState = {};
  let cells = [];
  const get = id => document.getElementById(id);
  const plots = [['demo-raw', 'features', 1], ['demo-average', 'average_5s', 1], ['demo-target', 'finger_curls', 100]];

  function draw() {
    if (!dataset || get('demo-controls').hidden) return;
    const row = rows[Math.min(rows.length - 1, Math.round(seconds * dataset.sample_rate_hz))];
    get('demo-clock').value = `${seconds.toFixed(2)} / 10 s`;
    get('demo-scrub').value = String(seconds);
    for (const [id, field, multiplier] of plots) {
      const canvas = get(id);
      const width = canvas.clientWidth || 600;
      const height = 180;
      const ratio = window.devicePixelRatio || 1;
      canvas.width = Math.round(width * ratio); canvas.height = height * ratio;
      const context = canvas.getContext('2d');
      context.scale(ratio, ratio);
      const left = 38, right = width - 14, top = 15, bottom = height - 27;
      const x = time => left + time / 10 * (right - left);
      const y = value => bottom - value * (bottom - top);
      context.font = '12px sans-serif';
      for (let tick = 0; tick <= 4; tick++) {
        const value = tick / 4;
        context.strokeStyle = '#30415b'; context.lineWidth = 1;
        context.beginPath(); context.moveTo(left, y(value)); context.lineTo(right, y(value)); context.stroke();
        context.fillStyle = '#b7c8dd'; context.textAlign = 'right';
        context.fillText(String(value * multiplier), left - 6, y(value) + 4);
      }
      context.textAlign = 'center';
      for (let tick = 0; tick <= 10; tick += 2) context.fillText(`${tick}s`, x(tick), height - 7);
      if (field === 'average_5s') {
        context.fillStyle = '#ffffff0c';
        context.fillRect(x(Math.max(0, seconds - 5)), top, x(seconds) - x(Math.max(0, seconds - 5)), bottom - top);
      }
      dataset.mapping.forEach((mapping, finger) => {
        context.strokeStyle = mapping.color; context.lineWidth = 2;
        context.beginPath();
        rows.forEach((sample, index) => {
          if (index === 0) context.moveTo(x(sample.time_s), y(sample[field][finger]));
          else context.lineTo(x(sample.time_s), y(sample[field][finger]));
        });
        context.stroke();
        context.fillStyle = mapping.color; context.beginPath();
        context.arc(x(seconds), y(row[field][finger]), 3, 0, Math.PI * 2); context.fill();
      });
      context.strokeStyle = '#ffffff'; context.lineWidth = 1;
      context.beginPath(); context.moveTo(x(seconds), top); context.lineTo(x(seconds), bottom); context.stroke();
    }
    cells.forEach((cell, finger) => {
      cell.textContent = `${dataset.mapping[finger].finger}: input ${row.features[finger].toFixed(2)}, avg ${row.average_5s[finger].toFixed(2)}, target ${Math.round(row.finger_curls[finger] * 100)}%`;
    });
  }

  async function load() {
    if (dataset) {draw(); return;}
    if (pending) return pending;
    pending = (async () => {
      try {
        const response = await fetch('/api/eeg-demo', {cache:'no-store', signal:AbortSignal.timeout(5000)});
        if (!response.ok) throw new Error('Sample request failed');
        dataset = await response.json();
        rows = dataset.rows.filter(row => !row.warmup);
        cells = dataset.mapping.map(mapping => {
          const label = document.createElement('span');
          const swatch = document.createElement('span');
          swatch.className = 'demo-swatch'; swatch.style.backgroundColor = mapping.color;
          label.append(swatch, document.createTextNode(`${mapping.feature.replaceAll('_', ' ')} → ${mapping.finger}`));
          get('demo-legend').append(label);
          const cell = document.createElement('p'); cell.style.color = mapping.color;
          get('demo-values').append(cell);
          return cell;
        });
        get('demo-help').textContent = 'Sample ready. Preview is chart-only; hand playback requires clearance confirmation.';
        draw();
      } catch (error) {
        get('demo-help').textContent = `Sample unavailable: ${error.message}. Reselect this mode to retry.`;
      } finally {pending = null;}
    })();
    return pending;
  }

  function update(state, connected, busy, confirmed) {
    if (state.mode === 'demo' || (lastState.mode === 'demo' && state.mode === 'preview')) {
      seconds = state.demo_elapsed || 0;
    }
    if (state.mode === 'demo' && state.revision !== revision) seconds = state.demo_elapsed || 0;
    revision = state.revision;
    lastState = state;
    get('demo-scrub').disabled = state.mode === 'demo';
    if (dataset) {
      get('demo-help').textContent = !connected ? 'Connection lost; playback will disarm.'
        : busy ? 'Waiting for request...'
        : state.mode === 'demo' ? (state.demo_physical ? 'Hand playback running · server playhead' : 'Chart-only playback · no movement')
        : state.mode !== 'preview' ? 'Stop the current mode before starting a demo.'
        : confirmed ? 'Ready for chart preview or hand playback.'
        : 'Chart preview available. Confirm clearance above to enable hand playback.';
    }
    draw();
  }

  document.addEventListener('DOMContentLoaded', () => {
    get('demo-scrub').addEventListener('input', () => {
      if (lastState.mode === 'demo') return;
      seconds = Number(get('demo-scrub').value); draw();
    });
    window.addEventListener('resize', draw);
  });
  window.eegDemo = {load, update};
})();