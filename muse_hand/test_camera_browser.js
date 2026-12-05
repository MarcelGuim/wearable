// Hardware-free browser-state regression tests. Run with node test_camera_browser.js.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

class Element {
  constructor() {
    this.value = ''; this.checked = false; this.hidden = false;
    this.disabled = false; this.style = {}; this.events = {};
  }
  addEventListener(name, fn) { this.events[name] = fn; }
  setAttribute(name, value) { this[name] = value; }
  append() {}
}

const elements = new Map();
const get = id => {
  if (!elements.has(id)) elements.set(id, new Element());
  return elements.get(id);
};
get('feature').value = 'hand';
let state = {mode:'preview', message:'Preview', session_owned:false,
  hand_detected:false, copy_ready:false, revision:0, curls:null};
let nextHeartbeat = null;
let heartbeatCalls = 0;
const events = {};
const windowEvents = {};
let lastStopReason;
let lastFinger;
let rejectFinger = false;
let nextSession = null;
let lastSessionRequest = null;
let rejectStop = false;
const document = {getElementById:get, createElement:()=>new Element(),
  createTextNode:x=>x, addEventListener(name, fn){events[name] = fn;}, hidden:false};
const context = {document, window:{addEventListener(name, fn){windowEvents[name] = fn;}},
  crypto:require('node:crypto').webcrypto, AbortSignal, setTimeout(){}, console,
  fetch:async (url, options) => {
    assert.equal(url, '/api/control');
    const request = JSON.parse(options.body);
    if (['session_preview', 'session_run'].includes(request.action)) {
      lastSessionRequest = request;
      const complete = () => {
        if (request.revision !== state.revision) return {ok:false, json:async()=>({error:'Session changed'})};
        if (request.action === 'session_run') assert.equal(request.confirmed, true);
        state = {...state, mode:'session', session_owned:true, session_elapsed:0,
          session_physical:request.action === 'session_run', revision:state.revision+1};
        const snapshot = {...state};
        return {ok:true, json:async()=>snapshot};
      };
      if (nextSession) {const callback=nextSession; nextSession=null; return callback(request, complete);}
      return complete();
    }
    if (request.action === 'speed') {
      assert.equal(state.mode, 'preview');
      assert.equal(request.revision, state.revision);
      state = {...state, speed:request.speed, revision:state.revision + 1};
    }
    if (request.action === 'heartbeat') heartbeatCalls++;
    if (request.action === 'heartbeat' && nextHeartbeat) {
      const callback = nextHeartbeat;
      nextHeartbeat = null;
      return callback();
    }
    if (request.action === 'track') state = {...state, mode:'track',
      session_owned:true, hand_detected:true, copy_ready:true, revision:state.revision + 1};
    if (request.action === 'copy') {
      assert.equal(request.confirmed, true);
      state = {...state, mode:'copy', copy_ready:false, revision:state.revision + 1};
    }
    if (request.action === 'manual') {
      assert.equal(request.confirmed, true);
      state = {...state, mode:'manual', session_owned:true, hand_detected:false,
        copy_ready:false, manual_curls:[null, null, null, null, null], revision:state.revision + 1};
    }
    if (request.action === 'finger') {
      assert.equal(request.confirmed, true);
      assert.equal(request.revision, state.revision);
      assert.equal(state.mode, 'manual');
      lastFinger = request;
      if (rejectFinger) return {ok:false, json:async()=>({error:'Simulated target rejection'})};
      const curls = [...state.manual_curls];
      if (request.finger === 'all') curls.fill(request.curl);
      else curls[request.finger] = request.curl;
      state = {...state, manual_curls:curls, revision:state.revision + 1};
    }
    if (request.action === 'stop') {
      if (rejectStop) throw new Error('simulated lost stop request');
      lastStopReason = request.stop_reason;
      state = {...state, mode:'preview', session_owned:false,
        hand_detected:false, copy_ready:false, manual_curls:[null, null, null, null, null],
        revision:state.revision + 1};
    }
    const snapshot = {...state};
    return {ok:true, json:async()=>snapshot};
  }};
vm.createContext(context);
const html = fs.readFileSync(path.join(__dirname, 'camera_app.html'), 'utf8');
const modeOptions = html.match(/<select id="feature">([\s\S]*?)<\/select>/)[1];
assert.deepEqual([...modeOptions.matchAll(/<option value="([^"]+)"[^>]*>([^<]+)<\/option>/g)].map(m=>[m[1],m[2]]),
  [['manual','Finger control'],['session','Recorded CSV session'],['bands','Live Muse continuous wave'],['gestures','Muse gesture control']]);
vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], context);
const poll = () => vm.runInContext('poll()', context);

(async () => {
  await new Promise(setImmediate); // Complete the page's initial heartbeat.
  assert.equal(get('movement-speed').disabled, false);
  get('movement-speed').value = '50'; get('movement-speed').events.input();
  assert.equal(get('speed-value').value, '0.50x');
  await get('movement-speed').events.change();
  assert.equal(state.speed, 0.5);
  await get('speed-reset').events.click();
  assert.equal(state.speed, 1);
  assert.equal(get('copy').disabled, true);
  assert.match(get('copy-help').textContent, /Preview tracking first/);

  // Reproduce a heartbeat returning PREVIEW after the TRACK click completes.
  const stale = {...state};
  let release;
  nextHeartbeat = () => new Promise(resolve => { release = resolve; });
  const delayedPoll = poll();
  await get('track').events.click();
  release({ok:true, json:async()=>stale});
  await delayedPoll;
  assert.match(get('status').textContent, /^TRACK:/);
  assert.equal(get('movement-speed').disabled, true);
  assert.equal(get('copy').disabled, true);
  assert.match(get('copy-help').textContent, /clearance checkbox/);

  get('clear').checked = true; get('clear').events.change();
  assert.equal(get('copy').disabled, false, 'tracking plus confirmation should enable copying');
  assert.match(get('copy-help').textContent, /Ready:/);

  // A transient connection failure must not permanently erase session ownership.
  nextHeartbeat = () => { throw new Error('simulated network error'); };
  await poll();
  assert.equal(get('copy').disabled, true);
  assert.match(get('copy-help').textContent, /Not connected/);
  await poll();
  assert.equal(get('copy').disabled, false, 'server ownership restores button after recovery');
  assert.equal(get('error').hidden, true);

  // A slow action must not prevent heartbeat renewal.
  const before = heartbeatCalls;
  vm.runInContext('busy = true', context);
  await poll();
  assert.equal(heartbeatCalls, before + 1);
  vm.runInContext('busy = false', context);

  state.copy_ready = false;
  await poll();
  assert.equal(get('copy').disabled, true);
  assert.match(get('copy-help').textContent, /steady/);
  state.hand_detected = false;
  await poll();
  assert.match(get('copy-help').textContent, /one hand/);
  state.hand_detected = true; state.copy_ready = true; state.session_owned = false;
  await poll();
  assert.equal(get('copy').disabled, true);
  assert.match(get('copy-help').textContent, /Another tab/);

  state.session_owned = true;
  await poll();
  await get('copy').events.click();
  assert.equal(state.mode, 'copy');
  assert.match(get('copy-help').textContent, /Copying is active/);
  await get('stop').events.click();
  assert.equal(state.mode, 'preview');
  assert.equal(get('clear').checked, false);
  assert.equal(get('copy').disabled, true);
  state.last_stop = 'Hand tracking lost. Copying disarmed.';
  await poll();
  assert.match(get('last-stop').textContent, /Hand tracking lost/);
  assert.equal(get('last-stop').hidden, false);

  await get('track').events.click();
  document.hidden = true;
  events.visibilitychange();
  await new Promise(setImmediate);
  assert.equal(lastStopReason, 'hidden');
  document.hidden = false;
  await poll();
  await get('track').events.click();
  windowEvents.pagehide();
  await new Promise(setImmediate);
  assert.equal(lastStopReason, 'closed');

  get('feature').value = 'manual';
  get('feature').events.change();
  await new Promise(setImmediate);
  assert.equal(get('manual-controls').hidden, false);
  assert.equal(get('hand-controls').hidden, true);
  assert.equal(get('movement-confirmation').hidden, false);
  assert.equal(get('manual').disabled, true);
  const fingers = vm.runInContext('manualControls', context);
  assert.equal(fingers.length, 5);
  assert.equal(fingers[0].slider.disabled, true);
  get('clear').checked = true; get('clear').events.change();
  assert.equal(get('manual').disabled, false);
  await get('manual').events.click();
  assert.equal(state.mode, 'manual');
  assert.equal(lastFinger, undefined, 'enabling manual must not send targets');
  assert.equal(get('track').disabled, true);
  assert.equal(get('copy').disabled, true);
  for (let index = 0; index < 5; index++) {
    const finger = fingers[index];
    assert.equal(finger.slider.disabled, false);
    assert.equal(finger.slider.min, '0'); assert.equal(finger.slider.max, '100');
    await finger.curve.events.click();
    assert.equal(lastFinger.finger, index); assert.equal(lastFinger.curl, 1);
    assert.equal(finger.target.textContent, 'Target: 100% curled');
    finger.slider.value = '37'; finger.slider.events.input();
    assert.equal(lastFinger.curl, 1, 'dragging must wait until slider release');
    await finger.slider.events.change();
    assert.equal(lastFinger.curl, 0.37);
    assert.equal(finger.target.textContent, 'Target: 37% curled');
    await finger.open.events.click();
    assert.equal(lastFinger.curl, 0);
  }
  assert.equal(get('open-all').disabled, false);
  await get('curve-all').events.click();
  assert.equal(lastFinger.finger, 'all'); assert.equal(lastFinger.curl, 1);
  assert.deepEqual([...state.manual_curls], [1, 1, 1, 1, 1]);
  assert.equal(fingers[3].slider.value, '100');
  await get('open-all').events.click();
  assert.equal(lastFinger.finger, 'all'); assert.equal(lastFinger.curl, 0);
  assert.equal(fingers[3].target.textContent, 'Target: 0% curled');
  rejectFinger = true;
  await fingers[0].curve.events.click();
  assert.match(get('error').textContent, /Simulated target rejection/);
  assert.equal(fingers[0].target.textContent, 'Target: 0% curled');
  rejectFinger = false;
  state.session_owned = false; await poll();
  assert.equal(fingers[0].open.disabled, true);
  assert.match(get('manual-help').textContent, /Another tab/);
  state.session_owned = true; await poll();
  nextHeartbeat = () => { throw new Error('simulated network error'); };
  await poll();
  assert.equal(fingers[0].slider.disabled, true);
  await poll();
  assert.equal(fingers[0].slider.disabled, false);
  get('clear').checked = false; get('clear').events.change();
  await new Promise(setImmediate);
  assert.equal(state.mode, 'preview', 'removing confirmation stops manual movement');
  assert.equal(fingers[0].curve.disabled, true);
  assert.equal(get('curve-all').disabled, true);
  get('clear').checked = true; get('clear').events.change();
  await get('manual').events.click();
  document.hidden = true; events.visibilitychange();
  await new Promise(setImmediate);
  assert.equal(state.mode, 'preview');
  assert.equal(lastStopReason, 'hidden');
  document.hidden = false; await poll();
  get('clear').checked = true; get('clear').events.change();
  await get('manual').events.click();
  get('feature').value = 'hand'; get('feature').events.change();
  await new Promise(setImmediate);
  assert.equal(state.mode, 'preview', 'switching modes stops movement');
  assert.equal(get('clear').checked, false);
  assert.equal(get('manual-controls').hidden, true);
  // The browser still sees PREVIEW while an accepted session start response is pending.
  // Every cancellation must stop that session even without observed ownership.
  const cancelActions = {
    clearance: () => {get('clear').checked=false; get('clear').events.change();},
    hideThenReturn: () => {document.hidden=true; events.visibilitychange(); document.hidden=false; events.visibilitychange();},
    dropdown: () => {get('feature').value='hand'; get('feature').events.change();},
    stop: () => get('stop').events.click(),
    pagehide: () => windowEvents.pagehide(),
  };
  for (const [name,cancel] of Object.entries(cancelActions)) {
    await poll();
    get('feature').value='session'; get('clear').checked=true; get('clear').events.change();
    const expectedRevision=state.revision;
    let finish;
    nextSession = (request,complete) => {
      const response=complete();
      return new Promise(resolve=>{finish=()=>resolve(response);});
    };
    const starting=get('session-run').events.click();
    assert.equal(lastSessionRequest.revision,expectedRevision);
    assert.equal(state.mode,'session', `${name}: server accepted before response`);
    assert.match(get('status').textContent,/^PREVIEW:/, `${name}: client does not own start yet`);
    cancel();
    await new Promise(setImmediate);
    assert.equal(state.mode,'preview', `${name}: cancellation sends stop immediately`);
    finish(); await starting;
    assert.equal(state.mode,'preview', `${name}: late response cannot revive movement`);
    assert.match(get('status').textContent,/^PREVIEW:/);
  }
  // Opposite ordering: stop reaches the server before the delayed start is processed.
  await poll(); get('feature').value='session';get('clear').checked=true;get('clear').events.change();
  let finishLate;
  nextSession=(request,complete)=>new Promise(resolve=>{finishLate=()=>resolve(complete());});
  const lateStarting=get('session-run').events.click();
  get('clear').checked=false;get('clear').events.change();
  await new Promise(setImmediate);
  finishLate();await lateStarting;
  assert.equal(state.mode,'preview','stale start revision rejected after stop');
  assert.match(get('status').textContent,/^PREVIEW:/);
  // A fresh simulation does not require physical clearance and still sends a revision.
  await get('session-preview').events.click();
  assert.equal(state.mode,'session');assert.equal(state.session_physical,false);
  await get('stop').events.click();
  // Ambiguous start: server accepts it but its response is lost; stop must be attempted.
  get('clear').checked=true;get('clear').events.change();
  nextSession=(request,complete)=>{complete();throw new Error('start response lost');};
  await get('session-run').events.click();
  assert.equal(state.mode,'preview','ambiguous start is followed by stop');
  // If stop also fails, polling retries STOP rather than keeping physical playback alive.
  get('clear').checked=true;get('clear').events.change();
  nextSession=(request,complete)=>{complete();throw new Error('start response lost');};
  rejectStop=true;
  await get('session-run').events.click();
  assert.equal(state.mode,'session');
  const heartbeatsBeforeRecovery=heartbeatCalls;
  await poll();
  assert.equal(heartbeatCalls,heartbeatsBeforeRecovery,'no heartbeat while stop unacknowledged');
  rejectStop=false;await poll();
  assert.equal(state.mode,'preview');
  assert.equal(heartbeatCalls,heartbeatsBeforeRecovery,'recovery poll sends stop');
  assert.equal(get('clear').checked,false);
  await poll();assert.equal(heartbeatCalls,heartbeatsBeforeRecovery+1,'normal polling resumes after stop ack');
  console.log('PASS: existing controls and session cancellation races (clearance, hide/return, mode change, stop, pagehide, stale revision)');
})().catch(error => {console.error(error); process.exitCode = 1;});
