const stamp = new URL(import.meta.url).searchParams.get('stamp') || Date.now();
const stamped = file => import(`./${file}?stamp=${stamp}`);
const {CAPTURES, model, capture, rvmNetworkSize, formatR, modelsFor, holdsUncertainMask, offersF16, sharesDeviceByDefault} = await stamped('models.mjs');
const {GpuClient} = await stamped('gpu-client.js');
const {cooperativeSupport} = await stamped('cooperative.mjs');
const {FrameRate} = await stamped('frame-rate.mjs');
const {emptyPump, rememberFrame, startSend, finishSend} = await stamped('frame-pump.mjs');
const {inspectorView, textureBytes} = await stamped('inspector.mjs');

const $ = id => document.getElementById(id);
const status = text => ($('status').textContent = text);
// Camera frames go to the worker as VideoFrames when its GPU devices can read them in place, and
// as ImageBitmaps otherwise. ?ingest=canvas always sends ImageBitmaps.
const allowsVideoFrames = new URLSearchParams(location.search).get('ingest') !== 'canvas';
const bar = fraction => ($('bar').style.width = `${Math.round(fraction * 100)}%`);
const go = $('go');
const video = $('camera-feed');
const state = {client: null, stream: null, running: false, starting: false, generation: 0, callback: null, inFlight: null, pump: emptyPump()};
// Past this without a composited frame or a mask, the camera is stopped with what was pending.
const STALL_MS = 15000;
const WORKER_SILENCE_MS = 10000;

for (const c of CAPTURES) $('capture').append(new Option(`${c.width} × ${c.height}`, c.id));
$('capture').value = '1280x720';

function idle(label = 'Start camera') {
  go.disabled = false;
  go.textContent = label;
}

function resetStats() {
  Object.assign(state, {
    rate: new FrameRate(), cameraRate: new FrameRate(), maskRate: new FrameRate(),
    frames: 0, masks: 0, latencies: [], lastStats: 0,
    cameraTimes: [], outputTimes: [], compositeMs: [], sent: 0, drops: 0,
  });
  $('camera-fps').textContent = $('out-fps').textContent = $('stats').textContent = '';
  showInspector();
}

const median = values => [...values].sort((a, b) => a - b)[values.length >> 1];

// Composited frames are counted when the GPU has finished them, not when they were submitted.
function frameCompleted() {
  state.lastCompleted = performance.now();
  state.outputTimes.push(state.lastCompleted);
  if (state.outputTimes.length > 60) state.outputTimes.shift();
  state.rate.add(state.lastCompleted, ++state.frames);
  showStats();
}

function noteComposite(ms, advanced) {
  state.compositeMs.push(ms);
  if (state.compositeMs.length > 60) state.compositeMs.shift();
  if (advanced) frameCompleted();
  else showStats();
}

function maskReady(ms) {
  state.lastMask = performance.now();
  state.maskRate.add(state.lastMask, ++state.masks);
  state.latencies.push(ms);
  if (state.latencies.length > 60) state.latencies.shift();
  showStats();
}

function showStats() {
  const now = performance.now();
  if (now - state.lastStats < 250) return;
  state.lastStats = now;
  const rate = r => (r.fps() === null ? '' : `${r.fps().toFixed(1)} fps`);
  $('out-fps').textContent = rate(state.rate);
  $('camera-fps').textContent = rate(state.cameraRate);
  const maskFps = state.maskRate.fps();
  $('stats').textContent = maskFps === null ? '' : `mask ${maskFps.toFixed(1)} fps · ${median(state.latencies).toFixed(0)} ms to compute the mask${motionSuffix()}`;
  showInspector();
}

function tensorSize() {
  const size = capture($('capture').value);
  const chosen = model($('model').value);
  if (chosen.kind === 'rvm') {
    const network = rvmNetworkSize(size.width, size.height);
    return {width: network.width, height: network.height, label: `${network.width}×${network.height}`};
  }
  return {width: chosen.width, height: chosen.height, label: `${chosen.width}×${chosen.height}`};
}

function showInspector() {
  const tensor = tensorSize();
  const mask = model($('model').value).kind === 'rvm'
    ? {width: state.captureWidth || 0, height: state.captureHeight || 0}
    : tensor;
  const view = inspectorView({
    cameraFps: state.cameraRate?.fps() ?? null,
    cameraTimes: state.cameraTimes || [],
    captureWidth: state.captureWidth || 0,
    captureHeight: state.captureHeight || 0,
    latencies: state.latencies || [],
    tensor: tensor.label,
    compositeMs: state.compositeMs || [],
    bytes: textureBytes({
      width: state.captureWidth || 0,
      height: state.captureHeight || 0,
      maskWidth: mask.width,
      maskHeight: mask.height,
      motion: state.motionAllocated,
      blur: $('blur').value,
    }),
    outputFps: state.rate?.fps() ?? null,
    outputTimes: state.outputTimes || [],
    sent: state.sent || 0,
    drops: state.drops || 0,
  });
  for (const name of ['ingest', 'inference', 'composite', 'output']) {
    const meter = view[name];
    $(`${name}-value`).textContent = meter.value;
    $(`${name}-detail`).textContent = meter.detail;
    $(`${name}-spark`).setAttribute('points', meter.points);
  }
  $('budget-value').textContent = view.budget.text;
  $('budget-fill').style.width = `${Math.round(view.budget.fill * 100)}%`;
  $('budget-track').classList.toggle('over', view.budget.over);
}

// What the last composited frame actually did. The line still starts with "mask " so the
// frame-rate check can read the number.
function motionSuffix() {
  const reply = state.lastReply;
  if (!reply) return '';
  if (reply.warped) return ' · mask moving';
  if (reply.held) return ' · frame matched to the mask';
  if (reply.synced) return ' · in sync';
  return '';
}

// Still images. Livestorm's library is free for commercial use. The Sonos photo is credited
// to Sonos.com. The page credits whichever one is selected.
const LIVESTORM = 'the Livestorm virtual background library';
const SCENES = {
  library: {
    file: 'backgrounds/library.jpg',
    title: 'White library with shelves and stairs',
    page: 'https://livestorm.co/virtual-background-library/white-library-with-shelves-and-stairs',
    source: LIVESTORM,
  },
  conference: {
    file: 'backgrounds/conference.jpg',
    title: 'Hewn oak wood conference room table',
    page: 'https://livestorm.co/virtual-background-library/hewn-oak-wood-conference-room-table',
    source: LIVESTORM,
  },
  beach: {
    file: 'backgrounds/beach.jpg',
    title: 'Palm trees on white beach near ocean',
    page: 'https://livestorm.co/virtual-background-library/palm-trees-on-white-beach-near-ocean',
    source: LIVESTORM,
  },
  mountains: {
    file: 'backgrounds/mountains.jpg',
    title: 'Path leading through Swiss mountains',
    page: 'https://livestorm.co/virtual-background-library/path-leading-through-swiss-mountains',
    source: LIVESTORM,
  },
  sonos: {
    file: 'backgrounds/sonos.jpg',
    title: 'White Sonos Five pair',
    page: 'https://www.sonos.com/',
    source: 'Sonos.com',
  },
};

function showBackground() {
  const mode = $('background').value;
  const scene = SCENES[mode];
  $('blur').hidden = mode !== 'blur';
  $('colour').disabled = mode !== 'colour';
  $('harmonize-label').hidden = mode === 'blur';
  $('background-credit').hidden = !scene;
  if (!scene) return;
  $('background-credit-title').textContent = scene.title;
  $('background-credit-source').textContent = scene.source;
  $('background-credit-link').href = scene.page;
}

async function applyBackground() {
  showBackground();
  const mode = $('background').value;
  if (!state.client) return;
  const scene = SCENES[mode];
  const harmonize = $('harmonize').checked;
  if (scene) {
    const bitmap = await createImageBitmap(await (await fetch(scene.file)).blob());
    await state.client.request('background', {mode: 'image', bitmap, harmonize}, [bitmap]);
    return;
  }
  await state.client.request('background', {mode, colour: $('colour').value, blur: $('blur').value, harmonize});
}
$('background').onchange = () => applyBackground().catch(error => status(error.message));
$('colour').oninput = () => applyBackground().catch(error => status(error.message));
$('blur').onchange = () => applyBackground().catch(error => status(error.message));
$('harmonize').onchange = () => {
  if (!state.client) return;
  state.client.request('harmonize', {enabled: $('harmonize').checked}).catch(error => status(error.message));
};
showBackground();
$('refine').onchange = resetStats;
$('hold').onchange = () => {
  resetStats();
  if (!state.client) return;
  state.client.request('hold', {enabled: $('hold').checked}).catch(error => status(error.message));
};

const LOAD_CONTROLS = ['model', 'camera', 'capture', 'f16', 'cooperative', 'shared-device'];

function liveStatus(ratio, ops) {
  const scale = ratio !== undefined && ratio !== null ? ` (R=${formatR(Number(ratio))})` : '';
  const precision = state.f16 ? ', f16' : '';
  const devices = state.sharedDevice ? 'one GPU device' : 'two GPU devices';
  const matrices = state.cooperative ? ', cooperative matrices' : '';
  status(`Live: ${state.modelName}, ${state.modelNote}${scale}${precision}${matrices}, ${ops} GPU ops, ${devices}.`);
}

// Keep the chosen model when it still matches. Otherwise use RVM, which fits every shape.
function showModels() {
  const size = capture($('capture').value);
  const fitting = modelsFor(size.width, size.height);
  const previous = $('model').value;
  const keep = fitting.some(entry => entry.id === previous) ? previous : (fitting.some(entry => entry.id === 'rvm') ? 'rvm' : fitting[0].id);
  $('model').replaceChildren(...fitting.map(entry => new Option(entry.name, entry.id)));
  $('model').value = keep;
  showScale();
  showHold();
  showF16();
  showGpuOptions();
}

function showHold() {
  $('hold-label').hidden = !holdsUncertainMask(model($('model').value));
}

// f16 is offered only where it is an option, and starts off.
function showF16() {
  $('f16-label').hidden = !offersF16(model($('model').value));
  $('f16').checked = false;
}

// The device default follows the model.
function showGpuOptions() {
  $('shared-device').checked = sharesDeviceByDefault(model($('model').value));
}

// On where the browser has the matrices, greyed out elsewhere.
async function showCooperative() {
  const adapter = await navigator.gpu?.requestAdapter({powerPreference: 'high-performance'}).catch(() => null);
  state.cooperativeSupported = cooperativeSupport(adapter);
  $('cooperative').checked = state.cooperativeSupported;
  $('cooperative').disabled = !state.cooperativeSupported || state.running || state.starting;
  $('cooperative-label').classList.toggle('disabled', !state.cooperativeSupported);
}

// The factor for this capture size. The long side of the inner frame stays at 512.
function showScale() {
  const rvm = model($('model').value).kind === 'rvm';
  $('scale').hidden = !rvm;
  if (!rvm) return;
  const size = capture($('capture').value);
  const network = rvmNetworkSize(size.width, size.height);
  $('scale').textContent = `R=${formatR(network.ratio)}. Main network ${network.width} × ${network.height}.`;
}

$('model').onchange = () => {
  showScale();
  showHold();
  showF16();
  showGpuOptions();
};
$('f16').onchange = () => state.running && (stop(), start());
$('shared-device').onchange = () => state.running && (stop(), start());
$('capture').onchange = showModels;
showModels();
await showCooperative();

function applyLayout() {
  $('tiles').classList.toggle('output', $('layout').value === 'output');
}
$('layout').onchange = applyLayout;
applyLayout();

// What the frame loop is stuck on, or '' while frames and masks keep coming.
function stallReport(now = performance.now()) {
  const ago = t => `${((now - t) / 1000).toFixed(0)} s`;
  const timers = state.tick !== undefined && now - state.tick > 3000 ? [`page timers last ran ${ago(state.tick)} ago`] : [];
  if (!state.running) {
    const worker = state.starting && state.lastWorker && now - state.lastWorker.at > WORKER_SILENCE_MS ? [`starting, last word from the GPU worker ${ago(state.lastWorker.at)} ago: ${state.lastWorker.status}`] : [];
    return [...worker, ...timers].join('; ');
  }
  if (document.hidden) return timers.join('; ');
  const since = t => Math.max(t ?? 0, state.liveSince);
  const stalled = [];
  if (now - since(state.lastCompleted) > STALL_MS) stalled.push(`no composited frame for ${ago(since(state.lastCompleted))}`);
  if (now - since(state.lastMask) > STALL_MS) stalled.push(`no mask for ${ago(since(state.lastMask))}`);
  if (!stalled.length) return timers.join('; ');
  const reply = state.lastReply;
  const cause = state.waiting ? `${state.waiting.stage} pending for ${ago(state.waiting.since)}`
    : reply ? `last frame reply ${ago(reply.at)} ago: ${reply.dropped ? 'dropped, ' : ''}${reply.gpuFrames} frames on the GPU, mask inference ${reply.inferring ? 'running' : 'idle'}`
    : 'no frame sent yet';
  return [...stalled, cause, ...timers].join('; ');
}
window.pixelLabStall = () => stallReport();

function watch() {
  const report = state.running && stallReport();
  if (report) stop(`Stopped: ${report}`);
}
setInterval(() => ((state.tick = performance.now()), watch()), 1000);

function stop(message = 'Camera stopped.') {
  state.generation++;
  const holdsFrame = state.running && state.videoFrames;
  state.running = false;
  state.inFlight = state.waiting = null;
  state.pump = emptyPump();
  if (state.callback !== null) video.cancelVideoFrameCallback(state.callback);
  state.callback = null;
  const client = state.client;
  state.client = null;
  // Let the worker close the camera frame it keeps before it is terminated.
  if (holdsFrame) client?.request('release', {}, [], 1000).catch(() => {}).finally(() => client.close());
  else client?.close();
  state.stream?.getTracks().forEach(track => track.stop());
  state.stream = null;
  video.pause();
  video.srcObject = null;
  // Dropping the attribute and calling load() is what lets the next Start assign
  // the recording again. Chrome otherwise keeps the old currentSrc with readyState 0.
  if (video.getAttribute('src')) {
    video.removeAttribute('src');
    video.load();
  }
  // The composited canvas was given to the worker, so the last frame stays painted
  // there. A new canvas is empty, which is the blank tile from before the camera started.
  const previous = $('out');
  const output = document.createElement('canvas');
  output.id = 'out';
  output.width = previous.width;
  output.height = previous.height;
  previous.replaceWith(output);
  resetStats();
  $('capture-chip').textContent = '';
  state.captureWidth = state.captureHeight = 0;
  state.motionAllocated = false;
  showInspector();
  for (const id of LOAD_CONTROLS) $(id).disabled = id === 'cooperative' && !state.cooperativeSupported;
  status(message);
  idle();
}

// Input names the camera once one is chosen. Output follows the view.
function showOutput() {
  $('output-caption').textContent = $('view').value === 'mask' ? 'Output: Alpha Mask' : 'Output: Composited';
}
$('view').onchange = showOutput;
showOutput();

function showInput(name) {
  const option = $('camera').selectedOptions[0];
  const listed = option && option.value ? option.textContent.trim() : '';
  const real = text => Boolean(text) && !/^Camera \d+$/.test(text);
  const label = real(listed) ? listed : (name || '').trim();
  $('input-caption').textContent = real(label) ? `Input: ${label}` : 'Input';
}

async function listCameras(selected) {
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter(device => device.kind === 'videoinput');
  $('camera').replaceChildren(...devices.map((device, i) => new Option(device.label || `Camera ${i + 1}`, device.deviceId)));
  if (selected) $('camera').value = selected;
  showInput();
}

async function start() {
  if (state.running || state.starting) return;
  state.starting = true;
  const generation = ++state.generation;
  go.disabled = true;
  for (const id of LOAD_CONTROLS) $(id).disabled = true;
  try {
    const size = capture($('capture').value);
    const m = model($('model').value);
    // ?deskmem plays vcd-seated.mp4 from this directory instead of opening the camera.
    const clipUrl = new URLSearchParams(location.search).has('deskmem') ? 'vcd-seated.mp4' : '';
    let capturedWidth = 0;
    let capturedHeight = 0;
    // The worker loads the model and compiles its shaders while the camera opens. Until then the
    // status asks for the camera, and what the worker says last shows once it is open.
    let cameraOpen = false;
    let workerStatus = '';
    const showWorker = text => {
      workerStatus = text;
      if (!cameraOpen) return;
      state.lastWorker = {at: performance.now(), status: text};
      status(text);
    };
    bar(0);
    state.client = new GpuClient(message => {
      if (generation !== state.generation) return;
      if (message.download !== undefined) bar(message.download);
      if (message.status) showWorker(message.status);
      if (message.fatal) stop(message.fatal);
      if (message.compositeMs !== undefined && state.running) {
        if (message.synced !== undefined) state.lastReply = {warped: message.warped, held: message.held, synced: message.synced, at: performance.now()};
        noteComposite(message.compositeMs, message.advanced);
      }
      if (message.mask !== undefined && state.running) maskReady(message.mask);
    });
    const f16 = offersF16(m) && $('f16').checked;
    const sharedDevice = $('shared-device').checked;
    const cooperative = $('cooperative').checked;
    const options = {model: m.id, ratio: 'auto', f16, cooperative, sharedDevice};
    const preparing = state.client.request('prepare', {...options, size: {width: size.width, height: size.height}}, [], 180000);
    preparing.catch(() => {});
    if (clipUrl) {
      status('Opening the recording…');
      video.srcObject = null;
      video.muted = true;
      video.loop = true;
      video.playsInline = true;
      video.setAttribute('playsinline', '');
      // stop() removes the src attribute and calls load(). Chrome keeps the
      // previous currentSrc, so checking that name would skip the assignment
      // and play() would wait forever on an empty element.
      let ready = Promise.resolve();
      if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !video.videoWidth) {
        ready = new Promise((resolve, reject) => {
          video.addEventListener('loadeddata', () => resolve(), {once: true});
          video.addEventListener('error', () => reject(new Error('The recording did not load.')), {once: true});
        });
        video.src = clipUrl;
      }
      await Promise.all([video.play(), ready]);
      if (generation !== state.generation) return;
      capturedWidth = size.width || video.videoWidth;
      capturedHeight = size.height || video.videoHeight;
      showInput('seated clip');
    } else {
      status('Asking for the camera…');
      const deviceId = $('camera').value;
      const stream = await navigator.mediaDevices.getUserMedia({audio: false, video: {width: {exact: size.width}, height: {exact: size.height}, frameRate: {ideal: 30}, ...(deviceId ? {deviceId: {exact: deviceId}} : {facingMode: 'user'})}});
      if (generation !== state.generation) return stream.getTracks().forEach(track => track.stop());
      state.stream = stream;
      video.srcObject = stream;
      await video.play();
      const track = stream.getVideoTracks()[0];
      track.addEventListener('ended', () => generation === state.generation && stop('The camera disconnected.'), {once: true});
      showInput(track.label);
      const settings = stream.getVideoTracks()[0].getSettings();
      capturedWidth = settings.width || video.videoWidth;
      capturedHeight = settings.height || video.videoHeight;
      listCameras(settings.deviceId).then(() => showInput(track.label)).catch(() => {});
    }
    $('capture-chip').textContent = capturedWidth && capturedHeight ? `${capturedWidth} × ${capturedHeight}` : '';
    const previous = $('out');
    const output = previous.cloneNode();
    output.width = capturedWidth;
    output.height = capturedHeight;
    previous.replaceWith(output);
    const canvas = output.transferControlToOffscreen();
    cameraOpen = true;
    if (workerStatus) showWorker(workerStatus);
    await preparing;
    if (generation !== state.generation) return;
    const prepared = await state.client.request('init', {...options, canvas}, [canvas], 180000);
    state.f16 = prepared.f16;
    state.sharedDevice = prepared.sharedDevice;
    state.cooperative = prepared.cooperative;
    state.videoFrames = allowsVideoFrames && prepared.videoFrames;
    if (generation !== state.generation) return;
    await applyBackground();
    bar(1);
    resetStats();
    state.captureWidth = output.width;
    state.captureHeight = output.height;
    state.motionAllocated = false;
    Object.assign(state, {liveSince: performance.now(), lastCompleted: undefined, lastMask: undefined, lastReply: null, waiting: null, lastWorker: null});
    state.running = true;
    state.pump = emptyPump();
    go.disabled = false;
    go.textContent = 'Stop camera';
    Object.assign(state, {modelName: m.name, modelNote: m.note, ops: prepared.ops});
    liveStatus(prepared.ratio, prepared.ops);
    // The display may call this at 60 Hz for a 30 fps camera. Motion moves the
    // mask onto each new camera frame, and does not invent frames the camera never sent.
    const launchSend = () => {
      state.inFlight = (async () => {
        let image;
        try {
          state.waiting = {stage: 'grab frame', since: performance.now()};
          image = state.videoFrames ? new VideoFrame(video) : await createImageBitmap(video);
          if (!state.running || generation !== state.generation) return image.close();
          state.waiting = {stage: 'frame request', since: performance.now()};
          const moving = $('motion').checked;
          if (moving) state.motionAllocated = true;
          const reply = await state.client.request('frame', {
            image,
            refine: $('refine').checked,
            hold: holdsUncertainMask(model($('model').value)) && $('hold').checked,
            view: $('view').value,
            motion: moving,
          }, [image], 15000);
          state.lastReply = {...reply, at: performance.now()};
          state.sent++;
          if (reply.dropped) state.drops++;
        } catch (error) {
          // A frame the worker never received. Closing one it did receive does nothing.
          image?.close();
          if (generation === state.generation) stop(`Stopped: ${error.message || error}`);
        } finally {
          if (generation !== state.generation) return;
          state.inFlight = state.waiting = null;
          state.pump = finishSend(state.pump);
          if (document.hidden) return;
          const step = startSend(state.pump);
          state.pump = step.pump;
          if (step.start) launchSend();
        }
      })();
    };
    const frame = (_now, metadata) => {
      if (!state.running || generation !== state.generation) return;
      state.callback = video.requestVideoFrameCallback(frame);
      const noted = rememberFrame(state.pump, metadata.presentedFrames);
      state.pump = noted.pump;
      if (noted.fresh) {
        const now = performance.now();
        state.cameraRate.add(now, metadata.presentedFrames);
        state.cameraTimes.push(now);
        if (state.cameraTimes.length > 60) state.cameraTimes.shift();
        watch();
      }
      if (!state.running || document.hidden) return;
      const step = startSend(state.pump);
      state.pump = step.pump;
      if (step.start) launchSend();
    };
    state.callback = video.requestVideoFrameCallback(frame);
  } catch (error) {
    if (generation !== state.generation) return;
    const reasons = {
      NotAllowedError: 'Camera access was denied. Allow it in the site settings, then retry.',
      NotFoundError: 'No camera found.',
      NotReadableError: 'The camera is busy in another application.',
      OverconstrainedError: 'This camera cannot capture at that size. Pick another one.',
    };
    stop(reasons[error.name] || `Error: ${error.message || error}`);
  } finally {
    state.starting = false;
  }
}

go.onclick = () => (state.running ? stop() : start());
$('camera').onchange = () => (showInput(), state.running && (stop(), start()));
document.addEventListener('visibilitychange', () => !document.hidden && state.running && (resetStats(), (state.liveSince = performance.now())));
window.addEventListener('pagehide', () => stop());

// Which commit and day this page was built from, when the build says so.
async function buildInfo() {
  try {
    const {version, commit, dirty, date} = await (await fetch('build.json', {cache: 'no-store'})).json();
    $('source').href = `https://github.com/sonos/tract/tree/${commit}/examples/pixel-lab/web`;
    $('build').textContent = `${version ? `tract ${version} · ` : ''}${commit.slice(0, 9)}${dirty ? '+dirty' : ''} · ${date}`;
  } catch {}
}

function check() {
  if (!window.isSecureContext) return 'The camera needs a secure context: HTTPS, or localhost.';
  if (!navigator.mediaDevices?.getUserMedia) return 'This browser exposes no camera here.';
  if (!navigator.gpu) return 'This browser has no WebGPU. Try a recent Chrome, Edge, Firefox or Safari.';
  if (!window.Worker || !HTMLCanvasElement.prototype.transferControlToOffscreen) return 'This browser lacks OffscreenCanvas in workers.';
  if (!HTMLVideoElement.prototype.requestVideoFrameCallback) return 'This browser lacks requestVideoFrameCallback.';
  return null;
}

buildInfo();
const problem = check();
if (problem) {
  status(problem);
  go.textContent = 'Unsupported';
} else {
  status('Ready. The first start downloads the chosen model.');
  idle();
}

// ?deskmem=640x360&model=lp-small opens on that capture and model and plays the
// seated recording. The file is not part of the repository.
if (new URLSearchParams(location.search).has('deskmem') && !problem) {
  const asked = new URLSearchParams(location.search).get('deskmem');
  const parsed = /^(\d+)x(\d+)$/.exec(asked || '');
  const width = parsed ? Number(parsed[1]) : 640;
  const height = parsed ? Number(parsed[2]) : 360;
  const captureId = `${width}x${height}`;
  if ([...$('capture').options].some(option => option.value === captureId)) {
    $('capture').value = captureId;
    $('capture').onchange();
  }
  const modelId = new URLSearchParams(location.search).get('model');
  if (modelId && [...$('model').options].some(option => option.value === modelId)) {
    $('model').value = modelId;
    showScale();
    showHold();
  }
  $('background').value = 'colour';
  $('motion').checked = false;
  go.click();
}
