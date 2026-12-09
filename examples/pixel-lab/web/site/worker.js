// Runs the segmenter and the compositor off the page's thread, on one WebGPU device or on two.
const stamp = new URL(import.meta.url).searchParams.get('stamp') || Date.now();
const stamped = file => import(`./${file}?stamp=${stamp}`);
// The page posts the first command as soon as the worker is created. A top-level
// await yields before onmessage exists, and Chrome drops that message, so the
// canvas is transferred and never drawn. Load the modules in the handler instead.
let model, modelUrl, rvmScale, formatR, holdsUncertainMask, runsF16, sharesDeviceByDefault, shouldWarp, isFirefox, createCompletionPoll, usesCooperative;
const modulesReady = Promise.all([
  stamped('models.mjs'), stamped('pairing.mjs'), stamped('firefox-poll.mjs'), stamped('cooperative.mjs'),
]).then(([models, pairing, firefoxPoll, cooperative]) => {
  ({model, modelUrl, rvmScale, formatR, holdsUncertainMask, runsF16, sharesDeviceByDefault} = models);
  shouldWarp = pairing.shouldWarp;
  ({isFirefox, createCompletionPoll} = firefoxPoll);
  ({usesCooperative} = cooperative);
});

let modulePromise, prepared, segmenter, tractDevice, composer, device, frameCanvas, frameContext, modelCanvas, modelContext, mask, gpuFrames = 0, framesSeen = 0, inferredFrame = 0, motion = false;
let tractPoll, compositePoll;
// Set while a new R factor is installed, so the in-flight mask can finish and the next one waits.
let holdInference = false;
let canHold = false;
let rvmSize = null;
// How the latest camera frame was drawn. A finished mask is shown with these,
// instead of waiting for the next camera frame.
let shown = null;
// The newest camera frame as a VideoFrame, kept open so an inference can read it in place, with
// the part of it the canvas shows. Null when the page sends ImageBitmaps.
let latest = null;
// The picture last counted on the output. Redrawing that same picture is not a new frame.
let lastPresented = null;
// Last mask, view and refine actually drawn to the canvas, used to skip a repeat composite when Motion is off.
let lastPresentedMaskId = -1;
let lastDrawnRefine = null;
let lastDrawnView = null;
// Composited frames submitted and not finished yet. Past this a new frame is dropped rather than
// queued, so latency stays bounded.
const MAX_GPU_FRAMES = 3;
const DOWNLOAD_STALL_MS = 30000;
const post = message => postMessage(message);

async function wasm() {
  if (!modulePromise) modulePromise = (async () => {
    if (!self.navigator.gpu) throw new Error('This browser has no WebGPU in workers.');
    post({status: 'Loading Rust / Wasm…'});
    const loaded = await import('./pkg/pixel_lab_web.js');
    await loaded.default({module_or_path: new URL('./pkg/pixel_lab_web_bg.wasm', import.meta.url)});
    return loaded;
  })();
  return modulePromise;
}

// The model file, from this browser's cache when an earlier visit stored it.
async function download(m) {
  const url = modelUrl(m);
  const cache = await caches.open('pixel-lab-models').catch(() => null);
  const cached = await cache?.match(url);
  if (cached) return new Uint8Array(await cached.arrayBuffer());
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  const bytes = new Uint8Array(m.bytes);
  const reader = response.body.getReader();
  let loaded = 0;
  for (;;) {
    let timer;
    const stalled = new Promise((_, reject) => (timer = setTimeout(() => reject(new Error(`${m.name}: download stalled at ${(loaded / 1e6).toFixed(1)} MB`)), DOWNLOAD_STALL_MS)));
    const {done, value} = await Promise.race([reader.read(), stalled]).finally(() => clearTimeout(timer));
    if (done) break;
    if (loaded + value.length > bytes.length) throw new Error(`${m.name}: more bytes than expected`);
    bytes.set(value, loaded);
    loaded += value.length;
    post({download: loaded / m.bytes, status: `Downloading ${m.name}: ${(loaded / 1e6).toFixed(1)} / ${(m.bytes / 1e6).toFixed(1)} MB`});
  }
  if (loaded !== m.bytes) throw new Error(`${m.name}: got ${loaded} bytes, expected ${m.bytes}`);
  await cache?.put(url, new Response(bytes)).catch(() => {});
  return bytes;
}

function audit(runner) {
  const nodes = JSON.parse(runner.graph()).nodes;
  const glue = new Set(['Source', 'Const', 'DeviceSyncToDevice', 'DeviceSyncToHost']);
  const gpu = op => op.startsWith('Wgpu') || op.startsWith('Gpu');
  const fallback = nodes.filter(node => !gpu(node.op_name) && !glue.has(node.op_name));
  if (fallback.length) throw new Error(`CPU compute fallback: ${fallback.map(node => node.op_name).join(', ')}`);
  return nodes.filter(node => gpu(node.op_name)).length;
}

// Pack the RGBA mask to r8unorm on the tract device before CPU readback.
const MASK_PACK_WGSL = `
@vertex fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(p[vi], 0.0, 1.0);
}
@group(0) @binding(0) var src: texture_2d<f32>;
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let dims = vec2i(textureDimensions(src));
  let coord = min(vec2i(pos.xy), dims - vec2i(1, 1));
  let m = textureLoad(src, coord, 0).r;
  return vec4f(m, 0.0, 0.0, 1.0);
}
`;

// The compositor has a GPU device of its own. A device's queue runs in order, so on tract's device
// every composite would wait behind the inference before it; here the camera is composited at its
// own rate with the latest mask, and each finished mask is copied across, once per inference.
class MaskRelay {
  constructor(source, target, width, height) {
    Object.assign(this, {source, target, width, height, busy: false});
    // r8unorm readback: one byte per texel; WebGPU requires bytesPerRow multiple of 256.
    this.bytesPerRow = Math.ceil(width / 256) * 256;
    this.staging = tractDevice.createBuffer({size: this.bytesPerRow * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
    this.packed = tractDevice.createTexture({
      size: [width, height], format: 'r8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING,
    });
    const module = tractDevice.createShaderModule({code: MASK_PACK_WGSL});
    this.packPipeline = tractDevice.createRenderPipeline({
      layout: 'auto',
      vertex: {module, entryPoint: 'vs'},
      fragment: {module, entryPoint: 'fs', targets: [{format: 'r8unorm'}]},
      primitive: {topology: 'triangle-list'},
    });
    this.packBindGroup = tractDevice.createBindGroup({
      layout: this.packPipeline.getBindGroupLayout(0),
      entries: [{binding: 0, resource: source.createView()}],
    });
  }

  // Run tract on the latest frame; resolves once the packed r8unorm mask is copied.
  async infer() {
    this.busy = true;
    try {
      const started = performance.now();
      runModel();
      const encoder = tractDevice.createCommandEncoder({label: 'mask pack+readback'});
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: this.packed.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: {r: 0, g: 0, b: 0, a: 1},
        }],
      });
      pass.setPipeline(this.packPipeline);
      pass.setBindGroup(0, this.packBindGroup);
      pass.draw(3);
      pass.end();
      encoder.copyTextureToBuffer({texture: this.packed}, {buffer: this.staging, bytesPerRow: this.bytesPerRow}, [this.width, this.height]);
      tractDevice.queue.submit([encoder.finish()]);
      await tractPoll.track(this.staging.mapAsync(GPUMapMode.READ));
      device.queue.writeTexture({texture: this.target}, this.staging.getMappedRange(), {bytesPerRow: this.bytesPerRow}, [this.width, this.height]);
      this.staging.unmap();
      composer.setMaskFrame(this.frameId);
      post({mask: performance.now() - started});
      // The camera loop only draws on a new video frame. Show this mask on the
      // frame already uploaded, so a fast model is not held for a whole frame.
      showMask();
    } finally {
      this.busy = false;
    }
  }
}

// The compositor runs on tract's device and samples tract's mask texture, so nothing is copied.
// Composites queue behind the inference before them, which a fast model keeps short. Busy until
// the GPU finishes the inference, so inferences never pile up ahead of the composites.
class SharedMask {
  constructor() {
    this.busy = false;
  }

  async infer() {
    this.busy = true;
    try {
      const started = performance.now();
      runModel();
      // Covers what is submitted so far, which is the inference without the composite.
      const inferred = tractPoll.track(tractDevice.queue.onSubmittedWorkDone());
      composer.setMaskFrame(this.frameId);
      showMask();
      await inferred;
      post({mask: performance.now() - started});
    } finally {
      this.busy = false;
    }
  }
}

function runModel() {
  if (latest) segmenter.run_frame(latest.frame, latest.crop);
  else segmenter.run(modelCanvas);
}

// Whether this GPU device can read a VideoFrame in place. A browser without it gets ImageBitmaps.
async function importsVideoFrames(gpu) {
  if (typeof VideoFrame === 'undefined') return false;
  let frame;
  try {
    const canvas = new OffscreenCanvas(2, 2);
    canvas.getContext('2d').fillRect(0, 0, 2, 2);
    frame = new VideoFrame(canvas, {timestamp: 0});
    gpu.pushErrorScope('validation');
    try {
      gpu.importExternalTexture({source: frame});
    } finally {
      if (await gpu.popErrorScope()) return false;
    }
    return true;
  } catch {
    return false;
  } finally {
    frame?.close();
  }
}

function keepLatest(frame, crop) {
  latest?.frame.close();
  latest = frame && {frame, crop};
}

// Composite the latest uploaded frame again. Skipped when too many draws are
// still on the GPU; the next camera frame shows the mask instead.
// The checkbox asks for the fill. A frame inference is already computing waits
// for that mask. Only a camera frame that will not get one is warped.
function warpNow(frameId) {
  return shouldWarp(motion, frameId, inferredFrame, composer.maskFrameId);
}

function showMask() {
  if (!shown || gpuFrames >= MAX_GPU_FRAMES) return;
  present(composer.draw(shown.refine, shown.view, {frameId: framesSeen, motion: warpNow(framesSeen), hold: shown.hold}));
}

// Count a composited picture once. A held frame is drawn on every camera frame,
// and only the first of those draws is a new output frame.
function present(drawn) {
  const advanced = drawn.presented !== lastPresented;
  lastPresented = drawn.presented;
  lastPresentedMaskId = composer?.maskFrameId ?? lastPresentedMaskId;
  lastDrawnRefine = shown?.refine ?? lastDrawnRefine;
  lastDrawnView = shown?.view ?? lastDrawnView;
  const submitted = performance.now();
  gpuFrames++;
  compositePoll.track(device.queue.onSubmittedWorkDone()).then(() => {
    gpuFrames--;
    post({compositeMs: performance.now() - submitted, advanced, warped: drawn.warped, held: drawn.held, synced: drawn.synced});
  }, () => { gpuFrames--; });
}

// Motion off: the held mask picture is unchanged until a new mask lands (showMask draws those).
function holdStillBlending() {
  if (!composer?.hold) return false;
  return composer.smoothedMaskId !== composer.maskFrameId || !composer.holdRead;
}
function propsOrOverlayNeedRedraw() {
  // Head-locked props move every frame; a static overlay on an unchanged held picture does not.
  if (composer?.props?.enabled) return true;
  return false;
}
function canSkipRepeatComposite({refine, view}) {
  if (motion) return false;
  if (lastPresented == null || composer.maskFrameId < 0) return false;
  if (composer.maskFrameId !== lastPresentedMaskId) return false;
  if (holdStillBlending()) return false;
  if (propsOrOverlayNeedRedraw()) return false;
  if (refine !== lastDrawnRefine || view !== lastDrawnView) return false;
  return true;
}

// Start an inference on the latest camera frame if none is running. When a mask lands and a newer
// frame is already there, the next inference starts at once instead of waiting for the next frame.
function inferLatest() {
  if (holdInference || mask.busy || inferredFrame === framesSeen) return;
  inferredFrame = framesSeen;
  mask.frameId = inferredFrame;
  composer.setInferenceFrame(inferredFrame);
  if (motion) composer.captureKey(inferredFrame);
  if (!latest) modelContext.drawImage(frameCanvas, 0, 0, modelCanvas.width, modelCanvas.height);
  mask.infer().then(inferLatest, error => post({fatal: `Inference failed: ${error?.message || error}`}));
}

function failOn(gpu) {
  gpu.addEventListener('uncapturederror', event => post({fatal: `WebGPU: ${event.error.message}`}));
  gpu.lost.then(info => post({fatal: `WebGPU device lost: ${info.message}`}));
}

// Load the model and start compiling its shaders. The browser compiles them off this thread, and
// `init` waits for them, so the page can ask for the camera meanwhile. RVM runs at `size`, the
// camera's.
async function prepare(payload, size) {
  const m = model(payload.model);
  const [{Segmenter, use_cooperative_matrices: useCooperativeMatrices}, bytes] = await Promise.all([wasm(), download(m)]);
  const {width, height} = m.kind === 'rvm' ? size : m;
  const ratio = m.kind === 'rvm' ? rvmScale(width, height, payload.ratio) : undefined;
  post({status: `Preparing ${m.name} on WebGPU…`});
  if (payload.cooperative) useCooperativeMatrices();
  segmenter = m.kind === 'rvm'
    ? await Segmenter.create_rvm(bytes, width, height, ratio)
    : await Segmenter.create(bytes, width, height, m.mean, m.std, runsF16(m, payload.f16));
  const ops = audit(segmenter);
  tractDevice = segmenter.device();
  failOn(tractDevice);
  modelCanvas = new OffscreenCanvas(width, height);
  modelContext = modelCanvas.getContext('2d');
  segmenter.warm_up(modelCanvas);
  prepared = {width, height, ratio, ops};
}

async function command(type, payload) {
  // The page sends these again once `init` is done.
  if (!composer && ['harmonize', 'hold', 'background'].includes(type)) return {};
  if (type === 'prepare') {
    await prepare(payload, payload.size);
    return {};
  }
  if (type === 'init') {
    const m = model(payload.model);
    const {Compositor} = await stamped('compositor.js');
    const {canvas} = payload;
    if (m.kind === 'rvm' && (prepared.width !== canvas.width || prepared.height !== canvas.height)) await prepare(payload, canvas);
    const {width, height, ratio, ops} = prepared;
    const shared = payload.sharedDevice ?? sharesDeviceByDefault(m);
    device = shared
      ? tractDevice
      : await (await navigator.gpu.requestAdapter({powerPreference: 'high-performance'})).requestDevice();
    const poll = gpu => createCompletionPoll({
      firefox: isFirefox(navigator.userAgent),
      device: gpu,
      schedule: (fn, ms) => setTimeout(fn, ms),
      clear: id => clearTimeout(id),
    });
    tractPoll = poll(tractDevice);
    compositePoll = shared ? tractPoll : poll(device);
    if (!shared) failOn(device);
    let target;
    if (shared) {
      target = segmenter.mask_texture();
      mask = new SharedMask();
    } else {
      target = device.createTexture({size: [width, height], format: 'r8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST});
      mask = new MaskRelay(segmenter.mask_texture(), target, width, height);
    }
    composer = await Compositor.create(device, target, payload.canvas);
    canHold = holdsUncertainMask(m);
    composer.setHold(canHold);
    frameCanvas = new OffscreenCanvas(payload.canvas.width, payload.canvas.height);
    frameContext = frameCanvas.getContext('2d');
    keepLatest(null);
    framesSeen = inferredFrame = 0;
    lastPresented = null;
    lastPresentedMaskId = -1;
    lastDrawnRefine = lastDrawnView = null;
    rvmSize = m.kind === 'rvm' ? {width, height} : null;
    post({status: `Compiling shaders for ${m.name}…`});
    await tractPoll.track(tractDevice.queue.onSubmittedWorkDone());
    const videoFrames = await importsVideoFrames(tractDevice) && await importsVideoFrames(device);
    return {ops, ratio, f16: runsF16(m, payload.f16), cooperative: usesCooperative(tractDevice), sharedDevice: shared, videoFrames};
  }
  if (type === 'ratio') {
    if (!rvmSize) throw new Error('R factor is only for RVM');
    const ratio = rvmScale(rvmSize.width, rvmSize.height, payload.ratio);
    holdInference = true;
    try {
      while (mask?.busy) await new Promise(resolve => setTimeout(resolve, 5));
      post({status: `Preparing R=${formatR(ratio)}…`});
      const applied = segmenter.set_ratio(ratio);
      return {ratio: applied, ops: audit(segmenter)};
    } finally {
      holdInference = false;
      inferLatest();
    }
  }
  if (type === 'release') {
    keepLatest(null);
    return {};
  }
  if (type === 'harmonize') {
    composer.setHarmonize(payload.enabled);
    return {};
  }
  if (type === 'hold') {
    const enabled = canHold && payload.enabled;
    composer.setHold(enabled);
    if (shown) {
      shown.hold = enabled;
      showMask();
    }
    return {};
  }
  if (type === 'background') {
    const bitmap = payload.bitmap;
    try {
      if (payload.mode === 'colour') composer.setColour(payload.colour);
      else if (payload.mode === 'image') composer.setImage(bitmap);
      else composer.setBlur(payload.blur);
      composer.setHarmonize(payload.harmonize);
    } finally {
      bitmap?.close();
    }
    return {};
  }
  if (type === 'frame') {
    const image = payload.image;
    if (gpuFrames >= MAX_GPU_FRAMES) {
      image.close();
      return {dropped: true, gpuFrames, inferring: mask.busy};
    }
    const isFrame = typeof VideoFrame !== 'undefined' && image instanceof VideoFrame;
    let kept = false;
    try {
      const imageWidth = isFrame ? image.displayWidth : image.width;
      const imageHeight = isFrame ? image.displayHeight : image.height;
      const scale = Math.max(frameCanvas.width / imageWidth, frameCanvas.height / imageHeight);
      const width = frameCanvas.width / scale, height = frameCanvas.height / scale;
      const crop = [(imageWidth - width) / 2, (imageHeight - height) / 2, width, height];
      if (!isFrame) frameContext.drawImage(image, ...crop, 0, 0, frameCanvas.width, frameCanvas.height);
      const frameId = ++framesSeen;
      if (isFrame) {
        keepLatest(image, crop);
        kept = true;
      }
      motion = Boolean(payload.motion);
      if (motion) await composer.ensureMotion();
      if (isFrame) composer.uploadVideoFrame(image, crop, frameId);
      else composer.uploadFrame(frameCanvas, frameId);
      inferLatest();
    } finally { if (!kept) image.close(); }
    const hold = canHold && payload.hold;
    shown = {refine: payload.refine, view: payload.view, motion, hold};
    // With Motion off, skip redrawing an identical held picture; uploadFrame and infer still run.
    if (canSkipRepeatComposite({refine: payload.refine, view: payload.view})) {
      return {gpuFrames, inferring: mask.busy, warped: false, held: true, synced: false, skippedRepeat: true};
    }
    const drawn = composer.draw(payload.refine, payload.view, {frameId: framesSeen, motion: warpNow(framesSeen), hold});
    present(drawn);
    return {gpuFrames, inferring: mask.busy, warped: drawn.warped, held: drawn.held, synced: drawn.synced};
  }
  throw new Error(`Unknown command: ${type}`);
}

let pending = Promise.resolve();
self.onmessage = ({data}) => {
  pending = pending.then(async () => {
    try {
      await modulesReady;
      postMessage({id: data.id, result: await command(data.type, data.payload)});
    } catch (error) {
      postMessage({id: data.id, error: `${error?.name || 'Error'}: ${error?.message || error}`});
    }
  });
};
