// Runs the model: weights cached in OPFS from Hugging Face, graphs from this site, the encoder and
// the decoder on WebGPU. Audio comes from the page at 16 kHz, a whole recording or file at a time,
// and the transcript goes back as it is decoded.
import initWasm, * as asr from "./pkg/cohere_transcribe_web.js";

const post = (message) => self.postMessage(message);

let weights = null;
globalThis.cohereReadInto = (offset, dest) => weights.read(dest, { at: offset }) === dest.length;

// The file at `url` in OPFS under `name`, downloaded (or resumed) unless already complete.
async function cache(dir, name, url, size, onBytes) {
  const handle = await dir.getFileHandle(name, { create: true });
  if ((await handle.getFile()).size === size) {
    onBytes(size);
    return handle;
  }
  const access = await handle.createSyncAccessHandle();
  try {
    let position = access.getSize();
    if (position > size) {
      access.truncate(0);
      position = 0;
    }
    const response = await fetch(url, position ? { headers: { Range: `bytes=${position}-` } } : {});
    if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
    if (position && response.status !== 206) {
      access.truncate(0);
      position = 0;
    }
    const reader = response.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      access.write(value, { at: position });
      position += value.length;
      onBytes(position);
    }
    access.flush();
    if (position !== size) throw new Error(`${name}: got ${position} bytes, expected ${size}`);
  } finally {
    access.close();
  }
  return handle;
}

class StorageUnavailable extends Error {}

async function storage() {
  try {
    return await navigator.storage.getDirectory();
  } catch (e) {
    throw new StorageUnavailable(
      "This browser does not let the page store the model on this device, which happens " +
        "in private windows and when site data is blocked. Try a regular window.",
      { cause: e },
    );
  }
}

// What went wrong, whatever threw it: Firefox leaves the name and message out of a stack.
function describe(e) {
  if (!(e instanceof Error) && !(e instanceof DOMException)) return String(e);
  const head = `${e.name}: ${e.message}`;
  return e.stack && !e.stack.startsWith(head) ? `${head}\n${e.stack}` : e.stack || head;
}

// Each model's weights in their own OPFS directory.
let opfsDir = null;

async function start(id) {
  await initWasm();
  await asr.init();
  // f16 halves the GPU memory and the time to prepare; without shader-f16, f32, which the 2B
  // model is too big for.
  const adapter = await navigator.gpu.requestAdapter();
  const half = !!adapter?.features.has("shader-f16");
  const manifest = await (await fetch("manifest.json")).json();
  const model = manifest.models[id];
  if (!model) throw new Error(`no model ${id}`);
  if (model.f16 && !half) throw new Error(`The ${model.name} model needs WebGPU's shader-f16, which this GPU lacks.`);
  const tokenizer = await (await fetch(model.hf + manifest.tokenizer)).text();

  const root = await storage();
  opfsDir = `cohere-transcribe-2-${id}`;
  const dir = await root.getDirectoryHandle(opfsDir, { create: true });
  const handle = await cache(dir, manifest.weights, model.hf + manifest.weights, model.size, (loaded) =>
    post({ type: "download", loaded, total: model.size }),
  );
  weights = await handle.createSyncAccessHandle();

  post({ type: "loading" });
  const graphs = await Promise.all(
    manifest.graphs.map(async (name) => {
      const response = await fetch(`models/${id}/${name}.nnef.tar`);
      if (!response.ok) throw new Error(`${name} graph: HTTP ${response.status}`);
      return new Uint8Array(await response.arrayBuffer());
    }),
  );
  let t = performance.now();
  asr.load(...graphs, tokenizer, half);
  // The first run brings the weights onto the GPU and compiles the kernels: a second of silence.
  asr.begin(new Float32Array(16000), "en", "verbatim");
  while (await asr.step());
  post({ type: "ready", ms: performance.now() - t, half });
}

// The job being decoded; a newer one, or a cancel, makes it stop at its next token.
let job = 0;

async function transcribe({ samples, language, mode }) {
  const id = ++job;
  const separator = language === "ja" || language === "zh" ? "" : " ";
  const bounds = asr.split(samples);
  const done = [];
  // The GPU runs asynchronously: the encoder's time shows in the first token's.
  const stats = { audio: samples.length / 16000, encode: 0, decode: 0, tokens: 0 };
  let shown = 0;
  for (let i = 0; i < bounds.length; i += 2) {
    let t = performance.now();
    asr.begin(samples.subarray(bounds[i], bounds[i + 1]), language, mode);
    stats.encode += performance.now() - t;
    t = performance.now();
    while (await asr.step()) {
      if (id !== job) return;
      stats.tokens++;
      if (performance.now() - shown > 50) {
        shown = performance.now();
        post({ type: "text", text: [...done, asr.text()].join(separator), done: false, stats });
      }
    }
    stats.decode += performance.now() - t;
    done.push(asr.text());
  }
  if (id === job) post({ type: "text", text: done.join(separator), done: true, stats });
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "start") {
      await start(data.model);
    } else if (data.type === "transcribe") {
      await transcribe(data);
    } else if (data.type === "cancel") {
      job++;
    } else if (data.type === "forget") {
      job++;
      weights?.close();
      weights = null;
      const root = await navigator.storage.getDirectory();
      await root.removeEntry(opfsDir, { recursive: true });
      post({ type: "forgotten" });
    }
  } catch (e) {
    const busy = e && e.name === "NoModificationAllowedError";
    post({
      type: "error",
      message: busy
        ? "The model is already open in another tab of this site: close it and reload."
        : e instanceof StorageUnavailable
          ? e.message
          : describe(e),
    });
  }
};
