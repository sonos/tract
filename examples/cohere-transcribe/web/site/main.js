// Records the microphone (or decodes a file or a sample) into 16 kHz audio, hands it to the model's
// worker, and shows the transcript as the worker decodes it.
const $ = (id) => document.getElementById(id);
const RATE = 16000;
const MAX_RECORDING = 300;

let worker = null;
const state = { ready: false, busy: false, recording: null, manifest: null, model: null };
const status = (text, warn = false) => {
  $("status").textContent = text;
  $("status").className = warn ? "warn" : "";
};
const gb = (bytes) => (bytes / 1e9).toFixed(2);

function controls() {
  const idle = state.ready && !state.busy;
  $("record").disabled = !state.ready || (state.busy && !state.recording);
  $("record").textContent = state.recording ? "Stop and transcribe" : "Record";
  $("file-button").disabled = !idle;
  $("sample").disabled = !idle;
  $("lang").disabled = state.busy;
  $("model").disabled = state.busy || !!state.recording;
  $("mode").disabled = state.busy;
}

// Mono 16 kHz samples of an audio buffer, resampled by the browser.
async function resample(buffer) {
  const length = Math.ceil((buffer.length * RATE) / buffer.sampleRate);
  const context = new OfflineAudioContext(1, length, RATE);
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  source.start();
  return (await context.startRendering()).getChannelData(0);
}

async function decode(bytes) {
  return resample(await new OfflineAudioContext(1, 1, RATE).decodeAudioData(bytes));
}

function play(samples) {
  const wav = new DataView(new ArrayBuffer(44 + 2 * samples.length));
  const text = (at, s) => [...s].forEach((c, i) => wav.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF");
  wav.setUint32(4, 36 + 2 * samples.length, true);
  text(8, "WAVEfmt ");
  wav.setUint32(16, 16, true);
  wav.setUint16(20, 1, true);
  wav.setUint16(22, 1, true);
  wav.setUint32(24, RATE, true);
  wav.setUint32(28, 2 * RATE, true);
  wav.setUint16(32, 2, true);
  wav.setUint16(34, 16, true);
  text(36, "data");
  wav.setUint32(40, 2 * samples.length, true);
  samples.forEach((x, i) => wav.setInt16(44 + 2 * i, Math.max(-1, Math.min(1, x)) * 32767, true));
  const player = $("player");
  if (player.src) URL.revokeObjectURL(player.src);
  player.src = URL.createObjectURL(new Blob([wav], { type: "audio/wav" }));
  player.hidden = false;
}

function transcribe(samples, what, language = $("lang").value) {
  state.busy = true;
  controls();
  play(samples);
  $("transcript").textContent = "";
  $("stats").textContent = "";
  status(`Transcribing ${what} (${(samples.length / RATE).toFixed(1)} s)…`);
  const copy = new Float32Array(samples);
  worker.postMessage({ type: "transcribe", samples: copy, language, mode: $("mode").value }, [copy.buffer]);
}

async function record() {
  state.busy = true;
  controls();
  try {
    const raw = { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false };
    const stream = await navigator.mediaDevices.getUserMedia({ audio: raw }).catch((error) => {
      if (error.name === "NotAllowedError") throw error;
      return navigator.mediaDevices.getUserMedia({ audio: true });
    });
    const context = new AudioContext();
    await context.audioWorklet.addModule("capture.js");
    const capture = new AudioWorkletNode(context, "capture", { numberOfOutputs: 0 });
    context.createMediaStreamSource(stream).connect(capture);
    const channel = new MessageChannel();
    capture.port.postMessage({ port: channel.port1 }, [channel.port1]);
    const recording = { stream, context, blocks: [], length: 0, timer: null };
    channel.port2.onmessage = ({ data }) => {
      recording.blocks.push(data);
      recording.length += data.length;
      const seconds = recording.length / context.sampleRate;
      status(`Recording: ${seconds.toFixed(0)} s. Speak, then stop.`);
      if (seconds >= MAX_RECORDING) stopRecording();
    };
    state.recording = recording;
    status("Recording. Speak, then stop.");
  } catch (error) {
    state.busy = false;
    const reasons = {
      NotAllowedError: "Microphone access was refused.",
      NotFoundError: "No microphone found. If there is one, the system may be keeping it from this browser: on macOS, see System Settings › Privacy & Security › Microphone.",
    };
    status(reasons[error.name] || `Error: ${error.message || error}`, true);
  }
  controls();
}

async function stopRecording() {
  const recording = state.recording;
  if (!recording) return;
  state.recording = null;
  recording.stream.getTracks().forEach((track) => track.stop());
  const rate = recording.context.sampleRate;
  await recording.context.close();
  if (!recording.length) {
    state.busy = false;
    status("Nothing was recorded.", true);
    controls();
    return;
  }
  const buffer = new AudioBuffer({ length: recording.length, sampleRate: rate, numberOfChannels: 1 });
  let at = 0;
  for (const block of recording.blocks) {
    buffer.copyToChannel(block, 0, at);
    at += block.length;
  }
  transcribe(await resample(buffer), "the recording");
}

async function transcribeFile(file) {
  state.busy = true;
  controls();
  status(`Decoding ${file.name}…`);
  try {
    transcribe(await decode(await file.arrayBuffer()), file.name);
  } catch (error) {
    state.busy = false;
    status(`Could not decode ${file.name}: ${error.message || error}`, true);
    controls();
  }
}

async function transcribeSample(index) {
  const sample = state.manifest.samples[index];
  state.busy = true;
  controls();
  status("Fetching the sample…");
  try {
    const response = await fetch(state.manifest.models[state.model].hf + sample.file);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const samples = await decode(await response.arrayBuffer());
    $("lang").value = sample.language;
    transcribe(samples, `the ${languageName(sample.language)} sample`, sample.language);
  } catch (error) {
    state.busy = false;
    status(`Could not fetch the sample: ${error.message || error}`, true);
    controls();
  }
}

// A worker per model: switching ends the current one, which frees its GPU memory.
function startModel(id) {
  worker?.terminate();
  state.model = id;
  state.ready = state.busy = false;
  localStorage.setItem("model", id);
  $("forget").hidden = true;
  $("progress").hidden = true;
  controls();
  status("Starting…");
  worker = new Worker("worker.js", { type: "module" });
  worker.onmessage = onMessage;
  worker.postMessage({ type: "start", model: id });
}

function onMessage({ data }) {
  if (data.type === "download") {
    $("progress").hidden = false;
    $("progress").max = data.total;
    $("progress").value = data.loaded;
    status(data.loaded < data.total ? `Downloading the weights from Hugging Face: ${gb(data.loaded)} / ${gb(data.total)} GB` : "Weights cached.");
  } else if (data.type === "loading") {
    $("progress").hidden = true;
    status("Loading the model on the GPU…");
  } else if (data.type === "ready") {
    state.ready = true;
    $("forget").hidden = false;
    const name = state.manifest.models[state.model].name;
    status(`${name} ready (loaded in ${(data.ms / 1000).toFixed(1)} s, ${data.half ? "f16" : "f32"}). Your audio is not recorded or sent anywhere.`);
    controls();
  } else if (data.type === "text") {
    $("transcript").textContent = data.text;
    const s = data.stats;
    const seconds = (s.encode + s.decode) / 1000;
    $("stats").textContent =
      `${s.audio.toFixed(1)} s of audio · ${s.tokens} tokens in ${seconds.toFixed(2)} s` +
      (data.done ? ` · ${(s.audio / seconds).toFixed(1)}× real time` : "");
    if (data.done) {
      state.busy = false;
      status("Done.");
      controls();
    }
  } else if (data.type === "forgotten") {
    state.ready = false;
    $("forget").hidden = true;
    status("The cached model is deleted. Reload the page to download it again.");
    controls();
  } else if (data.type === "error") {
    state.busy = false;
    status(`Error: ${data.message}`, true);
    controls();
  }
}

$("record").onclick = () => (state.recording ? stopRecording() : record());
$("file-button").onclick = () => $("file").click();
$("file").onchange = () => {
  const file = $("file").files[0];
  $("file").value = "";
  if (file) transcribeFile(file);
};
$("model").onchange = () => startModel($("model").value);
$("sample").onchange = () => {
  const index = $("sample").value;
  $("sample").value = "";
  if (index !== "") transcribeSample(Number(index));
};
$("forget").onclick = () => {
  state.busy = true;
  controls();
  worker.postMessage({ type: "forget" });
};
window.addEventListener("pagehide", () => state.recording?.stream.getTracks().forEach((t) => t.stop()));

const names = new Intl.DisplayNames(["en"], { type: "language" });
function languageName(code) {
  try {
    return names.of(code);
  } catch {
    return code;
  }
}

// Fills the menus; the models the GPU cannot run in f32 need shader-f16.
async function setup() {
  const manifest = await (await fetch("manifest.json")).json();
  state.manifest = manifest;
  const adapter = await navigator.gpu?.requestAdapter();
  const half = !!adapter?.features.has("shader-f16");
  for (const [id, m] of Object.entries(manifest.models)) {
    const size = `${(m.size / 1e9).toFixed(1)} GB`;
    const option = new Option(`Cohere Transcribe 2 ${m.name} (${size})`, id);
    if (m.f16 && !half) {
      option.disabled = true;
      option.text += ": needs shader-f16";
    }
    $("model").append(option);
  }
  const select = $("lang");
  select.append(new Option("Detect automatically", ""));
  for (const [label, code] of manifest.languages.map((c) => [languageName(c), c]).sort(([a], [b]) => a.localeCompare(b))) {
    select.append(new Option(label, code));
  }
  const samples = $("sample");
  manifest.samples.forEach((s, i) => samples.append(new Option(languageName(s.language), i)));
}

async function buildInfo() {
  try {
    const { version, commit, dirty, date } = await (await fetch("build.json")).json();
    $("source").href = `https://github.com/sonos/tract/tree/${commit}/examples/cohere-transcribe/web`;
    $("build").textContent = `${version ? `tract ${version} · ` : ""}${commit.slice(0, 9)}${dirty ? "+dirty" : ""} · ${date}`;
  } catch {}
}

function check() {
  if (!navigator.gpu) return "This browser gives no WebGPU, which the model needs. Recent Chrome, Edge, Firefox and Safari support it on most GPUs.";
  if (!window.AudioWorkletNode) return "This browser lacks AudioWorklet.";
  return null;
}

buildInfo();
const problem = check();
if (problem) {
  status(problem, true);
  controls();
} else {
  setup().then(() => {
    const saved = localStorage.getItem("model");
    const option = [...$("model").options].find((o) => o.value === saved && !o.disabled);
    $("model").value = option ? saved : "nano";
    startModel($("model").value);
  });
}
