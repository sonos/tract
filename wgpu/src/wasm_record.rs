//! On wasm, each `set_pipeline` / `set_bind_group` / `dispatch_workgroups` is a
//! wasm-bindgen import. A compute pass is packed into one JS call instead.
//!
//! Recording passes here also lets pipelines compile concurrently: between
//! `tract_begin_compile` and `tract_end_compile`, wgpu is handed a placeholder that nothing
//! dispatches, and the real pipeline replaces it under the same label once it is compiled.

use wasm_bindgen::prelude::*;

#[wasm_bindgen(inline_js = r#"
let installed = false;
const pipes = new Map();
const bgs = new Map();
const late = new Map();
let compiling = null;
export function tract_install_record_hooks() {
  if (installed) return;
  installed = true;
  const origCP = GPUDevice.prototype.createComputePipeline;
  GPUDevice.prototype.createComputePipeline = function(desc) {
    const label = desc && desc.label;
    if (compiling && label && label.startsWith("tp")) {
      late.set(label, () => origCP.call(this, desc));
      compiling.push(this.createComputePipelineAsync(desc).then(p => {
        if (late.delete(label)) pipes.set(label, p);
      }));
      return Object.create(GPUComputePipeline.prototype);
    }
    const p = origCP.call(this, desc);
    if (label) pipes.set(label, p);
    return p;
  };
  const origBG = GPUDevice.prototype.createBindGroup;
  GPUDevice.prototype.createBindGroup = function(desc) {
    const g = origBG.call(this, desc);
    if (desc && desc.label) bgs.set(desc.label, new WeakRef(g));
    return g;
  };
  const origBegin = GPUCommandEncoder.prototype.beginComputePass;
  GPUCommandEncoder.prototype.beginComputePass = function(desc) {
    const pass = origBegin.call(this, desc);
    globalThis.__tractPass = pass;
    return pass;
  };
}
export function tract_begin_compile() {
  compiling = [];
}
export function tract_end_compile() {
  const done = Promise.all(compiling);
  compiling = null;
  return done;
}
function pipeline(label) {
  const create = late.get(label);
  if (create) {
    late.delete(label);
    pipes.set(label, create());
  }
  return pipes.get(label);
}
export function tract_record_pass(data) {
  const pass = globalThis.__tractPass;
  if (!pass) throw new Error("tract-wgpu: no compute pass");
  for (const [key, ref] of bgs) if (!ref.deref()) bgs.delete(key);
  const u32 = new Uint32Array(data.buffer, data.byteOffset, data.byteLength >> 2);
  let last = null;
  for (let i = 0; i < u32.length; i += 6) {
    const pl = pipeline("tp" + u32[i]);
    const bg = bgs.get("tb" + u32[i + 1])?.deref();
    if (!pl) throw new Error("tract-wgpu: missing pipeline tp" + u32[i]);
    if (!bg) throw new Error("tract-wgpu: missing bind group tb" + u32[i + 1]);
    if (pl !== last) { pass.setPipeline(pl); last = pl; }
    pass.setBindGroup(0, bg, [u32[i + 2]]);
    pass.dispatchWorkgroups(u32[i + 3], u32[i + 4], u32[i + 5]);
  }
}
"#)]
extern "C" {
    pub fn tract_install_record_hooks();
    pub fn tract_record_pass(data: &[u8]);
    pub fn tract_begin_compile();
    pub fn tract_end_compile() -> js_sys::Promise;
}
