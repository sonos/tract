//! The worker-side API: the model loaded from weights cached in the origin private file system,
//! one clip decoded at a time on the browser's WebGPU.

use std::cell::RefCell;

use anyhow::Result;
use tract::ReadAt;
use wasm_bindgen::prelude::*;

use crate::{Clip, Graphs, LANGUAGES, Models};

#[wasm_bindgen]
extern "C" {
    /// Fills `dest` from byte `offset` of the weight file, synchronously: the worker reads
    /// through an OPFS sync access handle.
    #[wasm_bindgen(js_name = cohereReadInto)]
    fn read_into(offset: f64, dest: &mut [u8]) -> bool;
}

/// The weight file the worker holds open.
struct OpfsFile;

impl ReadAt for OpfsFile {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        if read_into(offset as f64, buf) {
            Ok(())
        } else {
            Err(std::io::ErrorKind::UnexpectedEof.into())
        }
    }
}

thread_local! {
    static MODELS: RefCell<Option<Models>> = const { RefCell::new(None) };
    static CLIP: RefCell<Option<Clip>> = const { RefCell::new(None) };
}

fn js(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&format!("{e:#}"))
}

/// Brings up the WebGPU device. Await it once before loading.
#[wasm_bindgen]
pub async fn init() -> Result<(), JsValue> {
    console_error_panic_hook::set_once();
    tract::wgpu::init().await.map_err(js)
}

/// Loads the three graphs, the vocabulary and, as the runtime needs them, the weights; in f16
/// with `half`.
#[wasm_bindgen]
pub fn load(
    preprocessor: &[u8],
    encoder: &[u8],
    decoder: &[u8],
    tokenizer_json: &str,
    half: bool,
) -> Result<(), JsValue> {
    let graphs = Graphs { preprocessor, encoder, decoder };
    let models = Models::load(graphs, tokenizer_json, || Ok(OpfsFile), half).map_err(js)?;
    MODELS.with_borrow_mut(|m| *m = Some(models));
    Ok(())
}

/// The clips of 16 kHz audio, as [start, end, start, end, …] sample offsets.
#[wasm_bindgen]
pub fn split(samples: &[f32]) -> Vec<u32> {
    crate::split(samples).into_iter().flat_map(|r| [r.start as u32, r.end as u32]).collect()
}

/// The languages the model knows.
#[wasm_bindgen]
pub fn languages() -> Vec<String> {
    LANGUAGES.iter().map(|l| l.to_string()).collect()
}

/// Encodes a clip of 16 kHz audio (at most 35 s) to decode with [`step`]. An empty `language`
/// has the model detect it; `mode` is `verbatim` or `clean`.
#[wasm_bindgen]
pub fn begin(samples: &[f32], language: &str, mode: &str) -> Result<(), JsValue> {
    let clip = MODELS.with_borrow(|m| -> Result<Clip> {
        let models = m.as_ref().ok_or_else(|| anyhow::anyhow!("model not loaded"))?;
        let language = Some(language).filter(|l| !l.is_empty());
        models.begin(samples, &models.prompt(language, mode)?)
    });
    let clip = clip.map_err(js)?;
    CLIP.with_borrow_mut(|c| *c = Some(clip));
    Ok(())
}

/// Decodes the clip's next token; false once its transcript is complete.
#[wasm_bindgen]
pub async fn step() -> Result<bool, JsValue> {
    let mut clip = CLIP.with_borrow_mut(Option::take).ok_or_else(|| js("no clip begun"))?;
    let more = clip.step().await;
    CLIP.with_borrow_mut(|c| {
        if c.is_none() {
            *c = Some(clip)
        }
    });
    more.map_err(js)
}

/// The transcript of the clip so far.
#[wasm_bindgen]
pub fn text() -> String {
    CLIP.with_borrow(|c| c.as_ref().map(Clip::text).unwrap_or_default())
}
