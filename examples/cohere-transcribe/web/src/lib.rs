//! Speech recognition with `CohereLabs/cohere-transcribe-2.0-nano`: the preprocessor on the CPU,
//! the encoder and the decoder on tract's WebGPU runtime, their weights read from Hugging Face's
//! own bf16 model.safetensors.

use std::collections::HashMap;
use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};
use tract::ReadAt;
use tract::prelude::*;

#[cfg(target_arch = "wasm32")]
mod web;

/// The sample rate the model takes.
pub const SAMPLE_RATE: usize = 16000;
/// The longest clip the encoder takes: longer audio is split.
const MAX_CLIP: usize = 35 * SAMPLE_RATE;
const SPLIT_SEARCH: usize = 5 * SAMPLE_RATE;
const ENERGY_WINDOW: usize = 1600;
/// The shortest clip the preprocessor takes.
const MIN_CLIP: usize = SAMPLE_RATE / 10;
const MAX_TOKENS: usize = 448;
/// The languages the model knows, by their prompt token.
pub const LANGUAGES: [&str; 14] =
    ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"];

/// The three NNEF graphs, as `export.py` writes them.
pub struct Graphs<'a> {
    pub preprocessor: &'a [u8],
    pub encoder: &'a [u8],
    pub decoder: &'a [u8],
}

/// The token strings of a Hugging Face `tokenizer.json`, for prompts and transcripts.
#[derive(Clone)]
struct Vocabulary {
    pieces: Vec<String>,
    special: Vec<bool>,
    ids: HashMap<String, usize>,
}

impl Vocabulary {
    fn parse(tokenizer_json: &str) -> Result<Vocabulary> {
        let tokenizer: serde_json::Value = serde_json::from_str(tokenizer_json)?;
        let vocab =
            tokenizer["model"]["vocab"].as_object().context("tokenizer.json has no vocab")?;
        let mut pieces = vec![String::new(); vocab.len()];
        let mut special = vec![false; vocab.len()];
        for (piece, id) in vocab {
            let id = id.as_u64().context("token id")? as usize;
            *pieces.get_mut(id).context("sparse token ids")? = piece.clone();
        }
        for added in tokenizer["added_tokens"].as_array().context("added_tokens")? {
            let id = added["id"].as_u64().context("added token id")? as usize;
            *special.get_mut(id).context("added token out of the vocabulary")? =
                added["special"].as_bool().unwrap_or(false);
        }
        let ids = pieces.iter().enumerate().map(|(id, p)| (p.clone(), id)).collect();
        Ok(Vocabulary { pieces, special, ids })
    }

    fn id(&self, piece: &str) -> Result<i64> {
        self.ids.get(piece).map(|&id| id as i64).with_context(|| format!("no token {piece}"))
    }

    /// The text of these tokens, without the special ones, byte-fallback tokens joined.
    fn decode(&self, tokens: &[usize]) -> String {
        let mut bytes = vec![];
        for &t in tokens.iter().filter(|&&t| !self.special[t]) {
            let piece = &self.pieces[t];
            match piece.strip_prefix("<0x").and_then(|p| p.strip_suffix('>')) {
                Some(hex) if hex.len() == 2 => {
                    bytes.push(u8::from_str_radix(hex, 16).unwrap_or(b'?'))
                }
                _ => bytes.extend(piece.replace('\u{2581}', " ").as_bytes()),
            }
        }
        String::from_utf8_lossy(&bytes).trim().to_string()
    }
}

/// The loaded model, ready to transcribe [`Clip`]s.
#[derive(Clone)]
pub struct Models {
    preprocessor: Runnable,
    encoder: Runnable,
    decoder: Runnable,
    vocab: Vocabulary,
    kv_shape: [usize; 3],
}

impl Models {
    /// Loads the graphs, the vocabulary of Hugging Face's `tokenizer.json`, and the weights from
    /// the model.safetensors that each reader `weights` makes reads. With `half`, the encoder and
    /// the decoder compute in f16, which needs the device's `shader-f16`.
    pub fn load<R: ReadAt + 'static>(
        graphs: Graphs,
        tokenizer_json: &str,
        weights: impl Fn() -> Result<R>,
        half: bool,
    ) -> Result<Models> {
        let nnef = tract::nnef()?.with_tract_transformers()?;
        let gpu = tract::runtime_for_name("wgpu")?;
        let prepare = |graph: &[u8]| -> Result<Runnable> {
            let mut model = nnef.load_buffer(graph)?;
            model.link_safetensors(weights()?)?;
            model.transform("transformers_detect_all")?;
            if half {
                model.transform(r#"{"name":"f32_to_f16","keep_io":true}"#)?;
            }
            gpu.prepare(model)
        };
        let preprocessor = nnef.load_buffer(graphs.preprocessor)?.into_runnable()?;
        let encoder = prepare(graphs.encoder)?;
        let decoder = prepare(graphs.decoder)?;
        let past = decoder.input_fact(1)?;
        let dim = |axis| -> Result<usize> { Ok(past.dim(axis)?.to_int64()? as usize) };
        let kv_shape = [dim(0)?, dim(1)?, dim(3)?];
        Ok(Models {
            preprocessor,
            encoder,
            decoder,
            vocab: Vocabulary::parse(tokenizer_json)?,
            kv_shape,
        })
    }

    /// The decoder prompt: `▁<|startofcontext|><|startoftranscript|><|pnc|><|mode|><|lang|>`,
    /// no language meaning detection, mode `verbatim` or `clean`.
    pub fn prompt(&self, language: Option<&str>, mode: &str) -> Result<Vec<i64>> {
        if let Some(language) = language {
            ensure!(LANGUAGES.contains(&language), "unknown language {language}");
        }
        ensure!(["verbatim", "clean"].contains(&mode), "unknown mode {mode}");
        let mode = format!("<|{mode}|>");
        let language = format!("<|{}|>", language.unwrap_or("unklang"));
        ["\u{2581}", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", &mode, &language]
            .iter()
            .map(|piece| self.vocab.id(piece))
            .collect()
    }

    /// Encodes a clip of at most 35 s of 16 kHz audio in [-1, 1], ready to decode.
    pub fn begin(&self, samples: &[f32], prompt: &[i64]) -> Result<Clip> {
        ensure!(samples.len() <= MAX_CLIP, "clip longer than 35 s");
        let mut padded = samples.to_vec();
        padded.resize(samples.len().max(MIN_CLIP), 0.0);
        let signal = Tensor::from_slice(&[1, padded.len()], &padded)?;
        let [features] = self.run(&self.preprocessor, vec![signal], "preprocessor")?;
        let [cross_k, cross_v] = self.run(&self.encoder, vec![features], "encoder")?;
        let [l, h, d] = self.kv_shape;
        let empty = Tensor::from_slice::<f32>(&[l, h, 0, d], &[])?;
        Ok(Clip {
            models: self.clone(),
            cross_k,
            cross_v,
            past_k: empty.clone(),
            past_v: empty,
            input: prompt.to_vec(),
            tokens: vec![],
            done: false,
        })
    }

    fn run<const N: usize>(
        &self,
        model: &Runnable,
        inputs: Vec<Tensor>,
        what: &str,
    ) -> Result<[Tensor; N]> {
        model.run(inputs)?.try_into().map_err(|_| anyhow::anyhow!("{what} outputs"))
    }
}

/// One clip being decoded, greedily, one token per [`Clip::step`].
pub struct Clip {
    models: Models,
    cross_k: Tensor,
    cross_v: Tensor,
    past_k: Tensor,
    past_v: Tensor,
    input: Vec<i64>,
    tokens: Vec<usize>,
    done: bool,
}

impl Clip {
    /// Decodes the next token; false once the transcript is complete.
    pub async fn step(&mut self) -> Result<bool> {
        if self.done {
            return Ok(false);
        }
        let ids = Tensor::from_slice(&[1, self.input.len()], &self.input)?;
        let inputs = vec![
            ids,
            self.past_k.clone(),
            self.past_v.clone(),
            self.cross_k.clone(),
            self.cross_v.clone(),
        ];
        let [logits, k, v] = self.models.run(&self.models.decoder, inputs, "decoder")?;
        (self.past_k, self.past_v) = (k, v);
        let logits = logits.to_host_async().await?;
        let logits = logits.as_slice::<f32>()?;
        let Some(token) = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])) else {
            bail!("empty logits");
        };
        if token == EOS || self.tokens.len() >= MAX_TOKENS {
            self.done = true;
            return Ok(false);
        }
        self.tokens.push(token);
        self.input = vec![token as i64];
        Ok(true)
    }

    pub fn text(&self) -> String {
        self.models.vocab.decode(&self.tokens)
    }
}

const EOS: usize = 3;

/// Clips of at most 35 s, cut at the quietest 100 ms of the last 5 s of each, as the reference
/// processor does; audio up to 30 s stays whole.
pub fn split(samples: &[f32]) -> Vec<Range<usize>> {
    if samples.len() <= MAX_CLIP - SPLIT_SEARCH {
        return vec![Range { start: 0, end: samples.len() }];
    }
    let mut clips = vec![];
    let mut start = 0;
    while start < samples.len() {
        if start + MAX_CLIP >= samples.len() {
            clips.push(start..samples.len());
            break;
        }
        let energy = |i: usize| samples[i..i + ENERGY_WINDOW].iter().map(|x| x * x).sum::<f32>();
        let cut = (start + MAX_CLIP - SPLIT_SEARCH..start + MAX_CLIP - ENERGY_WINDOW)
            .step_by(ENERGY_WINDOW)
            .min_by(|&a, &b| energy(a).total_cmp(&energy(b)))
            .unwrap_or(start + MAX_CLIP);
        clips.push(start..cut);
        start = cut;
    }
    clips
}

/// The separator of the transcripts of consecutive clips.
pub fn separator(language: Option<&str>) -> &'static str {
    if matches!(language, Some("ja" | "zh")) { "" } else { " " }
}
