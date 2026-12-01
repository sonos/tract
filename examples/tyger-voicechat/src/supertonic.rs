//! Supertonic 3 text to speech on tract, from Supertone's ONNX graphs: duration predictor, text encoder, a few
//! flow-matching steps of the vector estimator, vocoder. Not autoregressive: a line comes out whole, at 44.1 kHz.
//! The text front-end follows examples/supertonic.

use anyhow::*;
use tract::prelude::*;
use unicode_normalization::UnicodeNormalization;

const STEPS: usize = 8;
const SPEED: f32 = 1.05;

/// Standard normal samples from a xorshift + Box-Muller: the flow's starting noise, reproducible per seed.
struct Gauss(u64);

impl Gauss {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn fill(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                let (u, v) = (self.uniform(), self.uniform());
                ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
            })
            .collect()
    }
}

const REPLACEMENTS: &[(&str, &str)] = &[
    ("–", "-"),
    ("‑", "-"),
    ("—", "-"),
    ("_", " "),
    ("\u{201C}", "\""),
    ("\u{201D}", "\""),
    ("\u{2018}", "'"),
    ("\u{2019}", "'"),
    ("´", "'"),
    ("`", "'"),
    ("[", " "),
    ("]", " "),
    ("|", " "),
    ("/", " "),
    ("#", " "),
    ("→", " "),
    ("←", " "),
    ("♥", ""),
    ("☆", ""),
    ("♡", ""),
    ("©", ""),
    ("\\", ""),
    ("@", " at "),
    ("e.g.,", "for example, "),
    ("i.e.,", "that is, "),
];

fn is_emoji(c: char) -> bool {
    matches!(c as u32,
        0x1F300..=0x1F6FF | 0x1F700..=0x1FAFF | 0x2600..=0x27BF | 0x1F1E6..=0x1F1FF)
}

/// Normalizes one chunk of text and wraps it in its language tags, as the model was trained.
fn prepare(text: &str, lang: &str) -> String {
    let mut text: String = text.nfkd().filter(|c| !is_emoji(*c)).collect();
    for (from, to) in REPLACEMENTS {
        text = text.replace(from, to);
    }
    for punct in [",", ".", "!", "?", ";", ":", "'"] {
        text = text.replace(&format!(" {punct}"), punct);
    }
    for quote in ["\"", "'"] {
        let double = quote.repeat(2);
        while text.contains(&double) {
            text = text.replace(&double, quote);
        }
    }
    let mut text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if let Some(last) = text.chars().last()
        && !".!?;:,'\"\u{201C}\u{201D}\u{2018}\u{2019})]}…。」』】〉》›»".contains(last)
    {
        text.push('.');
    }
    format!("<{lang}>{text}</{lang}>")
}

pub struct Supertonic {
    lang: &'static str,
    sample_rate: usize,
    chunk_size: usize,
    latent_channels: usize,
    indexer: Vec<i64>,
    style_ttl: Tensor,
    style_dp: Tensor,
    duration: Runnable,
    text_encoder: Runnable,
    vector_estimator: Runnable,
    vocoder: Runnable,
}

fn json(path: String) -> Result<serde_json::Value> {
    Ok(serde_json::from_reader(std::fs::File::open(&path).with_context(|| path.clone())?)?)
}

fn style(v: &serde_json::Value) -> Result<Tensor> {
    let dims: Vec<usize> = serde_json::from_value(v["dims"].clone())?;
    let data: Vec<Vec<Vec<f32>>> = serde_json::from_value(v["data"].clone())?;
    let data: Vec<f32> = data.into_iter().flatten().flatten().collect();
    Tensor::from_slice(&dims, &data)
}

impl Supertonic {
    pub fn load(
        dir: &str,
        voice: &str,
        lang: &'static str,
        runtime: &Runtime,
    ) -> Result<Supertonic> {
        let prepare = |name: &str| -> Result<Runnable> {
            let options = OnnxOptions::new().ignore_value_info(true).assertion("text_length>=1");
            let onnx = std::fs::read(format!("{dir}/onnx/{name}.onnx"))?;
            let mut model = tract::onnx()?.load_buffer_with_options(&onnx, options)?;
            model.set_output_fact(0, ())?;
            runtime.prepare(model.into_model()?).with_context(|| format!("preparing {name}"))
        };
        let config = json(format!("{dir}/onnx/tts.json"))?;
        let n = |p: &str| {
            config
                .pointer(p)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .with_context(|| p.to_string())
        };
        let compress = n("/ttl/chunk_compress_factor")?;
        let voice = json(format!("{dir}/voice_styles/{voice}.json"))?;
        Ok(Supertonic {
            lang,
            sample_rate: n("/ae/sample_rate")?,
            chunk_size: n("/ae/base_chunk_size")? * compress,
            latent_channels: n("/ttl/latent_dim")? * compress,
            indexer: serde_json::from_value(json(format!("{dir}/onnx/unicode_indexer.json"))?)?,
            style_ttl: style(&voice["style_ttl"])?,
            style_dp: style(&voice["style_dp"])?,
            duration: prepare("duration_predictor")?,
            text_encoder: prepare("text_encoder")?,
            vector_estimator: prepare("vector_estimator")?,
            vocoder: prepare("vocoder")?,
        })
    }

    /// One line, whole, at 48 kHz. `stop` is looked at between steps: a stopped line is empty.
    pub fn say(&self, text: &str, seed: u64, stop: &dyn Fn() -> bool) -> Result<Vec<f32>> {
        let ids: Vec<i64> = prepare(text, self.lang)
            .chars()
            .map(|c| self.indexer.get(c as usize).copied().unwrap_or(-1))
            .collect();
        let length = ids.len();
        let ids = Tensor::from_slice(&[1, length], &ids)?;
        let text_mask = Tensor::from_slice(&[1, 1, length], &vec![1f32; length])?;
        let duration =
            self.duration.run([ids.clone(), self.style_dp.clone(), text_mask.clone()])?;
        let seconds = duration[0].as_slice::<f32>()?[0] / SPEED;
        let samples = (seconds * self.sample_rate as f32) as usize;
        let frames = samples.div_ceil(self.chunk_size).max(1);
        let text_emb =
            self.text_encoder.run([ids, self.style_ttl.clone(), text_mask.clone()])?.remove(0);
        let noise = Gauss(seed | 1).fill(self.latent_channels * frames);
        let mut latent = Tensor::from_slice(&[1, self.latent_channels, frames], &noise)?;
        let latent_mask = Tensor::from_slice(&[1, 1, frames], &vec![1f32; frames])?;
        let total = Tensor::from_slice(&[1], &[STEPS as f32])?;
        for step in 0..STEPS {
            if stop() {
                return Ok(vec![]);
            }
            latent = self
                .vector_estimator
                .run([
                    latent,
                    text_emb.clone(),
                    self.style_ttl.clone(),
                    latent_mask.clone(),
                    text_mask.clone(),
                    Tensor::from_slice(&[1], &[step as f32])?,
                    total.clone(),
                ])?
                .remove(0);
        }
        let wav = self.vocoder.run([latent])?;
        let wav = wav[0].as_slice::<f32>()?;
        Ok(crate::resample::to_48k(&wav[..samples.min(wav.len())], self.sample_rate))
    }
}
