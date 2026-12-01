//! Offline transcription with NVIDIA Parakeet TDT (0.6b v3): NeMo preprocessor, encoder, split TDT decoder and joint.

use anyhow::*;
use float_ord::FloatOrd;
use itertools::Itertools;
use tract::prelude::*;

const MEL: usize = 128;
const HIDDEN: usize = 1024;
const DEC_HIDDEN: usize = 640;
const MAX_SYMBOLS: usize = 10;

pub struct Parakeet {
    preproc: Runnable,
    encoder: Runnable,
    decoder: Runnable,
    dec_wants_length: bool,
    joint: Runnable,
    vocab: Vec<String>,
    blank: usize,
}

impl Parakeet {
    /// `dir` holds torch-to-nnef's split export: preprocessor, encoder, decoder, joint and
    /// model_config.json (the vocabulary).
    pub fn load(dir: &str, runtime: &Runtime) -> Result<Parakeet> {
        let config: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(format!("{dir}/model_config.json"))?)?;
        let vocab: Vec<String> = config
            .pointer("/joint/vocabulary")
            .and_then(|v| v.as_array())
            .context("no /joint/vocabulary in model_config.json")?
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_owned())
            .collect();
        let nnef = tract::nnef()?.with_tract_transformers()?;
        let preproc = nnef.load(format!("{dir}/preprocessor.nnef.tgz"))?.into_runnable()?;
        let mut encoder = nnef.load(format!("{dir}/encoder.nnef.tgz"))?;
        encoder.transform(SetSymbols::new().value("BATCH", 1))?;
        encoder.transform("transformers_detect_all")?;
        encoder.transform(
            r#"{"name":"patch","body":"length = tract_core_shape_of(audio_signal)[2];"}"#,
        )?;
        encoder.transform(r#"{"name":"select_inputs","inputs":["audio_signal"]}"#)?;
        let decoder = runtime.prepare(nnef.load(format!("{dir}/decoder.nnef.tgz"))?)?;
        let joint = runtime.prepare(nnef.load(format!("{dir}/joint.nnef.tgz"))?)?;
        Ok(Parakeet {
            preproc,
            encoder: runtime.prepare(encoder)?,
            dec_wants_length: decoder.input_count()? == 4,
            decoder,
            joint,
            blank: vocab.len(),
            vocab,
        })
    }

    fn decoder_step(
        &self,
        token: usize,
        s0: Tensor,
        s1: Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let mut inputs = vec![Tensor::from_slice(&[1, 1], &[token as i32])?];
        if self.dec_wants_length {
            inputs.push(Tensor::from_slice(&[1], &[1i32])?);
        }
        inputs.push(s0);
        inputs.push(s1);
        let out = self.decoder.run(inputs)?;
        Ok((out[0].clone(), out[out.len() - 2].clone(), out[out.len() - 1].clone()))
    }

    /// Greedy TDT: the joint scores the tokens, the blank, then the durations (0..=4 frames).
    pub fn transcribe(&self, wav: &[f32]) -> Result<String> {
        if wav.len() < 1600 {
            return Ok(String::new());
        }
        let out = self.preproc.run([
            Tensor::from_slice(&[1, wav.len()], wav)?,
            Tensor::from_slice(&[1], &[wav.len() as i64])?,
        ])?;
        let n = out[1].as_slice::<i64>()?[0] as usize;
        let mel_all = out[0].as_slice::<f32>()?;
        let t_all = mel_all.len() / MEL;
        let n = n.min(t_all);
        let mut mel = Vec::with_capacity(MEL * n);
        for c in 0..MEL {
            mel.extend_from_slice(&mel_all[c * t_all..c * t_all + n]);
        }
        let enc = self.encoder.run([Tensor::from_slice(&[1, MEL, n], &mel)?])?;
        let enc = enc[0].as_slice::<f32>()?;
        let frames = enc.len() / HIDDEN;

        let zero = Tensor::from_slice(&[2, 1, DEC_HIDDEN], &vec![0f32; 2 * DEC_HIDDEN])?;
        let blank = self.blank;
        // NeMo primes the prednet with the blank (zero embedding)
        let (mut emb, mut s0, mut s1) = self.decoder_step(blank, zero.clone(), zero)?;
        let (mut t, mut at_t) = (0, 0);
        let mut text = String::new();
        while t < frames {
            let col: Vec<f32> = (0..HIDDEN).map(|c| enc[c * frames + t]).collect();
            let logits =
                self.joint.run([Tensor::from_slice(&[1, HIDDEN, 1], &col)?, emb.clone()])?;
            let logits = logits[0].as_slice::<f32>()?;
            let tok = argmax(&logits[..blank + 1]);
            let skip = argmax(&logits[blank + 1..]);
            if tok == blank {
                t += skip.max(1);
                at_t = 0;
                continue;
            }
            text.push_str(self.vocab.get(tok).map(|s| s.as_str()).unwrap_or(""));
            (emb, s0, s1) = self.decoder_step(tok, s0, s1)?;
            at_t += 1;
            if skip > 0 || at_t >= MAX_SYMBOLS {
                t += skip.max(1);
                at_t = 0;
            }
        }
        Ok(text.replace('\u{2581}', " ").trim().to_string())
    }
}

fn argmax(v: &[f32]) -> usize {
    v.iter().position_max_by_key(|x| FloatOrd(**x)).unwrap()
}
