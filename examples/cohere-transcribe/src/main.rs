use std::time::Instant;

use anyhow::*;
use float_ord::FloatOrd;
use itertools::Itertools;
use tract::prelude::*;

const SAMPLE_RATE: usize = 16000;
const MAX_CLIP: usize = 35 * SAMPLE_RATE;
const SPLIT_SEARCH: usize = 5 * SAMPLE_RATE;
const ENERGY_WINDOW: usize = 1600;
const EOS: usize = 3;
const MAX_TOKENS: usize = 448;

struct Models {
    preprocessor: Runnable,
    encoder: Runnable,
    decoder: Runnable,
    tokenizer: tokenizers::Tokenizer,
}

impl Models {
    fn load(dir: &str) -> Result<Models> {
        let nnef = tract::nnef()?.with_tract_extra()?.with_tract_transformers()?;
        let runtime =
            std::env::var("COHERE_TRANSCRIBE_RUNTIME").unwrap_or("gpu-or-cpu".to_string());
        let gpu = tract::runtime_for_name(&runtime)?;
        eprintln!("runtime: {}", gpu.name()?);
        let preprocessor = nnef.load(format!("{dir}/preprocessor.nnef.tgz"))?.into_runnable()?;
        let mut encoder = nnef.load(format!("{dir}/encoder.nnef.tgz"))?;
        encoder.transform("transformers_detect_all")?;
        let encoder = gpu.prepare(encoder)?;
        let mut decoder = nnef.load(format!("{dir}/decoder.nnef.tgz"))?;
        decoder.transform("transformers_detect_all")?;
        let decoder = gpu.prepare(decoder)?;
        let tokenizer = tokenizers::Tokenizer::from_file(format!("{dir}/tokenizer.json"))
            .map_err(|e| anyhow!(e))?;
        Ok(Models { preprocessor, encoder, decoder, tokenizer })
    }

    fn token(&self, s: &str) -> Result<i64> {
        self.tokenizer.token_to_id(s).map(|i| i as i64).with_context(|| format!("no token {s}"))
    }

    /// `▁<|startofcontext|><|startoftranscript|><|pnc|><|mode|><|lang|>`; no language means
    /// detection.
    fn prompt(&self, language: Option<&str>, mode: &str) -> Result<Vec<i64>> {
        let mode = format!("<|{mode}|>");
        let lang = format!("<|{}|>", language.unwrap_or("unklang"));
        ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", &mode, &lang]
            .iter()
            .map(|t| self.token(t))
            .collect()
    }

    fn transcribe_clip(&self, clip: &[f32], prompt: &[i64]) -> Result<Vec<i64>> {
        let signal = Tensor::from_slice(&[1, clip.len()], clip)?;
        let [features] = self.preprocessor.run([signal])?.try_into().unwrap();
        let [cross_k, cross_v] = self.encoder.run([features])?.try_into().unwrap();
        let shape = cross_k.shape()?;
        let empty = Tensor::from_slice::<f32>(&[shape[0], shape[1] / 2, 0, shape[3]], &[])?;
        let (mut k, mut v) = (empty.clone(), empty);
        let mut ids = prompt.to_vec();
        let mut generated = vec![];
        loop {
            let input = Tensor::from_slice(&[1, ids.len()], &ids)?;
            let [logits, nk, nv] = self
                .decoder
                .run([input, k, v, cross_k.clone(), cross_v.clone()])?
                .try_into()
                .unwrap();
            (k, v) = (nk, nv);
            let logits = logits.as_slice::<f32>()?;
            let next = logits.iter().position_max_by_key(|x| FloatOrd(**x)).unwrap();
            if next == EOS || generated.len() >= MAX_TOKENS {
                break;
            }
            generated.push(next as i64);
            ids = vec![next as i64];
        }
        Ok(generated)
    }

    fn decode(&self, ids: &[i64]) -> Result<String> {
        let ids = ids.iter().map(|&i| i as u32).collect_vec();
        Ok(self.tokenizer.decode(&ids, true).map_err(|e| anyhow!(e))?.trim().to_string())
    }
}

/// Clips of at most 35 s, cut at the quietest 100 ms of the last 5 s of each.
fn split(signal: &[f32]) -> Vec<&[f32]> {
    if signal.len() <= MAX_CLIP - SPLIT_SEARCH {
        return vec![signal];
    }
    let mut clips = vec![];
    let mut start = 0;
    while start < signal.len() {
        if start + MAX_CLIP >= signal.len() {
            clips.push(&signal[start..]);
            break;
        }
        let cut = (start + MAX_CLIP - SPLIT_SEARCH..start + MAX_CLIP - ENERGY_WINDOW)
            .step_by(ENERGY_WINDOW)
            .min_by_key(|&i| {
                FloatOrd(signal[i..i + ENERGY_WINDOW].iter().map(|x| x * x).sum::<f32>())
            })
            .unwrap();
        clips.push(&signal[start..cut]);
        start = cut;
    }
    clips
}

fn load_wav(path: &str) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    ensure!(spec.sample_rate as usize == SAMPLE_RATE && spec.channels == 1, "need 16 kHz mono");
    Ok(match spec.sample_format {
        hound::SampleFormat::Int => {
            reader.samples::<i16>().map(|x| Ok(x? as f32 / 32768.0)).collect::<Result<_>>()?
        }
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
    })
}

const SAMPLE_WAV: &str = "assets/2086-149220-0033.wav";
const SAMPLE_TRANSCRIPT: &str = r#"Well, I don't wish to see it any more," observed Phoebe, turning away her eyes. It is certainly very like the old portrait."#;

fn main() -> Result<()> {
    let args = std::env::args().collect_vec();
    let wav = args.get(1).map(|s| s.as_str());
    let language = args.get(2).map(|s| s.as_str()).unwrap_or("en");
    let language = Some(language).filter(|&l| l != "auto");
    let mode = args.get(3).map(|s| s.as_str()).unwrap_or("verbatim");
    let dir = std::env::var("COHERE_TRANSCRIBE_MODEL").unwrap_or("assets/model".to_string());
    let models = Models::load(&dir)?;
    let prompt = models.prompt(language, mode)?;
    let signal = load_wav(wav.unwrap_or(SAMPLE_WAV))?;
    let start = Instant::now();
    let texts = split(&signal)
        .into_iter()
        .map(|clip| models.decode(&models.transcribe_clip(clip, &prompt)?))
        .collect::<Result<Vec<_>>>()?;
    eprintln!("{:.2}s of audio in {:?}", signal.len() as f32 / SAMPLE_RATE as f32, start.elapsed());
    let separator = if matches!(language, Some("ja" | "zh")) { "" } else { " " };
    let transcript = texts.join(separator);
    println!("{transcript}");
    if wav.is_none() {
        assert_eq!(transcript, SAMPLE_TRANSCRIPT);
    }
    Ok(())
}
