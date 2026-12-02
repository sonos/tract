use anyhow::*;
use ndarray::{Array1, Array2, Array4, Axis, s};
use std::path::Path;
use tract::prelude::*;

tract::impl_ndarray_interop!();

/// Side of the generated square image, in pixels.
pub const SIZE: usize = 1024;
/// Longest templated prompt the exported text encoder and transformer accept, in tokens.
pub const MAX_PROMPT_TOKENS: usize = 1024;
const LATENT_CHANNELS: usize = 16;
const SEQ_MULTI_OF: usize = 32;
const SCHEDULER_SHIFT: f32 = 3.0;
const VAE_SCALING_FACTOR: f32 = 0.3611;
const VAE_SHIFT_FACTOR: f32 = 0.1159;

/// Shifted flow-matching sigmas, from pure noise (1) down to the clean image (0).
fn sigmas(steps: usize) -> Vec<f32> {
    let mut sigmas: Vec<f32> = (0..steps)
        .map(|i| {
            let s = 1.0 - i as f32 * (1.0 - 1.0 / steps as f32) / (steps - 1).max(1) as f32;
            SCHEDULER_SHIFT * s / (1.0 + (SCHEDULER_SHIFT - 1.0) * s)
        })
        .collect();
    sigmas.push(0.0);
    sigmas
}

/// Loads an exported ONNX graph with its attention fused, ready on `runtime`.
fn load(runtime: &Runtime, path: std::path::PathBuf) -> Result<Runnable> {
    let mut model = tract::onnx()?.load(path)?.into_model()?;
    model.transform("transformers_detect_all")?;
    runtime.prepare(model)
}

/// Z-Image-Turbo text-to-image, with its text encoder, transformer and VAE decoder kept loaded.
///
/// `assets` is the directory `export.py` fills: `text_encoder.onnx`, `transformer.onnx`,
/// `vae_decoder.onnx` and `tokenizer/`.
pub struct Pipeline {
    runtime_name: String,
    tokenizer: tokenizers::Tokenizer,
    text_encoder: Runnable,
    transformer: Runnable,
    vae: Runnable,
}

impl Pipeline {
    pub fn load(runtime: &Runtime, assets: &Path) -> Result<Pipeline> {
        let tokenizer = tokenizers::Tokenizer::from_file(assets.join("tokenizer/tokenizer.json"))
            .map_err(|e| anyhow!("{e}"))?;
        Ok(Pipeline {
            runtime_name: runtime.name()?,
            tokenizer,
            text_encoder: load(runtime, assets.join("text_encoder.onnx"))?,
            transformer: load(runtime, assets.join("transformer.onnx"))?,
            vae: load(runtime, assets.join("vae_decoder.onnx"))?,
        })
    }

    pub fn runtime_name(&self) -> &str {
        &self.runtime_name
    }

    /// Qwen3 penultimate hidden states for the chat-templated prompt, padded to a multiple of 32
    /// rows, with the padding flagged for the transformer's pad token.
    fn encode_prompt(&self, prompt: &str) -> Result<(Array2<f32>, Array2<bool>)> {
        let templated = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
        let encoding = self.tokenizer.encode(templated, false).map_err(|e| anyhow!("{e}"))?;
        let ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
        ensure!(
            ids.len() <= MAX_PROMPT_TOKENS,
            "prompt is {} tokens, the model takes at most {MAX_PROMPT_TOKENS}",
            ids.len()
        );
        let ids = Array2::from_shape_vec((1, ids.len()), ids)?;
        let embeds = self.text_encoder.run([ids.tract()?])?;
        let embeds = embeds[0].ndarray3::<f32>()?.index_axis(Axis(0), 0).to_owned();
        let len = embeds.nrows();
        let padded_len = len.next_multiple_of(SEQ_MULTI_OF);
        let mut feats = Array2::zeros((padded_len, embeds.ncols()));
        feats.slice_mut(s![..len, ..]).assign(&embeds);
        let pad = Array2::from_shape_fn((padded_len, 1), |(row, _)| row >= len);
        Ok((feats, pad))
    }

    /// Generates one SIZE x SIZE image in `steps` denoising steps (Turbo is distilled for 8),
    /// calling `on_step` after each one.
    pub fn generate(
        &self,
        prompt: &str,
        seed: u64,
        steps: usize,
        mut on_step: impl FnMut(usize),
    ) -> Result<image::RgbImage> {
        use rand::SeedableRng as _;
        use rand_distr::Distribution as _;

        ensure!(steps > 0, "steps must be at least 1");
        let (cap_feats, cap_pad) = self.encode_prompt(prompt)?;

        let latent_size = SIZE / 8;
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let mut latent =
            Array4::from_shape_simple_fn((1, LATENT_CHANNELS, latent_size, latent_size), || {
                rand_distr::StandardNormal.sample(&mut rng)
            });
        let sigmas = sigmas(steps);
        for step in 0..steps {
            let (sigma, next) = (sigmas[step], sigmas[step + 1]);
            let t = Array1::from_elem(1, 1.0 - sigma);
            let velocity = self.transformer.run([
                latent.clone().tract()?,
                t.tract()?,
                cap_feats.clone().tract()?,
                cap_pad.clone().tract()?,
            ])?;
            latent.scaled_add(sigma - next, &velocity[0].ndarray4::<f32>()?);
            on_step(step);
        }

        let latent = latent.mapv(|x| x / VAE_SCALING_FACTOR + VAE_SHIFT_FACTOR);
        let image = self.vae.run([latent.tract()?])?;
        let image = image[0].ndarray4::<f32>()?;
        let pixels = image
            .index_axis(Axis(0), 0)
            .permuted_axes([1, 2, 0])
            .mapv(|x| ((x / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
        let (pixels, _) = pixels.as_standard_layout().into_owned().into_raw_vec_and_offset();
        image::RgbImage::from_raw(SIZE as u32, SIZE as u32, pixels)
            .context("VAE output is not a SIZE x SIZE RGB image")
    }
}
