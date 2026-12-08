//! The browser pipeline, run natively on a WebGPU device (Vulkan, Metal or DX12), to check it:
//! `cohere-transcribe-native <graphs dir> <hf snapshot dir> <language|auto> <verbatim|clean> <f16|f32> <clip.wav>...`
//!
//! The graphs dir holds what `export.sh` writes; the snapshot dir, `model.safetensors` and
//! `tokenizer.json`. The clips are mono, at 16 kHz; each transcript goes on its own line.

/// The browser build has no use for it.
#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> anyhow::Result<()> {
    native::main()
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::fs;
    use std::path::Path;
    use std::time::Instant;

    use anyhow::{Result, ensure};
    use cohere_transcribe_web::{Graphs, Models, SAMPLE_RATE, separator, split};

    pub fn main() -> Result<()> {
        let args: Vec<String> = std::env::args().collect();
        ensure!(
            args.len() >= 7,
            "usage: cohere-transcribe-native <graphs dir> <hf snapshot dir> <language|auto> \
             <verbatim|clean> <f16|f32> <clip.wav>..."
        );
        let (graphs, hf) = (Path::new(&args[1]), Path::new(&args[2]));
        let language = Some(args[3].as_str()).filter(|&l| l != "auto");
        let mode = args[4].as_str();
        let half = args[5] == "f16";
        let graph = |name: &str| fs::read(graphs.join(format!("{name}.nnef.tar")));
        let (preprocessor, encoder, decoder) =
            (graph("preprocessor")?, graph("encoder")?, graph("decoder")?);
        let t = Instant::now();
        let models = Models::load(
            Graphs { preprocessor: &preprocessor, encoder: &encoder, decoder: &decoder },
            &fs::read_to_string(hf.join("tokenizer.json"))?,
            || Ok(fs::File::open(hf.join("model.safetensors"))?),
            half,
        )?;
        eprintln!("ready in {:.2?} ({})", t.elapsed(), if half { "f16" } else { "f32" });

        let prompt = models.prompt(language, mode)?;
        for wav in &args[6..] {
            let samples = load_wav(wav)?;
            let t = Instant::now();
            let texts = pollster::block_on(async {
                let mut texts = vec![];
                for range in split(&samples) {
                    let mut clip = models.begin(&samples[range], &prompt)?;
                    while clip.step().await? {}
                    texts.push(clip.text());
                }
                anyhow::Ok(texts)
            })?;
            let audio = samples.len() as f32 / SAMPLE_RATE as f32;
            eprintln!("{wav}: {audio:.1} s of audio in {:.2?}", t.elapsed());
            println!("{}", texts.join(separator(language)));
        }
        Ok(())
    }

    fn load_wav(path: &str) -> Result<Vec<f32>> {
        let mut reader = hound::WavReader::open(path)?;
        let spec = reader.spec();
        ensure!(spec.sample_rate as usize == SAMPLE_RATE && spec.channels == 1, "need 16 kHz mono");
        Ok(match spec.sample_format {
            hound::SampleFormat::Int => {
                reader.samples::<i16>().map(|s| Ok(s? as f32 / 32768.0)).collect::<Result<_>>()?
            }
            hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        })
    }
}
