use anyhow::*;
use tract::prelude::*;

/// Z-Image-Turbo text-to-image generation with tract
#[derive(clap::Parser)]
struct Args {
    /// Text prompt
    #[arg(short, long, default_value = "a photo of a cat")]
    prompt: String,

    /// Denoising steps (Turbo is distilled for 8)
    #[arg(short, long, default_value_t = 8)]
    steps: usize,

    /// Random seed
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Output filename
    #[arg(short, long, default_value = "output.png")]
    output: std::path::PathBuf,

    /// Model assets directory
    #[arg(long, default_value = "assets")]
    assets: std::path::PathBuf,
}

fn main() -> Result<()> {
    use clap::Parser as _;

    let args = Args::parse();
    let runtime = tract::runtime_for_name("gpu-or-cpu")?;
    eprintln!("Loading models on {}...", runtime.name()?);
    let pipeline = z_image::Pipeline::load(&runtime, &args.assets)?;
    eprintln!("Z-Image-Turbo: {:?}, {} steps, seed {}", args.prompt, args.steps, args.seed);
    let image = pipeline.generate(&args.prompt, args.seed, args.steps, |step| {
        eprintln!("  step {}/{}", step + 1, args.steps)
    })?;
    image.save(&args.output)?;
    eprintln!("Saved {}", args.output.display());
    Ok(())
}
