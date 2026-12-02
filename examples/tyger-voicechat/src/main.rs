//! A full-duplex voice agent on tract: tyger's turn-taking (nemotron-3.5 layer-15 features of both
//! sides of the conversation, read by a GRU) decides when the user is done, barging in, or wants a
//! backchannel; Parakeet transcribes, Qwen3 answers, Supertonic speaks. The server speaks tyger's
//! WebSocket protocol; `tyger-client` brings the microphone and speakers.

mod brain;
mod chunker;
mod ears;
mod parakeet;
mod resample;
mod rules;
mod serve;
mod supertonic;

use std::time::Instant;

use anyhow::*;
use clap::Parser;
use tract::prelude::*;

use crate::ears::*;

#[derive(Parser, Debug)]
struct Args {
    /// What export.py wrote.
    #[arg(long, default_value = "assets")]
    assets: String,
    #[arg(long, default_value_t = 9002)]
    port: u16,
    /// Supertonic voice: F1..F5, M1..M5.
    #[arg(long, default_value = "F1")]
    voice: String,
    /// tract runtime for every model.
    #[arg(long, default_value = "gpu")]
    runtime: String,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let rt = tract::runtime_for_name(&args.runtime)?;
    let dir = |sub: &str| format!("{}/{sub}", args.assets);
    let t0 = Instant::now();
    let l15 = WindowL15::load(&dir("tyger"), &rt)?;
    let gru = Gru::load(&dir("tyger"), &rt)?;
    let asr = parakeet::Parakeet::load(&dir("parakeet"), &rt)?;
    asr.transcribe(&vec![0f32; 2 * rules::SR])?;
    let tts = supertonic::Supertonic::load(&dir("supertonic"), &args.voice, "en", &rt)?;
    tts.say("Hello there, how are you today?", 1, &|| false)?;
    let brain = brain::Brain::load(&dir("qwen3"))?;
    eprintln!("models loaded in {:.1} s on {}", t0.elapsed().as_secs_f64(), rt.name()?);
    let config = format!(
        "turns tyger (barge >= {BARGE_THR} x{BARGE_DEB}, under {BARGE_SURE} after 0.4 s) | asr parakeet tdt 0.6b v3 | brain qwen3 1.7b | tts supertonic 3 {}",
        args.voice
    );
    serve::serve(args.port, config, (l15, gru, asr), (brain, tts))
}
