//! Echo cancellation in the client, for a mic and speakers that are separate devices: sonora's AEC3 (a pure-Rust port
//! of WebRTC's echo canceller, the one browsers run in video calls). What the speakers actually play, at 16 kHz, is
//! its reference; the mic is cleaned 10 ms at a time before it goes up. Echo cancellation only: no noise suppression,
//! no gain control (those squashed the user in the browser).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use sonora::config::EchoCanceller;
use sonora::{AudioProcessing, Config, StreamConfig};

pub const FRAME: usize = 160; // 10 ms at 16 kHz
const RENDER_KEPT: usize = 100 * FRAME; // 1 s of reference ahead of the mic at most

/// What the speakers played, 16 kHz, waiting for the mic side to hand it to the canceller.
#[derive(Clone, Default)]
pub struct Reference(Arc<Mutex<VecDeque<f32>>>);

impl Reference {
    pub fn played(&self, x16: &[f32]) {
        let mut q = self.0.lock().unwrap();
        q.extend(x16);
        let excess = q.len().saturating_sub(RENDER_KEPT);
        q.drain(..excess);
    }
}

pub struct Aec {
    apm: AudioProcessing,
    reference: Reference,
    raw: Vec<f32>,
    render: Vec<f32>,
}

impl Aec {
    pub fn new(reference: Reference) -> Aec {
        let config =
            Config { echo_canceller: Some(EchoCanceller::default()), ..Default::default() };
        let apm = AudioProcessing::builder()
            .config(config)
            .capture_config(StreamConfig::new(16000, 1))
            .render_config(StreamConfig::new(16000, 1))
            .build();
        Aec { apm, reference, raw: vec![], render: vec![0.0; FRAME] }
    }

    /// Mic samples not cleaned yet (less than one frame), for capture timing.
    pub fn lag(&self) -> usize {
        self.raw.len()
    }

    /// Cleans mic16 (16 kHz) into out, whole frames at a time, after feeding the canceller all the reference played
    /// so far.
    pub fn process(&mut self, mic16: &[f32], out: &mut Vec<f32>) {
        self.raw.extend_from_slice(mic16);
        while self.raw.len() >= FRAME {
            {
                let mut q = self.reference.0.lock().unwrap();
                while q.len() >= FRAME {
                    let frame: Vec<f32> = q.drain(..FRAME).collect();
                    let _ = self.apm.process_render_f32(&[&frame], &mut [&mut self.render]);
                }
            }
            let frame: Vec<f32> = self.raw.drain(..FRAME).collect();
            let mut clean = vec![0f32; FRAME];
            if self.apm.process_capture_f32(&[&frame], &mut [&mut clean]).is_err() {
                clean = frame;
            }
            out.extend(clean);
        }
    }
}
