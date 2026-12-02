//! tyger's EARS: layer-15 features of nemotron-3.5's encoder for both sides of the conversation, and the
//! turn-taker GRU that reads them frame by frame.

use anyhow::*;
use tract::prelude::*;

use crate::rules::*;

const MEL: usize = 128;
const HIDDEN: usize = 1024;
const GRU_LAYERS: usize = 3;
const GRU_HIDDEN: usize = 768;
/// The rolling window each hop re-encodes, as tyger does.
const WINDOW_N: usize = 8 * SR;
/// Barge at yield >= 0.25 on 2 frames in a row, not tyger's deployed 0.4: talking over the agent
/// mid-sentence peaks at 0.3-0.4, and yield stays near 0 while the user is silent.
pub const BARGE_THR: f32 = 0.25;
pub const BARGE_DEB: usize = 2;
/// Under yield 0.5 a barge also needs 0.4 s (5 frames) of the user's sound: a cough is short.
pub const BARGE_SURE: f32 = 0.5;
pub const BARGE_MIN_TALK: usize = 5;

/// Layer-15 features as tyger computes them: each hop, a channel's last 8 s re-encoded from
/// scratch, so they are the features the turn-taker was trained on.
pub struct WindowL15 {
    preproc: Runnable,
    encoder: Runnable,
}

impl WindowL15 {
    pub fn load(dir: &str, runtime: &Runtime) -> Result<WindowL15> {
        let nnef = tract::nnef()?.with_tract_transformers()?;
        let pp = nnef.load(format!("{dir}/preprocessor.nnef.tgz"))?;
        let mut enc = nnef.load(format!("{dir}/encoder_l15.nnef.tgz"))?;
        enc.transform("transformers_detect_all")?;
        Ok(WindowL15 { preproc: runtime.prepare(pp)?, encoder: runtime.prepare(enc)? })
    }

    /// A 16 kHz window -> its L15 frames, each [1024]. The encoder gets len/160 mel frames, as
    /// tyger masks the rest.
    pub fn encode(&self, wav: &[f32]) -> Result<Vec<Vec<f32>>> {
        let mel = self.preproc.run([
            Tensor::from_slice(&[1, wav.len()], wav)?,
            Tensor::from_slice(&[1], &[wav.len() as i64])?,
        ])?;
        let mel = mel[0].as_slice::<f32>()?;
        let t_all = mel.len() / MEL;
        let t = (wav.len() / 160).min(t_all);
        let mut x = Vec::with_capacity(MEL * t);
        for c in 0..MEL {
            x.extend_from_slice(&mel[c * t_all..c * t_all + t]);
        }
        let y = self.encoder.run([Tensor::from_slice(&[MEL, t], &x)?])?;
        let y = y[0].as_slice::<f32>()?;
        let n = y.len() / HIDDEN;
        Ok((0..n).map(|f| (0..HIDDEN).map(|c| y[c * n + f]).collect()).collect())
    }
}

/// The turn-taker step: (hu, ha, act_db, prev_state, h) -> (8 head outputs, h').
pub struct Gru {
    step: Runnable,
}

impl Gru {
    pub fn load(dir: &str, runtime: &Runtime) -> Result<Gru> {
        let model = tract::nnef()?.load(format!("{dir}/turn_taker.nnef.tgz"))?;
        Ok(Gru { step: runtime.prepare(model)? })
    }

    fn zero_state() -> Vec<f32> {
        vec![0.0; GRU_LAYERS * GRU_HIDDEN]
    }

    fn step(
        &self,
        hu: &[f32],
        ha: &[f32],
        act_db: f32,
        prev: i64,
        h: &mut Vec<f32>,
    ) -> Result<[f32; 8]> {
        let [out, h_out] = self
            .step
            .run([
                Tensor::from_slice(&[1, 1, HIDDEN], hu)?,
                Tensor::from_slice(&[1, 1, HIDDEN], ha)?,
                Tensor::from_slice(&[1, 1], &[act_db])?,
                Tensor::from_slice(&[1, 1], &[prev])?,
                Tensor::from_slice(&[GRU_LAYERS, 1, GRU_HIDDEN], h)?,
            ])?
            .try_into()
            .map_err(|_| anyhow!("gru: two outputs expected"))?;
        *h = h_out.as_slice::<f32>()?.to_vec();
        Ok(out.as_slice::<f32>()?.try_into()?)
    }
}

/// One side of the conversation: its last 8 s of audio.
struct Channel {
    window: Vec<f32>,
}

impl Channel {
    /// Push one hop: the window's newest HOP_FRAMES L15 frames.
    fn hop(&mut self, l15: &WindowL15, samples: &[f32]) -> Result<Vec<Vec<f32>>> {
        self.window.extend_from_slice(samples);
        let excess = self.window.len().saturating_sub(WINDOW_N);
        self.window.drain(..excess);
        let mut frames = l15.encode(&self.window)?;
        ensure!(frames.len() >= HOP_FRAMES, "window too short");
        Ok(frames.split_off(frames.len() - HOP_FRAMES))
    }
}

/// One conversation's ears: both channels, the GRU state and the turn rules.
pub struct Ears<'a> {
    l15: &'a WindowL15,
    gru: &'a Gru,
    user: Channel,
    agent: Channel,
    h: Vec<f32>,
    pub sess: Session,
}

impl<'a> Ears<'a> {
    pub fn new(l15: &'a WindowL15, gru: &'a Gru) -> Ears<'a> {
        Ears {
            l15,
            gru,
            user: Channel { window: vec![] },
            agent: Channel { window: vec![] },
            h: Gru::zero_state(),
            sess: Session::deployed()
                .with_barge_thr(BARGE_THR)
                .with_barge_deb(BARGE_DEB)
                .with_barge_min_talk(BARGE_MIN_TALK, BARGE_SURE),
        }
    }

    /// One 320 ms hop of the user's mic and of the agent's own voice -> the turn events.
    pub fn hop(&mut self, uh: &[f32], ah: &[f32], mode: Mode) -> Result<Vec<Event>> {
        if self.sess.begin_hop(uh, mode) {
            self.h = Gru::zero_state();
        }
        let hu = self.user.hop(self.l15, uh)?;
        let ha = self.agent.hop(self.l15, ah)?;
        let act = frame_energy(uh);
        if self.sess.switch_mode(mode) {
            self.h = Gru::zero_state();
        }
        let mut events = vec![];
        for j in 0..HOP_FRAMES {
            let out = self.gru.step(&hu[j], &ha[j], act[j], self.sess.prev_state, &mut self.h)?;
            let (evs, reset) = self.sess.on_frame(mode, &out, act[j], HOP_FRAMES - 1 - j);
            events.extend(evs);
            if reset {
                self.h = Gru::zero_state();
            }
        }
        Ok(events)
    }
}
