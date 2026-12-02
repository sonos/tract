//! tyger's turn rules (app/plugins/ears/tyger/rules.py), minus the page-only parts (FRAME events, partial
//! transcripts, long-turn segmentation): what the heads' per-frame outputs mean for one conversation's turn.

pub const SR: usize = 16000;
pub const FRAME_N: usize = 1280; // 80 ms: one L15 frame, one decision
pub const HOP_FRAMES: usize = 4;
pub const HOP_N: usize = FRAME_N * HOP_FRAMES;
const FRAME_MS: f32 = 80.0;
const VAD_DB: f32 = -50.0;
const MIN_SPEECH_MS: f32 = 350.0;
const WARMUP_FRAMES: usize = 6;
const TURN_MAX_N: usize = 20 * SR;
const BARGE_PRE_N: usize = 2 * SR;
const ONSET_GAP_FRAMES: usize = 8;
const ONSET_MAX_S: f32 = 4.0;

pub const LISTEN: i64 = 0;
pub const HOLD: i64 = 1;
pub const SPEAK: i64 = 2;
pub const BACKCHANNEL: i64 = 3;
const STATE_NAMES: [&str; 4] = ["LISTEN", "HOLD", "SPEAK", "BACKCHANNEL"];
const THETA: f32 = 0.2;
const PARTIAL_REFRESH_S: f32 = 0.8;
const PARTIAL_MIN_N: usize = SR * 3 / 10;

/// The 4-way state head's decision (rules.state_decision): live it only names the state shown on the page.
fn state_decision(logits: &[f32], hazard: f32, prev: i64) -> i64 {
    let max = logits.iter().cloned().fold(f32::MIN, f32::max);
    let e: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
    let sum: f32 = e.iter().sum();
    let p: Vec<f32> = e.iter().map(|x| x / sum).collect();
    let pmax = p.iter().cloned().fold(f32::MIN, f32::max);
    let bc = BACKCHANNEL as usize;
    match prev {
        LISTEN | HOLD if p[bc] >= 0.5 && p[bc] == pmax => BACKCHANNEL,
        LISTEN | HOLD if hazard >= THETA => SPEAK,
        LISTEN | HOLD => {
            if p[HOLD as usize] > p[LISTEN as usize] {
                HOLD
            } else {
                LISTEN
            }
        }
        SPEAK => {
            if p[SPEAK as usize] >= p[LISTEN as usize].max(p[HOLD as usize]) {
                SPEAK
            } else {
                LISTEN
            }
        }
        BACKCHANNEL => {
            if p[bc] == pmax {
                BACKCHANNEL
            } else {
                LISTEN
            }
        }
        _ => LISTEN,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Listen,
    Speaking,
}

#[derive(Clone, Debug)]
pub enum Event {
    Endpoint {
        p_end: f32,
        turn_s: f32,
        audio: Vec<f32>,
    },
    Backchannel {
        bc_prob: f32,
        partial: String,
    },
    Barge {
        yield_prob: f32,
        onset_s: f32,
    },
    /// Every frame: the state and the heads' values, for the client to show.
    Frame {
        state: &'static str,
        yield_prob: f32,
        bc_prob: f32,
        hazard: f32,
        p_end: f32,
    },
}

/// Per-80 ms-frame energy in dB.
pub fn frame_energy(wav: &[f32]) -> Vec<f32> {
    wav.as_chunks::<FRAME_N>()
        .0
        .iter()
        .map(|f| {
            let ms = f.iter().map(|x| x * x).sum::<f32>() / FRAME_N as f32;
            20.0 * ((ms + 1e-12).sqrt() + 1e-9).log10()
        })
        .collect()
}

pub struct Session {
    ep_thr: f32,
    ep_deb: usize,
    barge_thr: f32,
    barge_deb: usize,
    /// Below this yield, a barge also needs `barge_min_talk` frames of the user's sound: a cough is short.
    barge_sure: f32,
    barge_min_talk: usize,
    bc_thr: f32,
    bc_deb: usize,
    bc_refractory: usize,
    pub pending_reset: bool,
    turn_u: Vec<f32>,
    pre_u: Vec<f32>,
    seed_u: Option<Vec<f32>>,
    talk_frames: usize,
    quiet_frames: usize,
    pub prev_state: i64,
    yield_run: usize,
    voiced_ms: f32,
    in_turn: bool,
    warm: usize,
    mode: Mode,
    bc_run: usize,
    bc_cooldown: usize,
    ep_run: usize,
    partial_asr: String,
    partial_at_s: f32,
    words: String,
    words_sent: String,
}

impl Default for Session {
    fn default() -> Self {
        let mut s = Session {
            ep_thr: 0.9146,
            ep_deb: 2,
            barge_thr: 0.5,
            barge_deb: 2,
            barge_sure: 0.0,
            barge_min_talk: 0,
            bc_thr: 0.5,
            bc_deb: 2,
            bc_refractory: 15,
            pending_reset: true,
            turn_u: vec![],
            pre_u: vec![],
            seed_u: None,
            talk_frames: 0,
            quiet_frames: 0,
            prev_state: LISTEN,
            yield_run: 0,
            voiced_ms: 0.0,
            in_turn: false,
            warm: 0,
            mode: Mode::Listen,
            bc_run: 0,
            bc_cooldown: 0,
            ep_run: 0,
            partial_asr: String::new(),
            partial_at_s: 0.0,
            words: String::new(),
            words_sent: String::new(),
        };
        s.clear();
        s
    }
}

impl Session {
    /// tyger's deployed thresholds (config/default.yaml), not the bundle's defaults.
    pub fn deployed() -> Session {
        Session { ep_thr: 0.915, barge_thr: 0.4, bc_thr: 0.4, ..Session::default() }
    }

    /// The same session with another barge debounce (frames at or above barge_thr in a row): tyger's `barge_deb`,
    /// a slider on its page.
    /// The same session with another barge threshold (tyger's `barge_thr`, a slider on its page).
    pub fn with_barge_thr(mut self, thr: f32) -> Session {
        self.barge_thr = thr;
        self
    }

    pub fn with_barge_deb(mut self, frames: usize) -> Session {
        self.barge_deb = frames;
        self
    }

    /// The same session where a barge with a yield under `sure` also needs `frames` frames of the user's sound.
    pub fn with_barge_min_talk(mut self, frames: usize, sure: f32) -> Session {
        self.barge_min_talk = frames;
        self.barge_sure = sure;
        self
    }

    fn clear(&mut self) {
        self.turn_u.clear();
        self.pre_u.clear();
        self.seed_u = None;
        self.talk_frames = 0;
        self.quiet_frames = 0;
        self.prev_state = LISTEN;
        self.yield_run = 0;
        self.voiced_ms = 0.0;
        self.in_turn = false;
        self.warm = 0;
        self.mode = Mode::Listen;
        self.bc_run = 0;
        self.bc_cooldown = 0;
        self.ep_run = 0;
        self.partial_asr.clear();
        self.partial_at_s = 0.0;
        self.words.clear();
        self.words_sent.clear();
    }

    /// The turn's audio so far when a fresh partial is due (engine._maybe_partial): at most every
    /// PARTIAL_REFRESH_S once the user has made a sound.
    pub fn partial_due(&mut self) -> Option<Vec<f32>> {
        let cur = self.turn_s();
        if !self.in_turn
            || cur - self.partial_at_s < PARTIAL_REFRESH_S
            || self.turn_u.len() < PARTIAL_MIN_N
        {
            return None;
        }
        self.partial_at_s = cur;
        Some(self.turn_u.clone())
    }

    /// A partial transcript came back: the user's words so far.
    pub fn set_partial(&mut self, text: &str) {
        self.partial_asr = text.to_string();
        self.words = text.to_string();
    }

    /// The user's words so far when they changed since the last time (rules.words_event), listening only.
    pub fn words_event(&mut self, mode: Mode) -> Option<String> {
        if mode != Mode::Listen || self.words == self.words_sent {
            return None;
        }
        self.words_sent = self.words.clone();
        Some(self.words.clone())
    }

    fn turn_s(&self) -> f32 {
        self.turn_u.len() as f32 / SR as f32
    }

    /// Before a hop's frames. True if the heads' context must start over.
    pub fn begin_hop(&mut self, user_hop: &[f32], mode: Mode) -> bool {
        let reset = self.pending_reset;
        if reset {
            let seed = self.seed_u.take();
            self.clear();
            self.pending_reset = false;
            if let Some(seed) = seed {
                self.voiced_ms =
                    frame_energy(&seed).iter().filter(|&&e| e > VAD_DB).count() as f32 * FRAME_MS;
                self.in_turn = self.voiced_ms > 0.0;
                self.turn_u = seed;
            }
        }
        self.seed_u = None;
        if mode == Mode::Listen {
            self.turn_u.extend_from_slice(user_hop);
            let excess = self.turn_u.len().saturating_sub(TURN_MAX_N);
            self.turn_u.drain(..excess);
        } else {
            self.pre_u.extend_from_slice(user_hop);
            let excess = self.pre_u.len().saturating_sub(BARGE_PRE_N);
            self.pre_u.drain(..excess);
        }
        reset
    }

    /// A change between listening and speaking. True if the heads' context must start over.
    pub fn switch_mode(&mut self, mode: Mode) -> bool {
        if mode == self.mode {
            return false;
        }
        self.warm = 0;
        self.yield_run = 0;
        self.bc_run = 0;
        self.bc_cooldown = 0;
        self.ep_run = 0;
        self.talk_frames = 0;
        self.quiet_frames = 0;
        self.prev_state = if mode == Mode::Speaking { SPEAK } else { LISTEN };
        self.mode = mode;
        true
    }

    fn track_talk(&mut self, voiced: bool) {
        if self.talk_frames > 0 {
            self.talk_frames += 1;
            self.quiet_frames = if voiced { 0 } else { self.quiet_frames + 1 };
            if self.quiet_frames > ONSET_GAP_FRAMES {
                self.talk_frames = 0;
                self.quiet_frames = 0;
            }
        } else if voiced {
            self.talk_frames = 1;
            self.quiet_frames = 0;
        }
    }

    /// One frame's decision from the heads (state logits x4, hazard, yield, bc, p_end). `left`: the hop's frames
    /// after this one. Returns (events, reset): reset says the heads' context must start over.
    pub fn on_frame(
        &mut self,
        mode: Mode,
        out: &[f32; 8],
        act_db: f32,
        left: usize,
    ) -> (Vec<Event>, bool) {
        let mut events = vec![];
        let (hazard, yp, bcp, pep) = (out[4], out[5], out[6], out[7]);
        let st = state_decision(&out[..4], hazard, self.prev_state);
        let voiced = act_db > VAD_DB;
        if mode == Mode::Speaking {
            self.warm += 1;
            self.track_talk(voiced);
            if self.warm > WARMUP_FRAMES {
                self.yield_run = if yp >= self.barge_thr { self.yield_run + 1 } else { 0 };
                let talk = if self.talk_frames > 0 { self.talk_frames + left } else { 0 };
                let long_enough = yp >= self.barge_sure || talk >= self.barge_min_talk;
                if self.yield_run >= self.barge_deb && long_enough {
                    let onset_s = (talk as f32 * FRAME_MS / 1e3).min(ONSET_MAX_S);
                    events.push(Event::Barge { yield_prob: yp, onset_s });
                    self.yield_run = 0;
                    self.seed_u = Some(self.pre_u.clone());
                }
            }
            events.push(Event::Frame {
                state: "SPEAK",
                yield_prob: yp,
                bc_prob: bcp,
                hazard,
                p_end: pep,
            });
            self.prev_state = SPEAK;
            return (events, false);
        }
        self.warm += 1;
        if voiced {
            self.voiced_ms += FRAME_MS;
            self.in_turn = true;
        }
        if self.bc_cooldown > 0 {
            self.bc_cooldown -= 1;
            self.bc_run = 0;
        } else if self.in_turn && self.voiced_ms >= MIN_SPEECH_MS && self.warm > WARMUP_FRAMES {
            self.bc_run = if bcp >= self.bc_thr { self.bc_run + 1 } else { 0 };
            if self.bc_run >= self.bc_deb {
                events.push(Event::Backchannel { bc_prob: bcp, partial: self.partial_asr.clone() });
                self.bc_run = 0;
                self.bc_cooldown = self.bc_refractory;
            }
        }
        if self.warm > WARMUP_FRAMES {
            self.ep_run = if pep >= self.ep_thr { self.ep_run + 1 } else { 0 };
        } else {
            self.ep_run = 0;
        }
        if self.in_turn && self.voiced_ms >= MIN_SPEECH_MS && self.ep_run >= self.ep_deb {
            events.push(Event::Endpoint {
                p_end: pep,
                turn_s: self.turn_s(),
                audio: std::mem::take(&mut self.turn_u),
            });
            self.voiced_ms = 0.0;
            self.in_turn = false;
            self.prev_state = LISTEN;
            self.warm = 0;
            self.bc_run = 0;
            self.bc_cooldown = 0;
            self.ep_run = 0;
            self.partial_asr.clear();
            self.partial_at_s = 0.0;
            self.words.clear();
            self.words_sent.clear();
            events.push(Event::Frame {
                state: "idle",
                yield_prob: yp,
                bc_prob: bcp,
                hazard,
                p_end: pep,
            });
            return (events, true);
        }
        let shown = if self.in_turn {
            STATE_NAMES[st as usize]
        } else if voiced {
            "LISTEN"
        } else {
            "idle"
        };
        events.push(Event::Frame {
            state: shown,
            yield_prob: yp,
            bc_prob: bcp,
            hazard,
            p_end: pep,
        });
        self.prev_state = LISTEN;
        (events, false)
    }
}
