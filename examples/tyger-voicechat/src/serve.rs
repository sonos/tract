//! The server: tyger's browser protocol (app/ears: web.py, conversation.py, playback.py) on /ws,
//! one conversation at a time.
//!
//! Threads: the ears (L15 windows, turn-taker, Parakeet) run hops; the mouth (Qwen3 chat +
//! Supertonic) runs reply turns and backchannels, as tyger's MOUTH does; an async task per
//! WebSocket runs the conversation's state machine between them and the client.
//!
//! Wire (little-endian): a mic block from the client is [i32 reply id][i32 agent sample at 24 kHz,
//! -1: none][i16 PCM at 16 kHz]; audio to the client is [i32 reply id, 0: a backchannel][i16 PCM
//! at 24 kHz].

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::*;
use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::IntoResponse;
use axum::routing::get;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};

use crate::ears::*;
use crate::parakeet::Parakeet;
use crate::rules::*;
use crate::supertonic::Supertonic;
use crate::{brain, chunker, resample};

const WIRE_SR: usize = 24000;
const BACKCHANNEL_ID: i32 = 0;
const PLAYBACK_TIMEOUT_S: f64 = 2.0;
const LEAD_IN_S: f64 = 0.04;
const TAGS_KEPT_S: usize = 10;
const MAX_MIC_BUFFER_S: usize = 5;
/// 160 ms of 48 kHz audio: how much of a line goes to the client at once.
const SLICE: usize = 7680;

struct Hop {
    user: Vec<f32>,
    agent: Vec<f32>,
    mode: Mode,
    reset: bool,
    reply: oneshot::Sender<Result<HopOut>>,
}

struct HopOut {
    events: Vec<Event>,
    partial: Option<String>,
    transcript: Option<String>,
    asr_ms: f64,
}

enum EarsCmd {
    Open,
    Hop(Hop),
}

fn ears_thread(rx: std::sync::mpsc::Receiver<EarsCmd>, l15: WindowL15, gru: Gru, asr: Parakeet) {
    let mut ears: Option<Ears> = None;
    for cmd in rx {
        match cmd {
            EarsCmd::Open => ears = Some(Ears::new(&l15, &gru)),
            EarsCmd::Hop(h) => {
                let out = (|| -> Result<HopOut> {
                    let ears = ears.as_mut().context("no conversation open")?;
                    if h.reset {
                        ears.sess.pending_reset = true;
                    }
                    let partial = ears.sess.words_event(h.mode);
                    let events = ears.hop(&h.user, &h.agent, h.mode)?;
                    let mut transcript = None;
                    let mut asr_ms = 0.0;
                    for e in &events {
                        if let Event::Endpoint { audio, .. } = e {
                            let t = Instant::now();
                            transcript = Some(asr.transcribe(audio)?);
                            asr_ms = t.elapsed().as_secs_f64() * 1e3;
                        }
                    }
                    if h.mode == Mode::Listen
                        && transcript.is_none()
                        && let Some(turn) = ears.sess.partial_due()
                    {
                        let text = asr.transcribe(&turn)?;
                        ears.sess.set_partial(&text);
                    }
                    Ok(HopOut { events, partial, transcript, asr_ms })
                })();
                let _ = h.reply.send(out);
            }
        }
    }
}

enum MouthCmd {
    Open,
    Turn(String),
    /// The barge was no words: trim the history to what the user heard (seconds of the reply) and pick the reply
    /// back up.
    Resume(f32),
    Backchannel(String),
}

/// What MOUTH sends back (wire.py: X text, A reply audio, K backchannel audio, D done).
enum MouthMsg {
    Text {
        text: String,
        bc: bool,
    },
    Audio {
        a24: Vec<f32>,
        a16: Vec<f32>,
    },
    BcAudio(Vec<f32>),
    Done {
        bc: bool,
        barged: bool,
        aborted: bool,
        text: String,
    },
    /// What the brain and the mouth did, for the client to show: {"who", "event", ...}.
    Trace(Value),
}

/// Shared between the conversation and the mouth: a barge stops the reply (with how much the user had heard), a
/// queued turn makes a backchannel moot.
#[derive(Default)]
struct MouthFlags {
    stop_turn: AtomicBool,
    turn_queued: AtomicBool,
    played_s: Mutex<Option<f32>>,
}

struct MouthModels {
    brain: brain::Brain,
    tts: Supertonic,
}

/// One TTS line as reply audio at both rates: 24 kHz for the client, 16 kHz for the 2nd ear.
fn say_line(
    m: &MouthModels,
    text: &str,
    seed: &mut u64,
    stop: &dyn Fn() -> bool,
    mut out: impl FnMut(Vec<f32>, Vec<f32>),
) -> Result<bool> {
    let clean = chunker::say_clean(text);
    if clean.is_empty() {
        return Ok(false);
    }
    *seed += 1;
    let (mut d2, mut d3) = (resample::Decimate::new(2), resample::Decimate::new(3));
    let mut started = false;
    for a48 in m.tts.say(&clean, *seed, stop)?.chunks(SLICE) {
        if stop() {
            break;
        }
        started = true;
        out(d2.push(a48), d3.push(a48));
    }
    Ok(started)
}

fn mouth_thread(
    rx: std::sync::mpsc::Receiver<MouthCmd>,
    tx: Arc<Mutex<Option<mpsc::UnboundedSender<MouthMsg>>>>,
    flags: Arc<MouthFlags>,
    m: MouthModels,
) {
    let send = |msg: MouthMsg| {
        if let Some(tx) = tx.lock().unwrap().as_ref() {
            let _ = tx.send(msg);
        }
    };
    let mut chat: Option<brain::Chat> = None;
    let mut seed = 100u64;
    // the last reply's lines with the reply-audio offset each starts at, and whether its history was trimmed
    let mut last_said: Vec<(String, f32)> = vec![];
    let mut last_trimmed = true;
    for cmd in rx {
        let r = (|| -> Result<()> {
            let cmd = match cmd {
                MouthCmd::Resume(heard_s) => {
                    let chat = chat.as_mut().context("no conversation")?;
                    if !last_trimmed {
                        let heard: Vec<String> = last_said
                            .iter()
                            .filter(|(_, at)| *at < heard_s)
                            .map(|(l, _)| l.clone())
                            .collect();
                        chat.barged(&heard)?;
                        send(MouthMsg::Trace(
                            json!({"who": "brain", "event": "history", "kept": heard.join(" "),
                            "lines_heard": heard.len(), "lines_said": last_said.len()}),
                        ));
                    }
                    send(MouthMsg::Trace(json!({"who": "brain", "event": "resume"})));
                    MouthCmd::Turn(m.brain.prompts.resume.clone())
                }
                cmd => cmd,
            };
            match cmd {
                MouthCmd::Open => chat = Some(m.brain.chat()?),
                MouthCmd::Resume(_) => unreachable!("a resume is turned into a turn above"),
                MouthCmd::Turn(transcript) => {
                    flags.turn_queued.store(false, Ordering::Relaxed);
                    let chat = chat.as_mut().context("no conversation")?;
                    let stop = || flags.stop_turn.load(Ordering::Relaxed);
                    let mut said: Vec<(String, f32)> = vec![]; // each line and the reply-audio offset it starts at
                    let mut audio_s = 0f32;
                    let mut done = 0usize;
                    let t0 = Instant::now();
                    let mut tokens = 0usize;
                    let mut synth_ms = 0f64; // time in the mouth while the brain waits for it
                    let mut speak = |line: &str,
                                     said: &mut Vec<(String, f32)>,
                                     audio_s: &mut f32,
                                     synth_ms: &mut f64|
                     -> Result<()> {
                        let at = *audio_s;
                        let mut first = true;
                        let t = Instant::now();
                        let started = say_line(&m, line, &mut seed, &stop, |a24, a16| {
                            if first {
                                said.push((line.to_string(), at));
                                first = false;
                            }
                            *audio_s += a24.len() as f32 / WIRE_SR as f32;
                            send(MouthMsg::Audio { a24, a16 });
                        })?;
                        let ms = t.elapsed().as_secs_f64() * 1e3;
                        *synth_ms += ms;
                        if started {
                            send(MouthMsg::Trace(
                                json!({"who": "mouth", "event": "line", "text": line.trim(),
                                "synth_ms": ms.round(), "audio_s": ((*audio_s - at) * 10.0).round() / 10.0}),
                            ));
                        }
                        Ok(())
                    };
                    let reply = chat.reply(&transcript, &flags.stop_turn, |content| {
                        tokens += 1;
                        if tokens == 1 {
                            send(MouthMsg::Trace(json!({"who": "brain", "event": "first_token",
                                "ms": (t0.elapsed().as_secs_f64() * 1e3).round()})));
                        }
                        send(MouthMsg::Text { text: content.to_string(), bc: false });
                        let mut safe: String = content.chars().skip(done).collect();
                        while let Some((chunk, rest)) = chunker::next_sentence(&safe) {
                            done += safe.chars().count() - rest.chars().count();
                            safe = rest;
                            if !stop() {
                                speak(&chunk, &mut said, &mut audio_s, &mut synth_ms)?;
                            }
                        }
                        Ok(())
                    })?;
                    let brain_ms = t0.elapsed().as_secs_f64() * 1e3 - synth_ms;
                    send(MouthMsg::Trace(
                        json!({"who": "brain", "event": "done", "tokens": tokens,
                        "ms": brain_ms.round(), "stopped": stop()}),
                    ));
                    if !stop() {
                        let tail: String = reply.chars().skip(done).collect();
                        speak(&tail, &mut said, &mut audio_s, &mut synth_ms)?;
                    }
                    let barged = stop();
                    if barged {
                        let played = flags.played_s.lock().unwrap().take();
                        let heard: Vec<String> = said
                            .iter()
                            .filter(|(_, at)| played.is_none_or(|p| *at < p))
                            .map(|(l, _)| l.clone())
                            .collect();
                        chat.barged(&heard)?;
                        send(MouthMsg::Trace(
                            json!({"who": "brain", "event": "history", "kept": heard.join(" "),
                            "lines_heard": heard.len(), "lines_said": said.len()}),
                        ));
                    }
                    last_trimmed = barged;
                    last_said = said;
                    send(MouthMsg::Done { bc: false, barged, aborted: false, text: reply });
                }
                MouthCmd::Backchannel(partial) => {
                    let chat = chat.as_mut().context("no conversation")?;
                    let moot = || flags.turn_queued.load(Ordering::Relaxed);
                    let t = Instant::now();
                    let text = chat.backchannel(&m.brain, &partial, &flags.turn_queued)?;
                    send(MouthMsg::Trace(
                        json!({"who": "brain", "event": "backchannel", "text": text.trim(),
                        "ms": (t.elapsed().as_secs_f64() * 1e3).round()}),
                    ));
                    let text =
                        if chunker::say_clean(&text).is_empty() { String::new() } else { text };
                    if !text.is_empty() && !moot() {
                        send(MouthMsg::Text { text: text.clone(), bc: true });
                        let t = Instant::now();
                        let mut audio_s = 0f32;
                        say_line(&m, &text, &mut seed, &moot, |a24, _| {
                            audio_s += a24.len() as f32 / WIRE_SR as f32;
                            send(MouthMsg::BcAudio(a24))
                        })?;
                        send(MouthMsg::Trace(
                            json!({"who": "mouth", "event": "line", "bc": true, "text": text.trim(),
                            "synth_ms": (t.elapsed().as_secs_f64() * 1e3).round(),
                            "audio_s": (audio_s * 10.0).round() / 10.0}),
                        ));
                    }
                    send(MouthMsg::Done { bc: true, barged: false, aborted: moot(), text });
                }
            }
            Ok(())
        })();
        if let Err(e) = r {
            eprintln!("mouth: {e:?}");
        }
    }
}

/// The agent's reply audio on the client's clock (playback.py AgentPlayback).
struct Playback {
    rid: i32,
    audio16: Vec<f32>,
    sent24: usize,
    played24: usize,
    play_until: Instant,
    tags: VecDeque<(usize, usize, i32, i64)>,
}

impl Playback {
    fn new() -> Playback {
        Playback {
            rid: 0,
            audio16: vec![],
            sent24: 0,
            played24: 0,
            play_until: Instant::now(),
            tags: VecDeque::new(),
        }
    }

    fn start(&mut self) {
        self.rid += 1;
        self.audio16.clear();
        self.sent24 = 0;
        self.played24 = 0;
        self.play_until = Instant::now();
    }

    fn add(&mut self, a24: usize, a16: &[f32]) {
        let now = Instant::now() + Duration::from_secs_f64(LEAD_IN_S);
        self.play_until =
            self.play_until.max(now) + Duration::from_secs_f64(a24 as f64 / WIRE_SR as f64);
        self.sent24 += a24;
        self.audio16.extend_from_slice(a16);
    }

    /// The 2nd ear for a mic block of n samples at mic position pos, tagged (rid, at24).
    fn agent_block(&mut self, rid: i32, at24: i64, n: usize, pos: usize) -> Vec<f32> {
        let mut out = vec![0f32; n];
        let at24 = if at24 >= self.sent24 as i64 { -1 } else { at24 };
        if rid == self.rid && at24 >= 0 {
            let i = (at24 as usize * SR + WIRE_SR / 2) / WIRE_SR;
            let k = self.audio16.len().saturating_sub(i).min(n);
            out[..k].copy_from_slice(&self.audio16[i..i + k]);
        }
        self.tags.push_back((pos, n, rid, at24));
        while self.tags.front().is_some_and(|t| t.0 + TAGS_KEPT_S * SR < pos) {
            self.tags.pop_front();
        }
        out
    }

    /// How much of the current reply the user had heard by mic position pos (s).
    fn heard_s(&self, pos: usize) -> f32 {
        let mut best = 0f64;
        for &(p, n, rid, at24) in &self.tags {
            if rid == self.rid && at24 >= 0 && p <= pos {
                best = best.max(at24 as f64 + (n.min(pos - p)) as f64 * WIRE_SR as f64 / SR as f64);
            }
        }
        (best.min(self.sent24 as f64) / WIRE_SR as f64) as f32
    }

    fn client_done(&self) -> bool {
        self.played24 >= self.sent24
    }
}

fn audio_frame(rid: i32, a24: &[f32]) -> Vec<u8> {
    let mut b = rid.to_le_bytes().to_vec();
    for s in a24 {
        b.extend_from_slice(&((s * 32767.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes());
    }
    b
}

#[derive(Clone)]
struct App {
    ears: std::sync::mpsc::Sender<EarsCmd>,
    mouth: std::sync::mpsc::Sender<MouthCmd>,
    mouth_out: Arc<Mutex<Option<mpsc::UnboundedSender<MouthMsg>>>>,
    flags: Arc<MouthFlags>,
    busy: Arc<AtomicBool>,
    config: Arc<String>,
}

fn ready(config: &str) -> Value {
    json!({"type": "ready", "hop_ms": HOP_N * 1000 / SR, "sr": SR, "mouth": true, "max_session_s": 0,
           "config": config})
}

async fn ws_handler(ws: WebSocketUpgrade, State(app): State<App>) -> impl IntoResponse {
    ws.max_message_size(64 * 1024).on_upgrade(move |socket| async move {
        if app.busy.swap(true, Ordering::SeqCst) {
            let mut socket = socket;
            let _ = socket.send(Message::Text(json!({"type": "busy"}).to_string().into())).await;
            return;
        }
        if let Err(e) = Conversation::run(socket, &app).await {
            eprintln!("conversation: {e:?}");
        }
        *app.mouth_out.lock().unwrap() = None;
        app.busy.store(false, Ordering::SeqCst);
    })
}

struct Conversation<'a> {
    app: &'a App,
    ws: WebSocket,
    mic: Vec<f32>,
    ear: Vec<f32>,
    mic_pos: usize,
    hop_pos: usize,
    playback: Playback,
    speaking: bool,
    halting: bool,
    pending: Option<String>,
    /// How much of the reply the user had heard at the last barge, until the turn it started is transcribed.
    barge_heard: Option<f32>,
    pending_resume: bool,
    reset_due: bool,
    bc_active: bool,
    mouth_done: bool,
    done_deadline: Option<Instant>,
    t_turn: Option<Instant>,
}

impl<'a> Conversation<'a> {
    async fn run(ws: WebSocket, app: &'a App) -> Result<()> {
        let (tx, mut mouth_rx) = mpsc::unbounded_channel();
        *app.mouth_out.lock().unwrap() = Some(tx);
        app.ears.send(EarsCmd::Open)?;
        app.mouth.send(MouthCmd::Open)?;
        let mut c = Conversation {
            app,
            ws,
            mic: vec![],
            ear: vec![],
            mic_pos: 0,
            hop_pos: 0,
            playback: Playback::new(),
            speaking: false,
            halting: false,
            pending: None,
            barge_heard: None,
            pending_resume: false,
            reset_due: false,
            bc_active: false,
            mouth_done: false,
            done_deadline: None,
            t_turn: None,
        };
        c.send(ready(&app.config)).await?;
        eprintln!("conversation start");
        loop {
            let deadline = c.done_deadline;
            tokio::select! {
                msg = c.ws.recv() => match msg {
                    Some(Result::Ok(m)) => if !c.on_client(m).await? { break },
                    _ => break,
                },
                Some(m) = mouth_rx.recv() => c.on_mouth(m).await?,
                _ = async { tokio::time::sleep_until(deadline.unwrap().into()).await }, if deadline.is_some() => {
                    eprintln!("no playback report from the client: turn ended by the timeout");
                    c.finish_turn(false).await?;
                }
            }
            while c.mic.len() >= HOP_N {
                c.hop().await?;
            }
        }
        app.flags.stop_turn.store(true, Ordering::Relaxed);
        eprintln!("conversation end");
        Ok(())
    }

    async fn send(&mut self, v: Value) -> Result<()> {
        self.ws.send(Message::Text(v.to_string().into())).await?;
        Ok(())
    }

    async fn on_client(&mut self, m: Message) -> Result<bool> {
        match m {
            Message::Binary(b) => {
                if b.len() < 8 || (b.len() - 8) % 2 != 0 {
                    return Ok(true);
                }
                let rid = i32::from_le_bytes(b[0..4].try_into()?);
                let at24 = i32::from_le_bytes(b[4..8].try_into()?) as i64;
                let pcm: Vec<f32> = b[8..]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|s| i16::from_le_bytes(*s) as f32 / 32768.0)
                    .collect();
                if self.mic.len() + pcm.len() > MAX_MIC_BUFFER_S * SR {
                    eprintln!("mic audio too far ahead of the hops: closing");
                    self.send(json!({"type": "error", "error": "audio_too_fast"})).await?;
                    return Ok(false);
                }
                let ear = self.playback.agent_block(rid, at24, pcm.len(), self.mic_pos);
                self.mic_pos += pcm.len();
                self.mic.extend(pcm);
                self.ear.extend(ear);
            }
            Message::Text(t) => {
                let t = t.as_str();
                if t == "reset" {
                    self.reset_due = true;
                    self.hop_pos += self.mic.len();
                    self.mic.clear();
                    self.ear.clear();
                } else if let Some(rest) = t.strip_prefix("played:") {
                    let mut it = rest.split(':');
                    if let (Some(Result::Ok(rid)), Some(Result::Ok(n))) =
                        (it.next().map(str::parse::<i32>), it.next().map(str::parse::<usize>))
                    {
                        if rid == self.playback.rid {
                            self.playback.played24 = self.playback.played24.max(n);
                        }
                        self.finish_if_played().await?;
                    }
                } else if let Some(v) = t.strip_prefix("voice:") {
                    self.send(json!({"type": "voice", "voice": v})).await?;
                }
            }
            Message::Close(_) => return Ok(false),
            _ => (),
        }
        Ok(true)
    }

    async fn hop(&mut self) -> Result<()> {
        let user: Vec<f32> = self.mic.drain(..HOP_N).collect();
        let ear: Vec<f32> = self.ear.drain(..HOP_N).collect();
        self.hop_pos += HOP_N;
        let hop_end = self.hop_pos;
        let (agent, mode) =
            if self.speaking { (ear, Mode::Speaking) } else { (vec![0f32; HOP_N], Mode::Listen) };
        let reset = std::mem::take(&mut self.reset_due);
        let (reply, rx) = oneshot::channel();
        self.app.ears.send(EarsCmd::Hop(Hop { user, agent, mode, reset, reply }))?;
        let out = rx.await??;
        if let Some(words) = out.partial.filter(|_| !self.speaking) {
            self.send(json!({"type": "partial", "text": words})).await?;
        }
        let mut peak = (0f32, 0f32, 0f32);
        let mut last = None;
        for e in out.events {
            match e {
                Event::Frame { state, yield_prob, bc_prob, hazard, p_end } => {
                    peak = (peak.0.max(yield_prob), peak.1.max(bc_prob), peak.2.max(p_end));
                    last = Some((state, hazard));
                }
                Event::Endpoint { turn_s, p_end, .. } if !self.speaking => {
                    let transcript = out.transcript.clone().unwrap_or_default();
                    eprintln!("endpoint turn_s={turn_s:.2}: {transcript:?}");
                    self.send(json!({"type": "endpoint", "turn_s": (turn_s * 10.0).round() / 10.0, "by": "head",
                                     "transcript": transcript, "p_end": (p_end * 1000.0).round() / 1000.0,
                                     "asr_ms": out.asr_ms.round()})).await?;
                    let barge_heard = self.barge_heard.take();
                    if !transcript.trim().is_empty() {
                        if self.halting {
                            self.pending = Some(transcript);
                        } else {
                            self.send_turn(transcript)?;
                        }
                    } else if let Some(heard) = barge_heard {
                        eprintln!("empty turn after a barge: resuming");
                        self.barge_heard = Some(heard);
                        if self.halting {
                            self.pending_resume = true;
                        } else {
                            self.send_resume()?;
                        }
                    }
                }
                Event::Backchannel { bc_prob, partial, .. }
                    if !self.speaking && !self.halting && !self.bc_active =>
                {
                    eprintln!("backchannel bc_prob={bc_prob:.2}");
                    self.send(json!({"type": "bc_cue", "bc": bc_prob})).await?;
                    self.bc_active = true;
                    self.app.mouth.send(MouthCmd::Backchannel(partial))?;
                }
                Event::Barge { yield_prob, onset_s } if self.speaking => {
                    self.on_barge(yield_prob, onset_s, hop_end).await?
                }
                _ => (),
            }
        }
        if let Some((state, hazard)) = last {
            self.send(json!({"type": "state", "state": state, "yield": peak.0, "bc": peak.1, "hazard": hazard,
                             "p_end": (peak.2 * 1000.0).round() / 1000.0})).await?;
        }
        Ok(())
    }

    fn send_turn(&mut self, transcript: String) -> Result<()> {
        self.start_reply(MouthCmd::Turn(transcript))
    }

    fn send_resume(&mut self) -> Result<()> {
        let heard = self.barge_heard.take().unwrap_or(0.0);
        self.start_reply(MouthCmd::Resume(heard))
    }

    fn start_reply(&mut self, cmd: MouthCmd) -> Result<()> {
        self.speaking = true;
        self.mouth_done = false;
        self.playback.start();
        self.t_turn = Some(Instant::now());
        self.app.flags.stop_turn.store(false, Ordering::Relaxed);
        self.app.flags.turn_queued.store(true, Ordering::Relaxed);
        self.app.mouth.send(cmd)?;
        Ok(())
    }

    async fn on_barge(&mut self, yield_prob: f32, onset_s: f32, hop_end: usize) -> Result<()> {
        self.speaking = false;
        self.halting = true;
        self.reset_due = true;
        let heard = self.playback.heard_s(hop_end.saturating_sub((onset_s * SR as f32) as usize));
        eprintln!("barge yield={yield_prob:.2} onset {onset_s:.2} s: heard {heard:.2} s");
        self.barge_heard = Some(heard);
        self.send(json!({"type": "barge", "yield": yield_prob, "onset_s": (onset_s * 100.0).round() / 100.0,
                         "heard_s": (heard * 100.0).round() / 100.0})).await?;
        if self.mouth_done {
            self.done_deadline = None;
            self.halting = false;
            self.send(json!({"type": "trace", "who": "brain", "event": "history", "whole": true}))
                .await?;
            self.finish_turn(true).await?;
        } else {
            *self.app.flags.played_s.lock().unwrap() = Some(heard);
            self.app.flags.stop_turn.store(true, Ordering::Relaxed);
        }
        Ok(())
    }

    async fn on_mouth(&mut self, m: MouthMsg) -> Result<()> {
        match m {
            MouthMsg::Audio { a24, a16 } if self.speaking => {
                if let Some(t0) = self.t_turn.take() {
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    eprintln!("response onset {ms:.0} ms");
                    self.send(json!({"type": "trace", "who": "mouth", "event": "onset", "ms": ms.round()}))
                        .await?;
                }
                self.playback.add(a24.len(), &a16);
                let frame = audio_frame(self.playback.rid, &a24);
                self.ws.send(Message::Binary(frame.into())).await?;
            }
            MouthMsg::BcAudio(a24) if self.bc_active && !self.speaking => {
                self.ws.send(Message::Binary(audio_frame(BACKCHANNEL_ID, &a24).into())).await?;
            }
            MouthMsg::Trace(mut v) => {
                v["type"] = json!("trace");
                self.send(v).await?;
            }
            MouthMsg::Text { text, bc } => {
                self.send(json!({"type": if bc { "backchannel" } else { "reply" }, "text": text}))
                    .await?;
            }
            MouthMsg::Done { bc: true, aborted, text, .. } => {
                self.bc_active = false;
                self.send(json!({"type": "backchannel_done", "text": text, "aborted": aborted}))
                    .await?;
            }
            MouthMsg::Done { barged, .. } => {
                if barged || !self.speaking {
                    self.finish_turn(barged).await?;
                } else {
                    self.mouth_done = true;
                    if self.playback.client_done() {
                        self.finish_turn(false).await?;
                    } else {
                        self.done_deadline = Some(
                            self.playback.play_until + Duration::from_secs_f64(PLAYBACK_TIMEOUT_S),
                        );
                    }
                }
            }
            _ => (),
        }
        Ok(())
    }

    async fn finish_if_played(&mut self) -> Result<()> {
        if self.speaking && self.mouth_done && self.playback.client_done() {
            self.finish_turn(false).await?;
        }
        Ok(())
    }

    async fn finish_turn(&mut self, barged: bool) -> Result<()> {
        self.speaking = false;
        if !barged {
            self.reset_due = true;
        }
        self.mouth_done = false;
        self.done_deadline = None;
        eprintln!("turn_done barged={barged}");
        self.send(json!({"type": "turn_done", "barged": barged})).await?;
        if self.halting {
            self.halting = false;
            if let Some(t) = self.pending.take() {
                self.send_turn(t)?;
            } else if std::mem::take(&mut self.pending_resume) {
                self.send_resume()?;
            }
        }
        Ok(())
    }
}

pub fn serve(
    port: u16,
    config: String,
    ears: (WindowL15, Gru, Parakeet),
    mouth: (brain::Brain, Supertonic),
) -> Result<()> {
    let (ears_tx, ears_rx) = std::sync::mpsc::channel();
    let (l15, gru, asr) = ears;
    std::thread::spawn(move || ears_thread(ears_rx, l15, gru, asr));
    let (mouth_tx, mouth_rx) = std::sync::mpsc::channel();
    let mouth_out = Arc::new(Mutex::new(None));
    let flags = Arc::new(MouthFlags::default());
    let (brain, tts) = mouth;
    {
        let (out, flags) = (mouth_out.clone(), flags.clone());
        std::thread::spawn(move || mouth_thread(mouth_rx, out, flags, MouthModels { brain, tts }));
    }
    let app = App {
        ears: ears_tx,
        mouth: mouth_tx,
        mouth_out,
        flags,
        busy: Arc::new(AtomicBool::new(false)),
        config: Arc::new(config),
    };
    let router = axum::Router::new().route("/ws", get(ws_handler)).with_state(app);
    tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(async move {
        let listener = tokio::net::TcpListener::bind(("0.0.0.0", port)).await?;
        eprintln!("listening on port {port}");
        axum::serve(listener, router).await?;
        Ok(())
    })
}
