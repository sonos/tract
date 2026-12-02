//! The client of the tyger-voicechat server, as moshi-client is for moshi-server: the models run on the GPU
//! machine, this runs where the microphone and speakers are. It speaks tyger's /ws protocol, as tyger's web page
//! (web/lib/tyger/client.ts) does.
//!
//! The mic goes up in 20 ms blocks at 16 kHz, each tagged with the reply sample
//! the user was hearing when the block was captured ([i32 reply id][i32 reply sample, -1: none][i16 PCM]); the
//! agent's audio ([i32 reply id, 0: backchannel][i16 PCM at 24 kHz]) plays on a queue whose clock makes those tags;
//! once a reply has played out, `played:<id>:<samples>` goes back (it ends the agent's turn); `barge` and `endpoint`
//! stop playback at once.

use std::collections::{HashMap, VecDeque};
use std::io::IsTerminal;
use std::io::Write;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use anyhow::*;
use clap::Parser;
use serde_json::Value;
use tungstenite::Message;

const MIC_SR: usize = 16000;
const WIRE_SR: usize = 24000;
const BLOCK: usize = 320; // 20 ms at 16 kHz
const MARKS_KEPT: Duration = Duration::from_secs(2);

/// Talks to the tyger agent's server: streams the microphone (or a WAV, paced in real time) and plays the agent's
/// voice (or records the conversation to a WAV), printing what both sides say.
#[derive(Parser, Debug)]
struct Args {
    /// host:port of the tyger-voicechat server (or a full ws:// URL).
    #[arg(long)]
    server: String,
    /// Stream this mono WAV (any rate) instead of the microphone.
    #[arg(long)]
    input: Option<String>,
    /// With --input: write the conversation here instead of playing it, stereo 16 kHz, left the user, right the agent
    /// as heard.
    #[arg(long)]
    output: Option<String>,
    /// With --input: seconds of silence streamed after the WAV, for the agent to answer.
    #[arg(long, default_value = "8")]
    tail: f32,
    /// Print the turn-taker's heads every hop, not only when its state changes.
    #[arg(long)]
    verbose: bool,
    /// Cancel the agent's echo in the client (WebRTC's AEC3 via sonora), for a mic and speakers that are separate
    /// devices; works with --input too.
    #[arg(long)]
    aec: bool,
    /// Suppress steady background noise from the mic (WebRTC's noise suppressor via sonora): a fan or an extractor
    /// hood above tyger's -50 dB speech level keeps a turn from ever ending. Works with --input too.
    #[arg(long, value_enum)]
    ns: Option<NsLevel>,
    /// Test: with --input and --output, add an echo of what the agent plays (60 ms delay, short tail) at this gain to
    /// the user, as speakers in a room would.
    #[arg(long)]
    sim_echo: Option<f32>,
}

/// Linear-interpolation resampler for a mono stream, stateful across chunks (moshi's).
struct Resampler {
    step: f64,
    pos: f64,
    pending: Vec<f32>,
}

impl Resampler {
    fn new(from_rate: f64, to_rate: f64) -> Resampler {
        Resampler { step: from_rate / to_rate, pos: 0.0, pending: vec![] }
    }

    fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        self.pending.extend_from_slice(input);
        while self.pos + 1.0 < self.pending.len() as f64 {
            let i = self.pos as usize;
            let frac = (self.pos - i as f64) as f32;
            out.push(self.pending[i] * (1.0 - frac) + self.pending[i + 1] * frac);
            self.pos += self.step;
        }
        let consumed = (self.pos as usize).min(self.pending.len());
        self.pending.drain(..consumed);
        self.pos -= consumed as f64;
    }
}

/// The agent's audio as it plays: a queue of 24 kHz samples tagged with their reply id, pulled by the speakers (or a
/// virtual clock), and the marks that let a mic block say which reply sample was being heard when it was captured
/// (the page's `sched` / `tagAt`).
#[derive(Default)]
struct Player {
    queue: VecDeque<(i32, f32)>,
    frac: f64,
    queued: HashMap<i32, usize>,
    played: HashMap<i32, usize>,
    last_id: i32,
    /// (when, reply id, its sample heard then; -1: no reply playing)
    marks: VecDeque<(Instant, i32, i64)>,
    /// `played:` reports due to the server.
    reports: Vec<String>,
}

impl Player {
    fn chunk(&mut self, rid: i32, pcm: &[f32]) {
        if rid != 0 {
            *self.queued.entry(rid).or_default() += pcm.len();
            self.last_id = rid;
        }
        self.queue.extend(pcm.iter().map(|s| (rid, *s)));
    }

    fn stop(&mut self) {
        self.queue.clear();
        self.frac = 0.0;
    }

    /// Fills out (mono, at `rate`) from the queue; `at` is when out[0] reaches the ear.
    fn pull(&mut self, out: &mut [f32], rate: f64, at: Instant) {
        let mark = match self.queue.front() {
            Some(&(rid, _)) if rid != 0 => (at, rid, *self.played.get(&rid).unwrap_or(&0) as i64),
            _ => (at, self.last_id, -1),
        };
        self.marks.push_back(mark);
        while self.marks.front().is_some_and(|m| m.0 + MARKS_KEPT < at) {
            self.marks.pop_front();
        }
        let step = WIRE_SR as f64 / rate;
        for o in out.iter_mut() {
            let Some(&(_, a)) = self.queue.front() else {
                *o = 0.0;
                self.frac = 0.0;
                continue;
            };
            let b = self.queue.get(1).map_or(a, |s| s.1);
            *o = a + (b - a) * self.frac as f32;
            self.frac += step;
            while self.frac >= 1.0 {
                let Some((rid, _)) = self.queue.pop_front() else {
                    break;
                };
                self.frac -= 1.0;
                if rid != 0 {
                    *self.played.entry(rid).or_default() += 1;
                    if self.queue.front().is_none_or(|n| n.0 != rid) {
                        self.reports.push(format!("played:{rid}:{}", self.queued[&rid]));
                    }
                }
            }
        }
    }

    /// [reply id, its sample the user heard at t, or -1]
    fn tag_at(&self, t: Instant) -> (i32, i32) {
        match self.marks.iter().rev().find(|m| m.0 <= t) {
            Some(&(m_t, rid, at)) if at >= 0 => {
                let at = at + ((t - m_t).as_secs_f64() * WIRE_SR as f64) as i64;
                if at < *self.queued.get(&rid).unwrap_or(&0) as i64 {
                    (rid, at as i32)
                } else {
                    (rid, -1)
                }
            }
            _ => (self.last_id, -1),
        }
    }
}

type Shared = Arc<Mutex<Player>>;

/// A mic block on the wire.
fn mic_frame((rid, at): (i32, i32), x: &[f32]) -> Vec<u8> {
    let mut b = rid.to_le_bytes().to_vec();
    b.extend_from_slice(&at.to_le_bytes());
    for s in x {
        b.extend_from_slice(&((s * 32767.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes());
    }
    b
}

fn read_wav(path: &str) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|s| s as f32 / scale))
                .collect::<Result<_, _>>()?
        }
    };
    let ch = spec.channels as usize;
    let mono: Vec<f32> = samples.chunks(ch).map(|c| c.iter().sum::<f32>() / ch as f32).collect();
    let mut out = vec![];
    Resampler::new(spec.sample_rate as f64, MIC_SR as f64).push(&mono, &mut out);
    Ok(out)
}

/// Mono mic audio at the device rate -> 20 ms blocks at 16 kHz, each tagged with what the speakers played when its
/// first sample was captured.
#[allow(dead_code)]
struct MicBlocker {
    rate: f64,
    resampler: Resampler,
    pending: Vec<f32>,
    player: Shared,
    blocks: mpsc::SyncSender<Vec<u8>>,
    aec: Option<aec::Aec>,
}

#[allow(dead_code)]
impl MicBlocker {
    fn new(rate: f64, player: Shared, blocks: mpsc::SyncSender<Vec<u8>>) -> MicBlocker {
        MicBlocker {
            rate,
            resampler: Resampler::new(rate, MIC_SR as f64),
            pending: vec![],
            player,
            blocks,
            aec: None,
        }
    }

    /// `first`: when mono[0] was captured.
    fn push(&mut self, mono: &[f32], first: Instant) {
        // when the newest sample was captured, so the oldest pending one is that minus its length
        let newest = first + Duration::from_secs_f64(mono.len() as f64 / self.rate);
        match self.aec.as_mut() {
            Some(aec) => {
                let mut raw = vec![];
                self.resampler.push(mono, &mut raw);
                aec.process(&raw, &mut self.pending);
            }
            None => self.resampler.push(mono, &mut self.pending),
        }
        let lag = self.aec.as_ref().map_or(0, |a| a.lag());
        while self.pending.len() >= BLOCK {
            let t0 =
                newest - Duration::from_secs_f64((self.pending.len() + lag) as f64 / MIC_SR as f64);
            let tag = self.player.lock().unwrap().tag_at(t0);
            let block: Vec<f32> = self.pending.drain(..BLOCK).collect();
            let _ = self.blocks.try_send(mic_frame(tag, &block));
        }
    }
}

mod aec;

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum NsLevel {
    Low,
    Moderate,
    High,
    VeryHigh,
}

impl From<NsLevel> for sonora::config::NoiseSuppressionLevel {
    fn from(l: NsLevel) -> Self {
        match l {
            NsLevel::Low => Self::Low,
            NsLevel::Moderate => Self::Moderate,
            NsLevel::High => Self::High,
            NsLevel::VeryHigh => Self::VeryHigh,
        }
    }
}

#[cfg(feature = "live")]
mod live {
    use super::*;
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    /// Microphone blocks at 16 kHz, downmixed to mono, tagged with what the speakers played at capture time.
    pub fn microphone(
        player: Shared,
        blocks: mpsc::SyncSender<Vec<u8>>,
        aec: Option<aec::Aec>,
    ) -> Result<cpal::Stream> {
        let device = cpal::default_host().default_input_device().context("no microphone")?;
        let config = device.default_input_config()?;
        eprintln!("microphone: {} at {} Hz", device.description()?.name(), config.sample_rate());
        ensure!(config.sample_format() == cpal::SampleFormat::F32, "microphone is not f32");
        let channels = config.channels() as usize;
        let mut mic = MicBlocker::new(config.sample_rate() as f64, player, blocks);
        mic.aec = aec;
        let stream = device.build_input_stream(
            config.into(),
            move |data: &[f32], info: &cpal::InputCallbackInfo| {
                let ts = info.timestamp();
                let first = Instant::now() - ts.callback.duration_since(ts.capture);
                let mono: Vec<f32> = data
                    .chunks(channels)
                    .map(|c| c.iter().sum::<f32>() / channels as f32)
                    .collect();
                mic.push(&mono, first);
            },
            |err| eprintln!("microphone error: {err}"),
            None,
        )?;
        stream.play()?;
        Ok(stream)
    }

    /// Plays the player's queue on the default output.
    pub fn speakers(player: Shared, reference: Option<aec::Reference>) -> Result<cpal::Stream> {
        let device = cpal::default_host().default_output_device().context("no speakers")?;
        let config = device.default_output_config()?;
        eprintln!("speakers: {} at {} Hz", device.description()?.name(), config.sample_rate());
        ensure!(config.sample_format() == cpal::SampleFormat::F32, "speakers are not f32");
        let channels = config.channels() as usize;
        let rate = config.sample_rate() as f64;
        let mut mono = vec![];
        let mut down = Resampler::new(rate, MIC_SR as f64);
        let mut x16 = vec![];
        let stream = device.build_output_stream(
            config.into(),
            move |data: &mut [f32], info: &cpal::OutputCallbackInfo| {
                let ts = info.timestamp();
                let ahead = ts.playback.duration_since(ts.callback);
                mono.resize(data.len() / channels, 0.0);
                player.lock().unwrap().pull(&mut mono, rate, Instant::now() + ahead);
                for (frame, s) in data.chunks_mut(channels).zip(&mono) {
                    frame.iter_mut().for_each(|x| *x = *s);
                }
                if let Some(r) = &reference {
                    x16.clear();
                    down.push(&mono, &mut x16);
                    r.played(&x16);
                }
            },
            |err| eprintln!("speaker error: {err}"),
            None,
        )?;
        stream.play()?;
        Ok(stream)
    }
}

/// Prints the conversation from the server's JSON messages.
const EARS: &str = "36";
const BRAIN: &str = "35";
const MOUTH: &str = "33";
const YOU: &str = "1";
const AGENT: &str = "1;32";
/// Lines closer than this follow from one another (computation, not waiting): one paragraph.
const PARAGRAPH_GAP: Duration = Duration::from_millis(200);

/// Prints the conversation: both sides' words, and what the ears (cyan), the brain (magenta) and
/// the mouth (yellow) do, from the server's messages.
struct Printer {
    verbose: bool,
    color: bool,
    t0: Instant,
    reply: String,
    partial: bool,
    aec: bool,
    state: String,
    last: Option<Instant>,
}

fn f(m: &Value, key: &str) -> f64 {
    m[key].as_f64().unwrap_or_default()
}

impl Printer {
    fn paint(&self, code: &str, s: &str) -> String {
        if self.color { format!("\x1b[{code}m{s}\x1b[0m") } else { s.to_string() }
    }

    fn line(&mut self, s: &str) {
        if self.partial {
            eprint!("\r\x1b[K");
            self.partial = false;
        }
        let now = Instant::now();
        if self.last.is_some_and(|last| now - last > PARAGRAPH_GAP) {
            eprintln!();
        }
        self.last = Some(now);
        eprintln!("{:6.2}s {s}", (now - self.t0).as_secs_f64());
    }

    fn part(&mut self, who: &str, s: &str) {
        let (code, tag) = match who {
            "ears" => (EARS, "EARS "),
            "brain" => (BRAIN, "BRAIN"),
            _ => (MOUTH, "MOUTH"),
        };
        let tag = self.paint(&format!("1;{code}"), tag);
        let s = self.paint(code, s);
        self.line(&format!("{tag} {s}"));
    }

    fn said(&mut self, who: &str, text: &str) {
        let (code, who) = if who == "you" { (YOU, "you:  ") } else { (AGENT, "agent:") };
        let s = self.paint(code, &format!("{who} {text}"));
        self.line(&s);
    }

    fn on(&mut self, m: &Value) {
        let text = m["text"].as_str().unwrap_or_default();
        match m["type"].as_str().unwrap_or_default() {
            "ready" => {
                if let Some(config) = m["config"].as_str() {
                    self.line(&format!("server: {config}"));
                }
                self.line(if self.aec {
                    "connected: talk"
                } else {
                    "connected: talk (headphones, or the agent hears itself)"
                })
            }
            "busy" => self.line("the server is busy with another conversation"),
            "error" => self.line(&format!("server error: {}", m["error"])),
            "partial" => {
                eprint!("\r\x1b[K        you: {text}…");
                let _ = std::io::stderr().flush();
                self.partial = true;
            }
            "state" => {
                let state = m["state"].as_str().unwrap_or_default().to_string();
                let heads = format!(
                    "yield {:.2}  backchannel {:.2}  end {:.2}",
                    f(m, "yield"),
                    f(m, "bc"),
                    f(m, "p_end")
                );
                if state != self.state {
                    let from = if self.state.is_empty() { "-" } else { &self.state };
                    let s = format!("{from} -> {state}  ({heads})");
                    self.part("ears", &s);
                    self.state = state;
                } else if self.verbose {
                    self.part("ears", &format!("{state}  ({heads})"));
                }
            }
            "endpoint" => {
                self.part(
                    "ears",
                    &format!(
                        "end of your turn after {:.1} s (end {:.2}), transcribed in {:.0} ms",
                        f(m, "turn_s"),
                        f(m, "p_end"),
                        f(m, "asr_ms")
                    ),
                );
                self.said("you", m["transcript"].as_str().unwrap_or_default());
            }
            "bc_cue" => self.part("ears", &format!("backchannel cue (backchannel {:.2})", f(m, "bc"))),
            "barge" => self.part(
                "ears",
                &format!(
                    "barge-in: yield {:.2}, you started {:.2} s ago, after hearing {:.1} s of the reply",
                    f(m, "yield"),
                    f(m, "onset_s"),
                    f(m, "heard_s")
                ),
            ),
            "trace" => {
                let who = m["who"].as_str().unwrap_or_default().to_string();
                let s = match (who.as_str(), m["event"].as_str().unwrap_or_default()) {
                    ("brain", "first_token") => format!("first token {:.0} ms after the transcript", f(m, "ms")),
                    ("brain", "done") => format!(
                        "{} {:.0} tokens in {:.0} ms",
                        if m["stopped"].as_bool().unwrap_or_default() { "stopped after" } else { "done:" },
                        f(m, "tokens"),
                        f(m, "ms")
                    ),
                    ("brain", "backchannel") if text.is_empty() => "backchannel skipped: your turn ended".to_string(),
                    ("brain", "backchannel") => format!("backchannel {text:?} in {:.0} ms", f(m, "ms")),
                    ("brain", "resume") => {
                        "your turn after the barge-in had no words: picking the reply back up".to_string()
                    }
                    ("brain", "history") if m["whole"].as_bool().unwrap_or_default() => {
                        "history keeps the whole reply: it was generated before the barge-in".to_string()
                    }
                    ("brain", "history") => format!(
                        "history keeps what you heard ({} of {} lines): {:?}",
                        f(m, "lines_heard"),
                        f(m, "lines_said"),
                        m["kept"].as_str().unwrap_or_default()
                    ),
                    ("mouth", "line") => format!(
                        "{}{text:?}: {:.1} s of audio in {:.0} ms",
                        if m["bc"].as_bool().unwrap_or_default() { "backchannel " } else { "" },
                        f(m, "audio_s"),
                        f(m, "synth_ms")
                    ),
                    ("mouth", "onset") => format!("speaking, {:.0} ms after the transcript", f(m, "ms")),
                    _ => m.to_string(),
                };
                self.part(&who, &s);
            }
            "reply" => self.reply = text.to_string(),
            "backchannel" => self.said("agent", &format!("({text})")),
            "backchannel_done" if m["aborted"].as_bool().unwrap_or_default() && !text.is_empty() => {
                self.part("mouth", "backchannel dropped: your turn ended first")
            }
            "turn_done" => {
                let reply = std::mem::take(&mut self.reply);
                let barged = m["barged"].as_bool().unwrap_or_default();
                self.part("mouth", if barged { "stopped by the barge-in" } else { "played to the end" });
                self.said("agent", &format!("{reply}{}", if barged { " —" } else { "" }));
            }
            _ if self.verbose => self.line(&m.to_string()),
            _ => (),
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let url = if args.server.contains("://") {
        args.server.clone()
    } else {
        format!("ws://{}/ws", args.server)
    };
    // the TCP connection is made here, not by tungstenite, whose error hides the OS one (refused, no route, ...)
    let host = url
        .strip_prefix("ws://")
        .context("only ws:// is supported")?
        .split('/')
        .next()
        .unwrap_or_default();
    let tcp =
        std::net::TcpStream::connect(host).with_context(|| format!("TCP connection to {host}"))?;
    tcp.set_nodelay(true)?;
    let (mut ws, _) = tungstenite::client(url.as_str(), tcp)
        .map_err(|e| anyhow!("WebSocket handshake with {url}: {e}"))?;
    ws.get_mut().set_read_timeout(Some(Duration::from_millis(5)))?;
    eprintln!("connected to {url}");

    let player: Shared = Arc::default();
    let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(64);
    let recording = Arc::new(Mutex::new((vec![], vec![]))); // (user, agent as heard) at 16 kHz
    #[cfg(feature = "live")]
    let mut _streams = vec![];

    let streaming = if let Some(path) = &args.input {
        // one virtual clock plays the agent and sends the mic, 20 ms at a time
        let mut user = read_wav(path)?;
        user.extend(vec![0f32; (args.tail * MIC_SR as f32) as usize]);
        let (player, recording) = (player.clone(), recording.clone());
        let virtual_speaker = args.output.is_some();
        ensure!(args.sim_echo.is_none() || virtual_speaker, "--sim-echo needs --output");
        ensure!(!args.aec || virtual_speaker, "--aec with --input needs --output");
        ensure!(args.ns.is_none() || virtual_speaker, "--ns with --input needs --output");
        let sim_echo = args.sim_echo;
        let reference = args.aec.then(aec::Reference::default);
        let mut canceller = (args.aec || args.ns.is_some())
            .then(|| aec::Aec::new(reference.clone(), args.ns.map(Into::into)));
        if !virtual_speaker {
            #[cfg(feature = "live")]
            _streams.push(live::speakers(player.clone(), None)?);
            #[cfg(not(feature = "live"))]
            bail!("the speakers need the `live` feature, or pass --output");
        }
        Some(std::thread::spawn(move || {
            let start = Instant::now();
            let mut down = Resampler::new(WIRE_SR as f64, MIC_SR as f64);
            let mut heard16: Vec<f32> = vec![]; // all the agent audio played so far, 16 kHz
            for (i, block) in user.as_chunks::<BLOCK>().0.iter().enumerate() {
                let due = start + Duration::from_secs_f64((i * BLOCK) as f64 / MIC_SR as f64);
                std::thread::sleep(due.saturating_duration_since(Instant::now()));
                let mut p = player.lock().unwrap();
                let tag = p.tag_at(Instant::now());
                let mut mic = block.to_vec();
                if virtual_speaker {
                    let mut heard = vec![0f32; BLOCK * WIRE_SR / MIC_SR];
                    p.pull(&mut heard, WIRE_SR as f64, Instant::now());
                    let mut h16 = vec![];
                    down.push(&heard, &mut h16);
                    heard16.extend_from_slice(&h16);
                    if let Some(gain) = sim_echo {
                        // a room: direct path 60 ms late, two weaker reflections
                        for (k, m) in mic.iter_mut().enumerate() {
                            let j = i * BLOCK + k;
                            for (delay, g) in [(960, 1.0), (1280, 0.5), (1760, 0.25)] {
                                if let Some(x) = j.checked_sub(delay).and_then(|j| heard16.get(j)) {
                                    *m += gain * g * x;
                                }
                            }
                        }
                    }
                    if let Some(c) = canceller.as_mut() {
                        if let Some(r) = &reference {
                            r.played(&h16);
                        }
                        let mut clean = vec![];
                        c.process(&mic, &mut clean);
                        mic = clean;
                    }
                    let mut r = recording.lock().unwrap();
                    r.0.extend_from_slice(&mic);
                    r.1.extend_from_slice(&h16);
                }
                drop(p);
                if mic.len() != BLOCK {
                    continue;
                }
                if tx.send(mic_frame(tag, &mic)).is_err() {
                    break;
                }
            }
        }))
    } else {
        ensure!(args.output.is_none(), "--output needs --input");
        #[cfg(feature = "live")]
        {
            let reference = args.aec.then(aec::Reference::default);
            let canceller = (args.aec || args.ns.is_some())
                .then(|| aec::Aec::new(reference.clone(), args.ns.map(Into::into)));
            if args.aec {
                eprintln!("echo cancellation: WebRTC AEC3 (sonora)");
            }
            if let Some(ns) = args.ns {
                eprintln!("noise suppression: WebRTC, {ns:?} (sonora)");
            }
            _streams.push(live::speakers(player.clone(), reference)?);
            _streams.push(live::microphone(player.clone(), tx, canceller)?);
        }
        #[cfg(not(feature = "live"))]
        bail!("the microphone needs the `live` feature, or pass --input");
        #[cfg(feature = "live")]
        None
    };

    let mut printer = Printer {
        verbose: args.verbose,
        color: std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none(),
        state: String::new(),
        last: None,
        t0: Instant::now(),
        reply: String::new(),
        partial: false,
        aec: args.aec,
    };
    let mut mic_open = true;
    let (t_start, mut mic_blocks, mut mic_warned) = (Instant::now(), 0usize, false);
    loop {
        if mic_blocks == 0 && !mic_warned && t_start.elapsed() > Duration::from_secs(3) {
            printer.line(
                "no mic audio after 3 s: allow the microphone for this terminal (Privacy & Security -> Microphone)",
            );
            mic_warned = true;
        }
        loop {
            match rx.try_recv() {
                Result::Ok(block) => {
                    mic_blocks += 1;
                    ws.write(Message::Binary(block.into()))?
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    mic_open = false;
                    break;
                }
            }
        }
        let reports = std::mem::take(&mut player.lock().unwrap().reports);
        for r in reports {
            ws.write(Message::Text(r.into()))?;
        }
        ws.flush()?;
        if !mic_open {
            break;
        }
        match ws.read() {
            Result::Ok(Message::Binary(b)) if b.len() >= 4 => {
                let rid = i32::from_le_bytes(b[0..4].try_into()?);
                let pcm: Vec<f32> = b[4..]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|s| i16::from_le_bytes(*s) as f32 / 32768.0)
                    .collect();
                player.lock().unwrap().chunk(rid, &pcm);
            }
            Result::Ok(Message::Text(t)) => {
                let m: Value = serde_json::from_str(t.as_str())?;
                if matches!(m["type"].as_str(), Some("barge" | "endpoint")) {
                    player.lock().unwrap().stop();
                }
                printer.on(&m);
                if matches!(m["type"].as_str(), Some("busy" | "error")) {
                    break;
                }
            }
            Result::Ok(Message::Close(_)) => break,
            Result::Ok(_) => (),
            Err(tungstenite::Error::Io(e))
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            Err(tungstenite::Error::ConnectionClosed | tungstenite::Error::AlreadyClosed) => break,
            Err(e) => return Err(e.into()),
        }
    }
    let _ = ws.close(None);
    let _ = ws.flush();
    if let Some(h) = streaming {
        let _ = h.join();
    }
    if let Some(path) = &args.output {
        let (user, agent) = &*recording.lock().unwrap();
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: MIC_SR as u32,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::create(path, spec)?;
        for (i, u) in user.iter().enumerate() {
            w.write_sample(*u)?;
            w.write_sample(*agent.get(i).unwrap_or(&0.0))?;
        }
        w.finalize()?;
        eprintln!("wrote {:.1} s to {path}", user.len() as f32 / MIC_SR as f32);
    }
    Ok(())
}
