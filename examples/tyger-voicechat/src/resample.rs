//! Integer-factor decimation from 48 kHz: a streaming windowed-sinc low-pass (Blackman, cut-off at 0.45 of the
//! output Nyquist) keeping one sample in `factor`. 48 -> 24 kHz for the client, 48 -> 16 kHz for the ears.

const TAPS: usize = 127;

pub struct Decimate {
    factor: usize,
    taps: Vec<f32>,
    history: Vec<f32>,
    phase: usize,
}

impl Decimate {
    pub fn new(factor: usize) -> Decimate {
        let fc = 0.45 / factor as f64;
        let mid = (TAPS / 2) as f64;
        let mut taps: Vec<f64> = (0..TAPS)
            .map(|i| {
                let x = i as f64 - mid;
                let sinc = if x == 0.0 {
                    2.0 * fc
                } else {
                    (std::f64::consts::TAU * fc * x).sin() / (std::f64::consts::PI * x)
                };
                let w = std::f64::consts::TAU * i as f64 / (TAPS - 1) as f64;
                sinc * (0.42 - 0.5 * w.cos() + 0.08 * (2.0 * w).cos())
            })
            .collect();
        let sum: f64 = taps.iter().sum();
        taps.iter_mut().for_each(|t| *t /= sum);
        Decimate {
            factor,
            taps: taps.into_iter().map(|t| t as f32).collect(),
            history: vec![0.0; TAPS - 1],
            phase: 0,
        }
    }

    pub fn push(&mut self, input: &[f32]) -> Vec<f32> {
        self.history.extend_from_slice(input);
        let mut out = vec![];
        let mut i = self.phase;
        while i + TAPS <= self.history.len() {
            out.push(self.history[i..i + TAPS].iter().zip(&self.taps).map(|(x, t)| x * t).sum());
            i += self.factor;
        }
        let keep_from = i.min(self.history.len());
        self.history.drain(..keep_from);
        self.phase = i - keep_from;
        out
    }
}

/// A whole clip to 48 kHz from a lower rate: windowed sinc at the input's Nyquist, one set of taps per phase.
pub fn to_48k(x: &[f32], rate: usize) -> Vec<f32> {
    const HALF: usize = 24;
    const OUT: usize = 48000;
    let gcd = {
        let (mut a, mut b) = (OUT, rate);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let (up, down) = (OUT / gcd, rate / gcd);
    let taps: Vec<f32> = (0..up)
        .flat_map(|phase| {
            (0..2 * HALF).map(move |k| {
                let d = phase as f64 / up as f64 + (HALF as f64 - 1.0) - k as f64;
                let pid = std::f64::consts::PI * d;
                let sinc = if d == 0.0 { 1.0 } else { pid.sin() / pid };
                (sinc * (0.5 + 0.5 * (pid / HALF as f64).cos())) as f32
            })
        })
        .collect();
    let mut padded = vec![0f32; HALF - 1];
    padded.extend_from_slice(x);
    padded.extend(std::iter::repeat_n(0f32, HALF + 1));
    (0..x.len() * up / down)
        .map(|i| {
            let (at, phase) = (i * down / up, i * down % up);
            padded[at..at + 2 * HALF]
                .iter()
                .zip(&taps[phase * 2 * HALF..])
                .map(|(x, t)| x * t)
                .sum()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn to_48k_keeps_a_tone() {
        let tone = |rate: f64, n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (std::f64::consts::TAU * 1000.0 * i as f64 / rate).sin() as f32)
                .collect()
        };
        let out = super::to_48k(&tone(44100.0, 44100), 44100);
        assert_eq!(out.len(), 48000);
        let want = tone(48000.0, 48000);
        let worst = (100..47900).map(|i| (out[i] - want[i]).abs()).fold(0f32, f32::max);
        assert!(worst < 2e-3, "{worst}");
    }
}
