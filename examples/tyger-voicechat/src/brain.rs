//! The LLM (Qwen3 1.7B, q4) as tyger's MOUTH uses its LLM: the reply chat (persona, voice rules
//! and few-shot turns, one KV state per conversation, greedy, streamed) and the backchannel
//! request (its own system prompt and shots, the user's partial words, the last acks not to
//! repeat). The prompts are tyger's config/prompts.yaml, rendered to prompts.json.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::*;
use causal_llm::{CausalLlmModel, CausalLlmModelConfig, CausalLlmState};
use serde_json::Value;

/// How the model's chat is written.
struct Template {
    /// What opens the conversation, then a system, user or reply turn: text goes between `open` and `close`.
    bos: &'static str,
    system: &'static str,
    user: &'static str,
    reply: &'static str,
    /// Goes after `reply` when the model is to speak, not in the shots (Qwen3: an empty thinking block).
    generate: &'static str,
    end: &'static str,
    after_end: &'static str,
    /// Other tokens that end a reply.
    also_ends: &'static [&'static str],
}

static QWEN3: Template = Template {
    bos: "",
    system: "<|im_start|>system\n",
    user: "<|im_start|>user\n",
    reply: "<|im_start|>assistant\n",
    generate: "<think>\n\n</think>\n\n",
    end: "<|im_end|>",
    after_end: "\n",
    also_ends: &["<|endoftext|>"],
};

/// tyger's llm.max_tokens; greedy here where tyger samples at T=0.7.
const MAX_REPLY: usize = 1024;
const RECENT_ACKS: usize = 3;

pub struct Prompts {
    reply_system: String,
    reply_shots: Vec<(String, String)>,
    bc_system: String,
    bc_user_empty: String,
    bc_user_short: String,
    bc_user: String,
    bc_no_repeat: String,
    bc_shots: Vec<(String, String)>,
    bc_min_words: usize,
    bc_max_new: usize,
    pub interrupted: String,
    /// The user's turn when a barge turns out to be no words (a cough): the reply picks back up.
    pub resume: String,
}

impl Prompts {
    fn parse(json: &str) -> Result<Prompts> {
        let v: Value = serde_json::from_str(json)?;
        let s =
            |k: &str| v[k].as_str().map(str::to_string).with_context(|| format!("prompts: {k}"));
        let pairs = |k: &str| -> Result<Vec<(String, String)>> {
            v[k].as_array()
                .with_context(|| format!("prompts: {k}"))?
                .iter()
                .map(|p| {
                    Ok((
                        p[0].as_str().context("shot")?.to_string(),
                        p[1].as_str().context("shot")?.to_string(),
                    ))
                })
                .collect()
        };
        Ok(Prompts {
            reply_system: s("reply_system")?,
            reply_shots: pairs("reply_shots")?,
            bc_system: s("bc_system")?,
            bc_user_empty: s("bc_user_empty")?,
            bc_user_short: s("bc_user_short")?,
            bc_user: s("bc_user")?,
            bc_no_repeat: s("bc_no_repeat")?,
            bc_shots: pairs("bc_shots")?,
            bc_min_words: v["bc_min_words"].as_u64().context("bc_min_words")? as usize,
            bc_max_new: v["bc_max_new"].as_u64().context("bc_max_new")? as usize,
            interrupted: s("interrupted")?,
            resume: s("resume")?,
        })
    }
}

impl Template {
    /// The system turn, then the shots' user and reply turns.
    fn prefix(&self, system: &str, shots: &[(String, String)]) -> String {
        let Template { bos, system: sys, user, reply, end, after_end, .. } = self;
        let mut p = format!("{bos}{sys}{system}{end}{after_end}");
        for (q, a) in shots {
            p += &format!("{user}{q}{end}{after_end}{reply}{a}{end}{after_end}");
        }
        p
    }

    /// A user turn, and the opening of the reply to it.
    fn user_turn(&self, text: &str) -> String {
        let Template { user, reply, generate, end, after_end, .. } = self;
        format!("{user}{text}{end}{after_end}{reply}{generate}")
    }
}

pub struct Brain {
    llm: Arc<CausalLlmModel>,
    template: &'static Template,
    /// Tokens that end a reply; the first closes the turn in the history.
    ends: Vec<u32>,
    pub prompts: Prompts,
}

/// One conversation's LLM side: the reply chat and the backchannel request, each with its own KV state.
pub struct Chat {
    reply: CausalLlmState,
    bc: CausalLlmState,
    bc_prefix: usize,
    recent_acks: VecDeque<String>,
    interrupted: String,
    template: &'static Template,
    ends: Vec<u32>,
    /// Where the reply in progress (or the last one) starts in `reply.seq`.
    reply_start: usize,
}

impl Brain {
    /// `dir` holds the model (model.nnef.tgz) and its tokenizer.json.
    pub fn load(dir: &str) -> Result<Brain> {
        let llm = CausalLlmModel::from_paths_and_conf(
            format!("{dir}/tokenizer.json"),
            format!("{dir}/model.nnef.tgz"),
            CausalLlmModelConfig::default(),
        )?;
        let template = &QWEN3;
        let ends = std::iter::once(&template.end)
            .chain(template.also_ends)
            .map(|t| llm.tokenizer.token_to_id(t).with_context(|| format!("no token {t}")))
            .collect::<Result<Vec<_>>>()?;
        Ok(Brain { llm, template, ends, prompts: Prompts::parse(include_str!("prompts.json"))? })
    }

    pub fn chat(&self) -> Result<Chat> {
        let p = &self.prompts;
        let mut reply = self.llm.spawn()?;
        reply.seq = reply.encode(&self.template.prefix(&p.reply_system, &p.reply_shots), false)?;
        reply.prefill()?;
        let mut bc = self.llm.spawn()?;
        bc.seq = bc.encode(&self.template.prefix(&p.bc_system, &p.bc_shots), false)?;
        bc.prefill()?;
        let bc_prefix = bc.seq.len();
        Ok(Chat {
            reply,
            bc,
            bc_prefix,
            recent_acks: VecDeque::new(),
            interrupted: p.interrupted.clone(),
            template: self.template,
            ends: self.ends.clone(),
            reply_start: 0,
        })
    }

    /// The backchannel request's user line (tyger's bc_messages): the partial framed as empty, a few words, or an
    /// utterance to react to, with the acks not to repeat next to it.
    fn bc_user(&self, partial: &str, recent: &VecDeque<String>) -> String {
        let p = &self.prompts;
        let partial = partial.trim();
        let mut said = if partial.is_empty() {
            p.bc_user_empty.clone()
        } else if partial.split_whitespace().count() < p.bc_min_words {
            p.bc_user_short.replace("$partial", partial)
        } else {
            p.bc_user.replace("$partial", partial)
        };
        if !recent.is_empty() {
            let acks = recent.iter().map(|a| format!("'{a}'")).collect::<Vec<_>>().join(", ");
            said += &p.bc_no_repeat.replace("$acks", &acks);
        }
        said
    }
}

/// Greedy tokens until the end of turn, `max` of them, or `stop`; `on_text` sees the text so far after each.
fn generate(
    state: &mut CausalLlmState,
    ends: &[u32],
    max: usize,
    stop: &AtomicBool,
    mut on_text: impl FnMut(&str) -> Result<()>,
) -> Result<String> {
    let start = state.seq.len();
    let mut text = String::new();
    let ended = |seq: &[u32]| seq.last().is_some_and(|t| ends.contains(t));
    while state.seq.len() - start < max
        && !ended(&state.seq[start..])
        && !stop.load(Ordering::Relaxed)
    {
        state.generate_next_token()?;
        let new = &state.seq[start..];
        let new = if ended(new) { &new[..new.len() - 1] } else { new };
        text = state.decode(new, true)?;
        on_text(&text)?;
    }
    Ok(text)
}

impl Chat {
    /// The reply to `user`, streamed to `on_text`; stops early when `stop` is raised (a barge).
    pub fn reply(
        &mut self,
        user: &str,
        stop: &AtomicBool,
        on_text: impl FnMut(&str) -> Result<()>,
    ) -> Result<String> {
        let turn = self.reply.encode(&self.template.user_turn(user), false)?;
        self.reply.seq.extend(turn);
        self.reply_start = self.reply.seq.len();
        let text = generate(&mut self.reply, &self.ends, MAX_REPLY, stop, on_text)?;
        self.close_reply()?;
        Ok(text.trim().to_string())
    }

    fn close_reply(&mut self) -> Result<()> {
        if !self.reply.seq.last().is_some_and(|t| self.ends.contains(t)) {
            self.reply.seq.push(self.ends[0]);
        }
        let after = self.reply.encode(self.template.after_end, false)?;
        self.reply.seq.extend(after);
        Ok(())
    }

    /// The last reply was barged: the history keeps only the lines the user heard, marked interrupted (tyger's
    /// History.add_barged).
    pub fn barged(&mut self, heard: &[String]) -> Result<()> {
        let kept = format!(
            "{}{}",
            heard.iter().map(|l| l.trim()).collect::<Vec<_>>().join(" "),
            self.interrupted
        );
        self.reply.truncate(self.reply_start)?;
        let kept = self.reply.encode(kept.trim(), false)?;
        self.reply.seq.extend(kept);
        self.close_reply()
    }

    /// A short spoken ack to the user's partial words while they keep the floor.
    pub fn backchannel(
        &mut self,
        brain: &Brain,
        partial: &str,
        stop: &AtomicBool,
    ) -> Result<String> {
        let said = brain.bc_user(partial, &self.recent_acks);
        let turn = self.bc.encode(&self.template.user_turn(&said), false)?;
        self.bc.seq.extend(turn);
        let text = generate(&mut self.bc, &self.ends, brain.prompts.bc_max_new, stop, |_| Ok(()))?;
        self.bc.truncate(self.bc_prefix)?;
        let text = text.trim().to_string();
        if !text.is_empty() {
            self.recent_acks.push_back(text.clone());
            while self.recent_acks.len() > RECENT_ACKS {
                self.recent_acks.pop_front();
            }
        }
        Ok(text)
    }
}
