//! tyger MOUTH's streaming chunker and sanitizer (app/mouth/chunker.py), with its configured first_chunk: sentence:
//! as the reply streams in, whole sentences of at least MIN_CHARS go to the TTS, one request each; a run-on flushes
//! at SENT_MAX on a space; the tail is spoken when the reply ends. Indices are chars, as in the Python.

use std::sync::LazyLock;

use regex::Regex;

const MIN_CHARS: usize = 40;
const SENT_MAX: usize = 220;
const STRONG: &str = ".!?…";
const WEAK: &str = ",;:—–";
const CLOSERS: &str = "\"')]»”’";
const ABBREV: &[&str] =
    &["mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "approx", "mt", "ft", "no", "fig"];

static KEEP: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"[^\w\s.,!?;:'’‘ʼ`´"“”()\-$%]"#).unwrap());
static DASH: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s*[—–]\s*|\s+-(?:\s+|$)").unwrap());
static SPACES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
static SPACE_PUNCT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+([.,!?;:])").unwrap());
static COMMA_PUNCT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r",([,.!?;:])").unwrap());
static ACRONYM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(?:\w\.)+$").unwrap());

/// The text as said aloud: markdown, symbols and emoji gone, clause dashes as commas.
pub fn say_clean(text: &str) -> String {
    let s = DASH.replace_all(text, |c: &regex::Captures| {
        let m = c.get(0).unwrap();
        let left = text[..m.start()].trim_end();
        let right = text[m.end()..].trim_start();
        let digit = |c: Option<char>| c.is_some_and(|c| c.is_ascii_digit());
        if digit(left.chars().last()) && digit(right.chars().next()) {
            "-".to_string()
        } else {
            ", ".to_string()
        }
    });
    let s = KEEP.replace_all(&s, " ").replace('_', " ");
    let s = SPACES.replace_all(&s, " ");
    let s = SPACE_PUNCT.replace_all(&s, "$1");
    let s = COMMA_PUNCT.replace_all(&s, "$1");
    s.trim().trim_start_matches(',').trim().to_string()
}

fn is_abbrev(core: &[char], dot: usize) -> bool {
    let start =
        core[..dot].iter().rposition(|c| *c == ' ' || *c == '\n').map(|i| i + 1).unwrap_or(0);
    let tok: String = core[start..dot + 1].iter().collect();
    let tok = tok.trim_start_matches(['"', '\'', '(', '[', '«', '“', '‘']);
    if ACRONYM.is_match(tok) {
        return true;
    }
    let word: String = tok.chars().take(tok.chars().count() - 1).collect();
    ABBREV.contains(&word.to_lowercase().as_str())
}

/// (end, strong) for each confirmed boundary: core[..end] is the chunk with its punctuation and closers.
fn boundaries(core: &[char]) -> Vec<(usize, bool)> {
    let n = core.len();
    let mut out = vec![];
    let mut i = 0;
    while i < n {
        let ch = core[i];
        let spaced_hyphen = ch == '-' && i > 0 && core[i - 1] == ' ';
        if spaced_hyphen || ch == '–' {
            let before: String = core[..i].iter().collect();
            if before.trim_end().chars().last().is_some_and(|c| c.is_ascii_digit()) {
                i += 1;
                continue;
            }
        }
        if STRONG.contains(ch) || WEAK.contains(ch) || spaced_hyphen {
            let mut j = i;
            while j + 1 < n && (STRONG.contains(core[j + 1]) || CLOSERS.contains(core[j + 1])) {
                j += 1;
            }
            if j + 1 < n && core[j + 1].is_whitespace() {
                let strong = core[i..=j].iter().any(|c| STRONG.contains(*c));
                if !(ch == '.' && j == i && is_abbrev(core, i)) {
                    out.push((j + 1, strong));
                }
            }
            i = j + 1;
            continue;
        }
        i += 1;
    }
    out
}

fn trimmed(c: &[char]) -> String {
    c.iter().collect::<String>().trim().to_string()
}

/// A whole sentence ready for the TTS out of the not yet spoken tail, and the rest; None while it isn't.
pub fn next_sentence(pending: &str) -> Option<(String, String)> {
    let chars: Vec<char> = pending.chars().collect();
    let lead = chars.iter().take_while(|c| c.is_whitespace()).count();
    let core = &chars[lead..];
    if core.is_empty() {
        return None;
    }
    for (end, strong) in boundaries(core) {
        if end > SENT_MAX {
            break;
        }
        if strong && trimmed(&core[..end]).chars().count() >= MIN_CHARS {
            return Some((trimmed(&core[..end]), core[end..].iter().collect()));
        }
    }
    if core.len() >= SENT_MAX {
        let cut = core[SENT_MAX / 2..SENT_MAX]
            .iter()
            .rposition(|c| *c == ' ')
            .map(|i| i + SENT_MAX / 2)
            .unwrap_or(SENT_MAX);
        return Some((trimmed(&core[..cut]), core[cut..].iter().collect()));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentences_of_at_least_min_chars() {
        let text = "Paris is lovely. It is the capital of France, on the Seine. Dr. Smith agrees with 3.5 of it. ";
        let (a, rest) = next_sentence(text).unwrap();
        assert_eq!(a, "Paris is lovely. It is the capital of France, on the Seine.");
        assert!(next_sentence(&rest).is_none(), "33 chars: waits for more, or the tail flush");
        assert!(next_sentence("Short one. ").is_none());
        assert!(
            next_sentence("A sentence that is long enough to go out but has no end yet").is_none()
        );
    }

    #[test]
    fn cleaning() {
        assert_eq!(say_clean("**Paris** — the capital 🇫🇷!"), "Paris, the capital!");
        assert_eq!(say_clean("pages 5 – 10, see_also"), "pages 5-10, see also");
        assert_eq!(say_clean("Las-Palmas costs 0.50$ (50%)"), "Las-Palmas costs 0.50$ (50%)");
    }
}
