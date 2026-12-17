//! Text form of a wisdom file. A bad section header or a pair that sits
//! outside any section rejects the whole document, so a measure cannot attach
//! itself to the previous section.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use super::FORMAT_HEADER;
use super::PROBE_VERSION;
use super::identity::MachineId;
use super::identity::fnv1a64;
use super::identity::hex_decode;
use super::identity::hex_encode;

pub(crate) const EPOCH_ZERO: &str = "00000000000000000000000000000000";

const MEASURES: &[&str] = &[
    "launch_ns.cold",
    "launch_ns.hot",
    "ns_per_cycle",
    "scaling",
    "stream_ns_per_byte.dram",
    "stream_ns_per_byte.l2",
    "stream_ns_per_byte.llc",
];

/// Why a file cannot be used. Each variant is a different failure, so a caller
/// can tell a missing file from a broken one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadError {
    Unreadable,
    NotRegular,
    Symlink,
    Fifo,
    TooLarge,
    BadStructure,
    Truncated,
    Incompatible,
    IdentityMismatch,
    NoPath,
    InvalidOverride,
    Untrusted,
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LoadError::Unreadable => "wisdom file is unreadable",
            LoadError::NotRegular => "wisdom path is not a regular file",
            LoadError::Symlink => "wisdom path is a symlink",
            LoadError::Fifo => "wisdom path is a fifo",
            LoadError::TooLarge => "wisdom file exceeds 256 KiB",
            LoadError::BadStructure => "wisdom file structure is invalid",
            LoadError::Truncated => "wisdom file is missing required machine fields",
            LoadError::Incompatible => "wisdom file version is incompatible",
            LoadError::IdentityMismatch => "wisdom identity does not match this machine",
            LoadError::NoPath => "wisdom directory is unavailable",
            LoadError::InvalidOverride => "wisdom directory override is not an absolute path",
            LoadError::Untrusted => "wisdom directory is not owned by this user or group",
        })
    }
}

impl std::error::Error for LoadError {}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SectionBody {
    pub rejected: bool,
    pub spread: Option<f64>,
    /// `None` means the field was present and unusable. Absent means not present.
    pub values: BTreeMap<String, Option<f64>>,
    /// Kernel names and other stored strings. Same absent / unusable rule as `values`.
    pub texts: BTreeMap<String, Option<String>>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Section {
    pub name: String,
    pub known: bool,
    /// `None` poisons the whole section: duplicates, or a bad `spread` / `rejected`.
    pub body: Option<SectionBody>,
    pub unknown: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Parsed {
    pub fingerprint: String,
    pub identity: Vec<u8>,
    pub probe_version: u32,
    pub epoch: String,
    pub display: Vec<(String, String)>,
    pub sections: Vec<Section>,
}

impl Parsed {
    pub(crate) fn fresh(id: &MachineId, epoch: &str) -> Parsed {
        Parsed {
            fingerprint: id.fingerprint(),
            identity: id.canonical_bytes(),
            probe_version: PROBE_VERSION,
            epoch: epoch.to_string(),
            display: display_of(id),
            sections: Vec::new(),
        }
    }
}

fn display_of(id: &MachineId) -> Vec<(String, String)> {
    vec![
        (
            "cpu".to_string(),
            if id.cpu_name.is_empty() { id.cpu.clone() } else { id.cpu_name.clone() },
        ),
        (
            "levels".to_string(),
            id.profiles
                .iter()
                .map(|p| format!("p{}/smt{}/l2s{}*{}", p.perf, p.smt, p.l2_sharers, p.count))
                .collect::<Vec<_>>()
                .join(" "),
        ),
        ("cache".to_string(), id.cache.canonical()),
        ("isa".to_string(), id.isa.clone()),
        ("tract".to_string(), env!("CARGO_PKG_VERSION").to_string()),
    ]
}

pub(crate) fn known_section(name: &str) -> bool {
    if name == "machine.params" {
        return true;
    }
    if let Some(rest) = name.strip_prefix("executor.rayon.") {
        return canonical_u64(rest).is_some() && !rest.contains('.');
    }
    if let Some(rest) = name.strip_prefix("executor.spin.") {
        let Some((threads, window)) = rest.split_once(".spin_us.") else { return false };
        return canonical_u64(threads).is_some()
            && canonical_u64(window).is_some()
            && !threads.contains('.')
            && !window.contains('.');
    }
    mmm_section(name)
}

pub(crate) fn mmm_section(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("mmm.") else { return false };
    let mut parts = rest.split('.');
    let Some(datum) = parts.next() else { return false };
    if !matches!(datum, "f32" | "f16" | "i32") {
        return false;
    }
    let Some(m) = parts.next() else { return false };
    let Some(k) = parts.next() else { return false };
    let Some(n) = parts.next() else { return false };
    let Some(threads) = parts.next() else { return false };
    if parts.next().is_some() {
        return false;
    }
    let Some(threads) = threads.strip_prefix('t') else { return false };
    canonical_dim(m) && canonical_dim(k) && canonical_dim(n) && canonical_dim(threads)
}

pub(crate) fn mmm_section_name(
    datum: &str,
    m: usize,
    k: usize,
    n: usize,
    threads: usize,
) -> Option<String> {
    if !matches!(datum, "f32" | "f16" | "i32") || m == 0 || k == 0 || n == 0 || threads == 0 {
        return None;
    }
    Some(format!("mmm.{datum}.{m}.{k}.{n}.t{threads}"))
}

fn canonical_dim(text: &str) -> bool {
    canonical_u64(text).is_some_and(|value| value > 0)
}

pub(crate) fn kernel_name(text: &str) -> bool {
    !text.is_empty()
        && text.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

fn canonical_u64(text: &str) -> Option<u64> {
    if text.is_empty() || text.starts_with('+') || (text.len() > 1 && text.starts_with('0')) {
        return None;
    }
    if !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

fn is_name(text: &str) -> bool {
    !text.is_empty()
        && text.split('.').all(|seg| {
            !seg.is_empty()
                && seg.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        })
}

/// Parse one complete document. Does not check that `identity` is this host;
/// [`super::file`] does that when the file is bound to a [`MachineId`].
pub(crate) fn parse(text: &str) -> Result<Parsed, LoadError> {
    let mut lines = text.split('\n');
    let Some(first) = lines.next() else { return Err(LoadError::BadStructure) };
    let first = first.trim_end_matches('\r').trim();
    if let Some(version) = first.strip_prefix("# tract wisdom ") {
        if version != "1" {
            return Err(LoadError::Incompatible);
        }
    } else if first != FORMAT_HEADER {
        return Err(LoadError::BadStructure);
    }
    let mut machine_seen = false;
    let mut machine: Vec<(String, String)> = Vec::new();
    let mut raw: Vec<(String, Vec<(String, String)>)> = Vec::new();
    let mut current: Option<usize> = None;
    for line in lines {
        let trimmed = line.trim_end_matches('\r').trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('[') {
            let Some(inner) = trimmed.strip_prefix('[').and_then(|text| text.strip_suffix(']'))
            else {
                return Err(LoadError::BadStructure);
            };
            if !is_name(inner) {
                return Err(LoadError::BadStructure);
            }
            if inner == "machine" {
                if machine_seen {
                    return Err(LoadError::BadStructure);
                }
                machine_seen = true;
                current = None;
                continue;
            }
            raw.push((inner.to_string(), Vec::new()));
            current = Some(raw.len() - 1);
            continue;
        }
        let Some((key, value)) = trimmed.split_once('=') else {
            return Err(LoadError::BadStructure);
        };
        let key = key.trim();
        let value = value.trim();
        if !is_name(key) {
            return Err(LoadError::BadStructure);
        }
        if current.is_none() && !machine_seen {
            return Err(LoadError::BadStructure);
        }
        if let Some(index) = current {
            raw[index].1.push((key.to_string(), value.to_string()));
        } else {
            if machine.iter().any(|(k, _)| k == key) {
                return Err(LoadError::BadStructure);
            }
            machine.push((key.to_string(), value.to_string()));
        }
    }
    if !machine_seen {
        return Err(LoadError::Truncated);
    }
    let (fingerprint, identity, probe_version, epoch) = {
        let lookup = |key: &str| machine.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone());
        let Some(fingerprint) = lookup("fingerprint") else {
            return Err(LoadError::Truncated);
        };
        let Some(identity_hex) = lookup("identity") else { return Err(LoadError::Truncated) };
        let Some(probe) = lookup("probe_version") else { return Err(LoadError::Truncated) };
        let Some(epoch) = lookup("epoch") else { return Err(LoadError::Truncated) };
        if fingerprint.len() != 16
            || !fingerprint.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        {
            return Err(LoadError::BadStructure);
        }
        if epoch.len() != 32
            || !epoch.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        {
            return Err(LoadError::BadStructure);
        }
        let Some(probe_version) = canonical_u64(&probe).and_then(|n| u32::try_from(n).ok()) else {
            return Err(LoadError::BadStructure);
        };
        if probe_version != PROBE_VERSION {
            return Err(LoadError::Incompatible);
        }
        let Some(identity) = hex_decode(&identity_hex) else {
            return Err(LoadError::BadStructure);
        };
        if format!("{:016x}", fnv1a64(&identity)) != fingerprint {
            return Err(LoadError::IdentityMismatch);
        }
        (fingerprint, identity, probe_version, epoch)
    };
    let display: Vec<(String, String)> = machine
        .into_iter()
        .filter(|(k, _)| {
            !matches!(k.as_str(), "fingerprint" | "identity" | "probe_version" | "epoch")
        })
        .collect();
    let mut sections: Vec<Section> = Vec::new();
    let mut poisoned: BTreeMap<String, ()> = BTreeMap::new();
    for (name, pairs) in raw {
        let known = known_section(&name);
        if known && sections.iter().any(|s| s.name == name) {
            poisoned.insert(name.clone(), ());
        }
        sections.push(interpret(name, known, pairs));
    }
    for section in &mut sections {
        if poisoned.contains_key(&section.name) {
            section.body = None;
        }
    }
    Ok(Parsed {
        fingerprint: fingerprint.to_string(),
        identity,
        probe_version,
        epoch: epoch.to_string(),
        display,
        sections,
    })
}

fn interpret(name: String, known: bool, pairs: Vec<(String, String)>) -> Section {
    if !known {
        return Section { name, known, body: None, unknown: pairs };
    }
    let mut body = SectionBody {
        rejected: false,
        spread: None,
        values: BTreeMap::new(),
        texts: BTreeMap::new(),
    };
    let mut unknown = Vec::new();
    let mut poison = false;
    let mut rejected_seen = false;
    let mut spread_seen = false;
    let mmm = mmm_section(&name);
    for (key, value) in pairs {
        if key == "rejected" {
            if rejected_seen {
                poison = true;
            }
            rejected_seen = true;
            match value.as_str() {
                "true" => body.rejected = true,
                "false" => body.rejected = false,
                _ => poison = true,
            }
        } else if key == "spread" {
            if spread_seen {
                poison = true;
            }
            spread_seen = true;
            match value.parse::<f64>() {
                Ok(n) if n.is_finite() && n >= 0.0 => body.spread = Some(n),
                _ => poison = true,
            }
        } else if MEASURES.contains(&key.as_str()) {
            match body.values.entry(key) {
                Entry::Occupied(mut entry) => {
                    entry.insert(None);
                    continue;
                }
                Entry::Vacant(entry) => {
                    let parsed = value.parse::<f64>().ok().filter(|n| n.is_finite() && *n > 0.0);
                    entry.insert(parsed);
                }
            }
        } else if mmm && key == "kernel" {
            match body.texts.entry(key) {
                Entry::Occupied(mut entry) => {
                    entry.insert(None);
                    continue;
                }
                Entry::Vacant(entry) => {
                    entry.insert(kernel_name(&value).then_some(value));
                }
            }
        } else {
            unknown.push((key, value));
        }
    }
    Section { name, known, body: if poison { None } else { Some(body) }, unknown }
}

pub(crate) fn render(doc: &Parsed) -> String {
    let mut out = String::new();
    out.push_str(FORMAT_HEADER);
    out.push('\n');
    out.push_str("[machine]\n");
    push_pair(&mut out, "fingerprint", &doc.fingerprint);
    push_pair(&mut out, "identity", &hex_encode(&doc.identity));
    push_pair(&mut out, "probe_version", &doc.probe_version.to_string());
    push_pair(&mut out, "epoch", &doc.epoch);
    for (key, value) in &doc.display {
        push_pair(&mut out, key, value);
    }
    for section in &doc.sections {
        out.push('\n');
        out.push('[');
        out.push_str(&section.name);
        out.push_str("]\n");
        if let Some(body) = &section.body {
            if body.rejected {
                push_pair(&mut out, "rejected", "true");
            }
            if let Some(spread) = body.spread {
                push_pair(&mut out, "spread", &format_f64(spread));
            }
            for (key, value) in &body.values {
                if let Some(value) = value {
                    push_pair(&mut out, key, &format_f64(*value));
                }
            }
            for (key, value) in &body.texts {
                if let Some(value) = value {
                    push_pair(&mut out, key, value);
                }
            }
        }
        for (key, value) in &section.unknown {
            push_pair(&mut out, key, value);
        }
    }
    out.push('\n');
    out
}

fn push_pair(out: &mut String, key: &str, value: &str) {
    out.push_str(key);
    out.push_str(" = ");
    out.push_str(value);
    out.push('\n');
}

fn format_f64(value: f64) -> String {
    format!("{value:?}")
}

/// One section a calibration wants to publish.
#[derive(Clone, Debug)]
pub struct SectionUpdate {
    pub name: String,
    pub rejected: bool,
    pub spread: Option<f64>,
    pub values: Vec<(String, f64)>,
    pub texts: Vec<(String, String)>,
}

pub(crate) fn apply(doc: &mut Parsed, update: &SectionUpdate) -> Result<(), LoadError> {
    if !known_section(&update.name) {
        return Err(LoadError::BadStructure);
    }
    for (_, value) in &update.values {
        if !value.is_finite() || *value <= 0.0 {
            return Err(LoadError::BadStructure);
        }
    }
    if let Some(spread) = update.spread
        && (!spread.is_finite() || spread < 0.0)
    {
        return Err(LoadError::BadStructure);
    }
    let mmm = mmm_section(&update.name);
    for (key, value) in &update.texts {
        if !mmm || key != "kernel" || !kernel_name(value) {
            return Err(LoadError::BadStructure);
        }
    }
    let accepted = doc.sections.iter().any(|section| {
        section.name == update.name
            && section.body.as_ref().is_some_and(|body| {
                !body.rejected
                    && (body.values.values().any(|value| value.is_some())
                        || body.texts.values().any(|value| value.is_some()))
            })
    });
    if update.rejected && update.values.is_empty() && update.texts.is_empty() && accepted {
        return Ok(());
    }
    let previous = doc.sections.iter().find(|section| section.name == update.name);
    let unknown = previous.map(|section| section.unknown.clone()).unwrap_or_default();
    let previous_texts = previous
        .and_then(|section| section.body.as_ref())
        .map(|body| body.texts.clone())
        .unwrap_or_default();
    let insert_at = doc.sections.iter().position(|section| section.name == update.name);
    doc.sections.retain(|section| section.name != update.name);
    let mut values = BTreeMap::new();
    for (key, value) in &update.values {
        if MEASURES.contains(&key.as_str()) {
            values.insert(key.clone(), Some(*value));
        }
    }
    let mut texts = if update.texts.is_empty() { previous_texts } else { BTreeMap::new() };
    for (key, value) in &update.texts {
        texts.insert(key.clone(), Some(value.clone()));
    }
    let section = Section {
        name: update.name.clone(),
        known: true,
        body: Some(SectionBody {
            rejected: update.rejected && update.values.is_empty() && update.texts.is_empty(),
            spread: update.spread,
            values,
            texts,
        }),
        unknown,
    };
    match insert_at {
        Some(index) if index <= doc.sections.len() => doc.sections.insert(index, section),
        _ => doc.sections.push(section),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::identity::MachineId;
    use super::super::identity::fnv1a64;
    use super::super::identity::hex_encode;
    use super::*;

    fn machine_header(identity: &str, fingerprint: &str) -> String {
        format!(
            "# tract wisdom 1\n[machine]\nfingerprint = {fingerprint}\nidentity = {identity}\nprobe_version = 1\nepoch = {EPOCH_ZERO}\n"
        )
    }

    fn sample() -> (MachineId, String) {
        let id = MachineId {
            arch: "aarch64".to_string(),
            os: "linux".to_string(),
            kernel: "6.8.0".to_string(),
            translated: Some(false),
            cpu: "family=6,model=183,stepping=1".to_string(),
            cpu_name: "Example CPU".to_string(),
            profiles: vec![super::super::identity::CoreProfile {
                perf: 0,
                smt: 2,
                l2_sharers: 4,
                count: 4,
            }],
            cgroup: super::super::identity::Cgroup::None,
            cache: super::super::identity::CacheProfile {
                l1d: 1,
                l1_ways: 1,
                l2: 1,
                l2_sharers: 1,
                llc: 0,
            },
            isa: "aarch64".to_string(),
        };
        let doc = Parsed::fresh(&id, EPOCH_ZERO);
        (id, render(&doc))
    }

    #[test]
    fn round_trip_keeps_unknown_fields_and_spin_windows() {
        let (id, mut text) = sample();
        text.push_str("\n[executor.spin.4.spin_us.500]\nlaunch_ns.hot = 820\nnote = keep\n");
        text.push_str("[executor.spin.4.spin_us.0]\nlaunch_ns.hot = 100\n");
        text = text.replace('\n', "\r\n");
        let parsed = parse(&text).unwrap();
        assert_eq!(parsed.identity, id.canonical_bytes());
        let again = parse(&render(&parsed)).unwrap();
        assert_eq!(again.sections.len(), 2);
        assert_eq!(again.sections[0].unknown, vec![("note".to_string(), "keep".to_string())]);
        assert!(again.sections[0].body.as_ref().unwrap().values["launch_ns.hot"].is_some());
        assert_ne!(again.sections[0].name, again.sections[1].name);
    }

    #[test]
    fn a_bad_header_does_not_attach_to_the_previous_section() {
        let (_, text) = sample();
        let broken = format!(
            "{text}\n[executor.rayon.1]\nlaunch_ns.hot = 5\n[not a header\nlaunch_ns.hot = 9\n"
        );
        assert_eq!(parse(&broken), Err(LoadError::BadStructure));
        let mut lines = text.lines();
        let header = lines.next().unwrap();
        let rest = lines.collect::<Vec<_>>().join("\n");
        let outside = format!("{header}\nlaunch_ns.hot = 1\n{rest}\n");
        assert_eq!(parse(&outside), Err(LoadError::BadStructure));
    }

    #[test]
    fn partial_non_finite_and_duplicate_fields_fall_back_per_field() {
        let (_, text) = sample();
        let text = format!(
            "{text}\n[executor.rayon.4]\nlaunch_ns.hot = 9200\nlaunch_ns.cold = nan\nstream_ns_per_byte.dram = 0.021\nscaling = 1\nscaling = 2\n"
        );
        let parsed = parse(&text).unwrap();
        let body = parsed.sections[0].body.as_ref().unwrap();
        assert_eq!(body.values["launch_ns.hot"], Some(9200.0));
        assert_eq!(body.values["launch_ns.cold"], None);
        assert_eq!(body.values["stream_ns_per_byte.dram"], Some(0.021));
        assert_eq!(body.values["scaling"], None);
    }

    #[test]
    fn bad_spread_or_a_duplicate_section_drops_the_whole_section() {
        let (_, text) = sample();
        let spread = format!("{text}\n[executor.rayon.4]\nlaunch_ns.hot = 1\nspread = -1\n");
        let parsed = parse(&spread).unwrap();
        assert!(parsed.sections[0].body.is_none());
        let dup = format!(
            "{text}\n[executor.rayon.4]\nlaunch_ns.hot = 1\n[executor.rayon.4]\nlaunch_ns.hot = 2\n"
        );
        let parsed = parse(&dup).unwrap();
        assert!(parsed.sections.iter().all(|s| s.body.is_none()));
    }

    #[test]
    fn rejected_section_keeps_no_measures_and_a_later_rejection_loses() {
        let (id, text) = sample();
        let text = format!("{text}\n[executor.rayon.4]\nrejected = true\nlaunch_ns.hot = 5\n");
        let mut parsed = parse(&text).unwrap();
        assert!(parsed.sections[0].body.as_ref().unwrap().rejected);
        let mut update = SectionUpdate {
            name: "executor.rayon.4".to_string(),
            rejected: false,
            spread: None,
            values: vec![("launch_ns.hot".to_string(), 8.0)],
            texts: Vec::new(),
        };
        apply(&mut parsed, &update).unwrap();
        update.rejected = true;
        update.values.clear();
        apply(&mut parsed, &update).unwrap();
        let body = parsed.sections[0].body.as_ref().unwrap();
        assert!(!body.rejected);
        assert_eq!(body.values["launch_ns.hot"], Some(8.0));
        let _ = id;
    }

    #[test]
    fn truncated_incompatible_and_forged_fingerprint_are_distinct() {
        assert_eq!(parse("# tract wisdom 1\n"), Err(LoadError::Truncated));
        assert_eq!(parse("# tract wisdom 2\n"), Err(LoadError::Incompatible));
        let (id, _) = sample();
        let forged = machine_header(&hex_encode(&id.canonical_bytes()), "0123456789abcdef");
        assert_eq!(parse(&forged), Err(LoadError::IdentityMismatch));
        let mut other = id.canonical_bytes();
        other[0] ^= 0xff;
        let consistent = machine_header(&hex_encode(&other), &format!("{:016x}", fnv1a64(&other)));
        let parsed = parse(&consistent).unwrap();
        assert_ne!(parsed.identity, id.canonical_bytes());
    }

    #[test]
    fn padded_executor_names_are_not_the_canonical_section() {
        assert!(known_section("executor.rayon.4"));
        assert!(!known_section("executor.rayon.04"));
        assert!(known_section("executor.spin.4.spin_us.0"));
        assert!(known_section("executor.spin.4.spin_us.500"));
        assert!(!known_section("executor.spin.4.spin_us.0500"));
        assert!(known_section("mmm.f32.12544.16.96.t4"));
        assert!(!known_section("mmm.f32.12544.16.96.t04"));
        assert!(!known_section("mmm.f32.12544.16.96.4"));
        assert!(!known_section("mmm.bf16.12544.16.96.t4"));
    }

    #[test]
    fn an_mmm_section_keeps_a_kernel_name_and_drops_a_bad_one() {
        let (_, text) = sample();
        let text = format!(
            "{text}\n[mmm.f32.12544.16.96.t4]\nkernel = apple_amx_mmm_f32_32x32\nnote = keep\n"
        );
        let parsed = parse(&text).unwrap();
        let body = parsed.sections[0].body.as_ref().unwrap();
        assert_eq!(body.texts["kernel"].as_deref(), Some("apple_amx_mmm_f32_32x32"));
        assert_eq!(parsed.sections[0].unknown, vec![("note".to_string(), "keep".to_string())]);
        let again = parse(&render(&parsed)).unwrap();
        assert_eq!(
            again.sections[0].body.as_ref().unwrap().texts["kernel"].as_deref(),
            Some("apple_amx_mmm_f32_32x32")
        );
        let bad = format!("{}\n[mmm.f32.12544.16.96.t4]\nkernel = Apple-AMX\n", sample().1);
        let parsed = parse(&bad).unwrap();
        assert_eq!(parsed.sections[0].body.as_ref().unwrap().texts["kernel"], None);
        let dup = format!(
            "{}\n[mmm.f32.12544.16.96.t4]\nkernel = sme_mmm_f32_32x32\nkernel = apple_amx_mmm_f32_32x32\n",
            sample().1
        );
        let parsed = parse(&dup).unwrap();
        assert_eq!(parsed.sections[0].body.as_ref().unwrap().texts["kernel"], None);
    }
}
