//! Precision tolerances, and the deviations from `doc/precision-policy.md` that they make
//! compliant.
//!
//! A [`Tolerance`] is one key of the policy's vocabulary (`red.acc`, `mm.w`, ...): a model-scoped
//! permission to compute a hidden value in the listed formats, below the op's compute type. It is
//! granted by the knob `TRACT_TOLERATE_<FAMILY>_<ROLE>` or the model property
//! `tract.tolerate.<family>.<role>`, as a comma-separated list of formats; `none` revokes.
//!
//! A [`Deviation`] is one row of the policy's section 5 inventory, declared where the code
//! deviates. Its site asks [`Deviation::allowed`] at codegen or prepare time, never at eval: when
//! the tolerances it needs are granted it may deviate silently; otherwise the
//! [`TRACT_TOLERATE_PROFILE`] decides. Under `legacy-0.23` it deviates as tract 0.23 always did and
//! warns once per process, naming the tolerance that would make it compliant; under `strict` the
//! site takes its compliant path.

use std::collections::HashMap;
use std::sync::Arc;

use crate::TractResult;
use crate::knobs::Knob;
use crate::knobs::KnobSource;
use crate::tensor::Tensor;

pub use crate::knobs::inventory;

crate::declare_knob!(
    prepare TRACT_TOLERATE_PROFILE,
    String,
    "legacy-0.23".to_string(),
    "Precision profile: `legacy-0.23` keeps the deviations of doc/precision-policy.md section 5 \
     that no tolerance grants, warning once for each; `strict` takes the compliant path instead."
);

crate::declare_tolerance!(
    TRACT_TOLERATE_RED_ACC,
    "red.acc",
    "Formats reductions (sums, means, norm statistics, unfused softmax) may accumulate in, below \
     their f32 floor."
);

/// The precision profile in force, from [`TRACT_TOLERATE_PROFILE`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Legacy023,
    Strict,
}

impl Profile {
    pub fn current() -> TractResult<Profile> {
        match TRACT_TOLERATE_PROFILE.get().as_str() {
            "legacy-0.23" => Ok(Profile::Legacy023),
            "strict" => Ok(Profile::Strict),
            other => anyhow::bail!(
                "TRACT_TOLERATE_PROFILE: unknown profile {other:?}, expected legacy-0.23 or strict"
            ),
        }
    }
}

/// One key of the tolerance vocabulary. Declare with [`declare_tolerance!`].
pub struct Tolerance {
    /// The `<family>.<role>` key, e.g. `red.acc`.
    pub key: &'static str,
    pub knob: Knob<String>,
}

#[doc(hidden)]
pub struct ToleranceEntry(pub &'static Tolerance);
inventory::collect!(ToleranceEntry);

impl Tolerance {
    /// The model property granting this tolerance.
    pub fn property(&self) -> String {
        format!("tract.tolerate.{}", self.key)
    }

    /// The formats granted for this model. A programmatic override, a knob scope or the
    /// environment win over the model property, which wins over a deploy-config or application
    /// global.
    pub fn granted(&self, properties: &HashMap<String, Arc<Tensor>>) -> TractResult<Vec<String>> {
        let explicit = matches!(
            self.knob.source(),
            KnobSource::Override | KnobSource::Scope | KnobSource::Env
        );
        let value = match properties.get(&self.property()) {
            Some(prop) if !explicit => prop.try_as_plain_ram()?.to_scalar::<String>()?.clone(),
            _ => self.knob.get(),
        };
        Ok(value
            .split(',')
            .map(str::trim)
            .filter(|f| !f.is_empty() && *f != "none")
            .map(str::to_string)
            .collect())
    }
}

/// Declares a key of the tolerance vocabulary of `doc/precision-policy.md` section 3.2, with its
/// knob. `declare_tolerance!(TRACT_TOLERATE_RED_ACC, "red.acc", "doc")` declares the static
/// `TRACT_TOLERATE_RED_ACC`, read through the model property `tract.tolerate.red.acc` too.
#[macro_export]
macro_rules! declare_tolerance {
    ($ident:ident, $key:literal, $doc:literal) => {
        #[doc = $doc]
        pub static $ident: $crate::precision::Tolerance = $crate::precision::Tolerance {
            key: $key,
            knob: $crate::knobs::Knob::new(stringify!($ident), String::new, $doc, {
                ::std::thread_local! {
                    static CACHE: $crate::knobs::KnobCache<String> =
                        const { ::std::cell::RefCell::new(None) };
                }
                &CACHE
            }),
        };

        $crate::knobs::inventory::submit! {
            $crate::knobs::KnobInfo {
                name: stringify!($ident),
                doc: $doc,
                type_name: <String as $crate::knobs::KnobValue>::TYPE_NAME,
                reach: $crate::knobs::KnobReach::Prepare,
                parses: |_| true,
                default: String::new,
                current: || $ident.knob.get(),
                source: || $ident.knob.source(),
            }
        }

        $crate::knobs::inventory::submit! { $crate::precision::ToleranceEntry(&$ident) }
    };
}

/// A deviation from the precision policy, as inventoried in `doc/precision-policy.md` section 5.
/// Declare with [`declare_deviation!`] next to the code that deviates.
pub struct Deviation {
    /// The section 5 row id, e.g. `F4`.
    pub id: &'static str,
    /// What deviates, for the warning.
    pub what: &'static str,
    /// The tolerances that make the deviation compliant, each with the format it needs.
    pub needs: &'static [(&'static Tolerance, &'static str)],
    #[doc(hidden)]
    pub warned: std::sync::Once,
}

#[doc(hidden)]
pub struct DeviationEntry(pub &'static Deviation);
inventory::collect!(DeviationEntry);

impl Deviation {
    /// Whether every tolerance this deviation needs is granted for this model.
    pub fn tolerated(&self, properties: &HashMap<String, Arc<Tensor>>) -> TractResult<bool> {
        for (tolerance, format) in self.needs {
            if !tolerance.granted(properties)?.iter().any(|f| f == format) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Whether the site may take its deviating path for this model: silently when tolerated,
    /// with a one-time warning under `legacy-0.23`, never under `strict`.
    pub fn allowed(&self, properties: &HashMap<String, Arc<Tensor>>) -> TractResult<bool> {
        if self.tolerated(properties)? {
            return Ok(true);
        }
        match Profile::current()? {
            Profile::Strict => Ok(false),
            Profile::Legacy023 => {
                self.warned.call_once(|| log::warn!("{}", self.warning()));
                Ok(true)
            }
        }
    }

    /// The tolerances this deviation needs, as `red.acc=f16, ...`.
    pub fn needs(&self) -> String {
        self.needs.iter().map(|(t, f)| format!("{}={f}", t.key)).collect::<Vec<_>>().join(", ")
    }

    /// The warning logged when the `legacy-0.23` profile keeps this deviation.
    pub fn warning(&self) -> String {
        let knobs =
            self.needs.iter().map(|(t, f)| format!("{}={f}", t.knob.name)).collect::<Vec<_>>();
        let props =
            self.needs.iter().map(|(t, f)| format!("{} = {f}", t.property())).collect::<Vec<_>>();
        format!(
            "precision deviation {}: {}. From tract 0.24 this is computed at the declared \
             precision by default. To keep this behaviour, tolerate it, which also silences this \
             warning: {} in the environment or a knob scope, or the model property {}. See \
             doc/precision-policy.md.",
            self.id,
            self.what,
            knobs.join(" "),
            props.join(", "),
        )
    }
}

/// Declares a deviation of `doc/precision-policy.md` section 5, where the code deviates:
/// `declare_deviation!(F4, [TRACT_TOLERATE_RED_ACC = "f16"], "what deviates")` declares the static
/// `F4`. The tolerances listed are those that make it compliant; the site calls
/// [`Deviation::allowed`] to choose its path.
#[macro_export]
macro_rules! declare_deviation {
    ($id:ident, [$($tolerance:path = $format:literal),+ $(,)?], $what:literal) => {
        pub static $id: $crate::precision::Deviation = $crate::precision::Deviation {
            id: stringify!($id),
            what: $what,
            needs: &[$((&$tolerance, $format)),+],
            warned: ::std::sync::Once::new(),
        };

        $crate::knobs::inventory::submit! { $crate::precision::DeviationEntry(&$id) }
    };
}

/// Every tolerance this build declares, by key.
pub fn tolerances() -> Vec<&'static Tolerance> {
    let mut all: Vec<_> = inventory::iter::<ToleranceEntry>().map(|e| e.0).collect();
    all.sort_by_key(|t| t.key);
    all
}

/// Every deviation this build declares, by id.
pub fn deviations() -> Vec<&'static Deviation> {
    let mut all: Vec<_> = inventory::iter::<DeviationEntry>().map(|e| e.0).collect();
    all.sort_by_key(|d| d.id);
    all
}

/// Checks the declared deviations against the section 5 inventory of the policy, given as
/// markdown: each one has a row of its own whose `tolerance` column reads [`Deviation::needs`],
/// and no id or tolerance key is declared twice.
pub fn check_against_policy(policy: &str) -> TractResult<()> {
    let mut lines = policy.lines().skip_while(|l| !l.starts_with("| id | deviation |"));
    let header = lines.next().ok_or_else(|| anyhow::anyhow!("no section 5 table in the policy"))?;
    let column = header
        .split('|')
        .map(str::trim)
        .position(|c| c == "tolerance")
        .ok_or_else(|| anyhow::anyhow!("section 5 table has no tolerance column"))?;
    let rows: HashMap<&str, &str> = lines
        .take_while(|l| l.starts_with('|'))
        .filter_map(|l| {
            let cells: Vec<&str> = l.split('|').map(str::trim).collect();
            Some((*cells.get(1)?, *cells.get(column)?))
        })
        .collect();
    let mut seen = std::collections::HashSet::new();
    for t in tolerances() {
        anyhow::ensure!(seen.insert(t.key), "tolerance {} declared twice", t.key);
    }
    let mut seen = std::collections::HashSet::new();
    for d in deviations() {
        anyhow::ensure!(seen.insert(d.id), "deviation {} declared twice", d.id);
        let Some(row) = rows.get(d.id) else {
            anyhow::bail!("deviation {} is declared but not in the policy's section 5", d.id);
        };
        let row = row.trim_matches('`');
        anyhow::ensure!(
            row == d.needs(),
            "deviation {}: the policy tolerates it with `{row}`, the code with `{}`",
            d.id,
            d.needs()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knobs::KnobScope;

    crate::declare_tolerance!(TRACT_TOLERATE_TEST_ACC, "test.acc", "A tolerance for these tests.");
    crate::declare_deviation!(
        T1,
        [TRACT_TOLERATE_TEST_ACC = "f16"],
        "this test accumulates in f16"
    );

    fn props(value: Option<&str>) -> HashMap<String, Arc<Tensor>> {
        value
            .map(|v| ("tract.tolerate.test.acc".to_string(), Arc::new(Tensor::from(v.to_string()))))
            .into_iter()
            .collect()
    }

    fn scoped<R>(knobs: &[(&str, &str)], f: impl FnOnce() -> R) -> R {
        KnobScope::for_tests(knobs.iter().copied()).unwrap().enter(f)
    }

    #[test]
    fn legacy_keeps_it_strict_drops_it_a_tolerance_grants_it() {
        assert!(scoped(&[], || T1.allowed(&props(None))).unwrap());
        assert!(
            !scoped(&[("TRACT_TOLERATE_PROFILE", "strict")], || T1.allowed(&props(None))).unwrap()
        );
        assert!(
            scoped(&[("TRACT_TOLERATE_PROFILE", "strict")], || T1.allowed(&props(Some("f16"))))
                .unwrap()
        );
        assert!(
            scoped(
                &[("TRACT_TOLERATE_PROFILE", "strict"), ("TRACT_TOLERATE_TEST_ACC", "bf16,f16")],
                || { T1.allowed(&props(None)) }
            )
            .unwrap()
        );
        assert!(
            !scoped(&[("TRACT_TOLERATE_PROFILE", "strict")], || T1.allowed(&props(Some("bf16"))))
                .unwrap()
        );
    }

    #[test]
    fn an_explicit_knob_overrides_the_model_and_none_revokes() {
        let strict_revoked =
            [("TRACT_TOLERATE_PROFILE", "strict"), ("TRACT_TOLERATE_TEST_ACC", "none")];
        assert!(!scoped(&strict_revoked, || T1.allowed(&props(Some("f16")))).unwrap());
    }

    #[test]
    fn an_unknown_profile_is_an_error() {
        assert!(scoped(&[("TRACT_TOLERATE_PROFILE", "lax")], || T1.allowed(&props(None))).is_err());
    }

    #[test]
    fn the_warning_names_the_tolerance() {
        let warning = T1.warning();
        assert!(warning.contains("TRACT_TOLERATE_TEST_ACC=f16"), "{warning}");
        assert!(warning.contains("tract.tolerate.test.acc = f16"), "{warning}");
    }

    #[test]
    fn the_policy_must_list_a_declared_deviation_with_its_tolerance() {
        let table = |row: &str| {
            format!(
                "| id | what |\n|---|---|\n\n| id | deviation | tolerance |\n|---|---|---|\n{row}\n"
            )
        };
        check_against_policy(&table("| T1 | f16 sums | `test.acc=f16` |")).unwrap();
        assert!(check_against_policy(&table("| T1 | f16 sums | `test.acc=bf16` |")).is_err());
        assert!(check_against_policy(&table("| T2 | f16 sums | `test.acc=f16` |")).is_err());
    }
}
