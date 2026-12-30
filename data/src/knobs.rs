//! Runtime configuration knobs.
//!
//! A knob is a named, typed runtime setting — a kernel-selection toggle or a
//! heuristic threshold. Its value is resolved, in priority order, from an
//! explicit programmatic override, then the calling thread's [`KnobScope`],
//! then the process environment, then the global values a deployment config
//! installed ([`set_config_global`]), then those the application installed
//! ([`set_app_global`]), then a compiled-in default: the most specific setting
//! wins, and at equal reach the deployer's wins over the application's.
//!
//! Each knob declares its [reach](KnobReach): when it is read, and so what can
//! set it. A `prepare` knob is read while a model is transformed or prepared,
//! so a [`KnobScope`] entered around those calls tunes it for that one model. A
//! `load` knob is read earlier, while the model is loaded or its weights
//! linked, so only a scope around loading reaches it. A `global` knob is read
//! elsewhere (machine detection, eval) and only takes a process-wide value.
//!
//! Knobs are declared with [`declare_knob!`] and register themselves into a
//! stack-wide inventory (this crate is the lowest in the stack, so `linalg` and
//! everything above can declare). The inventory lets every knob be listed and
//! documented from one place, and set through the API on targets where
//! environment variables are unavailable (e.g. wasm).
//!
//! A knob is the lowest, deployer-facing layer of configuration; it is not a
//! substitute for settings that must travel with a model.
//!
//! [`Knob::get`] is cheap enough for a hot path: each thread keeps the
//! process-wide value it last resolved, and resolves again only after a setter
//! of this module ran or while a [`KnobScope`] sets the knob. The environment
//! is therefore read when a thread first needs a value and after such a
//! change: changing the process environment later is not seen.

use std::cell::RefCell;
use std::collections::HashMap;
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::thread::LocalKey;

use anyhow::bail;
use parking_lot::RwLock;

use crate::TractResult;

pub use inventory;

/// A type usable as a knob value: parseable from the string sources (env / API)
/// and renderable for listing.
pub trait KnobValue: Sized + Clone + Send + Sync + 'static {
    const TYPE_NAME: &'static str;
    /// Parse from a source string. `None` means "unset/invalid": the resolver
    /// falls through to the next source rather than overriding with garbage.
    fn parse_knob(s: &str) -> Option<Self>;
    fn render_knob(&self) -> String;
}

impl KnobValue for bool {
    const TYPE_NAME: &'static str = "bool";
    fn parse_knob(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "on" | "yes" => Some(true),
            "0" | "false" | "off" | "no" => Some(false),
            _ => None,
        }
    }
    fn render_knob(&self) -> String {
        if *self { "true" } else { "false" }.to_string()
    }
}

macro_rules! impl_knob_value_fromstr {
    ($ty:ty, $name:expr) => {
        impl KnobValue for $ty {
            const TYPE_NAME: &'static str = $name;
            fn parse_knob(s: &str) -> Option<Self> {
                <$ty>::from_str(s.trim()).ok()
            }
            fn render_knob(&self) -> String {
                self.to_string()
            }
        }
    };
}
impl_knob_value_fromstr!(i64, "i64");
impl_knob_value_fromstr!(usize, "usize");
impl_knob_value_fromstr!(f32, "f32");

impl KnobValue for String {
    const TYPE_NAME: &'static str = "string";
    fn parse_knob(s: &str) -> Option<Self> {
        Some(s.to_string())
    }
    fn render_knob(&self) -> String {
        self.clone()
    }
}

/// Optional knob: `None` is the unset/default state (e.g. "autodetect"), `Some`
/// is an explicit override. A source string that does not parse as `T` is
/// treated as unset, so the resolver falls through to the next source.
impl<T: KnobValue> KnobValue for Option<T> {
    const TYPE_NAME: &'static str = "option";
    fn parse_knob(s: &str) -> Option<Self> {
        T::parse_knob(s).map(Some)
    }
    fn render_knob(&self) -> String {
        match self {
            Some(v) => v.render_knob(),
            None => "(unset)".to_string(),
        }
    }
}

static OVERRIDES: RwLock<Option<HashMap<&'static str, String>>> = RwLock::new(None);

static CONFIG_GLOBALS: RwLock<Option<HashMap<&'static str, String>>> = RwLock::new(None);

static APP_GLOBALS: RwLock<Option<HashMap<&'static str, String>>> = RwLock::new(None);

thread_local! {
    static SCOPE: RefCell<Option<KnobScope>> = const { RefCell::new(None) };
}

/// Counts the changes to the process-wide sources, so a thread's cached value
/// can tell it is stale. Bumped after the change is visible.
static GENERATION: AtomicU64 = AtomicU64::new(1);

fn changed() {
    GENERATION.fetch_add(1, Ordering::Release);
}

/// A thread's cached resolution of one knob, with the [`GENERATION`] it was
/// resolved at. Declared by [`declare_knob!`] next to its knob.
#[doc(hidden)]
pub type KnobCache<T> = RefCell<Option<(u64, T)>>;

fn scope_sets(name: &str) -> bool {
    SCOPE
        .try_with(|s| {
            s.borrow().as_ref().is_some_and(|s| !s.0.is_empty() && s.0.contains_key(name))
        })
        .unwrap_or(false)
}

fn with_override<R>(name: &str, f: impl FnOnce(Option<&String>) -> R) -> R {
    let guard = OVERRIDES.read();
    f(guard.as_ref().and_then(|m| m.get(name)))
}

fn scoped_value<T: KnobValue>(name: &str) -> Option<T> {
    SCOPE
        .try_with(|s| s.borrow().as_ref()?.0.get(name).and_then(|v| T::parse_knob(v)))
        .ok()
        .flatten()
}

fn global_value<T: KnobValue>(
    globals: &RwLock<Option<HashMap<&'static str, String>>>,
    name: &str,
) -> Option<T> {
    globals.read().as_ref().and_then(|m| m.get(name)).and_then(|v| T::parse_knob(v))
}

fn find(name: &str) -> TractResult<&'static KnobInfo> {
    match all().into_iter().find(|k| k.name == name) {
        Some(info) => Ok(info),
        None => bail!("No knob named {name}"),
    }
}

fn checked(name: &str, value: &str) -> TractResult<&'static KnobInfo> {
    let info = find(name)?;
    if !(info.parses)(value) {
        bail!("{value:?} is not a valid {} for knob {name}", info.type_name);
    }
    Ok(info)
}

/// Knob values tuned for one model: entered around the calls that transform
/// and prepare it, they reach every `load` or `prepare` knob read on this
/// thread meanwhile.
#[derive(Clone, Debug, Default)]
pub struct KnobScope(Arc<HashMap<&'static str, String>>);

impl KnobScope {
    /// Fails on a name no knob carries, a `global` knob, or a value that does
    /// not parse as the knob's type.
    pub fn new<'a>(values: impl IntoIterator<Item = (&'a str, &'a str)>) -> TractResult<Self> {
        let mut map = HashMap::new();
        for (name, value) in values {
            let info = checked(name, value)?;
            if info.reach == KnobReach::Global {
                bail!(
                    "Knob {name} is not read while a model is prepared: it only takes a global value"
                );
            }
            map.insert(info.name, value.to_string());
        }
        Ok(KnobScope(Arc::new(map)))
    }

    /// Like [`new`](Self::new), for a scope entered around preparing a model
    /// only: also fails on a `load` knob, which such a scope would not reach.
    pub fn for_prepare<'a>(
        values: impl IntoIterator<Item = (&'a str, &'a str)>,
    ) -> TractResult<Self> {
        let scope = Self::new(values)?;
        if let Some(name) =
            scope.0.keys().find(|name| find(name).is_ok_and(|k| k.reach == KnobReach::Load))
        {
            bail!(
                "Knob {name} is read when a model is loaded, before it is prepared: set it for the \
                 process instead"
            );
        }
        Ok(scope)
    }

    /// For tests only: like [`new`](Self::new), but takes any knob. A `global`
    /// knob then follows the scope only where it is read on the
    /// entering thread, at eval included, and is ignored where it is cached for
    /// the process or read on another thread.
    pub fn for_tests<'a>(
        values: impl IntoIterator<Item = (&'a str, &'a str)>,
    ) -> TractResult<Self> {
        let mut map = HashMap::new();
        for (name, value) in values {
            map.insert(checked(name, value)?.name, value.to_string());
        }
        Ok(KnobScope(Arc::new(map)))
    }

    /// The scope active on the calling thread, empty outside any.
    pub fn current() -> KnobScope {
        SCOPE.with_borrow(|scope| scope.clone().unwrap_or_default())
    }

    /// Run `f` with this scope active on the calling thread, nested in the
    /// scope already active there: a knob this scope sets takes its value, any
    /// other keeps the outer scope's. The outer scope is restored afterwards.
    pub fn enter<R>(&self, f: impl FnOnce() -> R) -> R {
        let nested = SCOPE.with_borrow(|outer| match outer {
            Some(outer) if !self.0.is_empty() => {
                let mut values = (*outer.0).clone();
                values.extend(self.0.iter().map(|(name, value)| (*name, value.clone())));
                KnobScope(Arc::new(values))
            }
            Some(outer) => outer.clone(),
            None => self.clone(),
        });
        let previous = SCOPE.replace(Some(nested));
        struct Restore(Option<KnobScope>);
        impl Drop for Restore {
            fn drop(&mut self) {
                SCOPE.set(self.0.take());
            }
        }
        let _restore = Restore(previous);
        f()
    }
}

/// Install a process-wide value below the environment, for a deployment
/// config. Setting a knob again to a different value fails: two configs in one
/// process must agree on what they both set globally.
pub fn set_config_global(name: &str, value: &str) -> TractResult<()> {
    install_global(&CONFIG_GLOBALS, name, value, "another config")
}

/// Install a process-wide value for the application, below a deployment
/// config's ([`set_config_global`]) and the environment, so a deployer can
/// still retune what the application chose. Setting a knob again to a
/// different value fails.
pub fn set_app_global(name: &str, value: &str) -> TractResult<()> {
    install_global(&APP_GLOBALS, name, value, "the application")
}

fn install_global(
    globals: &RwLock<Option<HashMap<&'static str, String>>>,
    name: &str,
    value: &str,
    owner: &str,
) -> TractResult<()> {
    let info = checked(name, value)?;
    {
        let mut globals = globals.write();
        let globals = globals.get_or_insert_with(HashMap::new);
        if let Some(previous) = globals.get(info.name)
            && previous != value
        {
            bail!("Knob {name} already set to {previous:?} by {owner}, refusing {value:?}");
        }
        globals.insert(info.name, value.to_string());
    }
    changed();
    Ok(())
}

/// Where a knob's current value comes from, in priority order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnobSource {
    Override,
    Scope,
    Env,
    Config,
    App,
    Default,
}

impl std::fmt::Display for KnobSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            KnobSource::Override => "override",
            KnobSource::Scope => "scope",
            KnobSource::Env => "env",
            KnobSource::Config => "config",
            KnobSource::App => "app",
            KnobSource::Default => "default",
        };
        f.write_str(name)
    }
}

/// A declared knob. Construct via [`declare_knob!`] rather than directly so it
/// is registered for listing.
pub struct Knob<T: KnobValue> {
    pub name: &'static str,
    pub doc: &'static str,
    default: fn() -> T,
    cache: &'static LocalKey<KnobCache<T>>,
}

impl<T: KnobValue> Knob<T> {
    pub const fn new(
        name: &'static str,
        default: fn() -> T,
        doc: &'static str,
        cache: &'static LocalKey<KnobCache<T>>,
    ) -> Self {
        Knob { name, doc, default, cache }
    }

    /// The compiled-in default, ignoring override and environment.
    pub fn default_value(&self) -> T {
        (self.default)()
    }

    /// Resolve the current value: programmatic override, then the thread's
    /// [`KnobScope`], then environment, then config globals, then application
    /// globals, then default. Outside a scope setting this knob, a thread
    /// reuses its last resolution until a setter of this module runs.
    pub fn get(&self) -> T {
        let generation = GENERATION.load(Ordering::Acquire);
        if scope_sets(self.name) {
            return self.resolve().0;
        }
        self.cache
            .try_with(|cache| {
                let mut cache = cache.try_borrow_mut().ok()?;
                if let Some((resolved_at, value)) = &*cache
                    && *resolved_at == generation
                {
                    return Some(value.clone());
                }
                let value = self.resolve().0;
                *cache = Some((generation, value.clone()));
                Some(value)
            })
            .ok()
            .flatten()
            .unwrap_or_else(|| self.resolve().0)
    }

    /// Where [`get`](Self::get) takes the current value from.
    pub fn source(&self) -> KnobSource {
        self.resolve().1
    }

    fn resolve(&self) -> (T, KnobSource) {
        if let Some(v) = with_override(self.name, |o| o.and_then(|s| T::parse_knob(s))) {
            return (v, KnobSource::Override);
        }
        if let Some(v) = scoped_value(self.name) {
            return (v, KnobSource::Scope);
        }
        if let Ok(s) = std::env::var(self.name)
            && let Some(v) = T::parse_knob(&s)
        {
            return (v, KnobSource::Env);
        }
        if let Some(v) = global_value(&CONFIG_GLOBALS, self.name) {
            return (v, KnobSource::Config);
        }
        if let Some(v) = global_value(&APP_GLOBALS, self.name) {
            return (v, KnobSource::App);
        }
        (self.default_value(), KnobSource::Default)
    }

    /// Set a programmatic override (highest priority), effective for subsequent
    /// [`get`](Self::get) calls. Prefer threading config through build options
    /// where possible; this is global mutable state.
    pub fn set(&self, value: T) {
        OVERRIDES.write().get_or_insert_with(HashMap::new).insert(self.name, value.render_knob());
        changed();
    }

    /// Drop the programmatic override, reverting to environment/default.
    pub fn clear(&self) {
        if let Some(m) = OVERRIDES.write().as_mut() {
            m.remove(self.name);
        }
        changed();
    }
}

/// When a knob is read, and so what can set it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnobReach {
    /// Read at eval, at machine detection or cached for the process: it only
    /// takes a process-wide value.
    Global,
    /// Read while a model is loaded or its weights linked: a [`KnobScope`]
    /// around loading sets it for that model.
    Load,
    /// Read while a model is transformed or prepared, or by a step that
    /// re-enters the scope it was prepared in (the API's autobatch): a
    /// [`KnobScope`] around those calls sets it for that model.
    Prepare,
}

/// Type-erased description of a declared knob, collected stack-wide for listing
/// and documentation.
pub struct KnobInfo {
    pub name: &'static str,
    pub doc: &'static str,
    pub type_name: &'static str,
    pub reach: KnobReach,
    /// Whether a source string is a valid value.
    pub parses: fn(&str) -> bool,
    /// The default value, rendered.
    pub default: fn() -> String,
    /// The currently-resolved value, rendered.
    pub current: fn() -> String,
    /// Where the currently-resolved value comes from.
    pub source: fn() -> KnobSource,
}

inventory::collect!(KnobInfo);

/// All declared knobs, sorted by name.
pub fn all() -> Vec<&'static KnobInfo> {
    let mut v: Vec<&'static KnobInfo> = inventory::iter::<KnobInfo>.into_iter().collect();
    v.sort_by_key(|k| k.name);
    v
}

/// Set a knob by name from a raw string — the environment-style source, for
/// hosts where environment variables are unavailable (e.g. wasm). Returns
/// `false` if no knob by that name is declared.
pub fn set_str(name: &str, value: &str) -> bool {
    match all().into_iter().find(|k| k.name == name) {
        Some(info) => {
            OVERRIDES.write().get_or_insert_with(HashMap::new).insert(info.name, value.to_string());
            changed();
            true
        }
        None => false,
    }
}

/// Drop a knob's programmatic override by name. Returns `false` if not declared.
pub fn clear_str(name: &str) -> bool {
    match all().into_iter().find(|k| k.name == name) {
        Some(info) => {
            if let Some(m) = OVERRIDES.write().as_mut() {
                m.remove(info.name);
            }
            changed();
            true
        }
        None => false,
    }
}

/// Render all declared knobs as a human-readable list.
pub fn list() -> String {
    use std::fmt::Write;
    let shown = |s: String| if s.is_empty() { "(unset)".to_string() } else { s };
    let mut out = String::new();
    for k in all() {
        let current = shown((k.current)());
        let default = shown((k.default)());
        write!(out, "{} = {}  [{}", k.name, current, k.type_name).unwrap();
        match k.reach {
            KnobReach::Global => (),
            KnobReach::Load => write!(out, ", load").unwrap(),
            KnobReach::Prepare => write!(out, ", prepare").unwrap(),
        }
        if current != default {
            write!(out, ", default {default}").unwrap();
        }
        let source = (k.source)();
        if source != KnobSource::Default {
            write!(out, ", from {source}").unwrap();
        }
        writeln!(out, "]\n    {}\n", k.doc).unwrap();
    }
    out
}

/// Declare a knob: a typed runtime setting resolved from override / environment
/// / default, registered for listing.
///
/// The static is named exactly like the environment variable (the `TRACT_`
/// prefix included), so one grep finds both the declaration and any use, and
/// the env-var name is derived from the identifier — there is no separate
/// string to drift.
///
/// Prefix the name with its [reach](KnobReach): `prepare` for a knob read only
/// while a model is transformed or prepared, never at eval nor cached for the
/// process; `load` for one read only while a model is loaded or its weights
/// linked; `global` for any other. A `prepare` or `load` knob honours a
/// [`KnobScope`].
///
/// ```ignore
/// declare_knob!(global TRACT_MY_FLAG, bool, false, "Enable the thing.");
/// declare_knob!(prepare TRACT_MY_RULE_OFF, bool, false, "Skip my rewrite rule.");
/// declare_knob!(load TRACT_MY_LOADER_LIMIT, usize, 0, "Bytes the loader reads.");
/// // ... later ...
/// if TRACT_MY_FLAG.get() { /* ... */ }
/// ```
#[macro_export]
macro_rules! declare_knob {
    (global $ident:ident, $ty:ty, $default:expr, $doc:literal) => {
        $crate::declare_knob!(@ $ident, $ty, $default, $doc, Global);
    };
    (load $ident:ident, $ty:ty, $default:expr, $doc:literal) => {
        $crate::declare_knob!(@ $ident, $ty, $default, $doc, Load);
    };
    (prepare $ident:ident, $ty:ty, $default:expr, $doc:literal) => {
        $crate::declare_knob!(@ $ident, $ty, $default, $doc, Prepare);
    };
    (@ $ident:ident, $ty:ty, $default:expr, $doc:literal, $reach:ident) => {
        #[doc = $doc]
        pub static $ident: $crate::knobs::Knob<$ty> =
            $crate::knobs::Knob::new(stringify!($ident), || $default, $doc, {
                ::std::thread_local! {
                    static CACHE: $crate::knobs::KnobCache<$ty> =
                        const { ::std::cell::RefCell::new(None) };
                }
                &CACHE
            });

        $crate::knobs::inventory::submit! {
            $crate::knobs::KnobInfo {
                name: stringify!($ident),
                doc: $doc,
                type_name: <$ty as $crate::knobs::KnobValue>::TYPE_NAME,
                reach: $crate::knobs::KnobReach::$reach,
                parses: |s| <$ty as $crate::knobs::KnobValue>::parse_knob(s).is_some(),
                default: || $crate::knobs::KnobValue::render_knob(&$ident.default_value()),
                current: || $crate::knobs::KnobValue::render_knob(&$ident.get()),
                source: || $ident.source(),
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    declare_knob!(global TRACT_TEST_KNOB_BOOL, bool, false, "Test bool knob.");
    declare_knob!(global TRACT_TEST_KNOB_INT, usize, 7, "Test int knob.");
    declare_knob!(global TRACT_TEST_KNOB_SET_INT, usize, 7, "Test int knob for set-by-name.");
    declare_knob!(prepare TRACT_TEST_KNOB_SCOPED, usize, 7, "Test prepare knob.");
    declare_knob!(prepare TRACT_TEST_KNOB_NESTED, usize, 7, "Test prepare knob, outer only.");
    declare_knob!(global TRACT_TEST_KNOB_GLOBAL, usize, 7, "Test global knob.");
    declare_knob!(load TRACT_TEST_KNOB_LOAD, usize, 7, "Test knob read at load.");
    declare_knob!(global TRACT_TEST_KNOB_APP_FIRST, usize, 7, "Test global knob, app then config.");
    declare_knob!(global TRACT_TEST_KNOB_CONFIG_FIRST, usize, 7, "Test global knob, config then app.");
    declare_knob!(global TRACT_TEST_KNOB_FOR_TESTS, usize, 7, "Test global knob, set by a test scope.");
    declare_knob!(global TRACT_TEST_KNOB_CACHED, usize, 7, "Test global knob, set while cached.");
    declare_knob!(prepare TRACT_TEST_KNOB_SCOPE_CACHED, usize, 7, "Test prepare knob, cached first.");
    declare_knob!(global TRACT_TEST_KNOB_THREAD_END, usize, 7, "Test global knob, read as a thread ends.");

    #[test]
    fn scope_applies_inside_enter_only() {
        let scope = KnobScope::new([("TRACT_TEST_KNOB_SCOPED", "3")]).unwrap();
        assert_eq!(scope.enter(|| TRACT_TEST_KNOB_SCOPED.get()), 3);
        assert_eq!(TRACT_TEST_KNOB_SCOPED.get(), 7);
        let captured = scope.enter(KnobScope::current);
        assert_eq!(captured.enter(|| TRACT_TEST_KNOB_SCOPED.get()), 3);
        assert_eq!(KnobScope::current().enter(|| TRACT_TEST_KNOB_SCOPED.get()), 7);
        let other = std::thread::spawn(move || scope.enter(|| TRACT_TEST_KNOB_SCOPED.get()));
        assert_eq!(other.join().unwrap(), 3);
    }

    #[test]
    fn nested_scope_overrides_outer_knob_by_knob() {
        let outer =
            KnobScope::new([("TRACT_TEST_KNOB_SCOPED", "3"), ("TRACT_TEST_KNOB_NESTED", "4")])
                .unwrap();
        let inner = KnobScope::new([("TRACT_TEST_KNOB_SCOPED", "5")]).unwrap();
        let empty = KnobScope::default();
        let seen = outer.enter(|| {
            let nested =
                inner.enter(|| (TRACT_TEST_KNOB_SCOPED.get(), TRACT_TEST_KNOB_NESTED.get()));
            let under_empty =
                empty.enter(|| (TRACT_TEST_KNOB_SCOPED.get(), TRACT_TEST_KNOB_NESTED.get()));
            (nested, under_empty, TRACT_TEST_KNOB_SCOPED.get())
        });
        assert_eq!(seen, ((5, 4), (3, 4), 3));
        assert_eq!(TRACT_TEST_KNOB_SCOPED.get(), 7);
    }

    #[test]
    fn scope_rejects_bad_entries() {
        assert!(KnobScope::new([("TRACT_TEST_KNOB_GLOBAL", "3")]).is_err());
        assert!(KnobScope::new([("TRACT_TEST_KNOB_SCOPED", "three")]).is_err());
        assert!(KnobScope::new([("TRACT_TEST_KNOB_DOES_NOT_EXIST", "3")]).is_err());
    }

    #[test]
    fn prepare_scope_refuses_load_knobs() {
        let scope = KnobScope::new([("TRACT_TEST_KNOB_LOAD", "3")]).unwrap();
        assert_eq!(scope.enter(|| TRACT_TEST_KNOB_LOAD.get()), 3);
        assert!(KnobScope::for_prepare([("TRACT_TEST_KNOB_LOAD", "3")]).is_err());
        assert!(KnobScope::for_prepare([("TRACT_TEST_KNOB_GLOBAL", "3")]).is_err());
        assert!(KnobScope::for_prepare([("TRACT_TEST_KNOB_SCOPED", "3")]).is_ok());
    }

    #[test]
    fn test_scope_takes_global_knobs_on_its_thread() {
        let scope = KnobScope::for_tests([("TRACT_TEST_KNOB_FOR_TESTS", "3")]).unwrap();
        assert_eq!(scope.enter(|| TRACT_TEST_KNOB_FOR_TESTS.get()), 3);
        assert_eq!(TRACT_TEST_KNOB_FOR_TESTS.get(), 7);
        assert!(KnobScope::for_tests([("TRACT_TEST_KNOB_FOR_TESTS", "three")]).is_err());
        assert!(KnobScope::for_tests([("TRACT_TEST_KNOB_DOES_NOT_EXIST", "3")]).is_err());
    }

    #[test]
    fn config_global_below_override_and_scope() {
        set_config_global("TRACT_TEST_KNOB_GLOBAL", "5").unwrap();
        assert_eq!(TRACT_TEST_KNOB_GLOBAL.get(), 5);
        set_config_global("TRACT_TEST_KNOB_GLOBAL", "5").unwrap();
        assert!(set_config_global("TRACT_TEST_KNOB_GLOBAL", "6").is_err());
        TRACT_TEST_KNOB_GLOBAL.set(9);
        assert_eq!(TRACT_TEST_KNOB_GLOBAL.get(), 9);
        TRACT_TEST_KNOB_GLOBAL.clear();
    }

    #[test]
    fn config_wins_over_app_in_either_order() {
        let resolved = |k: &Knob<usize>| (k.get(), k.source());
        assert_eq!(resolved(&TRACT_TEST_KNOB_APP_FIRST), (7, KnobSource::Default));
        set_app_global("TRACT_TEST_KNOB_APP_FIRST", "1").unwrap();
        assert_eq!(resolved(&TRACT_TEST_KNOB_APP_FIRST), (1, KnobSource::App));
        set_config_global("TRACT_TEST_KNOB_APP_FIRST", "2").unwrap();
        assert_eq!(resolved(&TRACT_TEST_KNOB_APP_FIRST), (2, KnobSource::Config));

        set_config_global("TRACT_TEST_KNOB_CONFIG_FIRST", "2").unwrap();
        set_app_global("TRACT_TEST_KNOB_CONFIG_FIRST", "1").unwrap();
        assert_eq!(resolved(&TRACT_TEST_KNOB_CONFIG_FIRST), (2, KnobSource::Config));
        assert!(set_app_global("TRACT_TEST_KNOB_CONFIG_FIRST", "3").is_err());
    }

    #[test]
    fn default_then_override_then_clear() {
        assert!(!TRACT_TEST_KNOB_BOOL.get());
        assert_eq!(TRACT_TEST_KNOB_INT.get(), 7);

        TRACT_TEST_KNOB_BOOL.set(true);
        assert!(TRACT_TEST_KNOB_BOOL.get());
        TRACT_TEST_KNOB_BOOL.clear();
        assert!(!TRACT_TEST_KNOB_BOOL.get());
    }

    #[test]
    fn set_by_name() {
        assert!(set_str("TRACT_TEST_KNOB_SET_INT", "42"));
        assert_eq!(TRACT_TEST_KNOB_SET_INT.get(), 42);
        assert!(clear_str("TRACT_TEST_KNOB_SET_INT"));
        assert_eq!(TRACT_TEST_KNOB_SET_INT.get(), 7);
        assert!(!set_str("TRACT_TEST_KNOB_DOES_NOT_EXIST", "1"));
    }

    #[test]
    fn registered_in_inventory() {
        let names: Vec<_> = all().iter().map(|k| k.name).collect();
        assert!(names.contains(&"TRACT_TEST_KNOB_BOOL"));
        assert!(names.contains(&"TRACT_TEST_KNOB_INT"));
    }

    #[test]
    fn change_reaches_a_thread_holding_a_cached_value() {
        use std::sync::mpsc::channel;
        let (to_reader, reader_rx) = channel::<()>();
        let (to_main, main_rx) = channel();
        let reader = std::thread::spawn(move || {
            to_main.send(TRACT_TEST_KNOB_CACHED.get()).unwrap();
            reader_rx.recv().unwrap();
            TRACT_TEST_KNOB_CACHED.get()
        });
        assert_eq!(main_rx.recv().unwrap(), 7);
        TRACT_TEST_KNOB_CACHED.set(8);
        to_reader.send(()).unwrap();
        assert_eq!(reader.join().unwrap(), 8);
        TRACT_TEST_KNOB_CACHED.clear();
        assert_eq!(TRACT_TEST_KNOB_CACHED.get(), 7);
    }

    #[test]
    fn scope_wins_over_a_cached_value() {
        assert_eq!(TRACT_TEST_KNOB_SCOPE_CACHED.get(), 7);
        let scope = KnobScope::new([("TRACT_TEST_KNOB_SCOPE_CACHED", "3")]).unwrap();
        assert_eq!(scope.enter(|| TRACT_TEST_KNOB_SCOPE_CACHED.get()), 3);
        assert_eq!(TRACT_TEST_KNOB_SCOPE_CACHED.get(), 7);
    }

    #[test]
    fn bool_parsing() {
        assert_eq!(bool::parse_knob("1"), Some(true));
        assert_eq!(bool::parse_knob("Off"), Some(false));
        assert_eq!(bool::parse_knob("maybe"), None);
    }

    #[test]
    fn knob_is_read_as_a_thread_ends() {
        struct ReadOnDrop(std::sync::mpsc::Sender<usize>);
        impl Drop for ReadOnDrop {
            fn drop(&mut self) {
                let _ = self.0.send(TRACT_TEST_KNOB_THREAD_END.get());
            }
        }
        thread_local! {
            static BEFORE_SCOPE: RefCell<Option<ReadOnDrop>> = const { RefCell::new(None) };
        }
        let (sender, receiver) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || {
            BEFORE_SCOPE.set(Some(ReadOnDrop(sender)));
            KnobScope::current()
        });
        thread.join().unwrap();
        assert_eq!(receiver.recv(), Ok(7));
    }
}
