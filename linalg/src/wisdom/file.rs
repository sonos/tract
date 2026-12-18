//! Load, store, and clear the wisdom file. Load takes no lock and creates
//! nothing. Store and clear take an exclusive lock on the adjacent lock file,
//! which is never removed, and publish by renaming a temp file in the same
//! directory.

use std::fs::File;
use std::fs::OpenOptions;
use std::io::Read;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use super::MAX_BYTES;
use super::format::EPOCH_ZERO;
use super::format::LoadError;
use super::format::Parsed;
use super::format::Section;
use super::format::SectionUpdate;
use super::format::apply;
use super::format::parse;
use super::format::render;
use super::identity::MachineId;
use super::identity::hex_decode;

#[cfg(test)]
thread_local! {
    pub(crate) static FAIL_BEFORE_RENAME: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// A resolved wisdom file. Rejected and poisoned sections yield no measures.
#[derive(Clone, Debug, PartialEq)]
pub struct Wisdom {
    pub epoch: String,
    sections: Vec<Section>,
}

impl Wisdom {
    fn from_parsed(parsed: Parsed) -> Wisdom {
        Wisdom { epoch: parsed.epoch, sections: parsed.sections }
    }

    /// A usable positive finite measure, or `None` when that field cannot be used.
    pub fn measure(&self, section: &str, key: &str) -> Option<f64> {
        let section = self.sections.iter().find(|item| item.name == section)?;
        let body = section.body.as_ref()?;
        if body.rejected {
            return None;
        }
        body.values.get(key).copied().flatten()
    }

    /// A stored string, or `None` when that field cannot be used.
    pub fn text(&self, section: &str, key: &str) -> Option<&str> {
        let section = self.sections.iter().find(|item| item.name == section)?;
        let body = section.body.as_ref()?;
        if body.rejected {
            return None;
        }
        body.texts.get(key).and_then(|value| value.as_deref())
    }

    pub fn section_rejected(&self, section: &str) -> bool {
        self.sections.iter().any(|item| {
            item.name == section && item.body.as_ref().is_some_and(|body| body.rejected)
        })
    }

    pub fn section_unavailable(&self, section: &str) -> bool {
        self.sections.iter().any(|item| item.name == section && item.known && item.body.is_none())
    }

    /// Every stored section, in file order. Unknown keys are kept for display.
    pub fn sections(&self) -> Vec<SectionView> {
        self.sections
            .iter()
            .map(|section| {
                let (rejected, unavailable, spread, values, texts) = match &section.body {
                    None => (false, section.known, None, Vec::new(), Vec::new()),
                    Some(body) => (
                        body.rejected,
                        false,
                        body.spread,
                        body.values.iter().map(|(key, value)| (key.clone(), *value)).collect(),
                        body.texts
                            .iter()
                            .map(|(key, value)| (key.clone(), value.clone()))
                            .collect(),
                    ),
                };
                SectionView {
                    name: section.name.clone(),
                    rejected,
                    unavailable,
                    spread,
                    values,
                    texts,
                    unknown: section.unknown.clone(),
                }
            })
            .collect()
    }
}

/// One section as `show` prints it. `unavailable` is a poisoned known section.
#[derive(Clone, Debug, PartialEq)]
pub struct SectionView {
    pub name: String,
    pub rejected: bool,
    pub unavailable: bool,
    pub spread: Option<f64>,
    pub values: Vec<(String, Option<f64>)>,
    pub texts: Vec<(String, Option<String>)>,
    pub unknown: Vec<(String, String)>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum StoreError {
    Load(LoadError),
    /// The lock was still held when the wait elapsed.
    Busy,
    /// The epoch captured before this write is no longer the file's epoch.
    Cleared,
    Io,
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::Load(err) => write!(f, "{err}"),
            StoreError::Busy => f.write_str("wisdom cache is busy"),
            StoreError::Cleared => f.write_str("wisdom cache was cleared during calibration"),
            StoreError::Io => f.write_str("wisdom file could not be replaced"),
        }
    }
}

impl std::error::Error for StoreError {}

/// Directory that holds `wisdom-<fingerprint>.txt`. An invalid override does
/// not fall through to the OS default. This does not create the directory.
pub fn cache_dir() -> Result<PathBuf, LoadError> {
    if let Some(dir) = crate::knobs::TRACT_WISDOM_DIR.get() {
        let path = PathBuf::from(&dir);
        if dir.is_empty() || !path.is_absolute() {
            return Err(LoadError::InvalidOverride);
        }
        trusted(&path)?;
        return Ok(path);
    }
    default_dir()
}

pub fn cache_file(id: &MachineId) -> Result<PathBuf, LoadError> {
    Ok(cache_dir()?.join(format!("wisdom-{}.txt", id.fingerprint())))
}

fn default_dir() -> Result<PathBuf, LoadError> {
    let home = std::env::var_os("HOME").map(PathBuf::from).filter(|path| path.is_absolute());
    #[cfg(target_os = "macos")]
    {
        home.map(|path| path.join("Library/Caches/tract")).ok_or(LoadError::NoPath)
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from) {
            if xdg.is_absolute() {
                return Ok(xdg.join("tract"));
            }
        }
        home.map(|path| path.join(".cache/tract")).ok_or(LoadError::NoPath)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "android")))]
    {
        let _ = home;
        Err(LoadError::NoPath)
    }
}

fn trusted(dir: &Path) -> Result<(), LoadError> {
    if !dir.exists() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let meta = std::fs::metadata(dir).map_err(|_| LoadError::Unreadable)?;
        let uid = geteuid();
        let gid = getegid();
        if meta.uid() == uid || meta.gid() == gid {
            return Ok(());
        }
        Err(LoadError::Untrusted)
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(())
    }
}

#[cfg(unix)]
unsafe extern "C" {
    safe fn geteuid() -> u32;
    safe fn getegid() -> u32;
}

/// The current file, or `Ok(None)` when it is absent. Does not create the
/// path and does not follow a symlink. A fifo is reported without reading it.
pub fn load(id: &MachineId) -> Result<Option<Wisdom>, LoadError> {
    let path = cache_file(id)?;
    if !matches!(classify(&path)?, Kind::File) {
        return Ok(None);
    }
    let text = read_text(&path)?;
    let parsed = parse(&text)?;
    if parsed.identity != id.canonical_bytes() {
        return Err(LoadError::IdentityMismatch);
    }
    Ok(Some(Wisdom::from_parsed(parsed)))
}

/// Merge `updates` into the file when `expected_epoch` is still current.
/// An absent file has epoch zero. The previous file is left in place when
/// this returns an error.
pub fn store(
    id: &MachineId,
    expected_epoch: &str,
    updates: &[SectionUpdate],
    wait: Duration,
) -> Result<(), StoreError> {
    let path = cache_file(id).map_err(StoreError::Load)?;
    let dir = path.parent().ok_or(StoreError::Load(LoadError::NoPath))?;
    std::fs::create_dir_all(dir).map_err(|_| StoreError::Io)?;
    trusted(dir).map_err(StoreError::Load)?;
    let _lock = Lock::acquire(&lock_path(&path), wait)?;
    let current = read_for_store(&path, id)?;
    let actual = current.as_ref().map(|doc| doc.epoch.as_str()).unwrap_or(EPOCH_ZERO);
    if actual != expected_epoch {
        return Err(StoreError::Cleared);
    }
    let mut doc = current.unwrap_or_else(|| Parsed::fresh(id, expected_epoch));
    for update in updates {
        apply(&mut doc, update).map_err(StoreError::Load)?;
    }
    publish(&path, &render(&doc))?;
    Ok(())
}

/// Replace the file with an empty wisdom and a new non-zero epoch. A file
/// whose identity or version is recognisably not ours is left untouched.
pub fn clear(id: &MachineId, wait: Duration) -> Result<String, StoreError> {
    let path = cache_file(id).map_err(StoreError::Load)?;
    let dir = path.parent().ok_or(StoreError::Load(LoadError::NoPath))?;
    std::fs::create_dir_all(dir).map_err(|_| StoreError::Io)?;
    trusted(dir).map_err(StoreError::Load)?;
    let _lock = Lock::acquire(&lock_path(&path), wait)?;
    if let Kind::File = classify(&path).map_err(StoreError::Load)? {
        refuse_foreign(&path, id)?;
    } else if let Err(err) = classify(&path) {
        return Err(StoreError::Load(err));
    }
    let epoch = fresh_epoch();
    publish(&path, &render(&Parsed::fresh(id, &epoch)))?;
    Ok(epoch)
}

fn lock_path(path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.lock", path.display()))
}

fn read_for_store(path: &Path, id: &MachineId) -> Result<Option<Parsed>, StoreError> {
    match classify(path).map_err(StoreError::Load)? {
        Kind::Absent => return Ok(None),
        Kind::File => {}
    }
    let text = read_text(path).map_err(StoreError::Load)?;
    let parsed = parse(&text).map_err(StoreError::Load)?;
    if parsed.identity != id.canonical_bytes() {
        return Err(StoreError::Load(LoadError::IdentityMismatch));
    }
    Ok(Some(parsed))
}

fn refuse_foreign(path: &Path, id: &MachineId) -> Result<(), StoreError> {
    let bytes = read_bytes(path).map_err(StoreError::Load)?;
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return Ok(());
    };
    let first = text.lines().next().unwrap_or("").trim_end_matches('\r').trim();
    if let Some(version) = first.strip_prefix("# tract wisdom ")
        && version != "1"
    {
        return Err(StoreError::Load(LoadError::Incompatible));
    }
    for line in text.lines() {
        let line = line.trim_end_matches('\r').trim();
        let Some(rest) = line.strip_prefix("identity") else { continue };
        let Some(hex) = rest.trim().strip_prefix('=').map(str::trim) else { continue };
        if let Some(identity) = hex_decode(hex)
            && identity != id.canonical_bytes()
        {
            return Err(StoreError::Load(LoadError::IdentityMismatch));
        }
        break;
    }
    Ok(())
}

fn publish(path: &Path, text: &str) -> Result<(), StoreError> {
    if text.len() > MAX_BYTES {
        return Err(StoreError::Load(LoadError::TooLarge));
    }
    let dir = path.parent().ok_or(StoreError::Io)?;
    let tmp = dir.join(format!(
        ".{}.{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("wisdom"),
        std::process::id(),
        TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let write = (|| {
        let mut file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        Ok::<(), std::io::Error>(())
    })();
    if write.is_err() {
        let _ = std::fs::remove_file(&tmp);
        return Err(StoreError::Io);
    }
    #[cfg(test)]
    if FAIL_BEFORE_RENAME.with(|flag| flag.replace(false)) {
        let _ = std::fs::remove_file(&tmp);
        return Err(StoreError::Io);
    }
    if std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
        return Err(StoreError::Io);
    }
    Ok(())
}

fn fresh_epoch() -> String {
    let mut bytes = [0u8; 16];
    if let Ok(mut urandom) = File::open("/dev/urandom") {
        let _ = urandom.read_exact(&mut bytes);
    }
    if bytes == [0u8; 16] {
        bytes[15] = 1;
    }
    super::identity::hex_encode(&bytes)
}

enum Kind {
    Absent,
    File,
}

fn classify(path: &Path) -> Result<Kind, LoadError> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Kind::Absent),
        Err(_) => return Err(LoadError::Unreadable),
    };
    let kind = meta.file_type();
    if kind.is_symlink() {
        return Err(LoadError::Symlink);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileTypeExt;
        if kind.is_fifo() {
            return Err(LoadError::Fifo);
        }
    }
    if !kind.is_file() {
        return Err(LoadError::NotRegular);
    }
    Ok(Kind::File)
}

fn read_text(path: &Path) -> Result<String, LoadError> {
    let bytes = read_bytes(path)?;
    String::from_utf8(bytes).map_err(|_| LoadError::BadStructure)
}

fn read_bytes(path: &Path) -> Result<Vec<u8>, LoadError> {
    let mut file = open_read(path)?;
    let mut buf = Vec::new();
    std::io::Read::by_ref(&mut file)
        .take((MAX_BYTES as u64) + 1)
        .read_to_end(&mut buf)
        .map_err(|_| LoadError::Unreadable)?;
    if buf.len() > MAX_BYTES {
        return Err(LoadError::TooLarge);
    }
    Ok(buf)
}

fn open_read(path: &Path) -> Result<File, LoadError> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        options.custom_flags(0o4000);
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        options.custom_flags(0x4);
    }
    options.open(path).map_err(|_| LoadError::Unreadable)
}

struct Lock {
    file: File,
}

impl Lock {
    fn acquire(path: &Path, wait: Duration) -> Result<Lock, StoreError> {
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)
            .map_err(|_| StoreError::Io)?;
        let start = Instant::now();
        loop {
            if flock_exclusive(&file) {
                return Ok(Lock { file });
            }
            if start.elapsed() >= wait {
                return Err(StoreError::Busy);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        flock_unlock(&self.file);
    }
}

#[cfg(unix)]
fn flock_exclusive(file: &File) -> bool {
    use std::os::unix::io::AsRawFd;
    unsafe extern "C" {
        fn flock(fd: i32, op: i32) -> i32;
    }
    const LOCK_EX: i32 = 2;
    const LOCK_NB: i32 = 4;
    unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) == 0 }
}

#[cfg(unix)]
fn flock_unlock(file: &File) {
    use std::os::unix::io::AsRawFd;
    unsafe extern "C" {
        fn flock(fd: i32, op: i32) -> i32;
    }
    const LOCK_UN: i32 = 8;
    unsafe {
        flock(file.as_raw_fd(), LOCK_UN);
    }
}

#[cfg(not(unix))]
fn flock_exclusive(_file: &File) -> bool {
    true
}

#[cfg(not(unix))]
fn flock_unlock(_file: &File) {}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use super::super::MAX_BYTES;
    use super::super::format::EPOCH_ZERO;
    use super::Lock;
    use super::TEMP_SEQ;
    use super::*;
    use crate::wisdom::enabled;

    #[cfg(unix)]
    use super::geteuid;

    fn host_id() -> MachineId {
        MachineId::detect().expect("host")
    }

    fn dir() -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "tract-wisdom-{}-{}",
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn scoped<T>(path: &Path, body: impl FnOnce() -> T) -> T {
        let scope =
            tract_data::knobs::KnobScope::for_tests([("TRACT_WISDOM_DIR", path.to_str().unwrap())])
                .unwrap();
        scope.enter(body)
    }

    fn hot(name: &str, value: f64) -> SectionUpdate {
        SectionUpdate {
            name: name.to_string(),
            rejected: false,
            spread: Some(0.01),
            values: vec![("launch_ns.hot".to_string(), value)],
            texts: Vec::new(),
        }
    }

    #[test]
    fn invalid_override_does_not_fall_through_and_load_creates_nothing() {
        let scope =
            tract_data::knobs::KnobScope::for_tests([("TRACT_WISDOM_DIR", "relative/path")])
                .unwrap();
        scope.enter(|| assert_eq!(cache_dir(), Err(LoadError::InvalidOverride)));
        let empty = tract_data::knobs::KnobScope::for_tests([("TRACT_WISDOM_DIR", "")]).unwrap();
        empty.enter(|| assert_eq!(cache_dir(), Err(LoadError::InvalidOverride)));
        let missing =
            std::env::temp_dir().join(format!("tract-wisdom-missing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&missing);
        scoped(&missing, || {
            let found = load(&host_id()).unwrap();
            assert!(found.is_none());
            assert!(!missing.exists());
        });
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_default_directory_is_the_user_cache() {
        if let Ok(path) = cache_dir() {
            assert!(path.ends_with("Library/Caches/tract"));
            let file = path.join("wisdom-created-by-load");
            assert!(!file.exists());
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_directory_owned_by_someone_else_is_refused() {
        if geteuid() == 0 {
            return;
        }
        let scope =
            tract_data::knobs::KnobScope::for_tests([("TRACT_WISDOM_DIR", "/usr")]).unwrap();
        scope.enter(|| assert_eq!(cache_dir(), Err(LoadError::Untrusted)));
    }

    #[test]
    fn load_store_clear_are_visible_in_this_process() {
        let root = dir();
        scoped(&root, || {
            let id = host_id();
            assert!(load(&id).unwrap().is_none());
            let off = tract_data::knobs::KnobScope::for_tests([("TRACT_DISABLE_WISDOM", "true")])
                .unwrap();
            off.enter(|| {
                assert!(!enabled());
                store(&id, EPOCH_ZERO, &[hot("executor.rayon.4", 12.0)], Duration::from_secs(2))
                    .unwrap();
            });
            let loaded = load(&id).unwrap().unwrap();
            assert_eq!(loaded.epoch, EPOCH_ZERO);
            assert_eq!(loaded.measure("executor.rayon.4", "launch_ns.hot"), Some(12.0));
            let cleared = clear(&id, Duration::from_secs(2)).unwrap();
            assert_ne!(cleared, EPOCH_ZERO);
            let empty = load(&id).unwrap().unwrap();
            assert_eq!(empty.epoch, cleared);
            assert!(empty.measure("executor.rayon.4", "launch_ns.hot").is_none());
            assert_eq!(
                store(&id, EPOCH_ZERO, &[hot("executor.rayon.1", 1.0)], Duration::from_secs(2)),
                Err(StoreError::Cleared)
            );
            store(&id, &cleared, &[hot("executor.rayon.1", 3.0)], Duration::from_secs(2)).unwrap();
            assert_eq!(
                load(&id).unwrap().unwrap().measure("executor.rayon.1", "launch_ns.hot"),
                Some(3.0)
            );
            assert!(root.join(format!("wisdom-{}.txt.lock", id.fingerprint())).exists());
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_failed_replace_leaves_the_previous_file() {
        let root = dir();
        scoped(&root, || {
            let id = host_id();
            store(&id, EPOCH_ZERO, &[hot("executor.rayon.4", 12.0)], Duration::from_secs(2))
                .unwrap();
            FAIL_BEFORE_RENAME.with(|flag| flag.set(true));
            let err =
                store(&id, EPOCH_ZERO, &[hot("executor.rayon.4", 99.0)], Duration::from_secs(2));
            assert_eq!(err, Err(StoreError::Io));
            assert_eq!(
                load(&id).unwrap().unwrap().measure("executor.rayon.4", "launch_ns.hot"),
                Some(12.0)
            );
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_held_lock_returns_busy_and_the_lock_file_stays() {
        let root = dir();
        scoped(&root, || {
            let id = host_id();
            let path = cache_file(&id).unwrap();
            let lock_path = super::lock_path(&path);
            let held = Lock::acquire(&lock_path, Duration::from_secs(1)).unwrap();
            let err =
                store(&id, EPOCH_ZERO, &[hot("executor.rayon.4", 1.0)], Duration::from_millis(30));
            assert_eq!(err, Err(StoreError::Busy));
            drop(held);
            store(&id, EPOCH_ZERO, &[hot("executor.rayon.4", 1.0)], Duration::from_secs(2))
                .unwrap();
            assert!(lock_path.exists());
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_fifo_directory_and_oversize_files_are_distinct() {
        let root = dir();
        scoped(&root, || {
            let id = host_id();
            let path = cache_file(&id).unwrap();
            std::os::unix::fs::symlink("/etc/hosts", &path).unwrap();
            assert_eq!(load(&id), Err(LoadError::Symlink));
            std::fs::remove_file(&path).unwrap();
            std::fs::create_dir(&path).unwrap();
            assert_eq!(load(&id), Err(LoadError::NotRegular));
            std::fs::remove_dir(&path).unwrap();
            let fifo = path.clone();
            assert!(std::process::Command::new("mkfifo").arg(&fifo).status().unwrap().success());
            assert_eq!(load(&id), Err(LoadError::Fifo));
            std::fs::remove_file(&path).unwrap();
            std::fs::write(&path, vec![b'x'; MAX_BYTES + 1]).unwrap();
            assert_eq!(load(&id), Err(LoadError::TooLarge));
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn concurrent_readers_see_whole_files_only() {
        let root = dir();
        scoped(&root, || {
            let id = host_id();
            store(&id, EPOCH_ZERO, &[hot("executor.rayon.4", 10.0)], Duration::from_secs(2))
                .unwrap();
            let stop = Arc::new(AtomicBool::new(false));
            let flag = stop.clone();
            let root = root.clone();
            let reader = std::thread::spawn(move || {
                scoped(&root, || {
                    let id = host_id();
                    while !flag.load(Ordering::Relaxed) {
                        match load(&id) {
                            Ok(Some(doc)) => {
                                let value = doc.measure("executor.rayon.4", "launch_ns.hot");
                                assert!(value == Some(10.0) || value == Some(20.0));
                            }
                            Ok(None) => panic!("file disappeared"),
                            Err(err) => panic!("partial read: {err}"),
                        }
                    }
                });
            });
            for value in [20.0, 10.0, 20.0, 10.0] {
                store(&id, EPOCH_ZERO, &[hot("executor.rayon.4", value)], Duration::from_secs(2))
                    .unwrap();
            }
            stop.store(true, Ordering::Relaxed);
            reader.join().unwrap();
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn two_processes_merge_sections_and_a_clear_is_visible() {
        let root = dir();
        let epoch = EPOCH_ZERO.to_string();
        spawn(&root, "store", "executor.rayon.1", &epoch);
        spawn(&root, "store", "executor.rayon.2", &epoch);
        scoped(&root, || {
            let loaded = load(&host_id()).unwrap().unwrap();
            assert_eq!(loaded.measure("executor.rayon.1", "launch_ns.hot"), Some(11.0));
            assert_eq!(loaded.measure("executor.rayon.2", "launch_ns.hot"), Some(11.0));
        });
        spawn(&root, "clear", "executor.rayon.1", &epoch);
        scoped(&root, || {
            let loaded = load(&host_id()).unwrap().unwrap();
            assert!(loaded.measure("executor.rayon.1", "launch_ns.hot").is_none());
            assert_ne!(loaded.epoch, EPOCH_ZERO);
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    fn spawn(root: &Path, op: &str, section: &str, epoch: &str) {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["wisdom::file::tests::wisdom_ipc_child", "--exact"])
            .env("TRACT_WISDOM_DIR", root)
            .env("TRACT_WISDOM_IPC_OP", op)
            .env("TRACT_WISDOM_IPC_SECTION", section)
            .env("TRACT_WISDOM_IPC_EPOCH", epoch)
            .status()
            .unwrap();
        assert!(status.success(), "{op} child failed: {status}");
    }

    #[test]
    fn wisdom_ipc_child() {
        let Ok(op) = std::env::var("TRACT_WISDOM_IPC_OP") else { return };
        let root = PathBuf::from(std::env::var("TRACT_WISDOM_DIR").unwrap());
        let section = std::env::var("TRACT_WISDOM_IPC_SECTION").unwrap_or_default();
        let epoch =
            std::env::var("TRACT_WISDOM_IPC_EPOCH").unwrap_or_else(|_| EPOCH_ZERO.to_string());
        scoped(&root, || {
            let id = host_id();
            let result = if op == "clear" {
                clear(&id, Duration::from_secs(5)).map(|_| ())
            } else {
                store(&id, &epoch, &[hot(&section, 11.0)], Duration::from_secs(5))
            };
            std::process::exit(if result.is_ok() { 0 } else { 2 });
        });
    }

    #[test]
    fn two_threads_merge_distinct_sections_from_one_epoch() {
        let root = dir();
        let barrier = Arc::new(Barrier::new(2));
        let mut joins = Vec::new();
        for name in ["executor.spin.4.spin_us.500", "executor.spin.4.spin_us.0"] {
            let root = root.clone();
            let barrier = barrier.clone();
            joins.push(std::thread::spawn(move || {
                scoped(&root, || {
                    barrier.wait();
                    store(&host_id(), EPOCH_ZERO, &[hot(name, 7.0)], Duration::from_secs(5))
                        .unwrap();
                });
            }));
        }
        for join in joins {
            join.join().unwrap();
        }
        scoped(&root, || {
            let loaded = load(&host_id()).unwrap().unwrap();
            assert_eq!(loaded.measure("executor.spin.4.spin_us.500", "launch_ns.hot"), Some(7.0));
            assert_eq!(loaded.measure("executor.spin.4.spin_us.0", "launch_ns.hot"), Some(7.0));
        });
        let _ = std::fs::remove_dir_all(&root);
    }
}
