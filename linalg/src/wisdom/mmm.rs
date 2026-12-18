//! Matmul kernel names stored for one pinned shape and one executor width.
//!
//! A missing file, a disabled runtime, an unpinned dim, or a width that was not
//! stored leaves the compiled pick. A stored name that this query cannot run
//! does the same.

use tract_data::prelude::DatumType;

use super::enabled;
use super::file::load;
use super::format::mmm_section_name;
use super::identity::MachineId;
use crate::WeightType;
use crate::mmm::Query;
use crate::mmm::Suitable;
use crate::multithread::current_executor_threads;

pub(crate) fn preferred_index(
    accumulator: DatumType,
    query: &Query,
    suitable: &[Suitable],
) -> Option<usize> {
    let name = stored_kernel(accumulator, query)?;
    crate::mmm::suitable_named(suitable, &name)
}

fn stored_kernel(accumulator: DatumType, query: &Query) -> Option<String> {
    if !enabled() {
        return None;
    }
    let datum = plain_datum(accumulator, query)?;
    let (Some(m), Some(k), Some(n)) = (query.m, query.k, query.n) else {
        return None;
    };
    let threads = current_executor_threads();
    let section = mmm_section_name(datum, m, k, n, threads)?;
    let id = MachineId::detect().ok()?;
    let doc = match load(&id) {
        Ok(doc) => doc?,
        Err(err) => {
            log::debug!("wisdom file was not used: {err}");
            return None;
        }
    };
    doc.text(&section, "kernel").map(str::to_string)
}

fn plain_datum(accumulator: DatumType, query: &Query) -> Option<&'static str> {
    let datum = match accumulator {
        DatumType::F32 => "f32",
        DatumType::F16 => "f16",
        DatumType::I32 => "i32",
        _ => return None,
    };
    let operand = if accumulator == DatumType::I32 { DatumType::I8 } else { accumulator };
    if query.activation != operand {
        return None;
    }
    match &query.weight {
        WeightType::Plain(weight) if *weight == operand => Some(datum),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use tract_data::knobs::KnobScope;
    use tract_data::prelude::DatumType;

    use super::super::file::store;
    use super::super::format::EPOCH_ZERO;
    use super::super::format::SectionUpdate;
    use super::super::identity::MachineId;
    use crate::mmm::Query;

    fn pick(m: usize, k: usize, n: usize) -> Option<String> {
        crate::MmmDispatch::native()
            .preferred_kernel(DatumType::F32, Some(m), Some(k), Some(n))
            .map(|mmm| mmm.name().to_string())
    }

    fn suitable(m: usize, k: usize, n: usize, name: &str) -> bool {
        let query = Query::plain(DatumType::F32, Some(m), Some(k), Some(n));
        let suitable = crate::MmmDispatch::native().suitable(&query);
        crate::mmm::suitable_named(&suitable, name).is_some()
    }

    fn write_kernel(datum: &str, m: usize, k: usize, n: usize, threads: usize, kernel: &str) {
        let id = MachineId::detect().expect("host");
        let existing = super::super::file::load(&id).unwrap();
        let epoch = existing.map(|doc| doc.epoch).unwrap_or_else(|| EPOCH_ZERO.to_string());
        let name = super::super::format::mmm_section_name(datum, m, k, n, threads).unwrap();
        store(
            &id,
            &epoch,
            &[SectionUpdate {
                name,
                rejected: false,
                spread: None,
                values: Vec::new(),
                texts: vec![("kernel".to_string(), kernel.to_string())],
            }],
            Duration::from_millis(500),
        )
        .unwrap();
    }

    fn temp_dir() -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "tract-wisdom-mmm-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn scoped<T>(values: &[(&str, &str)], body: impl FnOnce() -> T) -> T {
        let scope = KnobScope::for_tests(values.iter().copied()).unwrap();
        scope.enter(body)
    }

    #[test]
    fn a_stored_kernel_wins_only_for_its_shape_and_width() {
        let root = temp_dir();
        scoped(&[("TRACT_WISDOM_DIR", root.to_str().unwrap())], || {
            let stock = pick(12544, 16, 96).expect("compiled pick");
            let other = pick(12544, 32, 32).expect("compiled pick");
            let narrow = pick(12544, 32, 16).expect("compiled pick");
            write_kernel("f32", 12544, 16, 96, 1, "apple_amx_mmm_f32_32x32");
            if suitable(12544, 16, 96, "apple_amx_mmm_f32_32x32") {
                assert_eq!(pick(12544, 16, 96).as_deref(), Some("apple_amx_mmm_f32_32x32"));
            } else {
                assert_eq!(pick(12544, 16, 96).as_deref(), Some(stock.as_str()));
            }
            assert_eq!(pick(12544, 32, 32).as_deref(), Some(other.as_str()));
            write_kernel("f32", 12544, 32, 16, 1, "not_a_real_kernel");
            assert_eq!(pick(12544, 32, 16).as_deref(), Some(narrow.as_str()));
        });
        let compiled = {
            let empty = temp_dir();
            let compiled_pick = scoped(&[("TRACT_WISDOM_DIR", empty.to_str().unwrap())], || {
                pick(12544, 16, 96).expect("compiled pick")
            });
            let _ = std::fs::remove_dir_all(&empty);
            compiled_pick
        };
        scoped(
            &[("TRACT_WISDOM_DIR", root.to_str().unwrap()), ("TRACT_DISABLE_WISDOM", "true")],
            || {
                assert_eq!(pick(12544, 16, 96).as_deref(), Some(compiled.as_str()));
            },
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "multithread-mm")]
    #[test]
    fn a_missing_width_is_not_taken_from_another_width() {
        let root = temp_dir();
        scoped(&[("TRACT_WISDOM_DIR", root.to_str().unwrap())], || {
            let one = pick(12544, 16, 96).expect("compiled pick");
            write_kernel("f32", 12544, 16, 96, 4, "apple_amx_mmm_f32_32x32");
            assert_eq!(pick(12544, 16, 96).as_deref(), Some(one.as_str()));
            let executor = crate::multithread::Executor::multithread(4);
            crate::multithread::multithread_tract_scope(executor, || {
                if suitable(12544, 16, 96, "apple_amx_mmm_f32_32x32") {
                    assert_eq!(pick(12544, 16, 96).as_deref(), Some("apple_amx_mmm_f32_32x32"));
                } else {
                    assert_eq!(pick(12544, 16, 96).as_deref(), Some(one.as_str()));
                }
            });
            let executor = crate::multithread::Executor::multithread(10);
            crate::multithread::multithread_tract_scope(executor, || {
                assert_eq!(pick(12544, 16, 96).as_deref(), Some(one.as_str()));
            });
        });
        let _ = std::fs::remove_dir_all(&root);
    }
}
