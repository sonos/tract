use tract::prelude::*;

#[test]
fn run_options_knobs_are_checked_and_scoped_to_prepare() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    std::fs::write(
        dir.path().join("graph.nnef"),
        "version 1.0;\nextension tract_symbol T;\ngraph arithmetic(x) -> (y) {\n x = external<scalar>(shape = [T]);\n squared = mul(x, x);\n y = add(squared, x);\n}\n",
    )?;
    let model = tract::nnef()?.load(dir.path())?;
    let runtime = tract::runtime_for_name("default")?;
    for (name, value) in [
        ("TRACT_NO_SUCH_KNOB", "1"),
        ("TRACT_KEPT_PACK_BYTES", "0"),
        ("TRACT_EAGER_WEIGHT_MAX_BYTES", "0"),
        ("TRACT_DISABLE_DIRECT_SPATIAL", "maybe"),
    ] {
        assert!(
            runtime
                .prepare_with_options(model.clone(), RunOptions::new().knob(name, value))
                .is_err(),
            "{name}={value} should be refused"
        );
    }
    let runnable = runtime
        .prepare_with_options(model, r#"{"knobs":{"TRACT_DISABLE_DIRECT_SPATIAL":"true"}}"#)?;
    let input = Tensor::from_slice(&[3], &[0.5f32; 3])?;
    assert_eq!(runnable.run([input])?[0], Tensor::from_slice(&[3], &[0.75f32; 3])?);
    Ok(())
}

#[test]
fn global_knobs_are_checked_and_set_once() -> anyhow::Result<()> {
    let default = (64usize << 20).to_string();
    tract::set_global_knob("TRACT_KEPT_PACK_BYTES", &default)?;
    tract::set_global_knob("TRACT_KEPT_PACK_BYTES", &default)?;
    assert!(tract::set_global_knob("TRACT_KEPT_PACK_BYTES", "1").is_err());
    assert!(tract::set_global_knob("TRACT_KEPT_PACK_BYTES", "many").is_err());
    assert!(tract::set_global_knob("TRACT_NO_SUCH_KNOB", "1").is_err());
    Ok(())
}

#[test]
fn a_deployment_config_wins_over_global_knobs() -> anyhow::Result<()> {
    tract::set_global_knob("TRACT_AVGPOOL_SEPARABLE", "true")?;
    tract_data::knobs::set_config_global("TRACT_AVGPOOL_SEPARABLE", "false")?;
    let listed = tract_data::knobs::list();
    let line = listed.lines().find(|l| l.starts_with("TRACT_AVGPOOL_SEPARABLE ")).unwrap();
    assert!(line.starts_with("TRACT_AVGPOOL_SEPARABLE = false") && line.contains("from config"));
    Ok(())
}

#[cfg(all(target_vendor = "apple", feature = "metal"))]
#[test]
fn metal_coverage_is_checked_in_the_prepare_scope() -> anyhow::Result<()> {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../harness/nnef-test-cases/metal-coverage");
    let runtime = tract::runtime_for_name("metal")?;
    let strict = RunOptions::new().knob("TRACT_METAL_DISALLOW_MID_GRAPH_READBACKS", "true");
    for name in ["covered", "host-prologue"] {
        let model = tract::nnef()?.load(fixtures.join(name))?;
        runtime.prepare_with_options(model, strict.clone())?;
    }
    let fallback = tract::nnef()?.load(fixtures.join("fallback"))?;
    let error = runtime.prepare_with_options(fallback.clone(), strict).unwrap_err();
    let message = format!("{error:#}");
    assert!(message.contains("mid-graph device-to-host synchronization"), "{message}");
    assert!(message.contains("IsNan"), "{message}");
    runtime.prepare(fallback.clone())?;
    runtime.prepare_with_options(
        fallback,
        RunOptions::new().knob("TRACT_METAL_DISALLOW_MID_GRAPH_READBACKS", "false"),
    )?;
    Ok(())
}
