use tract::prelude::*;

#[test]
fn external_weights_are_read_when_needed() -> anyhow::Result<()> {
    let case = concat!(env!("CARGO_MANIFEST_DIR"), "/../../harness/onnx-test-cases/external-data");
    let dir = tempfile::tempdir()?;
    for file in ["model.onnx", "weights.bin"] {
        std::fs::copy(format!("{case}/{file}"), dir.path().join(file))?;
    }
    let load = |lazy| {
        let options = OnnxOptions::new().lazy_external_data(lazy);
        tract::onnx()?.load_with_options(dir.path().join("model.onnx"), options)?.into_model()
    };
    let input = Tensor::from_slice(&[1, 129], &[1f32; 129])?;
    let expected = load(false)?.into_runnable()?.run([input.clone()])?;
    assert_eq!(load(true)?.into_runnable()?.run([input.clone()])?[0], expected[0]);

    let (eager, lazy) = (load(false)?, load(true)?);
    std::fs::remove_file(dir.path().join("weights.bin"))?;
    assert_eq!(eager.into_runnable()?.run([input.clone()])?[0], expected[0]);
    assert!(lazy.into_runnable().and_then(|m| m.run([input])).is_err());
    Ok(())
}
