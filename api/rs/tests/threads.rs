use tract::prelude::*;

#[test]
fn threads_do_not_change_the_result() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    std::fs::write(
        dir.path().join("graph.nnef"),
        "version 1.0;\ngraph product(a, b) -> (y) {\n a = external<scalar>(shape = [256, 256]);\n b = external<scalar>(shape = [256, 256]);\n y = matmul(a, b);\n}\n",
    )?;
    let model = tract::nnef()?.load(dir.path())?;
    let runtime = tract::runtime_for_name("default")?;
    let prepare =
        |threads| runtime.prepare_with_options(model.clone(), RunOptions::new().threads(threads));
    assert!(prepare(0).is_err());
    assert_eq!(prepare(4).is_ok(), cfg!(feature = "multithread"));

    let values: Vec<f32> = (0..256 * 256).map(|i| (i % 7) as f32).collect();
    let input = Tensor::from_slice(&[256, 256], &values)?;
    let run = |threads| prepare(threads)?.run([input.clone(), input.clone()]);
    let single = run(1)?;
    if cfg!(feature = "multithread") {
        assert_eq!(run(4)?[0], single[0]);
    }
    Ok(())
}
