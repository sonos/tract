use tract::prelude::*;

#[test]
fn float_precision_refuses_non_float_types() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    std::fs::write(
        dir.path().join("graph.nnef"),
        "version 1.0;\ngraph id(x) -> (y) {\n x = external<scalar>(shape = [4]);\n y = copy(x);\n}\n",
    )?;
    let mut model = tract::nnef()?.load(dir.path())?;
    assert!(model.transform(FloatPrecision::new(DatumType::I32, DatumType::F16)).is_err());
    Ok(())
}
