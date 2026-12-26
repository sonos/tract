use tract::prelude::*;

#[test]
fn outputs_have_the_names_the_model_declares() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    std::fs::write(
        dir.path().join("graph.nnef"),
        "version 1.0;\ngraph sum(x) -> (total) {\n x = external<scalar>(shape = [4]);\n total = add(mul(x, x), x);\n}\n",
    )?;
    let nnef = tract::nnef()?;
    let model = nnef.load(dir.path())?;
    assert_eq!(model.output_name(0)?, "total");
    let tar = dir.path().join("model.tar");
    nnef.write_model_to_tar(&tar, &model)?;
    assert_eq!(nnef.load(&tar)?.output_name(0)?, "total");
    Ok(())
}

#[test]
fn out_of_range_io_indices_are_errors() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    std::fs::write(
        dir.path().join("graph.nnef"),
        "version 1.0;\ngraph id(x) -> (y) {\n x = external<scalar>(shape = [4]);\n y = copy(x);\n}\n",
    )?;
    let model = tract::nnef()?.load(dir.path())?;
    assert!(model.input_name(1).is_err());
    assert!(model.output_name(1).is_err());
    assert!(model.input_fact(1).is_err());
    assert!(model.output_fact(1).is_err());
    Ok(())
}
