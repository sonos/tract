use tract::prelude::*;

#[test]
fn bool_bytes_read_as_zero_or_one() -> anyhow::Result<()> {
    let tensor = Tensor::from_bytes(DatumType::Bool, &[3], &[0, 2, 0xff])?;
    assert_eq!(tensor.as_bytes()?.2, &[0, 1, 1]);
    Ok(())
}

#[test]
fn oversized_shape_is_an_error() {
    assert!(Tensor::from_bytes(DatumType::F32, &[usize::MAX, 2], &[]).is_err());
}
