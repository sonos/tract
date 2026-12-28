use tract_nnef::internal::*;
use tract_nnef::tract_core::tract_linalg::MmmDispatch;
use tract_nnef::tract_core::tract_linalg::mmm::AsInputValue;
use tract_nnef::tract_core::tract_linalg::mmm::FusedSpec;
use tract_nnef::tract_core::tract_linalg::mmm::MMMInputValue;
use tract_nnef::tract_core::tract_linalg::mmm::MatMatMul;
use tract_nnef::tract_core::tract_linalg::mmm::Query;
use tract_nnef::tract_core::tract_linalg::pack::PackedFormat;

/// An f32 matrix product by a linalg kernel that reads both operands plainly packed, without a
/// panel extractor: callers pack them in [`Self::a_format`] and [`Self::b_format`].
#[derive(Clone, Debug)]
pub(super) struct PackedProduct {
    mmm: Box<dyn MatMatMul>,
    packing: usize,
    a_format: PackedFormat,
    b_format: PackedFormat,
}

impl PackedProduct {
    /// The preferred kernel for an inner dimension of `k` and `n` columns, `None` when the host has
    /// no such kernel.
    pub(super) fn pick(k: usize, n: usize) -> Option<Self> {
        let mut query = Query::plain(f32::datum_type(), None, Some(k), Some(n));
        query.allow_extractor = false;
        let (mmm, packing, _extractor) = MmmDispatch::native().pick(&query)?;
        let (a, b) = &mmm.packings()[packing];
        let a_format = a.downcast_ref::<PackedFormat>()?.clone();
        let b_format = b.downcast_ref::<PackedFormat>()?.clone();
        Some(Self { mmm, packing, a_format, b_format })
    }

    pub(super) fn a_format(&self) -> &PackedFormat {
        &self.a_format
    }

    pub(super) fn b_format(&self) -> &PackedFormat {
        &self.b_format
    }

    /// The `[m, n]` product of `a`, an `[m, k]` matrix, by `b`, a `[k, n]` one. Their panels must
    /// be whole panels of the format they declare.
    pub(super) fn run(&self, a: &dyn MMMInputValue, b: &dyn MMMInputValue) -> TractResult<Tensor> {
        ensure!(
            a.format().dyn_eq(&self.a_format) && b.format().dyn_eq(&self.b_format),
            "Operands packed as {} and {} for a product of {} by {}",
            a.format(),
            b.format(),
            self.a_format,
            self.b_format
        );
        ensure!(a.k() == b.k(), "Product of inner dimensions {} and {}", a.k(), b.k());
        let (m, n) = (a.mn(), b.mn());
        let mut c = Tensor::zero::<f32>(&[m, n])?;
        // SAFETY: the kernel was picked for this host, the operands declare the formats it reads,
        // and `c` holds the `m` rows and `n` columns it writes.
        unsafe {
            let store = self.mmm.c_view(Some(0), Some(1)).wrap(&mut c.view_mut());
            let product = FusedSpec::AddMatMul {
                a: AsInputValue::Borrowed(a),
                b: AsInputValue::Borrowed(b),
                packing: self.packing,
            };
            self.mmm.run(m, n, &[product, FusedSpec::Store(store)])?;
        }
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_of_packed_operands() -> TractResult<()> {
        let Some(product) = PackedProduct::pick(3, 2) else { return Ok(()) };
        let a = tensor2(&[[1f32, 2., 3.], [4., 5., 6.]]);
        let b = tensor2(&[[1f32, 0.], [0., 1.], [2., -1.]]);
        let packed_a = product.a_format().pack_tensor(&a, 1, 0)?;
        let packed_b = product.b_format().pack_tensor(&b, 0, 1)?;
        product
            .run(&*packed_a, &*packed_b)?
            .close_enough(&tensor2(&[[7f32, -1.], [16., -1.]]), Approximation::Approximate)?;

        let none = product.a_format().pack_tensor(&Tensor::zero::<f32>(&[0, 3])?, 1, 0)?;
        assert_eq!(product.run(&*none, &*packed_b)?.shape(), &[0, 2]);
        let shorter = product.b_format().pack_tensor(&a, 0, 1)?;
        assert!(product.run(&*packed_a, &*shorter).is_err());
        let foreign = PackedFormat::new(f32::datum_type(), product.b_format().r + 1, 4);
        assert!(product.run(&*packed_a, &*foreign.pack_tensor(&b, 0, 1)?).is_err());
        Ok(())
    }
}
