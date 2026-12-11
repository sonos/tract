use infra::Test;
use infra::TestResult;
use infra::TestSuite;
use proptest::collection::vec;
use proptest::prelude::*;
use tract_core::internal::*;
use tract_core::ndarray::ArrayD;
use tract_core::ndarray::Dimension;
use tract_transformers::ops::gdn_recurrent::GatedDeltaNetRecurrent;

/// query/key `[b, S, hk, w]`, value `[b, S, hv, w]`, log_decay/beta `[b, S, hv]`,
/// state `[b, hv, w, w]`; query, key, value and beta in `dt`, log_decay and state each in
/// `dt` or f32.
#[derive(Debug, Clone)]
pub struct GdnRecurrentProblem {
    dt: DatumType,
    log_decay_dt: DatumType,
    state_dt: DatumType,
    /// The op applies the beta sigmoid itself; that form has no NNEF serialization.
    pub sigmoid_beta: bool,
    query: ArrayD<f32>,
    key: ArrayD<f32>,
    value: ArrayD<f32>,
    log_decay: ArrayD<f32>,
    beta: ArrayD<f32>,
    state: ArrayD<f32>,
}

fn values(shape: &[usize], range: std::ops::RangeInclusive<i8>) -> BoxedStrategy<ArrayD<f32>> {
    let shape = shape.to_vec();
    let len = shape.iter().product::<usize>();
    vec(range.prop_map(|i| i as f32 / 8.0), len..=len)
        .prop_map(move |v| ArrayD::from_shape_vec(shape.clone(), v).unwrap())
        .boxed()
}

#[derive(Debug, Clone, Default)]
pub struct GdnRecurrentParams {
    pub dt: Option<DatumType>,
}

impl Arbitrary for GdnRecurrentProblem {
    type Parameters = GdnRecurrentParams;
    type Strategy = BoxedStrategy<Self>;

    fn arbitrary_with(params: Self::Parameters) -> Self::Strategy {
        let dt = params.dt.unwrap_or(DatumType::F32);
        (1usize..3, 1usize..5, 1usize..3, 1usize..3, 1usize..40, any::<[bool; 3]>())
            .prop_flat_map(move |(batch, s_len, k_heads, groups, width, flags)| {
                let heads = k_heads * groups;
                // Metal's folded sigmoid runs in the beta type, as the unfused graph would.
                let sigmoid_beta = flags[0] && dt == DatumType::F32;
                let beta_range = if sigmoid_beta { -32..=32 } else { 0..=8 };
                (
                    values(&[batch, s_len, k_heads, width], -8..=8),
                    values(&[batch, s_len, k_heads, width], -8..=8),
                    values(&[batch, s_len, heads, width], -8..=8),
                    values(&[batch, s_len, heads], -16..=0),
                    values(&[batch, s_len, heads], beta_range),
                    values(&[batch, heads, width, width], -8..=8),
                    Just([sigmoid_beta, flags[1], flags[2]]),
                )
            })
            .prop_map(move |(query, key, value, log_decay, beta, state, flags)| Self {
                dt,
                log_decay_dt: if flags[1] { DatumType::F32 } else { dt },
                state_dt: if flags[2] { DatumType::F32 } else { dt },
                sigmoid_beta: flags[0],
                query,
                key,
                value,
                log_decay,
                beta,
                state,
            })
            .boxed()
    }
}

impl GdnRecurrentProblem {
    /// Deterministic values for the given dims: q/k/v/state in [-1, 1], log_decay in
    /// [-2, 0], beta in [0, 1].
    #[allow(clippy::too_many_arguments)]
    pub fn sized(
        dt: DatumType,
        log_decay_dt: DatumType,
        state_dt: DatumType,
        batch: usize,
        s_len: usize,
        k_heads: usize,
        heads: usize,
        width: usize,
    ) -> Self {
        let fill = |shape: &[usize], seed: u64, scale: f32, offset: f32| {
            ArrayD::from_shape_fn(shape, |ix| {
                let i = ix.slice().iter().fold(seed, |acc, &v| acc * 31 + v as u64);
                let unit = (i.wrapping_mul(2654435761) % 1000) as f32 / 1000.0;
                unit * scale + offset
            })
        };
        Self {
            dt,
            log_decay_dt,
            state_dt,
            sigmoid_beta: false,
            query: fill(&[batch, s_len, k_heads, width], 1, 2.0, -1.0),
            key: fill(&[batch, s_len, k_heads, width], 2, 2.0, -1.0),
            value: fill(&[batch, s_len, heads, width], 3, 2.0, -1.0),
            log_decay: fill(&[batch, s_len, heads], 4, 2.0, -2.0),
            beta: fill(&[batch, s_len, heads], 5, 1.0, 0.0),
            state: fill(&[batch, heads, width, width], 6, 2.0, -1.0),
        }
    }

    pub fn with_sigmoid_beta(self) -> Self {
        Self { sigmoid_beta: true, beta: self.beta.mapv(|b| b * 8.0 - 4.0), ..self }
    }

    fn inputs(&self) -> TractResult<TVec<Tensor>> {
        let dts =
            [self.dt, self.dt, self.dt, self.log_decay_dt, self.dt, self.state_dt].into_iter();
        [&self.query, &self.key, &self.value, &self.log_decay, &self.beta, &self.state]
            .into_iter()
            .zip(dts)
            .map(|(a, dt)| Ok(a.clone().into_tensor().cast_to_dt(dt)?.into_owned()))
            .collect()
    }

    fn tract(&self) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let wires = ["query", "key", "value", "log_decay", "beta", "initial_state"]
            .iter()
            .zip(self.inputs()?)
            .map(|(name, t)| model.add_source(*name, TypedFact::shape_and_dt_of(&t)))
            .collect::<TractResult<TVec<_>>>()?;
        let op = GatedDeltaNetRecurrent { sigmoid_beta: self.sigmoid_beta, ..Default::default() };
        let outputs = model.wire_node("gdn", op, &wires)?;
        model.select_output_outlets(&outputs)?;
        Ok(model)
    }

    /// The gated delta rule over the inputs as rounded to their datum types, in f32.
    fn reference(&self) -> TractResult<(Tensor, Tensor)> {
        let rounded = self
            .inputs()?
            .into_iter()
            .map(|t| t.cast_to::<f32>()?.into_owned().into_plain_array::<f32>())
            .collect::<TractResult<Vec<_>>>()?;
        let [q, k, v, g, beta, s0] = &rounded[..] else { unreachable!() };
        let &[batch, s_len, k_heads, width] = q.shape() else { unreachable!() };
        let heads = v.shape()[2];
        let groups = heads / k_heads;
        let mut state = s0.clone();
        let mut output = ArrayD::<f32>::zeros(v.shape());
        let l2 = |x: Vec<f32>| {
            let inv = 1.0 / (x.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            x.into_iter().map(|x| x * inv).collect::<Vec<_>>()
        };
        for b in 0..batch {
            for t in 0..s_len {
                for h in 0..heads {
                    let kh = h / groups;
                    let qn = l2((0..width).map(|i| q[[b, t, kh, i]]).collect());
                    let kn = l2((0..width).map(|i| k[[b, t, kh, i]]).collect());
                    let decay = g[[b, t, h]].exp();
                    let mut bt = beta[[b, t, h]];
                    if self.sigmoid_beta {
                        bt = 1.0 / (1.0 + (-bt).exp());
                    }
                    for col in 0..width {
                        for row in 0..width {
                            state[[b, h, row, col]] *= decay;
                        }
                        let kv: f32 = (0..width).map(|r| kn[r] * state[[b, h, r, col]]).sum();
                        let delta = (v[[b, t, h, col]] - kv) * bt;
                        for row in 0..width {
                            state[[b, h, row, col]] += kn[row] * delta;
                        }
                        let out: f32 = (0..width).map(|r| qn[r] * state[[b, h, r, col]]).sum();
                        output[[b, t, h, col]] = out / (width as f32).sqrt();
                    }
                }
            }
        }
        Ok((
            output.into_tensor().cast_to_dt(self.dt)?.into_owned(),
            state.into_tensor().cast_to_dt(self.state_dt)?.into_owned(),
        ))
    }
}

impl Test for GdnRecurrentProblem {
    fn run_with_approx(
        &self,
        id: &str,
        runtime: &dyn Runtime,
        approx: Approximation,
    ) -> TestResult {
        let (output_ref, state_ref) = self.reference()?;
        let mut model = self.tract()?;
        model.properties.insert("tract-rt-test.id".to_string(), rctensor0(id.to_string()));
        let inputs = self.inputs()?.into_iter().map(|t| t.into_tvalue()).collect();
        let outputs = runtime.prepare(model)?.run(inputs)?;
        outputs[0].clone().into_tensor().close_enough(&output_ref, approx)?;
        outputs[1].clone().into_tensor().close_enough(&state_ref, approx)
    }
}

pub fn suite() -> TractResult<TestSuite> {
    use DatumType::*;
    let mut suite = TestSuite::default();
    for (dt, name) in [(F32, "proptest_f32"), (F16, "proptest_f16")] {
        suite.add_arbitrary::<GdnRecurrentProblem>(name, GdnRecurrentParams { dt: Some(dt) });
    }
    let qwen = |dt, ld, st, s_len| GdnRecurrentProblem::sized(dt, ld, st, 1, s_len, 2, 4, 128);
    suite.add_test("qwen_decode_f16", qwen(F16, F32, F32, 1));
    suite.add_test("qwen_prefill_f16", qwen(F16, F32, F32, 70));
    suite.add_test("qwen_prefill_state_f16", qwen(F16, F16, F16, 70));
    suite.add_test("qwen_prefill_f32", qwen(F32, F32, F32, 70));
    suite.add_test("qwen_prefill_sigmoid_beta_f32", qwen(F32, F32, F32, 9).with_sigmoid_beta());
    suite.add_test("batch_2_gqa", GdnRecurrentProblem::sized(F32, F32, F32, 2, 5, 2, 6, 64));
    suite.add_test("width_100", GdnRecurrentProblem::sized(F32, F32, F32, 1, 3, 1, 2, 100));
    suite.add_test("width_256_f32", GdnRecurrentProblem::sized(F32, F32, F32, 1, 3, 1, 2, 256));
    suite.add_test("width_256_f16", GdnRecurrentProblem::sized(F16, F32, F32, 1, 3, 1, 2, 256));
    Ok(suite)
}
