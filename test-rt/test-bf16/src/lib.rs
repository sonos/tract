#![cfg(test)]

#[path = "../suite.rs"]
mod suite;

mod run_as_bf16 {
    use super::*;
    use tract_core::internal::*;
    use tract_core::model::translator::Translate;

    #[derive(Debug)]
    struct RunAsBF16;

    impl Runtime for RunAsBF16 {
        fn name(&self) -> StaticName {
            "run_as_bf16".into()
        }

        fn prepare_with_options(
            &self,
            model: TypedModel,
            options: &RunOptions,
        ) -> TractResult<Box<dyn Runnable>> {
            let outputs_dt =
                model.outputs.iter().map(|o| model.outlet_fact(*o).unwrap().datum_type).collect();
            let tr =
                tract_core::floats::FloatPrecisionTranslator::new(DatumType::F32, DatumType::BF16);
            let model = tr.translate_model(&model)?;
            Ok(Box::new(RunnableAsBF16(
                model.into_optimized()?.into_runnable_with_options(options)?,
                outputs_dt,
            )))
        }

        fn check(&self) -> TractResult<()> {
            Ok(())
        }
    }

    #[derive(Debug)]
    pub struct RunnableAsBF16(pub Arc<TypedRunnableModel>, pub TVec<DatumType>);

    impl Runnable for RunnableAsBF16 {
        fn spawn(&self) -> TractResult<Box<dyn State>> {
            Ok(Box::new(StateAsBF16(self.0.spawn()?, self.1.clone())))
        }

        fn input_count(&self) -> usize {
            self.0.input_count()
        }

        fn output_count(&self) -> usize {
            self.0.output_count()
        }

        fn typed_model(&self) -> Option<&Arc<TypedModel>> {
            self.0.typed_model()
        }

        fn typed_plan(&self) -> Option<&Arc<TypedSimplePlan>> {
            self.0.typed_plan()
        }
    }

    #[derive(Clone, Debug)]
    struct StateAsBF16(TypedSimpleState, TVec<DatumType>);

    impl State for StateAsBF16 {
        fn run(&mut self, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
            let inputs = inputs
                .into_iter()
                .map(|v| {
                    if v.datum_type() == DatumType::F32 {
                        v.into_tensor()
                            .cast_to_dt(DatumType::BF16)
                            .unwrap()
                            .into_owned()
                            .into_tvalue()
                    } else {
                        v
                    }
                })
                .collect();
            let outputs = self.0.run(inputs)?;
            Ok(outputs
                .into_iter()
                .zip(self.1.iter())
                .map(|(t, dt)| t.into_tensor().cast_to_dt(*dt).unwrap().into_owned().into_tvalue())
                .collect())
        }

        fn resolve_symbol(&mut self, symbol: &Symbol, value: i64) -> TractResult<()> {
            self.0.resolve_symbol(symbol, value)
        }

        fn input_count(&self) -> usize {
            self.0.input_count()
        }

        fn output_count(&self) -> usize {
            self.0.output_count()
        }

        fn runnable(&self) -> &dyn Runnable {
            self.0.runnable()
        }
    }

    fn runtime() -> &'static RunAsBF16 {
        static RUN_AS_BF16: RunAsBF16 = RunAsBF16;
        &RUN_AS_BF16
    }

    include!(concat!(env!("OUT_DIR"), "/tests/tests.rs"));
}

mod nnef_bf16 {
    use std::fmt::Debug;

    use super::run_as_bf16::RunnableAsBF16;
    use super::*;
    use tract_core::internal::*;
    use tract_core::model::translator::Translate;
    use tract_nnef::internal::Nnef;
    use tract_onnx_opl::WithOnnx;
    use tract_transformers::WithTractTransformers;

    struct NnefBF16(Nnef);

    impl Debug for NnefBF16 {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "NnefBF16")
        }
    }

    impl Runtime for NnefBF16 {
        fn name(&self) -> StaticName {
            "nnef_bf16".into()
        }

        fn prepare_with_options(
            &self,
            model: TypedModel,
            options: &RunOptions,
        ) -> TractResult<Box<dyn Runnable>> {
            let outputs_dt =
                model.outputs.iter().map(|o| model.outlet_fact(*o).unwrap().datum_type).collect();
            let tr =
                tract_core::floats::FloatPrecisionTranslator::new(DatumType::F32, DatumType::BF16);
            let model = tr.translate_model(&model)?;
            let mut buf = vec![];
            self.0.write_to_tar(&model, &mut buf)?;
            let reloaded = self.0.model_for_read(&mut &*buf)?;
            Ok(Box::new(RunnableAsBF16(
                reloaded.into_optimized()?.into_runnable_with_options(options)?,
                outputs_dt,
            )))
        }
        fn check(&self) -> TractResult<()> {
            Ok(())
        }
    }

    fn runtime() -> &'static NnefBF16 {
        lazy_static::lazy_static! {
            static ref RT: NnefBF16 = NnefBF16(tract_nnef::nnef().with_onnx().with_tract_transformers());
        };
        &RT
    }

    include!(concat!(env!("OUT_DIR"), "/tests/tests.rs"));
}
