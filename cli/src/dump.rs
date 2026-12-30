use crate::Parameters;
use crate::params::SomeGraphDef;
use crate::plan_options::plan_options_from_subcommand;
use crate::tensor::run_params_from_subcommand;
use fs_err as fs;
use nu_ansi_term::Color::*;
#[allow(unused_imports)]
use nu_ansi_term::Style;
use tract_core::ops::einsum::EinSum;
use tract_core::ops::matmul::optimized::{OptMatMul, ProtoFusedSpec};
use tract_core::ops::matmul::pack::DynPackedExoticFact;
use tract_core::ops::scan::OptScan;
#[allow(unused_imports)]
#[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "cuda"))]
use tract_cuda::utils::ensure_cuda_runtime_dependencies;
use tract_hir::internal::*;
use tract_itertools::Itertools;
use tract_libcli::annotations::*;
use tract_libcli::display_params::*;
use tract_libcli::model::Model;
use tract_libcli::profile::BenchLimits;
use tract_libcli::tensor::get_or_make_inputs;
use tract_libcli::terminal;
use tract_linalg::block_quant::PackedBlockQuantFact;
use tract_linalg::mmm::PackedExoticFact;

#[allow(unused_variables)]
pub fn annotate_with_graph_def(
    annotations: &mut Annotations,
    model: &dyn Model,
    graph_def: &SomeGraphDef,
) -> TractResult<()> {
    match graph_def {
        SomeGraphDef::NoGraphDef => Ok(()),
        SomeGraphDef::Nnef(_) => todo!(),
        #[cfg(feature = "onnx")]
        SomeGraphDef::Onnx(onnx, _) => annotate_with_onnx_model(annotations, model, onnx),
        #[cfg(feature = "tf")]
        SomeGraphDef::Tf(tf) => annotate_with_tf_graph_def(annotations, model, tf),
        #[cfg(feature = "tflite")]
        SomeGraphDef::Tflite(tflite) => annotate_with_tflite_graph_def(annotations, model, tflite),
    }
}

#[cfg(feature = "tf")]
fn annotate_with_tf_graph_def(
    annotations: &mut Annotations,
    model: &dyn Model,
    graph_def: &tract_tensorflow::tfpb::tensorflow::GraphDef,
) -> TractResult<()> {
    let bold = Style::new().bold();
    for gnode in graph_def.node.iter() {
        if let Ok(node_id) = model.node_id_by_name(&gnode.name) {
            let mut v = vec![];
            for a in gnode.attr.iter() {
                let value =
                    if let Some(tract_tensorflow::tfpb::tensorflow::attr_value::Value::Tensor(r)) =
                        &a.1.value
                    {
                        format!("{r:?}")
                    } else {
                        format!("{:?}", a.1)
                    };
                v.push(format!("Attr {}: {:.300}", bold.paint(a.0), value));
            }
            annotations.node_mut(node_id.into()).sections.push(v);
        }
    }
    Ok(())
}

#[cfg(feature = "tflite")]
fn annotate_with_tflite_graph_def(
    _annotations: &mut Annotations,
    _model: &dyn Model,
    _graph_def: &tract_tflite::internal::TfliteProtoModel,
) -> TractResult<()> {
    Ok(())
}

#[cfg(feature = "onnx")]
fn annotate_with_onnx_model(
    annotations: &mut Annotations,
    model: &dyn Model,
    model_proto: &tract_onnx::pb::ModelProto,
) -> TractResult<()> {
    use tract_onnx::data_resolver::FopenDataResolver;
    use tract_onnx::tensor::load_tensor;

    let bold = Style::new().bold();
    for gnode in model_proto.graph.as_ref().unwrap().node.iter() {
        if let Some(id) = model
            .node_id_by_name(&gnode.name)
            .ok()
            .or_else(|| gnode.output.first().and_then(|n| model.node_id_by_name(n).ok()))
        {
            let mut v = vec![];
            for a in gnode.attribute.iter() {
                let value = if let Some(t) = &a.t {
                    format!("{:?}", load_tensor(&FopenDataResolver, t, None)?)
                } else {
                    format!("{a:?}")
                };
                v.push(format!("Attr {}: {:.240}", bold.paint(&a.name), value));
            }
            annotations.node_mut(id.into()).sections.push(v);
        }
    }
    Ok(())
}

pub fn handle(
    params: &Parameters,
    options: &DisplayParams,
    matches: &clap::ArgMatches,
    sub_matches: &clap::ArgMatches,
    bench_limits: &BenchLimits,
    _inner: Vec<String>,
) -> TractResult<()> {
    let mut annotations = Annotations::from_model(&*params.tract_model)?;
    annotate_with_graph_def(&mut annotations, &*params.tract_model, &params.graph)?;
    let run_params = run_params_from_subcommand(params, sub_matches)?;
    if options.cost || options.summary || options.audit_json {
        tract_libcli::profile::extract_costs(
            &mut annotations,
            &*params.tract_model,
            &run_params.symbols,
        )?;
    }
    if options.summary {
        terminal::render_summary(&*params.tract_model, &annotations)?;
        return Ok(());
    }
    if options.profile {
        let run_params = run_params_from_subcommand(params, sub_matches)?;
        let inputs = get_or_make_inputs(&params.tract_model, &run_params)?;

        #[cfg(not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "linux",
            target_os = "windows"
        )))]
        if matches.get_flag("metal") || matches.get_flag("cuda") {
            bail!("GPU profiling is only supported on window, linux, and osx, ios");
        }
        if matches.get_flag("metal") || matches.get_flag("cuda") {
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            {
                #[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "cuda"))]
                ensure_cuda_runtime_dependencies("GPU profiling called on non-GPU device")?;
            }

            #[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "cuda"))]
            let is_cuda = matches.get_flag("cuda");
            #[cfg(not(all(any(target_os = "linux", target_os = "windows"), feature = "cuda")))]
            let is_cuda = false;

            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            let is_metal = matches.get_flag("metal");
            #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
            let is_metal = false;

            if is_cuda {
                #[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "cuda"))]
                tract_cuda::with_cuda_stream(|s| {
                    s.enable_profiling();
                    Ok(())
                })?;
            }

            if is_metal {
                #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
                tract_metal::with_metal_stream(|s| s.enable_profiling())?;
            }

            let before_node: Box<dyn Fn(usize)> = if is_cuda {
                #[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "cuda"))]
                {
                    Box::new(|node_id| {
                        tract_cuda::with_cuda_stream(|s| {
                            s.set_current_node(node_id);
                            Ok(())
                        })
                        .ok();
                    })
                }
                #[cfg(not(all(
                    any(target_os = "linux", target_os = "windows"),
                    feature = "cuda"
                )))]
                Box::new(|_| {})
            } else if is_metal {
                #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
                {
                    Box::new(|node_id| {
                        tract_metal::with_metal_stream(|s| {
                            s.set_current_node(node_id);
                            Ok(())
                        })
                        .ok();
                    })
                }
                #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
                Box::new(|_| {})
            } else {
                Box::new(|_| {})
            };

            #[allow(clippy::type_complexity)]
            let after_iteration: Box<
                dyn Fn(
                    &mut tract_libcli::annotations::Annotations,
                    &[(usize, String)],
                ) -> TractResult<()>,
            > = if is_cuda {
                #[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "cuda"))]
                {
                    Box::new(|dg, prefix| {
                        tract_cuda::with_cuda_stream(|s| {
                            s.synchronize()?;
                            if let Some(entries) = s.drain_profile() {
                                for entry in entries {
                                    let ms = entry.start.elapsed_ms(&entry.end)?;
                                    let dur =
                                        std::time::Duration::from_secs_f64(ms as f64 / 1000.0);
                                    let node_id = tract_libcli::annotations::NodeQId(
                                        prefix.into(),
                                        entry.node_id,
                                    );
                                    *dg.node_mut(node_id)
                                        .accelerator_profile
                                        .get_or_insert(std::time::Duration::default()) += dur;
                                }
                            }
                            Ok(())
                        })
                    })
                }
                #[cfg(not(all(
                    any(target_os = "linux", target_os = "windows"),
                    feature = "cuda"
                )))]
                Box::new(|_, _| Ok(()))
            } else if is_metal {
                #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
                {
                    Box::new(|dg, prefix| {
                        tract_metal::with_metal_stream(|s| {
                            s.wait_until_completed()?;
                            for (node_id, dur) in s.drain_profile()? {
                                let node_id =
                                    tract_libcli::annotations::NodeQId(prefix.into(), node_id);
                                *dg.node_mut(node_id)
                                    .accelerator_profile
                                    .get_or_insert(std::time::Duration::default()) += dur;
                            }
                            Ok(())
                        })
                    })
                }
                #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
                Box::new(|_, _| Ok(()))
            } else {
                Box::new(|_, _| Ok(()))
            };

            tract_libcli::profile::profile_gpu(
                &params.req_runnable()?,
                bench_limits,
                sub_matches,
                &mut annotations,
                &inputs,
                &*before_node,
                &*after_iteration,
            )?;
        } else {
            tract_libcli::profile::profile(
                &params.req_runnable()?,
                bench_limits,
                &mut annotations,
                &inputs,
                None,
                options.folded,
            )?;
        }
    }

    if sub_matches.get_flag("axes") || sub_matches.contains_id("axes-names") {
        let mut hints = HashMap::default();
        if let Some(names) = sub_matches.get_many::<String>("axes-names") {
            for param in names {
                let param = param.as_str();
                let (node, names) = if let Some((node, axes)) = param.split_once('=') {
                    (params.tract_model.node_id_by_name(node)?, axes)
                } else {
                    (params.tract_model.input_outlets()[0].node, param)
                };
                let names: TVec<String> = names.split(',').map(|s| s.to_string()).collect();
                hints.insert(OutletId::new(node, 0), names);
            }
        }
        annotations.track_axes(&*params.tract_model, &hints)?;
    }

    if sub_matches.contains_id("memory-arena") {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "cuda"))]
        {
            ensure_cuda_runtime_dependencies(
                "Memory arena is only enabled for MacOS / iOS devices or CUDA devices",
            )?;
        }
        #[cfg(not(all(
            feature = "gpu",
            any(
                target_os = "macos",
                target_os = "ios",
                all(any(target_os = "linux", target_os = "windows"), feature = "cuda")
            )
        )))]
        bail!(
            "Memory arena requires CUDA (Linux/Windows with cuda-* feature) or Metal (macOS/iOS)"
        );
        #[cfg(all(
            feature = "gpu",
            any(
                target_os = "macos",
                target_os = "ios",
                all(any(target_os = "linux", target_os = "windows"), feature = "cuda")
            )
        ))]
        crate::memory_arena::dump_metrics(
            &params.req_typed_model(),
            &plan_options_from_subcommand(sub_matches)?,
            std::path::Path::new(
                sub_matches
                    .get_one::<String>("memory-arena")
                    .ok_or(anyhow!("Path to JSON file required"))?,
            ),
        )?;
    }

    if sub_matches.get_flag("tmp_mem_usage") {
        let plan_options = plan_options_from_subcommand(sub_matches)?;
        annotations.track_tmp_memory_usage(
            &*params.tract_model,
            |n| !(n.op_is::<tract_core::ops::konst::Const>()),
            plan_options.skip_order_opt_ram,
        )?;
    }

    if let Some(asserts) = &params.assertions.assert_output_facts {
        let outputs_facts: Vec<InferenceFact> = params
            .tract_model
            .output_outlets()
            .iter()
            .map(|o| Ok(InferenceFact::from(params.tract_model.outlet_typedfact(*o)?)))
            .collect::<TractResult<Vec<InferenceFact>>>()?;
        crate::utils::check_inferred(&outputs_facts, asserts)?;
    }
    if let Some(asserts) = &params.assertions.assert_op_count {
        for (name, expected) in asserts {
            let count = crate::utils::count_op(&*params.tract_model, name)?;
            if count != *expected {
                bail!("Wrong number of {} operators: expected {}, got {}", name, expected, count);
            }
        }
    }
    if let Some(patterns) = &params.assertions.assert_op_only {
        crate::utils::check_op_only(&*params.tract_model, patterns)?;
    }

    let compress_submodels = sub_matches.get_flag("compress-submodels");
    let deterministic = sub_matches.get_flag("nnef-deterministic");
    if let Some(path) = sub_matches.get_one::<String>("nnef") {
        let nnef = super::nnef(matches);
        if let Some(typed) = params.typed_model().to_owned() {
            let mut typed = Arc::unwrap_or_clone(typed);
            rename_outputs(&mut typed, sub_matches)?;
            let file = fs::File::create(path)?;
            let encoder = flate2::write::GzEncoder::new(file, flate2::Compression::default());
            nnef.write_to_tar_with_config(&typed, encoder, compress_submodels, deterministic)
                .context("Writing model to tgz")?;
        } else {
            bail!("Only typed model can be dumped")
        }
    }

    if let Some(path) = sub_matches.get_one::<String>("nnef-tar") {
        let nnef = super::nnef(matches);
        if let Some(typed) = params.typed_model().to_owned() {
            let mut typed = Arc::unwrap_or_clone(typed);
            rename_outputs(&mut typed, sub_matches)?;
            let file = fs::File::create(path)?;
            nnef.write_to_tar_with_config(&typed, file, compress_submodels, deterministic)
                .context("Writing model to tar")?;
        } else {
            bail!("Only typed model can be dumped")
        }
    }

    if let Some(path) = sub_matches.get_one::<String>("nnef-dir") {
        let nnef = super::nnef(matches);
        if let Some(typed) = params.typed_model().to_owned() {
            let mut typed = Arc::unwrap_or_clone(typed);
            rename_outputs(&mut typed, sub_matches)?;
            if let Some(renamed) = sub_matches.get_many::<String>("nnef-override-output-name") {
                for (ix, name) in renamed.enumerate() {
                    let output = typed.wire_node(
                        name.as_str(),
                        tract_core::ops::identity::Identity,
                        &[typed.output_outlets()?[ix]],
                    )?;
                    typed.outputs[ix] = output[0];
                }
            }
            nnef.write_to_dir(&typed, path)?
        } else {
            bail!("Only typed model can be dumped")
        }
    }

    if let Some(path) = sub_matches.get_one::<String>("nnef-graph") {
        let nnef = super::nnef(matches);
        if let Some(typed) = params.typed_model().to_owned() {
            let mut typed = Arc::unwrap_or_clone(typed);
            rename_outputs(&mut typed, sub_matches)?;
            let proto = tract_nnef::ser::to_proto_model(&nnef, &typed)?;
            if path == "-" {
                tract_nnef::ast::dump::Dumper::new(&nnef, &mut std::io::stdout())
                    .document(&proto.doc)?;
            } else {
                let mut file = fs::File::create(path)?;
                tract_nnef::ast::dump::Dumper::new(&nnef, &mut file).document(&proto.doc)?;
            }
        } else {
            bail!("Only typed model can be dumped")
        }
    }

    #[cfg(feature = "tflite")]
    if let Some(path) = sub_matches.get_one::<String>("tflite") {
        let tflite = tract_tflite::tflite();
        if let Some(typed) = params.typed_model().to_owned() {
            let mut typed = Arc::unwrap_or_clone(typed);
            rename_outputs(&mut typed, sub_matches)?;
            let file = fs::File::create(path)?;
            tflite.write(&typed, file).context("Writing model to tflite")?;
        } else {
            bail!("Only typed model can be dumped")
        }
    }

    #[cfg(not(feature = "tflite"))]
    if sub_matches.get_one::<String>("tflite").is_some() {
        bail!("This is a tract build without support for tflite.")
    }

    if options.cost {
        let total = annotations.tags.values().sum::<NodeTags>();
        let assert = sub_matches
            .get_one::<String>("assert-cost")
            .map(|s| crate::cost::parse_costs(s))
            .transpose()?;
        if let Some(assert) = assert {
            let assert: HashMap<Cost, TDim> =
                assert.iter().map(|(c, n)| (c.clone(), n.to_dim())).collect();
            let total = total.cost.iter().cloned().collect::<HashMap<_, _>>();
            if assert != total {
                bail!("Cost assertion not met: expected {:?} got {:?}", assert, total);
            }
        }
    }

    if stage_is_optimized(params.tract_model.properties()) {
        for n in 0..params.tract_model.nodes_len() {
            if params.tract_model.node_op_name(n) == "EinSum" {
                let tags = annotations.tags.entry(NodeQId(tvec!(), n)).or_default();
                tags.style = Some(Red.bold());
                tags.labels.push("⚠️⚠️⚠️ EinSum in optimised model".to_string());
            }
        }
    }

    if options.audit_json {
        tract_libcli::export::audit_json(&*params.tract_model, &annotations, std::io::stdout())?;
    } else if options.json {
        let export = tract_libcli::export::GraphPerfInfo::from(&*params.tract_model, &annotations);
        serde_json::to_writer(std::io::stdout(), &export)?;
    } else {
        terminal::render(&*params.tract_model, &annotations, options)?;
        terminal::render_summaries(&*params.tract_model, &annotations, options)?;
    }

    if options.mm {
        mm_report(params, options, matches, sub_matches)?;
    }

    Ok(())
}

fn rename_outputs(typed: &mut TypedModel, sub_matches: &clap::ArgMatches) -> TractResult<()> {
    if let Some(renamed) = sub_matches.get_many::<String>("nnef-override-output-name") {
        for (ix, name) in renamed.enumerate() {
            let output = typed.wire_node(
                name.as_str(),
                tract_core::ops::identity::Identity,
                &[typed.output_outlets()?[ix]],
            )?;
            typed.outputs[ix] = output[0];
        }
    }
    Ok(())
}
pub fn mm_report(
    params: &Parameters,
    _options: &DisplayParams,
    _matches: &clap::ArgMatches,
    _sub_matches: &clap::ArgMatches,
) -> TractResult<()> {
    println!("{}", White.bold().paint("# Matrix multiplication"));
    let Some(model) = params.tract_model.downcast_ref::<TypedModel>() else {
        println!("Only available on TypedModel");
        return Ok(());
    };
    let count = model.nodes.iter().filter(|n| n.op_is::<OptMatMul>()).count();
    println!("* {count} matrix multiplications");

    type EinsumConf<'m> = (String, String, String);
    type MatMulConf = (TDim, TDim, TDim, TDim, bool, String, String, String, String);

    let mut einsums = HashMap::<EinsumConf, TDim>::new();
    let mut opt_mat_muls = HashMap::<MatMulConf, TDim>::new();

    fn scan_model<'m>(
        model: &'m TypedModel,
        einsums: &mut HashMap<EinsumConf<'m>, TDim>,
        opt_mat_muls: &mut HashMap<MatMulConf, TDim>,
        mult: &TDim,
    ) -> TractResult<()> {
        for (n, op) in model.nodes.iter().filter_map(|n| n.op_as::<EinSum>().map(|m| (n, m))) {
            let it = (
                op.axes.to_string(),
                model
                    .node_input_facts(n.id)?
                    .iter()
                    .map(|f| format!("{:?}", f.without_value()))
                    .join(" • "),
                model
                    .node_output_facts(n.id)?
                    .iter()
                    .map(|f| format!("{:?}", f.without_value()))
                    .join(" • "),
            );
            *einsums.entry(it).or_default() += mult;
        }
        for (node, op) in model.nodes.iter().filter_map(|n| n.op_as::<OptMatMul>().map(|m| (n, m)))
        {
            let (m, k, n) = (op.m().clone(), op.guess_k().unwrap_or(TDim::Val(0)), op.n().clone());
            let facts = model.node_input_facts(node.id)?;
            let packings = op
                .micro_ops
                .iter()
                .find_map(|mo| {
                    if let ProtoFusedSpec::AddMatMul { packings, .. } = mo {
                        Some(packings.clone())
                    } else {
                        None
                    }
                })
                .unwrap();
            let panel_extractor = packings
                .iter()
                .map(|(_, repack)| {
                    repack.as_ref().map(|rp| rp.to_string()).unwrap_or("Ø".to_string())
                })
                .join(", ");
            // A matmul can reach the report with fewer than two input facts, so index the pair
            // rather than collecting it as a tuple: a node reporting none is still a node worth
            // a line in the table.
            let pack_of = |fact: Option<&TypedFact>| match fact {
                Some(fact) => fact
                    .exotic_fact
                    .as_ref()
                    .and_then(|of| {
                        of.downcast_ref::<DynPackedExoticFact>()
                            .map(|of| of.packers.iter().map(|m| format!("{m}")).join(", "))
                            .or_else(|| {
                                of.downcast_ref::<PackedExoticFact>()
                                    .map(|pof| format!("{}", pof.format))
                            })
                            .or_else(|| {
                                of.downcast_ref::<PackedBlockQuantFact>()
                                    .map(|pof| format!("{}", pof.format))
                            })
                    })
                    .unwrap_or_else(|| format!("{fact:?}")),
                None => "-".to_string(),
            };
            let (pack_a, pack_b) =
                (pack_of(facts.first().copied()), pack_of(facts.get(1).copied()));
            let iters = op
                .c_fact
                .shape
                .iter()
                .enumerate()
                .filter(|(ix, _dim)| Some(*ix) != op.c_m_axis && Some(*ix) != op.c_n_axis)
                .map(|(_ix, d)| d)
                .product::<TDim>();
            let mmm = op.mmm.iter().map(|m| format!("{m:?}")).join(", ");
            *opt_mat_muls
                .entry((
                    m,
                    k,
                    n,
                    iters * mult,
                    facts.first().is_some_and(|fact| fact.konst.is_some()),
                    mmm,
                    pack_a,
                    panel_extractor,
                    pack_b,
                ))
                .or_default() += mult;
        }
        for (node, op) in model.nodes.iter().filter_map(|n| n.op_as::<OptScan>().map(|o| (n, o))) {
            let inputs = model.node_input_facts(node.id)?;
            let iters = &op.nested_model_multipliers(&inputs)[0].1;
            scan_model(op.plan.model(), einsums, opt_mat_muls, &(mult.clone() * iters))?;
        }
        Ok(())
    }
    scan_model(model, &mut einsums, &mut opt_mat_muls, &1.to_dim())?;

    let mmm_width = opt_mat_muls.keys().map(|cf| cf.5.len()).max().unwrap_or(0);
    let pa_width = opt_mat_muls.keys().map(|cf| cf.6.len()).max().unwrap_or(0);
    let panel_width = opt_mat_muls.keys().map(|cf| cf.7.len()).max().unwrap_or(0);
    let pb_width = opt_mat_muls.keys().map(|cf| cf.8.len()).max().unwrap_or(0);
    println!(
        "| count |     |     m |     k |     n | iters | {:^mmm_width$} | {:^pa_width$} | {:^panel_width$} | {:^pb_width$} |",
        "kernels", "packing a", "panel", "packing b",
    );
    // The whole config breaks ties, so that two reports of the same model are diffable: the
    // count and m alone leave rows in `HashMap` order, which varies from run to run.
    for (config, count) in opt_mat_muls.iter().sorted_by_key(|(conf, count)| {
        (
            -(count.to_isize().unwrap_or_default()),
            -(conf.0.as_i64().unwrap_or(0)),
            format!("{conf:?}"),
        )
    }) {
        let (m, k, n, iters, w, mmm, pa, panel, pb) = config;
        println!(
            "| {:>5} | {} | {:>5} | {:>5} | {:>5} | {:>5} | {mmm:^mmm_width$} | {pa:^pa_width$} | {panel:^panel_width$} | {pb:^pb_width$} |",
            count.to_string(),
            if *w { "   " } else { "X•Y" },
            m.to_string(),
            k.to_string(),
            n.to_string(),
            iters.to_string()
        );
    }
    if einsums.len() > 0 {
        println!("{}", Red.bold().paint("# 💩💩💩 Unoptimized Einsums 💩💩💩"));
        for ((axes, ifacts, ofacts), count) in einsums.iter().sorted_by_key(|(conf, count)| {
            (-count.as_i64().unwrap_or_default(), format!("{conf:?}"))
        }) {
            println!(
                "{}",
                Red.bold().paint(format!(
                    "| {:>5} | {axes:^20} | {ifacts} => {ofacts}",
                    count.to_string(),
                ))
            )
        }
    }
    Ok(())
}
