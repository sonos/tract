use super::*;
use crate::prelude::*;
use std::path::Path;

fn prepared(name: &str) -> Result<Runnable> {
    let model = crate::nnef()?.load(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../harness/nnef-test-cases").join(name),
    )?;
    crate::runtime_for_name("metal")?.prepare_with_options(
        model,
        RunOptions::new()
            .knob("TRACT_METAL_KEEP_OUTPUTS_ON_DEVICE", "true")
            .knob("TRACT_GPU_RETAIN_ARENA", "true")
            .knob("TRACT_METAL_LAUNCH_TAPE", "true"),
    )
}
fn input(v: f32) -> Result<Tensor> {
    Tensor::from_slice(&[1, 1, 2, 2], &[v; 4])
}

#[test]
fn replay_rebinds_recurrent_inputs_and_preserves_previous_outputs() -> Result<()> {
    let runnable = prepared("metal-device-outputs")?;
    let before = launch_tape_stats()?;
    let mut state = runnable.spawn_state()?;
    let first = state.run_metal([input(1.0)?, input(0.0)?])?;
    let second = state.run_metal([input(2.0)?, first.outputs()[1].clone()])?;
    let mut next = second.clone();
    for i in 3..=64 {
        next = state.run_metal([input(i as f32)?, next.outputs()[1].clone()])?;
    }
    let stats = launch_tape_stats()?;
    assert_eq!(stats.recordings - before.recordings, 1);
    assert_eq!(stats.replays - before.replays, 62);
    assert_eq!(first.to_host()?[1], input(2.0)?);
    assert_eq!(second.to_host()?[1], input(6.0)?);
    assert_eq!(next.to_host()?[1], input(4160.0)?);
    assert!(first.outputs()[1].as_bytes().is_err());
    Ok(())
}

#[test]
fn warmup_and_profiling_bypass_a_tape_without_invalidating_it() -> Result<()> {
    let runnable = prepared("metal-device-outputs")?;
    let before = launch_tape_stats()?;
    runnable.compile_metal_pipelines([input(1.0)?, input(0.0)?])?;
    assert_eq!(launch_tape_stats()?.recordings, before.recordings);
    for _ in 0..3 {
        runnable.run_metal([input(1.0)?, input(0.0)?])?.completion().wait()?;
    }
    let taped = launch_tape_stats()?;
    assert_eq!(taped.recordings - before.recordings, 1);
    runnable.compile_metal_pipelines([input(2.0)?, input(0.0)?])?;
    let (run, profile) = runnable.profile_metal([input(3.0)?, input(0.0)?])?;
    assert_eq!(run.to_host()?[1], input(6.0)?);
    assert!(profile.nodes.iter().any(|n| n.dispatches > 0));
    assert_eq!(launch_tape_stats()?.replays, taped.replays);
    assert_eq!(runnable.run_metal([input(4.0)?, input(0.0)?])?.to_host()?[1], input(8.0)?);
    assert_eq!(launch_tape_stats()?.replays, taped.replays + 1);
    Ok(())
}

#[test]
fn changed_input_shape_records_a_new_tape() -> Result<()> {
    let runnable = prepared("metal-launch-tape")?;
    let before = launch_tape_stats()?;
    for (i, width) in [2, 2, 2, 3, 3, 3, 2, 2, 2].into_iter().enumerate() {
        let shape = [1, 1, 2, width];
        let tensor = Tensor::from_slice(&shape, &vec![i as f32; 2 * width])?;
        let run = runnable.run_metal([tensor])?;
        assert_eq!(
            run.to_host()?[0],
            Tensor::from_slice(&shape, &vec![2.0 * i as f32; 2 * width])?
        );
    }
    let stats = launch_tape_stats()?;
    assert_eq!(stats.recordings - before.recordings, 3);
    assert_eq!(stats.replays - before.replays, 3);
    Ok(())
}

#[test]
fn each_thread_has_its_own_tape_and_input_storage() -> Result<()> {
    let runnable = std::sync::Arc::new(prepared("metal-device-outputs")?);
    let workers = [1.0f32, 7.0].map(|v| {
        let runnable = runnable.clone();
        std::thread::spawn(move || -> Result<Run> {
            let before = launch_tape_stats()?;
            let mut last = None;
            for _ in 0..5 {
                last = Some(runnable.run_metal([input(v)?, input(0.0)?])?);
            }
            let stats = launch_tape_stats()?;
            assert_eq!(stats.recordings - before.recordings, 1);
            assert_eq!(stats.replays - before.replays, 3);
            Ok(last.expect("Five runs produced a result"))
        })
    });
    for (i, worker) in workers.into_iter().enumerate() {
        let run = worker.join().expect("Tape worker panicked")?;
        assert_eq!(run.to_host()?[1], input(if i == 0 { 2.0 } else { 14.0 })?);
    }
    Ok(())
}

#[test]
fn replay_returns_owned_outputs_while_the_gpu_is_blocked() -> Result<()> {
    use std::sync::mpsc;
    use std::time::Duration;
    let (gate_tx, gate_rx) = mpsc::channel();
    let (run_tx, run_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || -> Result<()> {
        let runnable = prepared("metal-device-outputs")?;
        for _ in 0..2 {
            runnable.run_metal([input(1.0)?, input(0.0)?])?.completion().wait()?;
        }
        let before = launch_tape_stats()?;
        let gate = device()?.new_shared_event();
        tract_metal::with_metal_stream(|s| {
            s.command_buffer().encode_wait_for_event(&gate, 1);
            Ok(())
        })?;
        gate_tx.send(gate)?;
        let run = runnable.run_metal([input(5.0)?, input(0.0)?])?;
        assert!(!run.completion().is_complete()?);
        assert_eq!(launch_tape_stats()?.replays, before.replays + 1);
        run_tx.send(run)?;
        Ok(())
    });
    let gate = gate_rx.recv_timeout(Duration::from_secs(30))?;
    let returned = run_rx.recv_timeout(Duration::from_secs(2));
    gate.set_signaled_value(1);
    worker.join().expect("Blocked tape worker panicked")?;
    let run = returned.map_err(|e| anyhow::anyhow!("Tape waited for the current GPU run: {e}"))?;
    assert_eq!(run.to_host()?[1], input(10.0)?);
    Ok(())
}

#[test]
fn half_precision_tapes_preserve_layout_and_earlier_outputs() -> Result<()> {
    for (name, shape) in [("f16-nchw", [1, 3, 1, 2]), ("f16-nhwc", [1, 1, 2, 3])] {
        let runnable = prepared(&format!("metal-texture-ingest/{name}"))?;
        let before = launch_tape_stats()?;
        let mut first = None;
        for i in 1..=8 {
            let x = Tensor::from_slice(&shape, &[half::f16::from_f32(i as f32); 6])?;
            let run = runnable.run_metal([x])?;
            assert_eq!(
                run.to_host()?[0],
                Tensor::from_slice(&shape, &[half::f16::from_f32(2.0 * i as f32); 6])?
            );
            if first.is_none() {
                first = Some(run);
            }
        }
        let stats = launch_tape_stats()?;
        assert_eq!(stats.recordings - before.recordings, 1);
        assert_eq!(stats.replays - before.replays, 6);
        assert_eq!(
            first.expect("Eight runs produced a result").to_host()?[0],
            Tensor::from_slice(&shape, &[half::f16::from_f32(2.0); 6])?
        );
    }
    Ok(())
}
