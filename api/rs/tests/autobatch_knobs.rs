#![cfg(feature = "unstable-autobatch")]
use tract::prelude::*;

/// Each session gets its own value plus the sum of the values seated in its turn.
const GRAPH: &str = "version 1.0;\nextension tract_symbol B;\ngraph turn_mates(x) -> (y) {\n x = external<scalar>(shape = [B]);\n total = sum_reduce(x, axes = [0]);\n y = add(x, total);\n}\n";

/// Runs one turn of two concurrent sessions, feeding 1 and 10. Both take their
/// lane before either runs, so the linger has their turns to seat together.
fn two_sessions(options: RunOptions) -> anyhow::Result<Vec<f32>> {
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("graph.nnef"), GRAPH)?;
    let model = tract::nnef()?.load(dir.path())?;
    let runnable =
        tract::runtime_for_name("default")?.prepare_with_options(model, options)?.autobatch(2)?;
    let states = [runnable.spawn_state()?, runnable.spawn_state()?];
    std::thread::scope(|scope| {
        let sessions: Vec<_> = states
            .into_iter()
            .zip([1f32, 10.])
            .map(|(mut state, x)| {
                scope.spawn(move || -> anyhow::Result<f32> {
                    let y = state.run([Tensor::from_slice(&[1], &[x])?])?;
                    Ok(y[0].as_slice::<f32>()?[0])
                })
            })
            .collect();
        sessions.into_iter().map(|session| session.join().unwrap()).collect()
    })
}

#[test]
fn autobatch_takes_the_knobs_the_model_was_prepared_with() -> anyhow::Result<()> {
    let linger = RunOptions::new().knob("TRACT_TURN_LINGER_US", "500000");
    assert_eq!(two_sessions(linger.clone())?, [12., 21.]);
    assert_eq!(two_sessions(linger.knob("TRACT_MAX_SEATS", "1"))?, [2., 20.]);
    Ok(())
}
