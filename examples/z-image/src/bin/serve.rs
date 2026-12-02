use anyhow::Result;
use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::http::header;
use axum::response::Html;
use axum::response::IntoResponse;
use axum::response::Response;
use axum::routing::get;
use axum::routing::post;
use std::sync::Arc;
use std::sync::Mutex;
use tract::prelude::*;
use z_image::Pipeline;

const MAX_STEPS: usize = 50;

/// Web page generating Z-Image-Turbo images with tract.
///
/// Loads the models once, then serves the page on `/` and `POST /generate`, which takes
/// `{"prompt": "...", "seed": 42, "steps": 8}` and answers a PNG. Generations run one at a time.
/// No authentication: keep it on a trusted network.
#[derive(clap::Parser)]
struct Args {
    /// Model assets directory
    #[arg(long, default_value = "assets")]
    assets: std::path::PathBuf,

    /// Address to listen on
    #[arg(long, default_value = "127.0.0.1:8080")]
    listen: String,
}

#[derive(serde::Deserialize)]
struct Request {
    prompt: String,
    seed: u64,
    steps: usize,
}

async fn generate(
    State(pipeline): State<Arc<Mutex<Pipeline>>>,
    Json(req): Json<Request>,
) -> Result<Response, (StatusCode, String)> {
    let bad_request = |msg: &str| Err((StatusCode::BAD_REQUEST, msg.to_string()));
    if req.prompt.trim().is_empty() {
        return bad_request("empty prompt");
    }
    if !(1..=MAX_STEPS).contains(&req.steps) {
        return bad_request(&format!("steps must be between 1 and {MAX_STEPS}"));
    }
    let png = tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
        let pipeline = pipeline.lock().map_err(|_| anyhow::anyhow!("a generation panicked"))?;
        let start = std::time::Instant::now();
        let image = pipeline.generate(req.prompt.trim(), req.seed, req.steps, |_| ())?;
        eprintln!("{:?} seed {}: {:.1?}", req.prompt, req.seed, start.elapsed());
        let mut png = std::io::Cursor::new(vec![]);
        image.write_to(&mut png, image::ImageFormat::Png)?;
        Ok(png.into_inner())
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, format!("{e:#}")))?;
    Ok(([(header::CONTENT_TYPE, "image/png")], png).into_response())
}

#[tokio::main]
async fn main() -> Result<()> {
    use clap::Parser as _;

    let args = Args::parse();
    let runtime = tract::runtime_for_name("gpu-or-cpu")?;
    eprintln!("Loading models on {}...", runtime.name()?);
    let pipeline = Pipeline::load(&runtime, &args.assets)?;

    let router = Router::new()
        .route("/", get(|| async { Html(include_str!("../../static/index.html")) }))
        .route("/generate", post(generate))
        .with_state(Arc::new(Mutex::new(pipeline)));
    let listener = tokio::net::TcpListener::bind(&args.listen).await?;
    eprintln!("Listening on http://{}", listener.local_addr()?);
    axum::serve(listener, router)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
