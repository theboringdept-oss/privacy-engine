//! Standalone HTTP sidecar binary (`privacy-engine-server`).

use std::env;
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use privacy_engine_core::budget::{ActionBudgetGate, BudgetPolicy};
use privacy_engine_core::cascade::CascadeModel;
use privacy_engine_core::onnx::NativeModel;
use privacy_engine_server::{build_router, AppState, EngineBackend, DEFAULT_SESSION_TTL_SECS};
use tokio::net::TcpListener;

#[tokio::main]
async fn main() {
    let args: Vec<String> = env::args().collect();
    let mut bind = String::from("127.0.0.1:8080");
    let mut mode = String::from("rules");
    let mut model_dir: Option<PathBuf> = None;
    let mut nano_dir: Option<PathBuf> = None;
    let mut tf_dir: Option<PathBuf> = None;
    let mut threads: usize = 1;
    let mut sessions: usize = 2;
    let mut conf_cut: f32 = 0.78;
    let mut risk_cut: f32 = 0.80;
    let mut cap_run: usize = 3;
    let mut merge_mode = privacy_engine_core::cascade::CascadeMerge::Replace;
    let mut budget_db: Option<PathBuf> = None;
    let mut budget_policy: Option<PathBuf> = None;
    let mut session_ttl_secs: u64 = DEFAULT_SESSION_TTL_SECS;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" if i + 1 < args.len() => { bind = args[i + 1].clone(); i += 2; }
            "--mode" if i + 1 < args.len() => { mode = args[i + 1].clone(); i += 2; }
            "--model" if i + 1 < args.len() => { model_dir = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--nano" if i + 1 < args.len() => { nano_dir = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--transformer" if i + 1 < args.len() => { tf_dir = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(1).max(1); i += 2; }
            "--sessions" if i + 1 < args.len() => { sessions = args[i + 1].parse().unwrap_or(2).max(1); i += 2; }
            "--conf-cut" if i + 1 < args.len() => { conf_cut = args[i + 1].parse().unwrap_or(0.78); i += 2; }
            "--risk-cut" if i + 1 < args.len() => { risk_cut = args[i + 1].parse().unwrap_or(0.80); i += 2; }
            "--cap-run" if i + 1 < args.len() => { cap_run = args[i + 1].parse().unwrap_or(3); i += 2; }
            "--merge-mode" if i + 1 < args.len() => { merge_mode = privacy_engine_core::cascade::CascadeMerge::parse(&args[i + 1]); i += 2; }
            "--budget-db" if i + 1 < args.len() => { budget_db = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--budget-policy" if i + 1 < args.len() => { budget_policy = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--session-ttl-secs" if i + 1 < args.len() => {
                session_ttl_secs = args[i + 1].parse().unwrap_or(DEFAULT_SESSION_TTL_SECS);
                i += 2;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }

    let engine = match mode.as_str() {
        "rules" => EngineBackend::Rules,
        "onnx" => {
            let dir = model_dir.unwrap_or_else(|| {
                eprintln!("--model <dir> required for --mode onnx");
                std::process::exit(2);
            });
            let m = NativeModel::load_with_pool(&dir, threads, sessions).unwrap_or_else(|e| {
                eprintln!("ModelUnavailable: {e}");
                std::process::exit(1);
            });
            EngineBackend::Single(m)
        }
        "cascade" => {
            let nd = nano_dir.unwrap_or_else(|| {
                eprintln!("--nano <dir> required for --mode cascade");
                std::process::exit(2);
            });
            let td = tf_dir.unwrap_or_else(|| {
                eprintln!("--transformer <dir> required for --mode cascade");
                std::process::exit(2);
            });
            let nano = NativeModel::load_with_pool(&nd, threads, sessions).unwrap_or_else(|e| {
                eprintln!("ModelUnavailable (nano): {e}");
                std::process::exit(1);
            });
            let tf = NativeModel::load_with_pool(&td, threads, sessions).unwrap_or_else(|e| {
                eprintln!("ModelUnavailable (transformer): {e}");
                std::process::exit(1);
            });
            EngineBackend::Cascade(
                CascadeModel::new(nano, tf, conf_cut, risk_cut)
                    .with_merge_mode(merge_mode)
                    .with_cap_run(cap_run),
            )
        }
        other => {
            eprintln!("Unsupported --mode {other}");
            std::process::exit(2);
        }
    };

    let budget = match (budget_db, budget_policy) {
        (Some(db), Some(pol_path)) => {
            let raw = fs::read_to_string(&pol_path).expect("read budget policy");
            let policy: BudgetPolicy = serde_json::from_str(&raw).expect("parse budget policy");
            Some(ActionBudgetGate::open(&db, policy).expect("open budget sqlite"))
        }
        _ => None,
    };

    let session_ttl = if session_ttl_secs == 0 {
        None
    } else {
        Some(Duration::from_secs(session_ttl_secs))
    };
    let addr: SocketAddr = bind.parse().expect("valid --bind SocketAddr");
    let state = Arc::new(AppState::with_session_ttl(engine, budget, session_ttl));
    let mode_name = state.engine.mode_name();
    let reaper = if session_ttl.is_some() {
        let reaper_state = Arc::clone(&state);
        Some(tokio::spawn(async move {
            let mut tick = tokio::time::interval(Duration::from_secs(60));
            tick.tick().await;
            loop {
                tick.tick().await;
                let _ = reaper_state.purge_expired_sessions();
            }
        }))
    } else {
        None
    };
    let app = build_router(state);
    let listener = TcpListener::bind(addr).await.expect("bind sidecar socket");
    eprintln!(
        "privacy-engine-server listening on http://{addr} (mode={mode_name}, session_ttl_secs={session_ttl_secs})"
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .expect("server failed");
    if let Some(handle) = reaper {
        handle.abort();
    }
}
