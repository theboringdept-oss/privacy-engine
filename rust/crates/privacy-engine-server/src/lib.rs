//! Axum HTTP sidecar library for `privacy-engine`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use privacy_engine_core::budget::{ActionBudgetGate, BudgetRequest};
use privacy_engine_core::cascade::CascadeModel;
use privacy_engine_core::engine::{protect_with_options, ProtectOptions, ProtectResult};
use privacy_engine_core::features::FeatureScratch;
use privacy_engine_core::normalize::normalize;
use privacy_engine_core::onnx::NativeModel;
use privacy_engine_core::regional::Region;
use privacy_engine_core::rules::RuleMode;
use privacy_engine_core::structured::{protect_messages, ChatMessage};
use privacy_engine_core::vault::{PolicyPreset, SessionVault, StreamRestorer};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub enum EngineBackend {
    Rules,
    Single(NativeModel),
    Cascade(CascadeModel),
}

impl EngineBackend {
    pub fn mode_name(&self) -> &'static str {
        match self {
            EngineBackend::Rules => "rules",
            EngineBackend::Single(_) => "onnx",
            EngineBackend::Cascade(_) => "cascade",
        }
    }

    pub fn protect(
        &self,
        text: &str,
        preset: PolicyPreset,
        rule_mode: RuleMode,
        regions: &[Region],
        vault: Option<&mut SessionVault>,
    ) -> Result<ProtectResult, String> {
        let mut sc = FeatureScratch::with_capacity(256);
        match self {
            EngineBackend::Rules => Ok(protect_with_options(
                text,
                ProtectOptions {
                    preset,
                    rule_mode,
                    regions,
                    neural_findings: &[],
                },
                vault,
            )),
            EngineBackend::Single(m) => m.protect_with_options(text, preset, rule_mode, regions, &mut sc, vault),
            EngineBackend::Cascade(c) => c.protect(text, preset, regions, &mut sc, vault),
        }
    }

    pub fn protect_batch(
        &self,
        texts: &[String],
        preset: PolicyPreset,
        rule_mode: RuleMode,
        regions: &[Region],
    ) -> Result<Vec<ProtectResult>, String> {
        match self {
            EngineBackend::Single(m) => {
                let norm_texts: Vec<Result<String, ()>> = texts
                    .iter()
                    .map(|t| normalize(t).map(|n| n.as_str().to_owned()).map_err(|_| ()))
                    .collect();
                let valid_refs: Vec<&str> = norm_texts
                    .iter()
                    .filter_map(|r| r.as_deref().ok())
                    .collect();
                let batch_findings = m.detect_batch(&valid_refs)?;
                let mut fi = batch_findings.into_iter();
                let mut out = Vec::with_capacity(texts.len());
                for (orig, nr) in texts.iter().zip(norm_texts.into_iter()) {
                    if nr.is_ok() {
                        let neural = fi.next().unwrap_or_default();
                        out.push(protect_with_options(
                            orig,
                            ProtectOptions {
                                preset,
                                rule_mode,
                                regions,
                                neural_findings: &neural,
                            },
                            None,
                        ));
                    } else {
                        out.push(ProtectResult {
                            allowed: false,
                            reason: "controls",
                            output: String::new(),
                            masked_ranges: Vec::new(),
                        });
                    }
                }
                Ok(out)
            }
            EngineBackend::Rules | EngineBackend::Cascade(_) => texts
                .par_iter()
                .map(|t| self.protect(t, preset, rule_mode, regions, None))
                .collect(),
        }
    }
}

pub const DEFAULT_SESSION_TTL_SECS: u64 = 900;

pub struct TimedVault {
    pub vault: SessionVault,
    pub last_used: Instant,
}

fn evict_expired(vaults: &mut HashMap<String, TimedVault>, ttl: Option<Duration>) -> usize {
    let Some(limit) = ttl else {
        return 0;
    };
    let now = Instant::now();
    let before = vaults.len();
    vaults.retain(|_, entry| now.duration_since(entry.last_used) < limit);
    before.saturating_sub(vaults.len())
}

pub struct AppState {
    pub engine: EngineBackend,
    pub vaults: Mutex<HashMap<String, TimedVault>>,
    pub session_ttl: Option<Duration>,
    pub budget: Option<Mutex<ActionBudgetGate>>,
}

impl AppState {
    pub fn new(engine: EngineBackend, budget: Option<ActionBudgetGate>) -> Self {
        Self::with_session_ttl(engine, budget, Some(Duration::from_secs(DEFAULT_SESSION_TTL_SECS)))
    }

    pub fn with_session_ttl(
        engine: EngineBackend,
        budget: Option<ActionBudgetGate>,
        session_ttl: Option<Duration>,
    ) -> Self {
        Self {
            engine,
            vaults: Mutex::new(HashMap::new()),
            session_ttl,
            budget: budget.map(Mutex::new),
        }
    }

    pub fn purge_expired_sessions(&self) -> usize {
        let Ok(mut guard) = self.vaults.lock() else {
            return 0;
        };
        evict_expired(&mut guard, self.session_ttl)
    }
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    mode: &'static str,
    version: &'static str,
}

#[derive(Deserialize)]
struct ProtectRequest {
    text: String,
    preset: Option<String>,
    rule_mode: Option<String>,
    #[serde(default)]
    regions: Vec<String>,
    session_id: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct ProtectResponse {
    allowed: bool,
    reason: String,
    output: String,
    masked_ranges: Vec<(usize, usize)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_id: Option<String>,
}

#[derive(Deserialize)]
struct BatchRequest {
    texts: Vec<String>,
    preset: Option<String>,
    rule_mode: Option<String>,
    #[serde(default)]
    regions: Vec<String>,
}

#[derive(Serialize)]
struct BatchResponse {
    results: Vec<ProtectResponse>,
}

#[derive(Deserialize)]
struct MessagesRequest {
    messages: Vec<ChatMessage>,
    preset: Option<String>,
    rule_mode: Option<String>,
    #[serde(default)]
    regions: Vec<String>,
    session_id: String,
}

#[derive(Serialize)]
struct MessagesResponse {
    allowed: bool,
    reason: String,
    messages: Vec<ChatMessage>,
    session_id: String,
}

#[derive(Deserialize)]
struct RestoreRequest {
    session_id: String,
    text: Option<String>,
    chunks: Option<Vec<String>>,
}

#[derive(Serialize)]
struct RestoreResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    output: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chunks: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct BudgetExecuteRequest {
    tenant: String,
    subject: String,
    recipient: String,
    label: String,
    operation: String,
    #[serde(default)]
    reserve_only: bool,
}

fn parse_regions(raw: &[String]) -> Vec<Region> {
    raw.iter().filter_map(|s| Region::parse(s)).collect()
}

fn to_resp(res: ProtectResult, session_id: Option<String>) -> ProtectResponse {
    ProtectResponse {
        allowed: res.allowed,
        reason: res.reason.to_owned(),
        output: res.output,
        masked_ranges: res.masked_ranges,
        session_id,
    }
}

async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        mode: state.engine.mode_name(),
        version: env!("CARGO_PKG_VERSION"),
    })
}

async fn handle_protect(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ProtectRequest>,
) -> impl IntoResponse {
    let preset = req.preset.as_deref().map(PolicyPreset::parse).unwrap_or(PolicyPreset::Llm);
    let rule_mode = req.rule_mode.as_deref().map(RuleMode::parse).unwrap_or(RuleMode::HighPrecision);
    let regions = parse_regions(&req.regions);
    let sid = req.session_id.clone();

    let result = if let Some(ref session_id) = req.session_id {
        let mut guard = match state.vaults.lock() {
            Ok(g) => g,
            Err(_) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": "vault poisoned"}))).into_response(),
        };
        evict_expired(&mut guard, state.session_ttl);
        let entry = guard.entry(session_id.clone()).or_insert_with(|| TimedVault {
            vault: SessionVault::default(),
            last_used: Instant::now(),
        });
        entry.last_used = Instant::now();
        state.engine.protect(&req.text, preset, rule_mode, &regions, Some(&mut entry.vault))
    } else {
        state.engine.protect(&req.text, preset, rule_mode, &regions, None)
    };

    match result {
        Ok(r) => (StatusCode::OK, Json(to_resp(r, sid))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e}))).into_response(),
    }
}

async fn handle_protect_batch(
    State(state): State<Arc<AppState>>,
    Json(req): Json<BatchRequest>,
) -> impl IntoResponse {
    let preset = req.preset.as_deref().map(PolicyPreset::parse).unwrap_or(PolicyPreset::Llm);
    let rule_mode = req.rule_mode.as_deref().map(RuleMode::parse).unwrap_or(RuleMode::HighPrecision);
    let regions = parse_regions(&req.regions);
    match state.engine.protect_batch(&req.texts, preset, rule_mode, &regions) {
        Ok(rows) => {
            let results = rows.into_iter().map(|r| to_resp(r, None)).collect();
            (StatusCode::OK, Json(BatchResponse { results })).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e}))).into_response(),
    }
}

async fn handle_messages_protect(
    State(state): State<Arc<AppState>>,
    Json(req): Json<MessagesRequest>,
) -> impl IntoResponse {
    let preset = req.preset.as_deref().map(PolicyPreset::parse).unwrap_or(PolicyPreset::Llm);
    let rule_mode = req.rule_mode.as_deref().map(RuleMode::parse).unwrap_or(RuleMode::HighPrecision);
    let regions = parse_regions(&req.regions);
    let mut guard = match state.vaults.lock() {
        Ok(g) => g,
        Err(_) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": "vault poisoned"}))).into_response(),
    };
    evict_expired(&mut guard, state.session_ttl);
    let entry = guard.entry(req.session_id.clone()).or_insert_with(|| TimedVault {
        vault: SessionVault::default(),
        last_used: Instant::now(),
    });
    entry.last_used = Instant::now();
    let vault = &mut entry.vault;
    match state.engine.mode_name() {
        "rules" => match protect_messages(&req.messages, preset, rule_mode, &regions, vault) {
            Ok(messages) => (
                StatusCode::OK,
                Json(MessagesResponse {
                    allowed: true,
                    reason: "checked".into(),
                    messages,
                    session_id: req.session_id,
                }),
            )
                .into_response(),
            Err(reason) => (
                StatusCode::OK,
                Json(MessagesResponse {
                    allowed: false,
                    reason: reason.into(),
                    messages: Vec::new(),
                    session_id: req.session_id,
                }),
            )
                .into_response(),
        },
        _ => {
            let mut safe = Vec::with_capacity(req.messages.len());
            for msg in &req.messages {
                match state.engine.protect(&msg.content, preset, rule_mode, &regions, Some(vault)) {
                    Ok(pr) if pr.allowed => safe.push(ChatMessage {
                        role: msg.role.clone(),
                        content: pr.output,
                    }),
                    Ok(pr) => {
                        return (
                            StatusCode::OK,
                            Json(MessagesResponse {
                                allowed: false,
                                reason: pr.reason.into(),
                                messages: Vec::new(),
                                session_id: req.session_id,
                            }),
                        )
                            .into_response();
                    }
                    Err(e) => {
                        return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e}))).into_response();
                    }
                }
            }
            (
                StatusCode::OK,
                Json(MessagesResponse {
                    allowed: true,
                    reason: "checked".into(),
                    messages: safe,
                    session_id: req.session_id,
                }),
            )
                .into_response()
        }
    }
}

async fn handle_restore(
    State(state): State<Arc<AppState>>,
    Json(req): Json<RestoreRequest>,
) -> impl IntoResponse {
    let mut guard = match state.vaults.lock() {
        Ok(g) => g,
        Err(_) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": "vault poisoned"}))).into_response(),
    };
    evict_expired(&mut guard, state.session_ttl);
    let Some(entry) = guard.get_mut(&req.session_id) else {
        return (StatusCode::NOT_FOUND, Json(serde_json::json!({"error": "unknown session_id"}))).into_response();
    };
    entry.last_used = Instant::now();
    let vault = &entry.vault;
    if let Some(chunks) = req.chunks {
        let mut r = StreamRestorer::new(vault);
        let mut out_chunks: Vec<String> = chunks.into_iter().map(|c| r.feed(&c)).collect();
        let tail = r.flush();
        if !tail.is_empty() {
            out_chunks.push(tail);
        }
        (StatusCode::OK, Json(RestoreResponse { output: None, chunks: Some(out_chunks) })).into_response()
    } else if let Some(text) = req.text {
        let out = vault.restore_text(&text);
        (StatusCode::OK, Json(RestoreResponse { output: Some(out), chunks: None })).into_response()
    } else {
        (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": "provide text or chunks"}))).into_response()
    }
}

async fn handle_delete_session(
    State(state): State<Arc<AppState>>,
    Path(session_id): Path<String>,
) -> impl IntoResponse {
    let mut guard = match state.vaults.lock() {
        Ok(g) => g,
        Err(_) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": "vault poisoned"}))).into_response(),
    };
    evict_expired(&mut guard, state.session_ttl);
    if guard.remove(&session_id).is_some() {
        (
            StatusCode::OK,
            Json(serde_json::json!({"deleted": true, "session_id": session_id})),
        )
            .into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": "unknown session_id"})),
        )
            .into_response()
    }
}

async fn handle_budget_execute(
    State(state): State<Arc<AppState>>,
    Json(req): Json<BudgetExecuteRequest>,
) -> impl IntoResponse {
    let Some(ref gate_mutex) = state.budget else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"error": "budget ledger not configured"})),
        )
            .into_response();
    };
    let mut gate = match gate_mutex.lock() {
        Ok(g) => g,
        Err(_) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": "budget poisoned"}))).into_response(),
    };
    let br = BudgetRequest {
        tenant: req.tenant,
        subject: req.subject,
        recipient: req.recipient,
        label: req.label,
        operation: req.operation,
    };
    match gate.reserve(&br) {
        Ok(dec) => {
            if dec.allowed && !req.reserve_only {
                if let Err(e) = gate.commit(&br.operation) {
                    return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e}))).into_response();
                }
            }
            (StatusCode::OK, Json(dec)).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e}))).into_response(),
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/protect", post(handle_protect))
        .route("/v1/protect/batch", post(handle_protect_batch))
        .route("/v1/messages/protect", post(handle_messages_protect))
        .route("/v1/restore", post(handle_restore))
        .route("/v1/sessions/{session_id}", delete(handle_delete_session))
        .route("/v1/budget/execute", post(handle_budget_execute))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use privacy_engine_core::budget::BudgetPolicy;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    async fn http_req(addr: std::net::SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let payload = body.unwrap_or("");
        let req = if body.is_some() {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            )
        } else {
            format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        };
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).await.unwrap();
        let (head, body_out) = resp.split_once("\r\n\r\n").unwrap();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (status, body_out.to_owned())
    }

    #[tokio::test]
    async fn sidecar_all_endpoints_end_to_end() {
        let mut audiences = HashMap::new();
        audiences.insert("svc_a".into(), vec!["aud_x".into()]);
        audiences.insert("svc_b".into(), vec!["aud_x".into()]);
        let gate = ActionBudgetGate::open_in_memory(BudgetPolicy {
            revision: 1,
            max_calls: 2,
            max_labels: 2,
            audiences,
            deny_together: vec![vec!["salary".into(), "national_id".into()]],
        })
        .unwrap();

        let state = Arc::new(AppState::new(EngineBackend::Rules, Some(gate)));
        let app = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (st, hb) = http_req(addr, "GET", "/health", None).await;
        assert_eq!(st, 200);
        assert!(hb.contains("\"status\":\"ok\""));

        let (st, pb) = http_req(
            addr,
            "POST",
            "/v1/protect",
            Some(r#"{"text":"Email alice@example.invalid and card 4111-1111-1111-1111","session_id":"s1"}"#),
        )
        .await;
        assert_eq!(st, 200);
        assert!(pb.contains("[[pe:email:1]]"));
        assert!(!pb.contains("alice@example.invalid"));

        let (st, rb) = http_req(
            addr,
            "POST",
            "/v1/restore",
            Some(r#"{"session_id":"s1","chunks":["Hi [[p","e:email:1]] not bad@example.invalid"]}"#),
        )
        .await;
        assert_eq!(st, 200);
        assert!(rb.contains("alice@example.invalid"));
        assert!(!rb.contains("bad@example.invalid"));

        let (st, bb) = http_req(
            addr,
            "POST",
            "/v1/protect/batch",
            Some(r#"{"texts":["NRIC S1234567D","clean doc"],"regions":["sg"]}"#),
        )
        .await;
        assert_eq!(st, 200);
        assert!(bb.contains("[removed]"));
        assert!(bb.contains("clean doc"));

        let (st, mb) = http_req(
            addr,
            "POST",
            "/v1/messages/protect",
            Some(r#"{"session_id":"s2","messages":[{"role":"user","content":"Mail bob@example.invalid"}]}"#),
        )
        .await;
        assert_eq!(st, 200);
        assert!(mb.contains("[[pe:email:1]]"));

        let (st, b1) = http_req(
            addr,
            "POST",
            "/v1/budget/execute",
            Some(r#"{"tenant":"t1","subject":"u1","recipient":"svc_a","label":"salary","operation":"op1"}"#),
        )
        .await;
        assert_eq!(st, 200);
        assert!(b1.contains("\"allowed\":true"));

        let (st, b2) = http_req(
            addr,
            "POST",
            "/v1/budget/execute",
            Some(r#"{"tenant":"t1","subject":"u1","recipient":"svc_b","label":"national_id","operation":"op2"}"#),
        )
        .await;
        assert_eq!(st, 200);
        assert!(b2.contains("\"allowed\":false"));
        assert!(b2.contains("deny_together"));

        server.abort();
    }

    #[tokio::test]
    async fn delete_session_clears_vault_immediately() {
        let state = Arc::new(AppState::new(EngineBackend::Rules, None));
        let app = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (st, pb) = http_req(
            addr,
            "POST",
            "/v1/protect",
            Some(r#"{"text":"Email alice@example.invalid","session_id":"del-1"}"#),
        )
        .await;
        assert_eq!(st, 200);
        assert!(pb.contains("[[pe:email:1]]"));

        let (st, db) = http_req(addr, "DELETE", "/v1/sessions/del-1", None).await;
        assert_eq!(st, 200);
        assert!(db.contains("\"deleted\":true"));

        let (st, db2) = http_req(addr, "DELETE", "/v1/sessions/del-1", None).await;
        assert_eq!(st, 404);
        assert!(db2.contains("unknown session_id"));

        let (st, rb) = http_req(
            addr,
            "POST",
            "/v1/restore",
            Some(r#"{"session_id":"del-1","text":"Hi [[pe:email:1]]"}"#),
        )
        .await;
        assert_eq!(st, 404);
        assert!(rb.contains("unknown session_id"));

        server.abort();
    }

    #[tokio::test]
    async fn session_ttl_expires_idle_vaults() {
        let state = Arc::new(AppState::with_session_ttl(
            EngineBackend::Rules,
            None,
            Some(Duration::from_millis(60)),
        ));
        let app = build_router(state.clone());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (st, _) = http_req(
            addr,
            "POST",
            "/v1/protect",
            Some(r#"{"text":"Email bob@example.invalid","session_id":"ttl-1"}"#),
        )
        .await;
        assert_eq!(st, 200);

        tokio::time::sleep(Duration::from_millis(90)).await;

        let (st, rb) = http_req(
            addr,
            "POST",
            "/v1/restore",
            Some(r#"{"session_id":"ttl-1","text":"Hi [[pe:email:1]]"}"#),
        )
        .await;
        assert_eq!(st, 404);
        assert!(rb.contains("unknown session_id"));
        assert_eq!(state.purge_expired_sessions(), 0);

        server.abort();
    }
}
