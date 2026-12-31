//! Durable WAL-mode SQLite Layer 2 cumulative disclosure budget gate (`ActionBudgetGate`).

use std::collections::{HashMap, HashSet};
use std::path::Path;

use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetPolicy {
    pub revision: u32,
    pub max_calls: usize,
    pub max_labels: usize,
    #[serde(default)]
    pub audiences: HashMap<String, Vec<String>>,
    #[serde(default)]
    pub deny_together: Vec<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetRequest {
    pub tenant: String,
    pub subject: String,
    pub recipient: String,
    pub label: String,
    pub operation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetDecision {
    pub allowed: bool,
    pub reason: String,
    pub calls_used: usize,
    pub distinct_labels: usize,
    pub overlapping_audiences: Vec<String>,
}

pub struct ActionBudgetGate {
    policy: BudgetPolicy,
    conn: Connection,
}

impl ActionBudgetGate {
    pub fn open(db_path: &Path, policy: BudgetPolicy) -> Result<Self, String> {
        let conn = Connection::open(db_path).map_err(|e| format!("sqlite open: {e}"))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=FULL;
             CREATE TABLE IF NOT EXISTS ledger (
                 operation TEXT PRIMARY KEY,
                 tenant TEXT NOT NULL,
                 subject TEXT NOT NULL,
                 recipient TEXT NOT NULL,
                 label TEXT NOT NULL,
                 state TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_ledger_subj ON ledger(tenant, subject);",
        )
        .map_err(|e| format!("sqlite schema: {e}"))?;
        Ok(Self { policy, conn })
    }

    pub fn open_in_memory(policy: BudgetPolicy) -> Result<Self, String> {
        let conn = Connection::open_in_memory().map_err(|e| format!("sqlite mem: {e}"))?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS ledger (
                 operation TEXT PRIMARY KEY,
                 tenant TEXT NOT NULL,
                 subject TEXT NOT NULL,
                 recipient TEXT NOT NULL,
                 label TEXT NOT NULL,
                 state TEXT NOT NULL
             );",
        )
        .map_err(|e| format!("sqlite schema: {e}"))?;
        Ok(Self { policy, conn })
    }

    /// Reserve a disclosure operation atomically before any side effect.
    ///
    /// Unknown recipients fail closed. Overlapping observer audiences are pooled
    /// across recipients for the same `(tenant, subject)`.
    pub fn reserve(&mut self, req: &BudgetRequest) -> Result<BudgetDecision, String> {
        // Idempotency check: never double-charge or silently replay uncertain state
        let existing: Option<String> = self
            .conn
            .query_row(
                "SELECT state FROM ledger WHERE operation = ?1",
                params![req.operation],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| format!("sqlite select op: {e}"))?;
        if let Some(st) = existing {
            return Ok(BudgetDecision {
                allowed: false,
                reason: format!("duplicate_operation:{st}"),
                calls_used: 0,
                distinct_labels: 0,
                overlapping_audiences: Vec::new(),
            });
        }

        let target_aud: HashSet<&str> = match self.policy.audiences.get(&req.recipient) {
            Some(a) if !a.is_empty() => a.iter().map(|s| s.as_str()).collect(),
            _ => {
                return Ok(BudgetDecision {
                    allowed: false,
                    reason: "unknown_audience".into(),
                    calls_used: 0,
                    distinct_labels: 0,
                    overlapping_audiences: Vec::new(),
                });
            }
        };

        let tx = self
            .conn
            .transaction()
            .map_err(|e| format!("sqlite tx: {e}"))?;
        let mut prior_calls = 0usize;
        let mut labels: HashSet<String> = HashSet::new();
        let mut overlap_auds: HashSet<String> = HashSet::new();
        {
            let mut stmt = tx
                .prepare("SELECT recipient, label FROM ledger WHERE tenant = ?1 AND subject = ?2")
                .map_err(|e| format!("sqlite prep: {e}"))?;
            let rows = stmt
                .query_map(params![req.tenant, req.subject], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })
                .map_err(|e| format!("sqlite query: {e}"))?;
            for row in rows {
                let (recip, lbl) = row.map_err(|e| format!("sqlite row: {e}"))?;
                if let Some(aud_vec) = self.policy.audiences.get(&recip) {
                    let aud: HashSet<&str> = aud_vec.iter().map(|s| s.as_str()).collect();
                    let inter: Vec<&str> = target_aud.intersection(&aud).copied().collect();
                    if !inter.is_empty() {
                        prior_calls += 1;
                        labels.insert(lbl);
                        for o in inter {
                            overlap_auds.insert(o.to_owned());
                        }
                    }
                }
            }
        }

        let mut new_labels = labels.clone();
        new_labels.insert(req.label.clone());
        let mut overlap_vec: Vec<String> = overlap_auds.into_iter().collect();
        overlap_vec.sort();

        // Check deny_together pairs
        for pair in &self.policy.deny_together {
            if pair.len() >= 2 && pair.iter().all(|l| new_labels.contains(l)) {
                return Ok(BudgetDecision {
                    allowed: false,
                    reason: format!("deny_together:{}", pair.join("+")),
                    calls_used: prior_calls,
                    distinct_labels: labels.len(),
                    overlapping_audiences: overlap_vec,
                });
            }
        }

        if prior_calls + 1 > self.policy.max_calls {
            return Ok(BudgetDecision {
                allowed: false,
                reason: "max_calls_exceeded".into(),
                calls_used: prior_calls,
                distinct_labels: labels.len(),
                overlapping_audiences: overlap_vec,
            });
        }
        if new_labels.len() > self.policy.max_labels {
            return Ok(BudgetDecision {
                allowed: false,
                reason: "max_labels_exceeded".into(),
                calls_used: prior_calls,
                distinct_labels: labels.len(),
                overlapping_audiences: overlap_vec,
            });
        }

        tx.execute(
            "INSERT INTO ledger (operation, tenant, subject, recipient, label, state) VALUES (?1, ?2, ?3, ?4, ?5, 'reserved')",
            params![req.operation, req.tenant, req.subject, req.recipient, req.label],
        )
        .map_err(|e| format!("sqlite insert: {e}"))?;
        tx.commit().map_err(|e| format!("sqlite commit: {e}"))?;

        Ok(BudgetDecision {
            allowed: true,
            reason: "reserved".into(),
            calls_used: prior_calls + 1,
            distinct_labels: new_labels.len(),
            overlapping_audiences: overlap_vec,
        })
    }

    pub fn commit(&mut self, operation: &str) -> Result<(), String> {
        self.conn
            .execute(
                "UPDATE ledger SET state = 'committed' WHERE operation = ?1",
                params![operation],
            )
            .map_err(|e| format!("sqlite update: {e}"))?;
        Ok(())
    }
}
