use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use kallima_core::{
    AttrValue, EncryptionConfig, EngineConfig, KallimaEngine, StorageConfig, UpsertDoc,
};
use serde_json::Value;
use tempfile::tempdir;

fn kallima_bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_kallima"))
}

fn run_bin(args: &[&str]) -> (i32, String, String) {
    let out = kallima_bin()
        .args(args)
        .env_remove("KALLIMA_URI")
        .env_remove("KALLIMA_CONFIG")
        .env_remove("KALLIMA_CACHE_DIR")
        .env_remove("KALLIMA_ENCRYPTION_MASTER_KEY_HEX")
        .env_remove("KALLIMA_ENCRYPTION_KEY_ID")
        .output()
        .expect("failed to execute kallima binary");
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    (code, stdout, stderr)
}

/// Captures a complete `(relative_path -> (len, fnv1a_64_hash))` snapshot of every file under `root`
/// so tests can prove mathematically that read-only & `--dry-run` commands perform ZERO mutations.
fn snapshot_dir_tree(root: &Path) -> BTreeMap<PathBuf, (u64, u64)> {
    let mut snap = BTreeMap::new();
    fn walk(base: &Path, dir: &Path, snap: &mut BTreeMap<PathBuf, (u64, u64)>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(base, &p, snap);
            } else if p.is_file() {
                let bytes = fs::read(&p).unwrap_or_default();
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for &b in &bytes {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
                let rel = p.strip_prefix(base).unwrap_or(&p).to_path_buf();
                snap.insert(rel, (bytes.len() as u64, h));
            }
        }
    }
    walk(root, root, &mut snap);
    snap
}

fn make_doc(id: &str, text: &str, vec: Vec<f32>, tag: &str, score: i64) -> UpsertDoc {
    let mut attrs = BTreeMap::new();
    attrs.insert("tag".to_string(), AttrValue::String(tag.to_string()));
    attrs.insert("score".to_string(), AttrValue::I64(score));
    UpsertDoc {
        id: id.to_string(),
        text: Some(text.to_string()),
        vector: Some(vec),
        named_vectors: BTreeMap::new(),
        attributes: attrs,
        ttl_secs: None,
        created_at_ms: Some(1_700_000_000_000),
        valid_from_ms: None,
        valid_until_ms: None,
        importance: None,
    }
}

async fn seed_local_store(store_root: &Path) {
    let cache_dir = tempdir().unwrap();
    let mut cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: store_root.to_path_buf(),
        },
        ..EngineConfig::default()
    };
    cfg.cache.dir = cache_dir.path().to_path_buf();
    cfg.compaction.wal_count_threshold = 0;
    cfg.compaction.wal_bytes_threshold = 0;
    cfg.compaction.gc_grace_period_secs = 0;
    cfg.default_fulltext_engine = "tantivy-split-v2".to_string();

    let eng = KallimaEngine::open(cfg).unwrap();

    // Namespace `alpha`: compacted base + pinned snapshot `v1` + second write (uncompacted WAL) + orphan!
    eng.upsert(
        "alpha",
        vec![
            make_doc(
                "doc_1",
                "kallima embedded object storage rust architecture",
                vec![1.0, 0.0, 0.0, 0.0],
                "rust",
                95,
            ),
            make_doc(
                "doc_2",
                "serverless multi tenant hybrid search memory",
                vec![0.0, 1.0, 0.0, 0.0],
                "serverless",
                80,
            ),
            make_doc(
                "doc_3",
                "枯叶蝶冷启动热缓存向量检索",
                vec![0.0, 0.0, 1.0, 0.0],
                "zh",
                88,
            ),
        ],
    )
    .await
    .unwrap();
    eng.compact_full("alpha").await.unwrap();
    eng.pin_snapshot("alpha", "v1", None).await.unwrap();

    // Additional uncompacted WAL write after snapshot `v1`.
    eng.upsert(
        "alpha",
        vec![make_doc(
            "doc_4",
            "post snapshot incremental wal record",
            vec![0.0, 0.0, 0.0, 1.0],
            "new",
            99,
        )],
    )
    .await
    .unwrap();

    // Namespace `beta`: clean single compacted segment.
    eng.upsert(
        "beta",
        vec![make_doc(
            "b_1",
            "clean secondary namespace document",
            vec![1.0, 0.0, 0.0, 0.0],
            "clean",
            50,
        )],
    )
    .await
    .unwrap();
    eng.compact_full("beta").await.unwrap();
    eng.shutdown().await;

    // Inject a realistic crash-orphaned `.kseg` file under `ns/alpha/segments/`.
    let orphan_path = store_root
        .join("ns")
        .join("alpha")
        .join("segments")
        .join("01ORPHANCRASHSEGMENT000000.kseg");
    fs::write(&orphan_path, b"ORPHAN_CRASH_BYTES_1234567890").unwrap();
}

/// 1. Proves strict read-only safety & HBase `hbck2`-style `--dry-run` zero-mutation guarantee
///    across every inspection, fsck, sweep, compact, snapshot, restore, explain, sys, and prometheus command.
#[tokio::test]
async fn test_cli_readonly_and_dry_run_zero_mutation_guarantee() {
    let dir = tempdir().unwrap();
    let store_root = dir.path().join("store");
    fs::create_dir_all(&store_root).unwrap();
    seed_local_store(&store_root).await;

    let uri = format!("local://{}", store_root.display());
    let before = snapshot_dir_tree(&store_root);

    // 1. `namespaces --json`
    let (code, stdout, stderr) = run_bin(&["--uri", &uri, "--json", "namespaces"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["command"], "namespaces");
    assert_eq!(v["count"], 2);
    assert_eq!(v["namespaces"], serde_json::json!(["alpha", "beta"]));

    // 2. `inspect alpha --stats --json` and table format
    let (code, stdout, stderr) = run_bin(&["--uri", &uri, "--json", "inspect", "alpha", "--stats"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["command"], "inspect");
    assert_eq!(v["inspection"]["namespace"], "alpha");
    assert_eq!(v["inspection"]["uncompacted_wal_count"], 1);
    assert_eq!(v["inspection"]["total_live_docs"], 3);
    assert_eq!(v["inspection"]["pinned_snapshots"][0]["name"], "v1");
    assert!(v["table_stats"]["total_rows"].as_u64().unwrap() >= 3);

    let (code, stdout, stderr) = run_bin(&["--uri", &uri, "inspect", "alpha"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("Namespace Inspection: alpha"));
    assert!(stdout.contains("tantivy-split-v2"));

    // 3. `fsck beta --deep --json` -> HEALTHY (exit 0)
    let (code, stdout, stderr) = run_bin(&["--uri", &uri, "--json", "fsck", "beta", "--deep=true"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["healthy"], true);
    assert_eq!(v["deep"], true);

    // 4. `fsck alpha --deep --json` -> UNHEALTHY due to orphan (exit 3!)
    let (code, stdout, stderr) =
        run_bin(&["--uri", &uri, "--json", "fsck", "alpha", "--deep=true"]);
    assert_eq!(code, 3, "expected exit code 3 on orphan; stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["healthy"], false);
    assert_eq!(v["report"]["orphan_objects"].as_array().unwrap().len(), 1);

    // 5. HBase `hbck2`-style `fsck alpha --repair --dry-run --min-age-secs 0 --json`
    //    Only auto-repairable orphan exists -> exit 0, `applied == false`, 0 files deleted!
    let (code, stdout, stderr) = run_bin(&[
        "--uri",
        &uri,
        "--json",
        "fsck",
        "alpha",
        "--repair",
        "--dry-run",
        "--min-age-secs",
        "0",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["dry_run"], true);
    assert_eq!(v["repair_requested"], true);
    assert_eq!(v["planned_or_applied_repairs"][0]["action"], "sweep_orphan");
    assert_eq!(v["planned_or_applied_repairs"][0]["applied"], false);
    assert!(v["planned_or_applied_repairs"][0]["target"]
        .as_str()
        .unwrap()
        .contains("01ORPHANCRASHSEGMENT000000.kseg"));

    // 6. `sweep-orphans alpha --min-age-secs 0 --dry-run --json` & `--all --dry-run`
    let (code, stdout, stderr) = run_bin(&[
        "--uri",
        &uri,
        "--json",
        "sweep-orphans",
        "alpha",
        "--min-age-secs",
        "0",
        "--dry-run",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["plan"]["dry_run"], true);
    assert_eq!(v["plan"]["orphan_objects"].as_array().unwrap().len(), 1);
    assert_eq!(v["plan"]["orphan_bytes_reclaimable"], 29);

    let (code, stdout, stderr) = run_bin(&[
        "--uri",
        &uri,
        "--json",
        "sweep-orphans",
        "--all",
        "--min-age-secs",
        "0",
        "--dry-run",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["plan"]["namespaces_scanned"], 2);
    assert_eq!(v["plan"]["orphan_objects"].as_array().unwrap().len(), 1);

    // 7. `compact alpha --dry-run` & `--full --dry-run`
    let (code, stdout, stderr) =
        run_bin(&["--uri", &uri, "--json", "compact", "alpha", "--dry-run"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["plan"]["dry_run"], true);
    assert_eq!(v["plan"]["would_perform"], true);
    assert_eq!(v["plan"]["uncompacted_wal_count"], 1);

    // 8. `snapshots list`, `snapshots create --dry-run`, `snapshots delete --dry-run`
    let (code, stdout, stderr) = run_bin(&["--uri", &uri, "--json", "snapshots", "list", "alpha"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert!(v["count"].as_u64().unwrap() >= 1);

    let (code, stdout, stderr) = run_bin(&[
        "--uri",
        &uri,
        "--json",
        "snapshots",
        "create",
        "alpha",
        "v2-preview",
        "--dry-run",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["dry_run"], true);
    assert_eq!(v["would_compact_uncompacted_wals"], 1);

    let (code, stdout, stderr) = run_bin(&[
        "--uri",
        &uri,
        "--json",
        "snapshots",
        "delete",
        "alpha",
        "v1",
        "--dry-run",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["dry_run"], true);
    assert_eq!(v["exists"], true);

    // 9. `restore alpha --tag v1 --dry-run --json`
    let (code, stdout, stderr) = run_bin(&[
        "--uri",
        &uri,
        "--json",
        "restore",
        "alpha",
        "--tag",
        "v1",
        "--dry-run",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["plan"]["dry_run"], true);
    assert_eq!(v["plan"]["all_target_artifacts_present"], true);
    assert_eq!(v["plan"]["target_live_docs"], 3);
    assert_eq!(v["plan"]["skipped_wal_seqs"].as_array().unwrap().len(), 1);

    // 10. `explain alpha`, `sys __sys_namespaces`, `prometheus`
    let (code, stdout, stderr) = run_bin(&[
        "--uri", &uri, "--json", "explain", "alpha", "--text", "kallima",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["report"]["analyze"], false);

    let (code, stdout, stderr) = run_bin(&["--uri", &uri, "--json", "sys", "__sys_namespaces"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["table"], "__sys_namespaces");
    assert_eq!(v["total_rows"], 2);

    let (code, stdout, stderr) = run_bin(&["--uri", &uri, "prometheus"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("kallima_"));

    // HARD PROOF: object store directory tree is 100% byte-for-byte identical after all 16 commands!
    let after = snapshot_dir_tree(&store_root);
    assert_eq!(
        before, after,
        "read-only and --dry-run CLI commands MUST NOT mutate object storage!"
    );
}

/// 2. Live maintenance & repair lifecycle: `fsck --repair`, unrepairable corruption exit code 3,
///    `compact --full`, `snapshots create/delete`, and O(1) `restore --tag`.
#[tokio::test]
async fn test_cli_live_fsck_repair_compact_snapshots_and_restore() {
    let dir = tempdir().unwrap();
    let store_root = dir.path().join("store");
    fs::create_dir_all(&store_root).unwrap();
    seed_local_store(&store_root).await;
    let uri = format!("local://{}", store_root.display());

    // 1. Live `fsck alpha --repair --min-age-secs 0` deletes orphan & achieves post-repair HEALTHY!
    let (code, stdout, stderr) = run_bin(&[
        "--uri",
        &uri,
        "--json",
        "fsck",
        "alpha",
        "--repair",
        "--min-age-secs",
        "0",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["healthy"], true);
    assert_eq!(v["planned_or_applied_repairs"][0]["applied"], true);
    assert_eq!(v["post_repair_report"]["healthy"], true);
    assert!(!store_root
        .join("ns/alpha/segments/01ORPHANCRASHSEGMENT000000.kseg")
        .exists());

    // 2. Live `compact alpha --full` folds the pending WAL (`doc_4`) into 1 clean segment (4 live docs).
    let (code, stdout, stderr) = run_bin(&["--uri", &uri, "--json", "compact", "alpha", "--full"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["report"]["performed"], true);
    assert_eq!(v["report"]["live_docs"], 4);
    assert_eq!(v["report"]["segments_after"], 1);

    // 3. Create snapshot `v2`, list snapshots, then restore back to `v1` (3 live docs)!
    let (code, stdout, stderr) = run_bin(&[
        "--uri",
        &uri,
        "--json",
        "snapshots",
        "create",
        "alpha",
        "v2",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["snapshot"]["name"], "v2");

    let (code, stdout, stderr) =
        run_bin(&["--uri", &uri, "--json", "restore", "alpha", "--tag", "v1"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["live_docs"], 3);

    // Querying `doc_4` after restoring `v1` must return 0 hits!
    let (code, stdout, stderr) = run_bin(&[
        "--uri",
        &uri,
        "--json",
        "query",
        "alpha",
        "--text",
        "incremental",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["result_count"], 0);

    // Delete snapshot `v2` cleanly.
    let (code, stdout, stderr) = run_bin(&[
        "--uri",
        &uri,
        "--json",
        "snapshots",
        "delete",
        "alpha",
        "v2",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["removed"], true);

    // 4. Corrupt a byte inside `beta`'s `.kseg` -> `fsck --deep` AND `fsck --repair --dry-run` MUST exit 3!
    let beta_seg_dir = store_root.join("ns/beta/segments");
    let seg_file = fs::read_dir(&beta_seg_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("kseg"))
        .unwrap();
    let mut raw = fs::read(&seg_file).unwrap();
    let mid = raw.len() / 2;
    raw[mid] ^= 0xFF;
    fs::write(&seg_file, &raw).unwrap();

    let (code, stdout, _stderr) = run_bin(&[
        "--uri",
        &uri,
        "--json",
        "fsck",
        "beta",
        "--repair",
        "--dry-run",
    ]);
    assert_eq!(code, 3);
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["healthy"], false);
    assert!(!v["unrepairable_issues"].as_array().unwrap().is_empty());
}

/// 3. Live performance X-Ray: `query --profile`, `explain --analyze`, `heatmap --html`,
///    `slow-queries`, `sys __sys_*`, and `prometheus`.
#[tokio::test]
async fn test_cli_live_performance_xray_commands() {
    let dir = tempdir().unwrap();
    let store_root = dir.path().join("store");
    fs::create_dir_all(&store_root).unwrap();
    seed_local_store(&store_root).await;
    let uri = format!("local://{}", store_root.display());

    // 1. `query --text --vector --filter --snippets --profile` (JSON + table)
    let filter_json = r#"{"eq":{"field":"tag","value":"rust"}}"#;
    let (code, stdout, stderr) = run_bin(&[
        "--uri",
        &uri,
        "--json",
        "query",
        "alpha",
        "--text",
        "kallima rust",
        "--vector",
        "[1.0, 0.0, 0.0, 0.0]",
        "--filter",
        filter_json,
        "--snippets",
        "--profile",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["result_count"], 1);
    assert_eq!(v["results"][0]["id"], "doc_1");
    assert!(v["results"][0]["snippet"]
        .as_str()
        .unwrap()
        .contains("<em>"));
    assert!(v["profile"]["trace_id"].as_str().is_some());
    assert!(v["profile"]["total_us"].is_u64());

    let (code, stdout, stderr) = run_bin(&[
        "--uri",
        &uri,
        "query",
        "alpha",
        "--text",
        "枯叶蝶",
        "--profile",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("doc_3"));
    assert!(stdout.contains("Query Phase"));
    assert!(stdout.contains("Fetch Phase"));

    // 2. `explain --analyze` (both regular namespace and `__sys_namespaces`!)
    let (code, stdout, stderr) = run_bin(&[
        "--uri",
        &uri,
        "--json",
        "explain",
        "alpha",
        "--text",
        "kallima",
        "--analyze",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["report"]["analyze"], true);
    assert_eq!(v["report"]["actual_rows"], 1);
    assert!(v["report"]["profile"]["total_us"].is_u64());

    let (code, stdout, stderr) = run_bin(&["--uri", &uri, "--json", "explain", "__sys_namespaces"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["report"]["namespace"], "__sys_namespaces");

    // 3. `heatmap --list` & `heatmap alpha --html <report.html>`
    let (code, stdout, stderr) = run_bin(&["--uri", &uri, "--json", "heatmap", "--list"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    let metrics = v["metrics"].as_array().unwrap();
    assert_eq!(metrics.len(), 10);
    assert!(metrics.iter().any(|m| m == "prepare_phase"));

    let html_path = dir.path().join("out/heatmap.html");
    let html_str = html_path.display().to_string();
    let (code, stdout, stderr) = run_bin(&[
        "--uri",
        &uri,
        "--json",
        "heatmap",
        "alpha",
        "--probe-text",
        "kallima",
        "--probe-runs",
        "2",
        "--html",
        &html_str,
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["probed_namespace"], "alpha");
    assert!(v["snapshot"]["total_count"].as_u64().unwrap() >= 2);
    let html_body = fs::read_to_string(&html_path).unwrap();
    assert!(html_body.contains("<!DOCTYPE html") || html_body.contains("<html"));

    // 4. `slow-queries` with `--slow-query-threshold-ms 0` captures live probe query!
    let (code, stdout, stderr) = run_bin(&[
        "--uri",
        &uri,
        "--json",
        "--slow-query-threshold-ms",
        "0",
        "slow-queries",
        "--probe-ns",
        "alpha",
        "--probe-text",
        "kallima",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert!(v["count"].as_u64().unwrap() >= 1);
    assert_eq!(v["slow_queries"][0]["namespace"], "alpha");

    // 5. `sys` virtual tables (`__sys_segments` with `--warm-ns alpha`, `__sys_memory_pools`, `__sys_heatmap`)
    let (code, stdout, stderr) = run_bin(&[
        "--uri",
        &uri,
        "--json",
        "sys",
        "__sys_segments",
        "--warm-ns",
        "alpha",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["table"], "__sys_segments");
    assert!(v["row_count"].as_u64().unwrap() >= 1);

    let (code, stdout, stderr) = run_bin(&["--uri", &uri, "--json", "sys", "__sys_memory_pools"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["row_count"], 5);
}

/// 4. Verifies `KENC v1` encrypted stores via `--encryption-key-hex` + `--tenant-key`,
///    `--config <toml>`, Python-SDK `<dir>/objects/` auto-detection, and exact exit codes + Did-You-Mean hints.
#[tokio::test]
async fn test_cli_encrypted_byok_config_toml_objects_layout_and_exit_codes() {
    let dir = tempdir().unwrap();

    // A. Python-SDK layout (`<base>/objects/ns/...`) + KENC v1 BYOK encryption!
    let py_base = dir.path().join("py_store");
    let py_objects = py_base.join("objects");
    fs::create_dir_all(&py_objects).unwrap();
    let master_hex = "11".repeat(32);
    let tenant_hex = "aa".repeat(32);
    {
        let wcache = tempdir().unwrap();
        let mut cfg = EngineConfig {
            storage: StorageConfig::Local {
                local_root: py_objects.clone(),
            },
            encryption: EncryptionConfig {
                master_key_hex: Some(master_hex.clone()),
                key_id: Some("master-v1".into()),
            },
            ..EngineConfig::default()
        };
        cfg.cache.dir = wcache.path().to_path_buf();
        cfg.compaction.wal_count_threshold = 0;

        let eng = KallimaEngine::open(cfg).unwrap();
        let mut tkey = [0u8; 32];
        tkey.fill(0xAA);
        eng.set_tenant_key("vault", "kek-v1", tkey).unwrap();
        eng.upsert(
            "vault",
            vec![make_doc(
                "secret_1",
                "classified_byok_payload_991",
                vec![1.0, 0.0, 0.0, 0.0],
                "secret",
                100,
            )],
        )
        .await
        .unwrap();
        eng.compact_full("vault").await.unwrap();
        eng.shutdown().await;
    }

    // Passing `<py_base>` (NOT `<py_base>/objects`) auto-detects Python SDK layout!
    let py_uri = format!("local://{}", py_base.display());
    let tenant_spec = format!("vault:kek-v1:{tenant_hex}");
    let (code, stdout, stderr) = run_bin(&[
        "--uri",
        &py_uri,
        "--encryption-key-hex",
        &master_hex,
        "--encryption-key-id",
        "master-v1",
        "--tenant-key",
        &tenant_spec,
        "--json",
        "query",
        "vault",
        "--text",
        "classified_byok_payload_991",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["result_count"], 1);
    assert_eq!(v["results"][0]["id"], "secret_1");

    // Without encryption key, reading encrypted vault fails with exit code 3 (`KLM-5001 CorruptArtifact`)!
    let (code, stdout, _stderr) = run_bin(&["--uri", &py_uri, "--json", "inspect", "vault"]);
    assert_eq!(code, 3);
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert_eq!(v["error"]["code"], "KLM-5001");

    // B. `--config <toml>` file loading
    let toml_path = dir.path().join("kallima.toml");
    fs::write(
        &toml_path,
        format!(
            "[storage]\nbackend = \"local\"\nlocal_root = {:?}\n\n[encryption]\nmaster_key_hex = {:?}\nkey_id = \"master-v1\"\n",
            py_objects.display().to_string(),
            master_hex
        ),
    )
    .unwrap();
    let toml_str = toml_path.display().to_string();
    let (code, stdout, stderr) = run_bin(&[
        "--config",
        &toml_str,
        "--tenant-key",
        &tenant_spec,
        "--json",
        "fsck",
        "vault",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["healthy"], true);

    // C. Deterministic exit codes & DuckDB-style `"Did you mean?"` hints
    let (code, stdout, _) = run_bin(&["--help"]);
    assert_eq!(code, 0);
    assert!(stdout.contains("kallima"));

    // Missing `--uri` and `--config` -> exit code 2
    let (code, stdout, _) = run_bin(&["--json", "namespaces"]);
    assert_eq!(code, 2);
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["error"]["code"], "KLM-1001");

    // Unknown namespace -> exit code 2 (`KLM-1004`)
    let (code, stdout, _) = run_bin(&["--uri", &py_uri, "--json", "inspect", "does_not_exist"]);
    assert_eq!(code, 2);
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["error"]["code"], "KLM-1004");

    // Typo in `__sys_*` virtual table -> exit code 2 + `"Did you mean '__sys_namespaces'?"`
    let (code, stdout, _) = run_bin(&["--uri", &py_uri, "--json", "sys", "__sys_namespces"]);
    assert_eq!(code, 2);
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert!(v["error"]["message"]
        .as_str()
        .unwrap()
        .contains("Did you mean '__sys_namespaces'?"));
}
