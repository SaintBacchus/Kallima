use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use kallima_core::cache::CacheStatus;
use kallima_core::clock::ManualClock;
use kallima_core::index::default_registry;
use kallima_core::storage::wal::{append_wal_conditional, WalBatch, WalOp};
use kallima_core::storage::StorageClient;
use kallima_core::{
    AttrValue, CacheConfig, CompactionConfig, ConsistencyLevel, EngineConfig, Filter,
    KallimaEngine, KallimaError, QueryRequest, StorageConfig, UpsertDoc,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use ulid::Ulid;

#[derive(Default)]
struct OssEmulatorState {
    objects: Mutex<BTreeMap<String, Vec<u8>>>,
    signed_requests: AtomicUsize,
    saw_if_none_match: AtomicUsize,
    forbid_overwrite_puts: AtomicUsize,
    forbid_overwrite_conflicts: AtomicUsize,
    total_requests: AtomicUsize,
}

struct OssEmulatorServer {
    endpoint: String,
    bucket: String,
    state: Arc<OssEmulatorState>,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
}

impl Drop for OssEmulatorServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

impl OssEmulatorServer {
    async fn start(bucket: &str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let state = Arc::new(OssEmulatorState::default());
        let state_bg = state.clone();
        let bucket_owned = bucket.to_string();
        let (tx, mut rx) = tokio::sync::oneshot::channel::<()>();

        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut rx => break,
                    accept_res = listener.accept() => {
                        let Ok((stream, _)) = accept_res else { break };
                        let st = state_bg.clone();
                        let bkt = bucket_owned.clone();
                        tokio::spawn(async move {
                            let _ = handle_oss_http_conn(stream, st, &bkt).await;
                        });
                    }
                }
            }
        });

        Self {
            endpoint: format!("http://127.0.0.1:{}", addr.port()),
            bucket: bucket.to_string(),
            state,
            shutdown_tx: Some(tx),
        }
    }
}

async fn handle_oss_http_conn(
    mut stream: TcpStream,
    state: Arc<OssEmulatorState>,
    bucket: &str,
) -> std::io::Result<()> {
    // Read headers until `\r\n\r\n`
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut tmp).await?;
        if n == 0 {
            return Ok(());
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find_subsequence(&buf, b"\r\n\r\n") {
            break pos;
        }
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = header_str.split("\r\n");
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("/");

    let mut headers: BTreeMap<String, String> = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let content_len: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);

    let body_start = header_end + 4;
    while buf.len() < body_start + content_len {
        let n = stream.read(&mut tmp).await?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body = &buf[body_start..(body_start + content_len).min(buf.len())];

    state.total_requests.fetch_add(1, Ordering::Relaxed);
    if headers
        .get("authorization")
        .is_some_and(|a| a.starts_with("OSS "))
    {
        state.signed_requests.fetch_add(1, Ordering::Relaxed);
    }

    let (raw_path, raw_query) = match raw_target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (raw_target, ""),
    };

    let bucket_prefix = format!("/{bucket}");
    let key = raw_path
        .strip_prefix(&bucket_prefix)
        .unwrap_or(raw_path)
        .trim_start_matches('/');
    let key = percent_decode(key);
    let query_params = parse_query(raw_query);

    match method {
        "PUT" => {
            // Aliyun OSS strictly rejects S3 `If-None-Match` on PutObject with HTTP 400 NotImplemented!
            if headers.contains_key("if-none-match") {
                state.saw_if_none_match.fetch_add(1, Ordering::Relaxed);
                let xml = r#"<?xml version="1.0" encoding="UTF-8"?><Error><Code>NotImplemented</Code><Message>If-None-Match is not supported on Aliyun OSS PutObject</Message></Error>"#;
                return write_http_response(
                    &mut stream,
                    "400 Bad Request",
                    &[("Content-Type", "application/xml")],
                    xml.as_bytes(),
                    false,
                )
                .await;
            }

            let forbid_overwrite = headers
                .get("x-oss-forbid-overwrite")
                .is_some_and(|v| v == "true");
            if forbid_overwrite {
                state.forbid_overwrite_puts.fetch_add(1, Ordering::Relaxed);
            }

            let etag = format!("\"{:08x}\"", crc32fast::hash(body));
            let conflict = {
                let mut map = state.objects.lock().unwrap();
                if forbid_overwrite && map.contains_key(&key) {
                    true
                } else {
                    map.insert(key, body.to_vec());
                    false
                }
            };

            if conflict {
                state
                    .forbid_overwrite_conflicts
                    .fetch_add(1, Ordering::Relaxed);
                let xml = r#"<?xml version="1.0" encoding="UTF-8"?><Error><Code>FileAlreadyExists</Code><Message>The object you specified already exists and can not be overwritten.</Message></Error>"#;
                write_http_response(
                    &mut stream,
                    "409 Conflict",
                    &[("Content-Type", "application/xml")],
                    xml.as_bytes(),
                    false,
                )
                .await
            } else {
                write_http_response(&mut stream, "200 OK", &[("ETag", &etag)], b"", false).await
            }
        }
        "HEAD" => {
            let found = {
                let map = state.objects.lock().unwrap();
                map.get(&key)
                    .map(|v| (v.len(), format!("\"{:08x}\"", crc32fast::hash(v))))
            };
            match found {
                Some((len, etag)) => {
                    let len_str = len.to_string();
                    let raw = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {len_str}\r\nETag: {etag}\r\nLast-Modified: Sat, 19 Dec 2026 04:00:00 GMT\r\nConnection: close\r\n\r\n"
                    );
                    stream.write_all(raw.as_bytes()).await?;
                    stream.shutdown().await
                }
                None => write_http_response(&mut stream, "404 Not Found", &[], b"", true).await,
            }
        }
        "GET" if query_params.get("list-type").map(String::as_str) == Some("2") => {
            let prefix = query_params.get("prefix").cloned().unwrap_or_default();
            let start_after = query_params.get("start-after").cloned();
            let entries: Vec<(String, usize, String)> = {
                let map = state.objects.lock().unwrap();
                map.iter()
                    .filter(|(k, _)| k.starts_with(&prefix))
                    .filter(|(k, _)| {
                        start_after
                            .as_ref()
                            .is_none_or(|sa| k.as_str() > sa.as_str())
                    })
                    .map(|(k, v)| {
                        (
                            k.clone(),
                            v.len(),
                            format!("\"{:08x}\"", crc32fast::hash(v)),
                        )
                    })
                    .collect()
            };

            let mut xml =
                String::from(r#"<?xml version="1.0" encoding="UTF-8"?><ListBucketResult>"#);
            xml.push_str(&format!(
                "<Prefix>{}</Prefix><MaxKeys>1000</MaxKeys><IsTruncated>false</IsTruncated><KeyCount>{}</KeyCount>",
                xml_escape(&prefix),
                entries.len()
            ));
            for (k, sz, etag) in entries {
                xml.push_str(&format!(
                    "<Contents><Key>{}</Key><LastModified>2026-12-19T04:00:00.000Z</LastModified><ETag>{}</ETag><Size>{}</Size></Contents>",
                    xml_escape(&k),
                    xml_escape(&etag),
                    sz
                ));
            }
            xml.push_str("</ListBucketResult>");
            write_http_response(
                &mut stream,
                "200 OK",
                &[("Content-Type", "application/xml")],
                xml.as_bytes(),
                false,
            )
            .await
        }
        "GET" => {
            let data_opt = {
                let map = state.objects.lock().unwrap();
                map.get(&key).cloned()
            };
            let Some(data) = data_opt else {
                let xml = r#"<?xml version="1.0" encoding="UTF-8"?><Error><Code>NoSuchKey</Code><Message>The specified key does not exist.</Message></Error>"#;
                return write_http_response(
                    &mut stream,
                    "404 Not Found",
                    &[("Content-Type", "application/xml")],
                    xml.as_bytes(),
                    false,
                )
                .await;
            };

            let etag = format!("\"{:08x}\"", crc32fast::hash(&data));
            if let Some(range_hdr) = headers.get("range") {
                if let Some((start, end_opt)) = parse_byte_range(range_hdr) {
                    if data.is_empty() || start >= data.len() {
                        return write_http_response(
                            &mut stream,
                            "200 OK",
                            &[("ETag", &etag)],
                            b"",
                            false,
                        )
                        .await;
                    }
                    let end = end_opt.unwrap_or(data.len() - 1).min(data.len() - 1);
                    let slice = &data[start..=end];
                    let content_range = format!("bytes {}-{}/{}", start, end, data.len());
                    return write_http_response(
                        &mut stream,
                        "206 Partial Content",
                        &[
                            ("ETag", &etag),
                            ("Content-Range", &content_range),
                            ("Last-Modified", "Sat, 19 Dec 2026 04:00:00 GMT"),
                        ],
                        slice,
                        false,
                    )
                    .await;
                }
            }

            write_http_response(
                &mut stream,
                "200 OK",
                &[
                    ("ETag", &etag),
                    ("Last-Modified", "Sat, 19 Dec 2026 04:00:00 GMT"),
                ],
                &data,
                false,
            )
            .await
        }
        "DELETE" => {
            state.objects.lock().unwrap().remove(&key);
            write_http_response(&mut stream, "204 No Content", &[], b"", false).await
        }
        "POST" if raw_query == "delete" || query_params.contains_key("delete") => {
            let body_str = String::from_utf8_lossy(body);
            let mut deleted_keys = Vec::new();
            let mut rest = body_str.as_ref();
            while let Some(s) = rest.find("<Key>") {
                let after_open = &rest[s + 5..];
                if let Some(e) = after_open.find("</Key>") {
                    let k = xml_unescape(&after_open[..e]);
                    deleted_keys.push(k);
                    rest = &after_open[e + 6..];
                } else {
                    break;
                }
            }
            {
                let mut map = state.objects.lock().unwrap();
                for k in &deleted_keys {
                    map.remove(k);
                }
            }
            let mut xml = String::from(r#"<?xml version="1.0" encoding="UTF-8"?><DeleteResult>"#);
            for k in &deleted_keys {
                xml.push_str(&format!("<Deleted><Key>{}</Key></Deleted>", xml_escape(k)));
            }
            xml.push_str("</DeleteResult>");
            write_http_response(
                &mut stream,
                "200 OK",
                &[("Content-Type", "application/xml")],
                xml.as_bytes(),
                false,
            )
            .await
        }
        _ => write_http_response(&mut stream, "405 Method Not Allowed", &[], b"", false).await,
    }
}

async fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    headers: &[(&str, &str)],
    body: &[u8],
    head_only: bool,
) -> std::io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).await?;
    if !head_only && !body.is_empty() {
        stream.write_all(body).await?;
    }
    stream.shutdown().await
}

fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_query(q: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for pair in q.split('&') {
        if pair.is_empty() {
            continue;
        }
        match pair.split_once('=') {
            Some((k, v)) => {
                out.insert(percent_decode(k), percent_decode(v));
            }
            None => {
                out.insert(percent_decode(pair), String::new());
            }
        }
    }
    out
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex_str) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex_str, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_byte_range(hdr: &str) -> Option<(usize, Option<usize>)> {
    let spec = hdr.trim().strip_prefix("bytes=")?;
    let (s, e) = spec.split_once('-')?;
    let start: usize = s.parse().ok()?;
    let end = if e.is_empty() {
        None
    } else {
        Some(e.parse().ok()?)
    };
    Some((start, end))
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn xml_unescape(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&amp;", "&")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_oss_wire_protocol_forbid_overwrite_emulator() {
    let oss = OssEmulatorServer::start("kallima-oss-ci").await;
    let tmp = tempfile::tempdir().unwrap();

    let make_cfg = |cache_sub: &str| EngineConfig {
        storage: StorageConfig::Oss {
            bucket: oss.bucket.clone(),
            endpoint: oss.endpoint.clone(),
            access_key_id: Some("LTAI5tMockKeyIdForTest".into()),
            access_key_secret: Some("MockSecretKeyForOssWireProtocolTest".into()),
            prefix: Some("env_dev".into()),
        },
        cache: CacheConfig {
            dir: tmp.path().join(cache_sub),
            max_disk_bytes: 64 * 1024 * 1024,
            max_hot_namespaces: 16,
            idle_unload_secs: 30,
            eventual_window_ms: 5_000,
            ..CacheConfig::default()
        },
        compaction: CompactionConfig {
            concurrency: 1,
            writer_memory_bytes: 15 * 1024 * 1024,
            wal_count_threshold: 0,
            wal_bytes_threshold: 0,
            gc_grace_period_secs: 0,
            ..CompactionConfig::default()
        },
        default_fulltext_engine: "tantivy-split-v1".into(),
        default_vector_engine: "flat-sq8-v1".into(),
        ..EngineConfig::default()
    };

    // 1. 4 concurrent stateless writers contending on the same Aliyun OSS namespace!
    let mut handles = Vec::new();
    for w in 0..4usize {
        let eng = KallimaEngine::open(make_cfg(&format!("cache_w{w}"))).unwrap();
        handles.push(tokio::spawn(async move {
            for i in 0..4usize {
                eng.upsert(
                    "oss_tenant_alpha",
                    vec![UpsertDoc {
                        id: format!("doc_{w}_{i}"),
                        text: Some(format!(
                            "Aliyun OSS conditional write forbid overwrite 阿里云对象存储无锁并发 worker_{w} item_{i}"
                        )),
                        vector: Some(vec![1.0, (w as f32) * 0.1, (i as f32) * 0.1, 0.5]),
                        attributes: BTreeMap::from([
                            ("worker".into(), AttrValue::I64(w as i64)),
                            ("env".into(), AttrValue::String("oss".into())),
                        ]),
                        ttl_secs: None,
                        created_at_ms: None,
                     ..Default::default() }],
                )
                .await
                .unwrap();
            }
        }));
    }
    for h in handles {
        h.await.unwrap();
    }

    // Verify wire-level OSS invariants:
    // - Every request was signed with `Authorization: OSS ...`
    // - ZERO `If-None-Match` headers were sent (which Aliyun OSS rejects with 400 NotImplemented)
    // - Every WAL PUT carried `x-oss-forbid-overwrite: true` and HTTP 409 conflicts occurred & recovered!
    assert_eq!(oss.state.saw_if_none_match.load(Ordering::Relaxed), 0);
    assert!(oss.state.signed_requests.load(Ordering::Relaxed) >= 16);
    assert!(oss.state.forbid_overwrite_puts.load(Ordering::Relaxed) >= 16);
    assert!(
        oss.state.forbid_overwrite_conflicts.load(Ordering::Relaxed) > 0,
        "expected genuine HTTP 409 FileAlreadyExists conflicts across 4 concurrent writers"
    );

    // 2. Compact all 16 WALs into `.kseg` + numbered Manifest on OSS and purge due GC (`grace = 0`)
    let verifier = KallimaEngine::open(make_cfg("cache_verifier")).unwrap();
    let rep = verifier.compact("oss_tenant_alpha").await.unwrap();
    assert!(rep.performed);
    assert_eq!(rep.live_docs, 16);
    assert_eq!(rep.new_epoch, 1);

    // 3. Cold-start fresh engine on empty cache directory and run hybrid bilingual query over OSS HTTP!
    let cold_reader = KallimaEngine::open(make_cfg("cache_cold")).unwrap();
    let q_resp = cold_reader
        .query(
            "oss_tenant_alpha",
            QueryRequest {
                text: Some("阿里云对象存储无锁并发".into()),
                vector: Some(vec![1.0, 0.1, 0.1, 0.5]),
                top_k: 20,
                filter: Some(Filter::Eq {
                    field: "env".into(),
                    value: AttrValue::String("oss".into()),
                }),
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(q_resp.cache_status, CacheStatus::Cold);
    assert_eq!(q_resp.results.len(), 16);

    // Warm/Hot follow-up check
    let hot_resp = cold_reader
        .query(
            "oss_tenant_alpha",
            QueryRequest {
                filter: Some(Filter::Eq {
                    field: "worker".into(),
                    value: AttrValue::I64(2),
                }),
                top_k: 10,
                consistency: ConsistencyLevel::Eventual,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(hot_resp.cache_status, CacheStatus::Hot);
    assert_eq!(hot_resp.results.len(), 4);

    // 4. `delete_namespace` must leave only the generation fence under `env_dev/ns/oss_tenant_alpha/`!
    let purged = cold_reader
        .delete_namespace("oss_tenant_alpha")
        .await
        .unwrap();
    assert!(purged >= 2);
    let remaining_keys: Vec<String> = oss
        .state
        .objects
        .lock()
        .unwrap()
        .keys()
        .filter(|k| k.contains("oss_tenant_alpha"))
        .cloned()
        .collect();
    assert_eq!(remaining_keys.len(), 1, "{remaining_keys:?}");
    assert!(remaining_keys[0].ends_with("/incarnations/00000000000000000001"));
    assert_eq!(oss.state.saw_if_none_match.load(Ordering::Relaxed), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_concurrent_compaction_cas_race_and_zero_orphan_leak() {
    let tmp = tempfile::tempdir().unwrap();
    let obj_dir = tmp.path().join("obj");
    let clock = Arc::new(ManualClock::new(1_766_100_000_000));

    let make_engine = |cache_name: &str| {
        let cfg = EngineConfig {
            storage: StorageConfig::Local {
                local_root: obj_dir.clone(),
            },
            cache: CacheConfig {
                dir: tmp.path().join(cache_name),
                max_disk_bytes: 64 * 1024 * 1024,
                max_hot_namespaces: 16,
                idle_unload_secs: 30,
                eventual_window_ms: 5_000,
                ..CacheConfig::default()
            },
            compaction: CompactionConfig {
                concurrency: 1,
                writer_memory_bytes: 15 * 1024 * 1024,
                wal_count_threshold: 0,
                wal_bytes_threshold: 0,
                gc_grace_period_secs: 60,
                ..CompactionConfig::default()
            },
            default_fulltext_engine: "tantivy-split-v1".into(),
            default_vector_engine: "flat-sq8-v1".into(),
            ..EngineConfig::default()
        };
        let store = Arc::new(StorageClient::from_config(&cfg.storage).unwrap());
        KallimaEngine::open_with(cfg, default_registry(), clock.clone(), store).unwrap()
    };

    let eng_a = make_engine("cache_a");
    let eng_b = make_engine("cache_b");

    // Seed 24 initial WAL documents
    for i in 0..24usize {
        eng_a
            .upsert(
                "chaos_race_ns",
                vec![UpsertDoc {
                    id: format!("init_{i:02}"),
                    text: Some(format!("initial memory payload {i} 并发压缩竞争测试")),
                    vector: Some(vec![1.0, (i as f32) * 0.02, 0.5, 0.1]),
                    attributes: BTreeMap::from([(
                        "phase".into(),
                        AttrValue::String("init".into()),
                    )]),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                }],
            )
            .await
            .unwrap();
    }

    // Launch competing compactors on two separate engine instances alongside concurrent writes & reads!
    let c1_eng = eng_a.clone();
    let c2_eng = eng_b.clone();
    let writer_eng = eng_a.clone();
    let reader_eng = eng_b.clone();

    let comp_1 = tokio::spawn(async move { c1_eng.compact("chaos_race_ns").await });
    let comp_2 = tokio::spawn(async move { c2_eng.compact("chaos_race_ns").await });

    let live_writer = tokio::spawn(async move {
        // Delete init_00 and init_01, and insert 10 fresh documents during compaction
        writer_eng
            .delete("chaos_race_ns", vec!["init_00".into(), "init_01".into()])
            .await
            .unwrap();
        for j in 0..10usize {
            writer_eng
                .upsert(
                    "chaos_race_ns",
                    vec![UpsertDoc {
                        id: format!("concurrent_{j:02}"),
                        text: Some(format!(
                            "concurrent write during compaction {j} 零丢数据校验"
                        )),
                        vector: Some(vec![0.8, 0.2, (j as f32) * 0.05, 0.4]),
                        attributes: BTreeMap::from([(
                            "phase".into(),
                            AttrValue::String("concurrent".into()),
                        )]),
                        ttl_secs: None,
                        created_at_ms: None,
                        ..Default::default()
                    }],
                )
                .await
                .unwrap();
        }
    });

    let live_reader = tokio::spawn(async move {
        for _ in 0..12 {
            let res = reader_eng
                .query(
                    "chaos_race_ns",
                    QueryRequest {
                        text: Some("测试".into()),
                        top_k: 50,
                        consistency: ConsistencyLevel::Strong,
                        ..QueryRequest::default()
                    },
                )
                .await
                .unwrap();
            assert!(
                res.results.len() >= 22,
                "concurrent reader saw unexpected drop in visible docs: {}",
                res.results.len()
            );
            tokio::task::yield_now().await;
        }
    });

    let (r1, r2, w_res, rd_res) = tokio::join!(comp_1, comp_2, live_writer, live_reader);
    w_res.unwrap();
    rd_res.unwrap();

    // At least one compactor must succeed; the other either succeeded on next epoch or cleanly aborted on CAS conflict.
    let mut successes = 0;
    for r in [r1.unwrap(), r2.unwrap()] {
        match r {
            Ok(_) => successes += 1,
            Err(KallimaError::PreconditionFailed(_)) => {}
            Err(other) => panic!("unexpected compaction error: {other:?}"),
        }
    }
    assert!(successes >= 1);

    // Advance past grace period (60s -> advance 120s) and run final convergence compaction + GC!
    clock.advance_ms(120_000);
    let final_rep = eng_a.compact("chaos_race_ns").await.unwrap();
    assert!(final_rep.performed);
    assert_eq!(final_rep.live_docs, 32); // 24 initial - 2 deleted + 10 concurrent

    // Advance another 120s and run one more GC sweep so all superseded WALs, Manifests, and old segments are physically purged.
    clock.advance_ms(120_000);
    let gc_rep = eng_a.compact("chaos_race_ns").await.unwrap();
    assert!(gc_rep.performed);

    // Inspect raw storage keys: ZERO orphaned `.kseg` files or leaked superseded manifests/WALs!
    let store = StorageClient::from_config(&StorageConfig::Local {
        local_root: obj_dir.clone(),
    })
    .unwrap();
    let all_keys = store
        .list_prefix(&store.ns_prefix("chaos_race_ns"))
        .await
        .unwrap();
    let seg_keys: Vec<_> = all_keys
        .iter()
        .filter(|p| p.as_ref().contains("/segments/"))
        .collect();
    let wal_keys: Vec<_> = all_keys
        .iter()
        .filter(|p| p.as_ref().contains("/wal/"))
        .collect();
    assert_eq!(
        seg_keys.len(),
        1,
        "expected exactly 1 active .kseg and 0 orphans, found: {seg_keys:?}"
    );
    assert!(
        wal_keys.is_empty(),
        "expected 0 unpurged compacted WAL files after grace period, found: {wal_keys:?}"
    );

    // Cold verify all 32 expected document IDs on a brand-new engine instance!
    let eng_cold = make_engine("cache_final_verify");
    let final_q = eng_cold
        .query(
            "chaos_race_ns",
            QueryRequest {
                top_k: 100,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    let got_ids: HashSet<String> = final_q.results.into_iter().map(|d| d.id).collect();
    assert_eq!(got_ids.len(), 32);
    assert!(!got_ids.contains("init_00"));
    assert!(!got_ids.contains("init_01"));
    for i in 2..24 {
        assert!(got_ids.contains(&format!("init_{i:02}")));
    }
    for j in 0..10 {
        assert!(got_ids.contains(&format!("concurrent_{j:02}")));
    }
}

#[tokio::test]
async fn test_live_aliyun_oss_smoke_if_env_present() {
    let Some(oss_storage) = StorageConfig::oss_from_env() else {
        println!(
            "[skip] KALLIMA_OSS_BUCKET not set; set KALLIMA_OSS_* env vars to run live Aliyun OSS smoke test."
        );
        return;
    };

    let tmp = tempfile::tempdir().unwrap();
    let ns = format!("oss_smoke_{}", Ulid::new().to_string().to_ascii_lowercase());
    let store = Arc::new(StorageClient::from_config(&oss_storage).unwrap());

    // 1. Direct `x-oss-forbid-overwrite: true` duplicate WAL test against live Aliyun OSS
    let probe_ns = format!("{ns}_probe");
    let probe_batch = WalBatch {
        seq: 1,
        written_at_ms: 1_766_100_000_000,
        ops: vec![WalOp::Delete {
            id: "probe_doc".into(),
        }],
    };
    append_wal_conditional(&store, &probe_ns, &probe_batch)
        .await
        .expect("first conditional WAL put to live OSS failed");
    let dup = append_wal_conditional(&store, &probe_ns, &probe_batch).await;
    assert!(
        matches!(dup, Err(KallimaError::AlreadyExists(_))),
        "live OSS did not enforce x-oss-forbid-overwrite (check that bucket versioning is disabled!): {dup:?}"
    );
    store.purge_namespace_objects(&probe_ns).await.unwrap();

    // 2. Full KallimaEngine end-to-end lifecycle on live Aliyun OSS
    let make_cfg = |sub: &str| EngineConfig {
        storage: oss_storage.clone(),
        cache: CacheConfig {
            dir: tmp.path().join(sub),
            max_disk_bytes: 128 * 1024 * 1024,
            max_hot_namespaces: 16,
            idle_unload_secs: 30,
            eventual_window_ms: 5_000,
            ..CacheConfig::default()
        },
        compaction: CompactionConfig {
            concurrency: 1,
            writer_memory_bytes: 15 * 1024 * 1024,
            wal_count_threshold: 0,
            wal_bytes_threshold: 0,
            gc_grace_period_secs: 0,
            ..CompactionConfig::default()
        },
        default_fulltext_engine: "tantivy-split-v1".into(),
        default_vector_engine: "flat-sq8-v1".into(),
        ..EngineConfig::default()
    };

    let engine = KallimaEngine::open(make_cfg("cache_writer")).unwrap();
    engine
        .upsert(
            &ns,
            vec![
                UpsertDoc {
                    id: "m1".into(),
                    text: Some("Aliyun OSS live verification 阿里云实测混合检索".into()),
                    vector: Some(vec![0.9, 0.1, 0.0, 0.0]),
                    attributes: BTreeMap::from([("tag".into(), AttrValue::String("live".into()))]),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                },
                UpsertDoc {
                    id: "m2".into(),
                    text: Some("Kallima scale to zero agent memory 枯叶蝶冷启动唤醒".into()),
                    vector: Some(vec![0.1, 0.9, 0.0, 0.0]),
                    attributes: BTreeMap::from([("tag".into(), AttrValue::String("live".into()))]),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                },
            ],
        )
        .await
        .unwrap();

    let rep = engine.compact(&ns).await.unwrap();
    assert!(rep.performed && rep.live_docs == 2);

    let cold_engine = KallimaEngine::open(make_cfg("cache_cold_reader")).unwrap();
    let res = cold_engine
        .query(
            &ns,
            QueryRequest {
                text: Some("阿里云实测".into()),
                vector: Some(vec![0.9, 0.1, 0.0, 0.0]),
                top_k: 5,
                ..QueryRequest::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(res.cache_status, CacheStatus::Cold);
    assert_eq!(res.results[0].id, "m1");

    cold_engine.delete_namespace(&ns).await.unwrap();
}

#[tokio::test]
async fn test_corrupt_artifacts_and_non_contiguous_wal_safety() {
    use kallima_core::index::spi::BuildBudget;
    use kallima_core::types::{DistanceMetric, Document, VectorRecord};

    let tmp = tempfile::tempdir().unwrap();
    let reg = default_registry();
    let budget = BuildBudget::default();

    // 1. Corrupt `id_offsets` in KVEC (flat-sq8-v1) & KIVF (ivf-sq8-v1) must return CorruptArtifact, never panic!
    let records = vec![
        VectorRecord {
            doc_id: "doc_alpha".into(),
            vector: vec![1.0, 0.0, 0.0, 0.0],
        },
        VectorRecord {
            doc_id: "doc_beta".into(),
            vector: vec![0.0, 1.0, 0.0, 0.0],
        },
    ];

    for (id, offset_pos) in [("flat-sq8-v1", 32usize), ("ivf-sq8-v1", 64usize)] {
        let backend = reg.get_vector(id).unwrap();
        let art_path = tmp.path().join(format!("{id}_corrupt.bin"));
        backend
            .build(&records, 4, DistanceMetric::Cosine, &art_path, &budget)
            .unwrap();
        let mut bytes = std::fs::read(&art_path).unwrap();
        // Inject huge bogus u32 offset (0x7FFF_FFFF) into slot 0 start offset
        bytes[offset_pos..offset_pos + 4].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
        std::fs::write(&art_path, &bytes).unwrap();
        let err = match backend.open(&art_path) {
            Ok(_) => panic!("expected CorruptArtifact for {id}, but open() succeeded"),
            Err(e) => e,
        };
        assert!(
            matches!(err, KallimaError::CorruptArtifact(_)),
            "expected CorruptArtifact for {id}, got {err:?}"
        );
    }

    // 2. Corrupt KSPL footer entry bounds in tantivy-split-v1 must return CorruptArtifact!
    let ft_backend = reg.get_fulltext("tantivy-split-v1").unwrap();
    let ft_path = tmp.path().join("split_corrupt.bin");
    ft_backend
        .build(
            &[Document {
                id: "d1".into(),
                text: Some("corrupt split test".into()),
                vector: None,
                attributes: BTreeMap::new(),
                created_at_ms: 100,
                updated_at_ms: 100,
                expires_at_ms: None,
                ..Default::default()
            }],
            &ft_path,
            &budget,
        )
        .unwrap();
    let mut ft_bytes = std::fs::read(&ft_path).unwrap();
    // Corrupt footer_len (8 bytes before trailing "KSPL") to exceed file size
    let fl_pos = ft_bytes.len() - 12;
    ft_bytes[fl_pos..fl_pos + 8].copy_from_slice(&999_999_999u64.to_le_bytes());
    std::fs::write(&ft_path, &ft_bytes).unwrap();
    let ft_err = match ft_backend.open(&ft_path) {
        Ok(_) => panic!("expected CorruptArtifact for tantivy-split-v1"),
        Err(e) => e,
    };
    assert!(matches!(ft_err, KallimaError::CorruptArtifact(_)));

    // 3. Non-contiguous WAL gap (`seq=1` and `seq=3`, missing `seq=2`) MUST abort compaction before GC!
    let obj_dir = tmp.path().join("obj_gap");
    let cfg = EngineConfig {
        storage: StorageConfig::Local {
            local_root: obj_dir.clone(),
        },
        cache: CacheConfig {
            dir: tmp.path().join("cache_gap"),
            max_disk_bytes: 32 * 1024 * 1024,
            max_hot_namespaces: 8,
            idle_unload_secs: 0,
            eventual_window_ms: 5_000,
            ..CacheConfig::default()
        },
        compaction: CompactionConfig {
            concurrency: 1,
            writer_memory_bytes: 15 * 1024 * 1024,
            wal_count_threshold: 0,
            wal_bytes_threshold: 0,
            gc_grace_period_secs: 0,
            ..CompactionConfig::default()
        },
        ..EngineConfig::default()
    };
    let engine = KallimaEngine::open(cfg).unwrap();
    for i in 1..=3usize {
        engine
            .upsert(
                "wal_gap_ns",
                vec![UpsertDoc {
                    id: format!("g{i}"),
                    text: Some(format!("gap doc {i}")),
                    vector: None,
                    attributes: BTreeMap::new(),
                    ttl_secs: None,
                    created_at_ms: None,
                    ..Default::default()
                }],
            )
            .await
            .unwrap();
    }
    // Simulate accidental external deletion of WAL seq=2
    let raw_store = StorageClient::from_config(&StorageConfig::Local {
        local_root: obj_dir,
    })
    .unwrap();
    raw_store
        .delete_key(&raw_store.wal_key("wal_gap_ns", 2))
        .await
        .unwrap();

    let comp_err = engine.compact("wal_gap_ns").await;
    assert!(
        matches!(comp_err, Err(KallimaError::CorruptArtifact(_))),
        "expected CorruptArtifact on WAL sequence gap, got {comp_err:?}"
    );
    // Remaining WALs (1 and 3) must NOT have been deleted by GC!
    assert!(raw_store
        .exists(&raw_store.wal_key("wal_gap_ns", 1))
        .await
        .unwrap());
    assert!(raw_store
        .exists(&raw_store.wal_key("wal_gap_ns", 3))
        .await
        .unwrap());
}
