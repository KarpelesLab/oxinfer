use super::*;
use crate::server::{KeyRole, ServerOptions};
use crate::testdir::TestDir;

fn server(dir: &TestDir) -> Arc<Api> {
    let opts = ServerOptions::from_pairs(&format!(
        "listen=0.0.0.0:1;web=0;learn_dir=none;update_check=0;log=0;cache_dir={0}/cache;keys_dir={0}/keys;api_key=boot",
        dir.path().display()
    ))
    .unwrap();
    Api::new(opts).unwrap()
}

fn call(api: &Arc<Api>, method: &str, url: &str, key: &str, data: &[u8], status: u16) -> ApiResponse {
    let mut req = ApiRequest::new(method, url, None, data.to_vec());
    if !key.is_empty() {
        req = req.with_authorization(&format!("Bearer {key}"));
    }
    let r = api.handle(&req).collect();
    assert_eq!(r.status, status, "{method} {}", String::from_utf8_lossy(&r.body));
    r
}

fn json(r: ApiResponse) -> Value {
    serde_json::from_slice(&r.body).unwrap()
}

#[test]
fn signed_transfer_and_key_bound_lifetime() {
    let dir = TestDir::new("temporary-files");
    let api = server(&dir);
    let user = api.add_key(None, KeyRole::User).unwrap();
    let spec = br#"{"filename":"cat.png","content_type":"image/png","bytes":4}"#;
    call(&api, "POST", "/v1/files", "", spec, 401);
    let create = json(call(&api, "POST", "/v1/files", &user, spec, 200));
    let id = create["file_id"].as_str().unwrap();
    let put = create["upload_url"].as_str().unwrap();
    let path = format!("/v1/files/{id}");
    let content = format!("{path}/content");
    assert!(put.starts_with(&format!("{content}?")));
    assert!(create.get("download_url").is_none());
    assert_eq!(create["status"], "pending");
    call(&api, "GET", &content, &user, &[], 409);
    call(&api, "GET", &path, "boot", &[], 404);
    call(&api, "GET", put, "", &[], 403);
    call(&api, "PUT", &content, &user, b"abcd", 403);
    call(&api, "PUT", put, "", b"abc", 400);
    let bytes = b"\x00\xff\x80\n";
    let got = json(call(&api, "PUT", put, "", bytes, 200));
    assert_eq!(got["status"], "ready");
    assert_eq!(got["id"], id);
    assert_eq!(got["bytes"], 4);
    assert!(got.get("upload_url").is_none());
    call(&api, "PUT", put, "", b"oops", 409);
    let url = got["download_url"].as_str().unwrap();
    let download = call(&api, "GET", url, "", &[], 200);
    assert_eq!(download.body, bytes);
    assert_eq!(download.content_type, "image/png");
    assert_eq!(call(&api, "GET", &content, &user, &[], 200).body, bytes);
    call(&api, "GET", &content, "boot", &[], 404);
    call(&api, "PUT", url, "", bytes, 403);
    call(&api, "GET", &url.replace("expires=", "expires=1"), "", &[], 403);
    call(&api, "GET", &url.replace("sig=", "sig=0"), "", &[], 403);
    let second = json(call(&api, "POST", "/files", &user, spec, 200));
    call(&api, "GET", &url.replace(id, second["id"].as_str().unwrap()), "", &[], 403);
    call(&api, "DELETE", &path, "boot", &[], 404);
    let refreshed = json(call(&api, "GET", &path, &user, &[], 200));
    assert_eq!(refreshed["file_id"], id);
    assert!(refreshed["download_url"].is_string());
    call(&api, "DELETE", &path, &user, &[], 200);
    call(&api, "GET", url, "", &[], 404);
    let next = second["file_id"].as_str().unwrap();
    api.files.entries().items.get_mut(next).unwrap().deadline = Instant::now();
    api.files.sweep();
    call(&api, "PUT", second["upload_url"].as_str().unwrap(), "", bytes, 404);
    assert!(api.files.entries().items.is_empty());
}

#[test]
fn validate_metadata_and_bound_pending_files() {
    let dir = TestDir::new("file-limits");
    let api = server(&dir);
    for v in [
        json!({"bytes":0}),
        json!({"filename":"../bad"}),
        json!({"content_type":"image/png\r\nother:x"}),
        json!({"filename":"x\"y"}),
    ] {
        call(&api, "POST", "/v1/files", "boot", v.to_string().as_bytes(), 400);
    }
    call(&api, "POST", "/v1/files", "boot", br#"{"bytes":999999999}"#, 413);
    for _ in 0..MAX_PENDING {
        call(&api, "POST", "/v1/files", "boot", b"{}", 200);
    }
    call(&api, "POST", "/v1/files", "boot", b"{}", 507);
    let other = api.add_key(None, KeyRole::User).unwrap();
    call(&api, "POST", "/v1/files", &other, b"{}", 200);
    assert_eq!(api.files.entries().items.len(), MAX_PENDING + 1);
}

#[test]
fn multipart_file_and_racing_writers() {
    let dir = TestDir::new("file-multipart");
    let api = server(&dir);
    let req=ApiRequest::new("POST","/v1/files",Some("multipart/form-data; boundary=x"),
        b"--x\r\nContent-Disposition: form-data; name=\"file\"; filename=\"note.txt\"\r\nContent-Type: text/plain\r\n\r\nhello\r\n--x--\r\n".to_vec())
        .with_authorization("Bearer boot");
    let uploaded = json(api.handle(&req).collect());
    assert_eq!(uploaded["filename"], "note.txt");
    assert_eq!(
        call(&api, "GET", uploaded["download_url"].as_str().unwrap(), "", &[], 200).body,
        b"hello"
    );
    let v = json(call(&api, "POST", "/v1/files", "boot", b"{}", 200));
    let url = v["upload_url"].as_str().unwrap();
    let mut statuses = std::thread::scope(|scope| {
        let send = |i| api.handle(&ApiRequest::new("PUT", url, None, vec![i; 4])).collect().status;
        let a = scope.spawn(move || send(1));
        [send(2), a.join().unwrap()]
    });
    statuses.sort();
    assert_eq!(statuses, [200, 409]);
}
