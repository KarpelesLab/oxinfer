//! Tests of the `/v1/fhe` endpoints against the request handler, on the insecure test set.

use super::*;
use crate::fhe::SecretKey;
use crate::fhe::model::{argmax, decrypt_output, encrypt_prompt};
use crate::fhe::rng::SeedEntropy;
use crate::server::ServerOptions;

const SET: &str = "insecure-n10-l14";

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("oxinfer-fhe-test-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn api(opts: &str) -> Arc<Api> {
    let mut o = ServerOptions::from_pairs(opts).unwrap();
    o.set("log", "0").unwrap();
    o.set("update_check", "0").unwrap();
    o.set("keys_dir", "none").unwrap();
    Api::new(o).unwrap()
}

fn send(api: &Arc<Api>, method: &str, path: &str, body: &[u8]) -> (u16, Vec<u8>) {
    let r = api
        .handle(&ApiRequest::new(method, path, Some("application/octet-stream"), body.to_vec()))
        .collect();
    (r.status, r.body)
}

fn ask(api: &Arc<Api>, method: &str, path: &str, body: &[u8]) -> (u16, Value) {
    let (status, out) = send(api, method, path, body);
    (status, serde_json::from_slice(&out).unwrap_or(Value::Null))
}

fn sha(b: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(b);
    let d: [u8; 32] = h.finalize();
    hex(&d)
}

/// Waits for a job to end; its record.
fn finished(a: &Arc<Api>, id: &str) -> Value {
    let t = std::time::Instant::now();
    loop {
        let (_, j) = ask(a, "GET", &format!("/v1/fhe/jobs/{id}?wait=5"), b"");
        if j["status"] == "done" || j["status"] == "failed" {
            return j;
        }
        assert!(t.elapsed().as_secs() < 300, "the job did not finish: {j}");
    }
}

#[test]
fn off_unless_asked_for() {
    let a = api("");
    assert_eq!(ask(&a, "GET", "/v1/fhe", b"").0, 404);
    assert_eq!(ask(&a, "POST", "/v1/fhe/keys", b"{}").0, 404);
}

/// The whole flow against the request handler: discovery, key upload in chunks, a job, its
/// output decrypted by the client, which alone holds the secret key.
#[test]
fn a_client_runs_the_tiny_transformer() {
    let tmp = TempDir::new("flow");
    let a = api(&format!("fhe=1;fhe_insecure=1;fhe_dir={}", tmp.0.display()));
    // Discovery: both models, with the secure set and the test set.
    let (status, info) = ask(&a, "GET", "/v1/fhe", b"");
    assert_eq!(status, 200);
    assert_eq!(info["protocol"], PROTOCOL);
    let offers = info["models"].as_array().unwrap();
    assert_eq!(offers.len(), 4);
    let offer = offers
        .iter()
        .find(|m| m["id"] == "tiny-attn-v0" && m["parameter_set"] == SET)
        .unwrap();
    assert_eq!(offer["circuit"]["depth"], 14);
    let set = info["parameter_sets"].as_array().unwrap().iter().find(|p| p["id"] == SET).unwrap();
    assert_eq!(set["insecure"], true);

    // The client: its own context from the discovered set, its secret key, the keys the
    // discovery asks for.
    let ctx = Context::new(Params::named(SET).unwrap());
    assert_eq!(set["sha256"], hex(ctx.id()).as_str());
    assert_eq!(set["q"].as_array().unwrap().len(), 15);
    assert_eq!(set["q"][0], ctx.params.q[0].to_string().as_str());
    let model = Model::build("tiny-attn-v0").unwrap();
    assert_eq!(offer["circuit"]["input"]["scale"].as_f64(), Some(ctx.scale_at(14)));
    let mut ent = SeedEntropy::new(b"client");
    let sk = SecretKey::generate(&ctx, &mut ent);
    let mut plan = KeyPlan {
        relin: offer["evaluation_keys"]["relinearisation"]["max_level"]
            .as_u64()
            .map(|l| l as usize),
        ..Default::default()
    };
    for r in offer["evaluation_keys"]["rotations"].as_array().unwrap() {
        plan.rotations
            .insert(r["rotation"].as_u64().unwrap() as usize, r["max_level"].as_u64().unwrap() as usize);
        assert_eq!(
            r["galois_element"].as_u64().unwrap() as usize,
            ctx.galois_element(r["rotation"].as_u64().unwrap() as usize)
        );
    }
    assert_eq!(plan, model.key_plan(ctx.slots()).unwrap());
    let keys = EvalKeys::generate(&ctx, &sk, &plan, &mut ent);
    let objects: Vec<Vec<u8>> = keys
        .relin
        .iter()
        .chain(keys.galois.values())
        .map(|k| wire::write_switch_key(&ctx, k))
        .collect();
    assert_eq!(
        objects.iter().map(Vec::len).sum::<usize>() as u64,
        offer["evaluation_keys"]["bytes"].as_u64().unwrap()
    );
    let list: Vec<Value> = objects.iter().map(|b| json!({ "sha256": sha(b), "size": b.len() })).collect();
    let (status, set) = ask(
        &a,
        "POST",
        "/v1/fhe/keys",
        json!({ "parameter_set": SET, "objects": list }).to_string().as_bytes(),
    );
    assert_eq!(status, 200, "{set}");
    let id = set["id"].as_str().unwrap().to_string();
    assert_eq!(set["complete"], false);

    // A job before the keys are there is refused.
    let inputs = encrypt_prompt(&ctx, &sk, &model, b"encrypted", &mut ent).unwrap();
    let body = wire::write_container(&inputs.iter().map(|c| wire::write_ciphertext(&ctx, c)).collect::<Vec<_>>());
    assert_eq!(
        inputs
            .iter()
            .map(|_| offer["circuit"]["input"]["bytes_each"].as_u64().unwrap() as usize + 4)
            .sum::<usize>()
            + 8,
        body.len()
    );
    let job_path = format!("/v1/fhe/jobs?model=tiny-attn-v0&key={id}&parameter_set={SET}");
    let (status, e) = ask(&a, "POST", &job_path, &body);
    assert_eq!((status, e["error"]["code"].as_str()), (409, Some("fhe_key_incomplete")));

    // The upload: in two chunks each, a wrong offset answered with the right one, a repeat of
    // a finished object accepted.
    for (i, (bytes, entry)) in objects.iter().zip(&list).enumerate() {
        let path = format!("/v1/fhe/keys/{id}/objects/{}", entry["sha256"].as_str().unwrap());
        let half = bytes.len() / 2;
        if i == 0 {
            let (status, e) = ask(&a, "POST", &format!("{path}?offset=5"), &bytes[..half]);
            assert_eq!((status, e["error"]["code"].as_str()), (409, Some("fhe_offset")), "{e}");
            assert_eq!(ask(&a, "POST", &path, &bytes[..half]).0, 400);
        }
        let (status, v) = ask(&a, "POST", &format!("{path}?offset=0"), &bytes[..half]);
        assert_eq!(
            (status, v["received"].as_u64(), v["complete"].as_bool()),
            (200, Some(half as u64), Some(false))
        );
        if i == 0 {
            // One byte too many.
            let mut over = bytes[half..].to_vec();
            over.push(0);
            assert_eq!(ask(&a, "POST", &format!("{path}?offset={half}"), &over).0, 413);
        }
        let (status, v) = ask(&a, "POST", &format!("{path}?offset={half}"), &bytes[half..]);
        assert_eq!((status, v["complete"].as_bool()), (200, Some(true)), "{v}");
        let (status, v) = ask(&a, "POST", &format!("{path}?offset=0"), &bytes[..half]);
        assert_eq!((status, v["complete"].as_bool()), (200, Some(true)));
    }
    let (_, set) = ask(&a, "GET", &format!("/v1/fhe/keys/{id}"), b"");
    assert_eq!(set["complete"], true);
    assert_eq!(ask(&a, "GET", "/v1/fhe/keys", b"").1["data"].as_array().unwrap().len(), 1);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir = tmp.0.join("keys").join(&id);
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&dir), 0o700);
        for e in std::fs::read_dir(&dir).unwrap().flatten() {
            assert_eq!(mode(&e.path()), 0o600, "{}", e.path().display());
        }
    }

    // The job.
    let (status, job) = ask(&a, "POST", &job_path, &body);
    assert_eq!(status, 202, "{job}");
    let jid = job["id"].as_str().unwrap().to_string();
    let job = finished(&a, &jid);
    assert_eq!(job["status"], "done", "{job}");
    assert_eq!(job["stages"].as_array().unwrap().len(), 8);
    let (status, out) = send(&a, "GET", &format!("/v1/fhe/jobs/{jid}/output"), b"");
    assert_eq!(status, 200);
    assert_eq!(out.len() as u64, offer["circuit"]["output"]["bytes"].as_u64().unwrap() + 12);
    let parts = wire::read_container(&out).unwrap();
    let ct = wire::read_ciphertext(&ctx, parts[0]).unwrap();
    let scores = decrypt_output(&ctx, &sk, &model, &ct).unwrap();
    let want = model.polynomial(b"encrypted");
    let err = scores.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(err < 1e-2, "{err}");
    assert_eq!(argmax(&scores), argmax(&model.exact(b"encrypted")));

    // What is refused: a truncated body, one ciphertext, an unknown model, an unknown key set,
    // a key set name that is a path.
    assert_eq!(ask(&a, "POST", &job_path, &body[..body.len() - 3]).0, 400);
    let one = wire::write_container(&[wire::write_ciphertext(&ctx, &inputs[0])]);
    assert_eq!(ask(&a, "POST", &job_path, &one).0, 400);
    assert_eq!(ask(&a, "POST", &format!("/v1/fhe/jobs?model=nope&key={id}"), &body).0, 404);
    assert_eq!(ask(&a, "POST", "/v1/fhe/jobs?model=tiny-attn-v0&key=fk_00", &body).0, 404);
    assert_eq!(ask(&a, "POST", "/v1/fhe/jobs?model=tiny-attn-v0&key=../x", &body).0, 404);
    // A ciphertext that parses but is not at the circuit's scale fails the job, with words.
    let mut bad = inputs[0].clone();
    bad.scale *= 2.0;
    let odd = wire::write_container(&[wire::write_ciphertext(&ctx, &bad), wire::write_ciphertext(&ctx, &inputs[1])]);
    let (status, j) = ask(&a, "POST", &job_path, &odd);
    assert_eq!(status, 202);
    let bad_id = j["id"].as_str().unwrap().to_string();
    let j = finished(&a, &bad_id);
    assert_eq!(j["status"], "failed");
    assert!(j["error"].as_str().unwrap().contains("scale"), "{j}");
    assert_eq!(ask(&a, "GET", &format!("/v1/fhe/jobs/{bad_id}/output"), b"").0, 409);

    // Deletion.
    assert_eq!(ask(&a, "DELETE", &format!("/v1/fhe/jobs/{jid}"), b"").0, 200);
    assert_eq!(ask(&a, "GET", &format!("/v1/fhe/jobs/{jid}"), b"").0, 404);
    assert_eq!(ask(&a, "DELETE", &format!("/v1/fhe/keys/{id}"), b"").0, 200);
    assert!(!tmp.0.join("keys").join(&id).exists());
    assert_eq!(ask(&a, "GET", &format!("/v1/fhe/keys/{id}"), b"").0, 404);
    assert_eq!(ask(&a, "PATCH", "/v1/fhe/keys", b"").0, 405);
    assert_eq!(ask(&a, "GET", "/v1/fhe/nothing", b"").0, 404);
}

#[test]
fn uploads_are_checked() {
    let tmp = TempDir::new("checks");
    let a = api(&format!("fhe=1;fhe_insecure=1;fhe_dir={}", tmp.0.display()));
    let ctx = Context::new(Params::named(SET).unwrap());
    let create = |objects: Value| {
        ask(
            &a,
            "POST",
            "/v1/fhe/keys",
            json!({ "parameter_set": SET, "objects": objects }).to_string().as_bytes(),
        )
    };
    assert_eq!(create(json!([])).0, 400);
    assert_eq!(create(json!([{ "sha256": "../../etc", "size": 10 }])).0, 400);
    assert_eq!(create(json!([{ "sha256": "0".repeat(64), "size": 1u64 << 40 }])).0, 413);
    let (status, e) = ask(&a, "POST", "/v1/fhe/keys", br#"{"parameter_set":"nope","objects":[]}"#);
    assert_eq!(status, 404, "{e}");
    // An object that is not its name, then one that is not a key: both refused when complete.
    let junk = vec![7u8; 1000];
    let wrong = "0".repeat(64);
    let (_, set) = create(json!([{ "sha256": wrong, "size": 1000 }, { "sha256": sha(&junk), "size": 1000 }]));
    let id = set["id"].as_str().unwrap();
    for name in [wrong.clone(), sha(&junk)] {
        let (status, e) = ask(&a, "POST", &format!("/v1/fhe/keys/{id}/objects/{name}?offset=0"), &junk);
        assert_eq!((status, e["error"]["code"].as_str()), (422, Some("fhe_bad_object")), "{e}");
        // It can be sent again from the start.
        assert_eq!(ask(&a, "GET", &format!("/v1/fhe/keys/{id}"), b"").1["objects"][0]["received"], 0);
    }
    let other = "1".repeat(64);
    assert_eq!(
        ask(&a, "POST", &format!("/v1/fhe/keys/{id}/objects/{other}?offset=0"), &junk).0,
        404
    );
    // A key set that is complete but lacks what the model needs: the job says what.
    let sk = SecretKey::generate(&ctx, &mut SeedEntropy::new(b"k"));
    let key = wire::write_switch_key(&ctx, &crate::fhe::SwitchKey::relin(&ctx, &sk, 1, &mut SeedEntropy::new(b"r")));
    let (_, set) = create(json!([{ "sha256": sha(&key), "size": key.len() }]));
    let id = set["id"].as_str().unwrap();
    let (status, v) = ask(&a, "POST", &format!("/v1/fhe/keys/{id}/objects/{}?offset=0", sha(&key)), &key);
    assert_eq!((status, v["complete"].as_bool()), (200, Some(true)), "{v}");
    let model = Model::build("mlp-v0").unwrap();
    let inputs = encrypt_prompt(&ctx, &sk, &model, b"x", &mut SeedEntropy::new(b"e")).unwrap();
    let body = wire::write_container(&[wire::write_ciphertext(&ctx, &inputs[0])]);
    let (status, j) = ask(&a, "POST", &format!("/v1/fhe/jobs?model=mlp-v0&key={id}"), &body);
    assert_eq!(status, 202, "{j}");
    let j = finished(&a, j["id"].as_str().unwrap());
    assert!(j["error"].as_str().unwrap().contains("the key set lacks"), "{j}");
}

/// A user key runs inference on the models; it has no access to these endpoints.
#[test]
fn admin_only() {
    let tmp = TempDir::new("admin");
    let a = api(&format!("fhe=1;fhe_dir={}", tmp.0.display()));
    let user = a.add_key(Some("u"), crate::server::keys::Role::User).unwrap();
    let admin = a.add_key(Some("a"), crate::server::keys::Role::Admin).unwrap();
    let with = |key: &str, method: &str, path: &str| {
        let r = ApiRequest::new(method, path, Some("application/json"), Vec::new()).with_authorization(&format!("Bearer {key}"));
        a.handle(&r).collect().status
    };
    assert_eq!(with(&user, "GET", "/v1/fhe"), 403);
    assert_eq!(with(&user, "POST", "/v1/fhe/jobs?model=mlp-v0&key=fk_0"), 403);
    assert_eq!(with(&admin, "GET", "/v1/fhe"), 200);
    // Not over a cluster link, whatever the member.
    let mut r = ApiRequest::new("GET", "/v1/fhe", None, Vec::new()).with_authorization(&format!("Bearer {admin}"));
    r.cluster = Some("node".into());
    assert_eq!(a.handle(&r).collect().status, 403);
    // Without the insecure flag only the 128-bit sets are offered.
    let r = ApiRequest::new("GET", "/v1/fhe", None, Vec::new()).with_authorization(&format!("Bearer {admin}"));
    let info: Value = serde_json::from_slice(&a.handle(&r).collect().body).unwrap();
    assert!(info["parameter_sets"].as_array().unwrap().iter().all(|p| p["insecure"] == false));
    assert_eq!(info["models"].as_array().unwrap().len(), 2);
}
