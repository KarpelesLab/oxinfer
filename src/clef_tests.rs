use super::*;

/// The tiny head of `tools/clef_head_ref.py`: hidden 24, width 16, 4 heads, feed-forward 20, 2
/// routing and 2 decoder layers.
const TINY: (usize, usize, usize, usize, usize, usize) = (24, 16, 4, 20, 2, 2);
const N: usize = 30;
const VOCAB: usize = 50;

/// `pattern` of the reference script: multiples of 1/64, exact in bf16.
fn pattern(salt: usize, n: usize, offset: f32, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|k| offset + scale * ((((k * 37 + salt * 101) % 23) as f32) - 11.0) / 64.0)
        .collect()
}

/// A head's tensors (name, shape) in name order, as `shapes()` of the reference script.
fn head_shapes(h: usize, w: usize, f: usize, routing: usize, layers: usize) -> Vec<(String, Vec<usize>)> {
    let mut s: Vec<(String, Vec<usize>)> = Vec::new();
    let mut add = |n: &str, shape: &[usize]| s.push((n.to_string(), shape.to_vec()));
    add("hidden_norm.weight", &[h]);
    add("hidden_norm.bias", &[h]);
    for n in [
        "memory_projection",
        "question_projection",
        "option_question_projection",
        "global_projection",
        "option_context_projection",
        "option_lexical_projection",
    ] {
        add(&format!("{n}.weight"), &[w, h]);
    }
    add("type_embedding.weight", &[3, w]);
    for n in ["option_summary_norm", "field_norm", "option_norm"] {
        add(&format!("{n}.weight"), &[w]);
        add(&format!("{n}.bias"), &[w]);
    }
    add("residual_scorer.0.weight", &[w, 4 * w]);
    add("residual_scorer.0.bias", &[w]);
    add("residual_scorer.3.weight", &[1, w]);
    add("residual_scorer.3.bias", &[1]);
    for n in ["prior_logit_scale", "joint_logit_scale", "residual_gate"] {
        add(n, &[]);
    }
    let attn = |add: &mut dyn FnMut(&str, &[usize]), p: &str| {
        add(&format!("{p}.in_proj_weight"), &[3 * w, w]);
        add(&format!("{p}.in_proj_bias"), &[3 * w]);
        add(&format!("{p}.out_proj.weight"), &[w, w]);
        add(&format!("{p}.out_proj.bias"), &[w]);
    };
    for i in 0..routing {
        let p = format!("evidence_layers.{i}");
        for n in ["query_norm", "memory_norm", "feedforward_norm"] {
            add(&format!("{p}.{n}.weight"), &[w]);
            add(&format!("{p}.{n}.bias"), &[w]);
        }
        attn(&mut add, &format!("{p}.attention"));
        add(&format!("{p}.feedforward.0.weight"), &[f, w]);
        add(&format!("{p}.feedforward.0.bias"), &[f]);
        add(&format!("{p}.feedforward.3.weight"), &[w, f]);
        add(&format!("{p}.feedforward.3.bias"), &[w]);
    }
    for i in 0..layers {
        let p = format!("layers.{i}");
        for n in ["norm1", "norm2", "norm3"] {
            add(&format!("{p}.{n}.weight"), &[w]);
            add(&format!("{p}.{n}.bias"), &[w]);
        }
        attn(&mut add, &format!("{p}.self_attn"));
        attn(&mut add, &format!("{p}.multihead_attn"));
        add(&format!("{p}.linear1.weight"), &[f, w]);
        add(&format!("{p}.linear1.bias"), &[f]);
        add(&format!("{p}.linear2.weight"), &[w, f]);
        add(&format!("{p}.linear2.bias"), &[w]);
    }
    s.sort();
    s
}

/// Writes `tensors` as a bf16 safetensors file.
fn write_bf16(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
    let mut header = Map::new();
    let mut data = Vec::new();
    for (name, shape, v) in tensors {
        let start = data.len();
        for &x in v {
            data.extend_from_slice(&f32_to_bf16(x).to_le_bytes());
        }
        header.insert(
            name.clone(),
            json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let mut h = serde_json::to_vec(&Value::Object(header)).unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    out.extend(data);
    std::fs::write(path, out).unwrap();
}

/// Writes the tiny head (`joint_head.safetensors`, `joint_head_config.json`) into `dir`.
fn write_tiny_head(dir: &Path) {
    let (h, w, heads, f, routing, layers) = TINY;
    write_head(dir, h, w, heads, f, routing, layers);
}

/// Writes a head of these sizes whose weights follow the reference script's patterns (the tiny
/// head's when the sizes are [`TINY`]'s).
fn write_head(dir: &Path, h: usize, w: usize, heads: usize, f: usize, routing: usize, layers: usize) {
    std::fs::create_dir_all(dir).unwrap();
    let shapes = head_shapes(h, w, f, routing, layers);
    let tensors: Vec<(String, Vec<usize>, Vec<f32>)> = shapes
        .into_iter()
        .enumerate()
        .map(|(salt, (name, shape))| {
            let n = shape.iter().product::<usize>();
            let norm_weight = name.contains("norm") && name.ends_with(".weight");
            let v = pattern(salt, n, if norm_weight { 1.0 } else { 0.0 }, 1.0);
            (name, shape, v)
        })
        .collect();
    write_bf16(&dir.join(HEAD_FILE), &tensors);
    let cfg = json!({"dropout": 0.1, "feedforward": f, "heads": heads, "hidden_size": h, "layers": layers,
                     "routing_layers": routing, "width": w});
    std::fs::write(dir.join(HEAD_CONFIG_FILE), serde_json::to_vec(&cfg).unwrap()).unwrap();
}

fn tiny_questions() -> Vec<EncodedQuestion> {
    let q = |kind, span, opts: &[(usize, usize)]| EncodedQuestion {
        id: String::new(),
        kind,
        question_span: span,
        option_spans: opts.to_vec(),
        option_ids: (0..opts.len()).map(|i| i.to_string()).collect(),
    };
    vec![
        q(QuestionType::Noul, (2, 5), &[(6, 9), (9, 12)]),
        q(QuestionType::Choice, (12, 14), &[(14, 16), (16, 19), (19, 22)]),
        q(QuestionType::Score, (22, 25), &[(25, 27), (27, 28), (28, 30)]),
    ]
}

fn temp_dir(what: &str) -> PathBuf {
    let d = crate::testdir::path(&format!("clef-{what}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The joint schema head against a numpy port of the release's `JointSchemaHead.forward`
/// (`tools/clef_head_ref.py`, float64; the port itself matches the release's torch class to
/// 1e-15 on these inputs), on a tiny head and inputs that both build from the same patterns.
#[test]
fn head_matches_the_reference() {
    let dir = temp_dir("head");
    write_tiny_head(&dir);
    let head = JointHead::load(&dir).unwrap();
    let (h, ..) = TINY;
    let hidden = pattern(2000, N * h, 0.0, 8.0);
    let lm = pattern(1000, VOCAB * h, 0.0, 1.0);
    let ids: Vec<u32> = (0..N).map(|i| ((i * 7 + 3) % VOCAB) as u32).collect();
    let got = head
        .forward(&hidden, &ids, &tiny_questions(), &|id, row| {
            row.copy_from_slice(&lm[id as usize * h..(id as usize + 1) * h]);
            Ok(())
        })
        .unwrap();
    // python3 tools/clef_head_ref.py
    let want: [&[f64]; 3] = [
        &[-0.418541725, 0.854130025],
        &[0.369805956, -0.173329248, 0.978551506],
        &[-0.0273893668, -0.166637652, -0.00652005336],
    ];
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.len(), w.len());
        for (a, b) in g.iter().zip(w) {
            assert!((*a as f64 - b).abs() < 2e-5, "{got:?} against {want:?}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Non-string values render as Python's `json.dumps(sort_keys=True, separators=(",", ":"),
/// ensure_ascii=False)` (expected strings from Python 3).
#[test]
fn render_as_python() {
    let v = json!({"invoice": {"vendor": "Acme", "total": 1250.0, "currency": "USD", "status": "overdue"}});
    assert_eq!(
        render(&v),
        r#"{"invoice":{"currency":"USD","status":"overdue","total":1250.0,"vendor":"Acme"}}"#
    );
    let v = json!({"b": [1, 2.5, -0.0, 1e16, 1.5e-5, 0.0001, 123456789012345.0, 1e-7, true, null],
                   "a": "é\n\t\"\\\u{1}\u{2028}x", "Z": {}});
    assert_eq!(
        render(&v),
        "{\"Z\":{},\"a\":\"é\\n\\t\\\"\\\\\\u0001\u{2028}x\",\"b\":[1,2.5,-0.0,1e+16,1.5e-05,0.0001,123456789012345.0,1e-07,true,null]}"
    );
    assert_eq!(render(&json!("as is: {\"x\"}")), "as is: {\"x\"}");
    for (x, s) in [
        (0.1, "0.1"),
        (1e16, "1e+16"),
        (1.5e16, "1.5e+16"),
        (1e-5, "1e-05"),
        (0.0001, "0.0001"),
        (123.0, "123.0"),
        (1e15, "1000000000000000.0"),
        (-2.5e-7, "-2.5e-07"),
        (5e-324, "5e-324"),
        (f64::MAX, "1.7976931348623157e+308"),
        (100.0, "100.0"),
        (0.5, "0.5"),
    ] {
        assert_eq!(py_float(x), s, "{x}");
    }
}

/// `systemone_answer` on fixed probabilities (expected bodies from the reference function).
#[test]
fn answers_as_the_reference() {
    let choice = Question::choice("status", "", [("paid", "a"), ("overdue", "b"), ("draft", "c")]);
    let p = |v: &[(&str, f64)]| v.iter().map(|(k, x)| (k.to_string(), *x)).collect::<Vec<_>>();
    let a = answer(&choice, &p(&[("draft", 0.24995), ("overdue", 0.62505), ("paid", 0.125)])).unwrap();
    assert_eq!(
        serde_json::to_string(&a.to_json()).unwrap(),
        r#"{"type":"choice","choice":"overdue","confidence":0.625,"probabilities":{"paid":0.125,"overdue":0.625,"draft":0.25}}"#
    );
    let score = Question::score("urgency", "", ["Can wait", "This week", "Today"]);
    let a = answer(&score, &p(&[("0", 0.1), ("1", 0.3), ("2", 0.6)])).unwrap();
    assert_eq!(
        serde_json::to_string(&a.to_json()).unwrap(),
        r#"{"type":"score","score":1.5,"confidence":0.6,"legend":{"0":"Can wait","1":"This week","2":"Today"},"probabilities":{"0":0.1,"1":0.3,"2":0.6}}"#
    );
    let noul = Question::noul("outage", "Is a service down?");
    let a = answer(&noul, &p(&[("true", 0.98765), ("false", 0.01235)])).unwrap();
    assert_eq!(serde_json::to_string(&a.to_json()).unwrap(), r#"{"type":"noul","noul":0.9877}"#);
}

/// The README's SystemOne request parses; the reference's validation errors.
#[test]
fn requests() {
    let r = Request::from_json(&readme_request()).unwrap();
    assert_eq!(r.model, "Cloudflare/clef-2");
    let ids: Vec<&str> = r.questions.iter().map(|q| q.id.as_str()).collect();
    assert_eq!(ids, ["department", "urgency", "outage"]);
    let opts: Vec<String> = r.questions[0].options().unwrap().into_iter().map(|o| o.0).collect();
    assert_eq!(opts, ["billing", "technical"]);
    let opts = r.questions[2].options().unwrap();
    assert_eq!(
        opts[0],
        ("true".into(), Some(json!("The proposition is true or the answer is yes.")))
    );
    let err = |v: Value| Request::from_json(&v).unwrap_err().to_string();
    assert_eq!(err(json!({"state": "x", "questions": {}})), "model and state are required");
    assert_eq!(
        err(json!({"model": "m", "state": "x", "questions": {}})),
        "at least one question is required"
    );
    assert_eq!(
        err(json!({"model": "m", "state": "x", "questions": {"q": {"type": "yes"}}})),
        "q: type must be noul, choice, or score"
    );
    assert_eq!(
        err(json!({"model": "m", "state": "x", "questions": {"q": {"type": "choice", "criteria": {}}}})),
        "q: criteria must not be empty"
    );
    // noul descriptions may be replaced or dropped (null).
    let q = Question {
        id: "q".into(),
        kind: QuestionType::Noul,
        instructions: None,
        criteria: Some(json!({"true": "Yes.", "false": null})),
    };
    assert_eq!(q.options().unwrap(), [("true".into(), Some(json!("Yes."))), ("false".into(), None)]);
}

fn readme_request() -> Value {
    json!({
        "model": "Cloudflare/clef-2",
        "state": "Our checkout started returning errors and orders are blocked.",
        "questions": {
            "department": {
                "type": "choice",
                "instructions": "Which team should handle the message?",
                "criteria": {"billing": "Payments or invoices", "technical": "Bugs or outages"},
            },
            "urgency": {"type": "score", "criteria": ["Can wait", "This week", "Today"]},
            "outage": {"type": "noul", "instructions": "Is a service down?"},
        },
    })
}

/// The tiny Qwen4 checkpoint's byte-level tokenizer.
fn byte_tok() -> Tokenizer {
    let v = crate::inkling::tiny::byte_tokenizer(&crate::qwen::tiny::SPECIAL, crate::qwen::tiny::SPECIAL_BASE);
    crate::tokenizer::from_value(&v).unwrap()
}

/// `encode_record`'s text, pieces and spans (a byte-level tokenizer: one token per byte, so the
/// spans are the pieces' byte ranges).
#[test]
fn encoding() {
    let tok = byte_tok();
    let req = Request::from_json(&readme_request()).unwrap();
    let enc = encode(&tok, &req, None).unwrap();
    let text = tok.decode(&enc.input_ids, false).unwrap();
    let want = concat!(
        "<|im_start|>system\nRead the complete state and schema. Decide every field jointly. Each answer ",
        "must be exactly one of that field's allowed options.<|im_end|>\n<|im_start|>user\nSTATE:\n",
        "Our checkout started returning errors and orders are blocked.",
        "\n\nSCHEMA FIELDS:\n",
        "\nFIELD 1\nID: department\nTYPE: choice\nINSTRUCTION: Which team should handle the message?\nALLOWED OPTIONS:\n",
        "OPTION 1: {\"description\":\"Payments or invoices\",\"option_id\":\"billing\"}\n",
        "OPTION 2: {\"description\":\"Bugs or outages\",\"option_id\":\"technical\"}\nEND FIELD\n",
        "\nFIELD 2\nID: urgency\nTYPE: score\nINSTRUCTION: urgency\nALLOWED OPTIONS:\n",
        "OPTION 1: {\"description\":\"Can wait\",\"option_id\":\"0\"}\n",
        "OPTION 2: {\"description\":\"This week\",\"option_id\":\"1\"}\n",
        "OPTION 3: {\"description\":\"Today\",\"option_id\":\"2\"}\nEND FIELD\n",
        "\nFIELD 3\nID: outage\nTYPE: noul\nINSTRUCTION: Is a service down?\nALLOWED OPTIONS:\n",
        "OPTION 1: {\"description\":\"The proposition is true or the answer is yes.\",\"option_id\":\"true\"}\n",
        "OPTION 2: {\"description\":\"The proposition is false or the answer is no.\",\"option_id\":\"false\"}\nEND FIELD\n",
        "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:",
    );
    assert_eq!(text, want);
    let piece = |s: (usize, usize)| tok.decode(&enc.input_ids[s.0..s.1], false).unwrap();
    let q = &enc.questions;
    assert_eq!(piece(q[0].question_span), "Which team should handle the message?");
    assert_eq!(piece(q[1].question_span), "urgency");
    assert_eq!(
        piece(q[2].option_spans[1]),
        "{\"description\":\"The proposition is false or the answer is no.\",\"option_id\":\"false\"}"
    );
    assert_eq!(q[1].option_ids, ["0", "1", "2"]);
    assert_eq!(q[2].option_ids, ["true", "false"]);
    // The state is truncated to fit `max_length`; media go after `STATE:\n`, then a newline.
    let mut short = req.clone();
    short.max_length = enc.input_ids.len() - 10;
    let e2 = encode(&tok, &short, Some("<think>")).unwrap();
    assert_eq!(e2.input_ids.len(), short.max_length);
    let t2 = tok.decode(&e2.input_ids, false).unwrap();
    let state = "Our checkout started returning errors and orders are blocked.";
    let kept = format!("STATE:\n<think>\n{}\n\nSCHEMA", &state[..state.len() - 12]);
    assert!(t2.contains(&kept), "{t2}");
    let s = e2.questions[0].question_span;
    assert_eq!(tok.decode(&e2.input_ids[s.0..s.1], false).unwrap(), piece(q[0].question_span));
    short.max_length = 10;
    assert!(encode(&tok, &short, None).unwrap_err().to_string().starts_with("schema requires"));
}

/// Qwen4's tiktoken tokenizer: a piece found whole is one token even where the ranks' merges
/// would not build it; otherwise the pair forming the lowest rank merges first; the split keeps
/// a letter run with its leading space; special and reserved tokens are recognized in text.
#[test]
fn tiktoken_vocabulary() {
    let dir = temp_dir("tiktoken");
    let mut lines = String::new();
    let mut add = |bytes: &[u8], rank: usize| lines.push_str(&format!("{} {rank}\n", crate::b64::encode(bytes)));
    for b in 0..=255u8 {
        add(&[b], b as usize);
    }
    // "ab" (256), " a" (257), "bb" (258), "abb" (259; from "ab"+"b", never built: "bb" ranks first)
    for (i, t) in ["ab", " a", "bb", "abb"].iter().enumerate() {
        add(t.as_bytes(), 256 + i);
    }
    std::fs::write(dir.join(TIKTOKEN_FILE), lines).unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec(&json!({"added_tokens_decoder": {"260": {"content": "<|im_start|>", "special": true}}})).unwrap(),
    )
    .unwrap();
    let tok = tiktoken_tokenizer(&dir).unwrap();
    let ids = |s: &str| tok.encode(s, false).unwrap().get_ids().to_vec();
    assert_eq!(ids("abb"), [259]);
    assert_eq!(ids("abbb"), [256, 258]);
    assert_eq!(ids("<|im_start|>a"), [260, b'a' as u32]);
    assert_eq!(ids("x<|reserved_token_261|>"), [b'x' as u32, 261]);
    assert_eq!(ids(" ab12"), [32, 256, b'1' as u32, b'2' as u32]);

    std::fs::write(dir.join(TIKTOKEN_FILE), "YQ== 0\nYg== 0\n").unwrap();
    assert!(tiktoken_tokenizer(&dir).is_err_and(|e| e.to_string().contains("duplicate BPE token id")));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn repo_file_list() {
    let names = [
        "config.json",
        "joint_head.safetensors",
        "joint_head_config.json",
        "joint_schema_model.py",
        "model-00001-of-00033.safetensors",
        "tiktoken.model",
        "tokenizer_config.json",
    ];
    assert_eq!(repo_files(&names), [HEAD_CONFIG_FILE, HEAD_FILE, TIKTOKEN_FILE]);
    assert!(repo_files(&["config.json", "tiktoken.model"]).is_empty());
}

/// The engine on a tiny random Qwen4 checkpoint in the release's layout with a tiny head: the
/// README's request scores to the SystemOne shape, and the logits are the head's on the model's
/// own last hidden states (computed apart, within rounding), the same in passes of 7 tokens as in one.
#[test]
fn engine_scores_a_record() {
    use crate::engine::{Engine, EngineOptions};
    let dir = temp_dir("engine");
    crate::qwen::tiny::write_qwen4(&dir, false).unwrap();
    // The tiny model is 128 wide.
    write_head(&dir, 128, 16, 4, 20, 1, 2);
    let opts = EngineOptions {
        device: crate::platform::DevicePref::Cpu,
        ..Default::default()
    };
    let mut e = Engine::load(&dir.to_string_lossy(), &opts).unwrap();
    let out = e.systemone_json(&readme_request()).unwrap();
    assert_eq!(out["model"], "Cloudflare/clef-2");
    assert_eq!(out["usage"]["output_tokens"], 0);
    let a = &out["answers"];
    let keys: Vec<&String> = a.as_object().unwrap().keys().collect();
    assert_eq!(keys, ["department", "urgency", "outage"]);
    assert_eq!(a["department"]["type"], "choice");
    let p = a["department"]["probabilities"].as_object().unwrap();
    assert_eq!(p.keys().collect::<Vec<_>>(), ["billing", "technical"]);
    assert!((p.values().map(|v| v.as_f64().unwrap()).sum::<f64>() - 1.0).abs() < 2e-4);
    assert_eq!(a["urgency"]["legend"], json!({"0": "Can wait", "1": "This week", "2": "Today"}));
    let pt = a["outage"]["noul"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&pt));

    let req = Request::from_json(&readme_request()).unwrap();
    let whole = e.systemone(&req).unwrap();
    assert_eq!(whole.stats.input_tokens, out["usage"]["input_tokens"].as_u64().unwrap() as usize);
    let o7 = EngineOptions {
        device: crate::platform::DevicePref::Cpu,
        prefill_chunk: Some(7),
        ..Default::default()
    };
    let mut e7 = Engine::load(&dir.to_string_lossy(), &o7).unwrap();
    let parts = e7.systemone(&req).unwrap();
    for ((_, _, a), (_, _, b)) in whole.logits.iter().zip(&parts.logits) {
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-3, "{:?} against {:?}", whole.logits, parts.logits);
        }
    }
    // The head on the model's hidden states, computed apart.
    let files: &'static crate::safetensors::ModelFiles = Box::leak(Box::new(crate::safetensors::ModelFiles::open(&dir, true).unwrap()));
    let cfg = crate::config::QwenConfig::load(&dir).unwrap();
    let m = crate::qwen::QwenModel::load(cfg, files, crate::model::Quant::Bf16).unwrap();
    let tok = crate::engine::load_tokenizer(&dir).unwrap();
    let enc = encode(&tok, &req, None).unwrap();
    let hidden = hidden_states(&m, &enc.input_ids, &[], 4096).unwrap();
    let logits = assets(&dir).unwrap().logits(&enc, &hidden).unwrap();
    for (l, (_, _, w)) in logits.iter().zip(&whole.logits) {
        for (x, y) in l.iter().zip(w) {
            assert!((x - y).abs() < 1e-4, "{logits:?} against {:?}", whole.logits);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A loaded decision checkpoint shares the Qwen engine, whose generic text
/// capabilities must never replace the joint head's advertised operation.
#[cfg(all(feature = "server", not(target_arch = "wasm32")))]
#[test]
fn systemone_alias_before_and_after_load() {
    use crate::server::{Api, ApiRequest, ServerOptions};
    let dir = crate::testdir::TestDir::new("clef-served");
    crate::qwen::tiny::write_qwen4(dir.path(), false).unwrap();
    write_head(dir.path(), 128, 16, 4, 20, 1, 2);
    let opts = format!(
        "keys_dir=none;update_check=0;log=0;learn_dir=none;parallel=1;model=judge={},device=cpu",
        dir.path().display()
    );
    let api = Api::new(ServerOptions::from_pairs(&opts).unwrap()).unwrap();
    let check = |loaded: bool| {
        let model = &api.models_local_json()[0];
        assert_eq!(model["id"], "judge");
        assert_eq!(model["loaded"], loaded);
        assert_eq!(model["systemone"], true);
        assert_eq!(model["capabilities"], json!(["decisions"]));
        assert!(model.get("modalities").is_none());
    };
    check(false);
    let mut request = readme_request();
    request["model"] = json!("judge");
    let out = api.handle(&ApiRequest::post_json("/v1/systemone", &request.to_string())).collect();
    assert_eq!(out.status, 200, "{}", String::from_utf8_lossy(&out.body));
    assert!(serde_json::from_slice::<Value>(&out.body).unwrap()["answers"]["outage"].is_object());
    check(true);
}

/// Writes the tiny checkpoint of [`engine_scores_a_record`] with its head into
/// `$OXINFER_CLEF_TINY` and `record.json` beside it (the README request's ids, question and
/// option spans, and the engine's logits), for `tools/clef_ref.py` to run the release's
/// transformers model and `JointSchemaHead` on the same ids.
#[test]
#[ignore = "writes a checkpoint for an external check"]
fn write_tiny_clef() {
    use crate::engine::{Engine, EngineOptions};
    let dir = PathBuf::from(std::env::var("OXINFER_CLEF_TINY").expect("OXINFER_CLEF_TINY"));
    std::fs::create_dir_all(&dir).unwrap();
    crate::qwen::tiny::write_qwen4(&dir, false).unwrap();
    write_head(&dir, 128, 16, 4, 20, 1, 2);
    let opts = EngineOptions {
        device: crate::platform::DevicePref::Cpu,
        ..Default::default()
    };
    let mut e = Engine::load(&dir.to_string_lossy(), &opts).unwrap();
    let req = Request::from_json(&readme_request()).unwrap();
    let r = e.systemone(&req).unwrap();
    let tok = crate::engine::load_tokenizer(&dir).unwrap();
    let enc = encode(&tok, &req, None).unwrap();
    let rec = json!({
        "input_ids": enc.input_ids,
        "questions": enc.questions.iter().map(|q| json!({
            "id": q.id, "type": q.kind.index(), "question_span": [q.question_span.0, q.question_span.1],
            "option_spans": q.option_spans.iter().map(|s| [s.0, s.1]).collect::<Vec<_>>(), "option_ids": q.option_ids,
        })).collect::<Vec<_>>(),
        "logits": r.logits.iter().map(|l| &l.2).collect::<Vec<_>>(),
    });
    std::fs::write(dir.join("record.json"), serde_json::to_vec_pretty(&rec).unwrap()).unwrap();
}

/// Qwen4's tiktoken tokenizer and [`encode`] against the release's tokenizer and
/// `encode_record` (`tools/clef_tokens.py`): `$OXINFER_CLEF_TOKENIZER` holds `tiktoken.model` and
/// `tokenizer_config.json`, `$OXINFER_CLEF_TOKEN_CASES` the script's output.
#[test]
#[ignore = "needs Qwen4's tiktoken.model and the output of tools/clef_tokens.py"]
fn tiktoken_against_the_release() {
    let dir = PathBuf::from(std::env::var("OXINFER_CLEF_TOKENIZER").expect("OXINFER_CLEF_TOKENIZER"));
    let cases: Value = serde_json::from_slice(&std::fs::read(std::env::var("OXINFER_CLEF_TOKEN_CASES").unwrap()).unwrap()).unwrap();
    let tok = tiktoken_tokenizer(&dir).unwrap();
    let mut n = 0;
    for c in cases["texts"].as_array().unwrap() {
        let want: Vec<u32> = serde_json::from_value(c[1].clone()).unwrap();
        let text = c[0].as_str().unwrap();
        assert_eq!(tok.encode(text, false).unwrap().get_ids(), want, "{text:?}");
        n += want.len();
    }
    for c in cases["records"].as_array().unwrap() {
        let want: Vec<u32> = serde_json::from_value(c[1].clone()).unwrap();
        let req = Request::from_json(&c[0]).unwrap();
        assert_eq!(encode(&tok, &req, None).unwrap().input_ids, want);
        n += want.len();
    }
    eprintln!("{n} tokens the same");
}
