use super::*;

fn tok(json: &str) -> Tokenizer {
    Tokenizer::from_bytes(json).unwrap()
}

#[test]
fn infill_needs_a_complete_set_of_marker_ids() {
    // Some tokenizers mark the three added tokens as ordinary tokens.
    let mut t = tok(r#"{
        "added_tokens": [
            {"id": 2, "content": "<fim_prefix>", "special":false},
            {"id": 3, "content": "<fim_suffix>", "special":false},
            {"id": 4, "content": "<fim_middle>", "special":false}],
        "model": {"type":"BPE", "vocab":{"a":0,"b":1}, "merges":[]}
    }"#);
    assert_eq!(t.encode_infill("ab", "ba").unwrap(), [2, 0, 1, 3, 1, 0, 4]);
    assert_eq!(t.encode_infill("", "b").unwrap(), [2, 3, 1, 4]);
    assert_eq!(t.encode_infill_ids(&[1, 0, 1], "").unwrap(), [2, 1, 0, 1, 3, 4]);
    assert!(t.encode_infill_ids(&[88], "b").is_err());
    t.set_id_limit(Some(4));
    assert!(t.encode_infill("ab", "a").is_err());
}

#[test]
fn byte_level_bpe_with_added_tokens() {
    let t = tok(r#"{
        "added_tokens": [{"id": 6, "content": "<|end|>", "special": true, "normalized": false}],
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "Ġ": 2, "ab": 3, "Ġab": 4, "Ġa": 5},
                  "merges": [["Ġ", "a"], "a b", "Ġa b"]}
    }"#);
    let e = t.encode("ab ab<|end|>a", false).unwrap();
    assert_eq!(e.get_ids(), [3, 4, 6, 0]);
    assert_eq!(t.decode(e.get_ids(), false).unwrap(), "ab ab<|end|>a");
    assert_eq!(t.decode(e.get_ids(), true).unwrap(), "ab aba");
    assert_eq!(t.token_to_id("<|end|>"), Some(6));
    assert_eq!(t.get_vocab_size(true), 7);
    t.validate_ids(&[0, 6], 7).unwrap();
    assert!(t.validate_ids(&[], 7).is_err());
    assert!(t.validate_ids(&[6], 6).is_err());
    assert!(t.validate_ids(&[7], 8).is_err());
}

#[test]
fn byte_level_decodes_across_tokens_and_keeps_literal_tokens_whole() {
    let spec = r#"{
        "added_tokens": [{"id": 3, "content": "Ġa 語", "special": true, "normalized": false}],
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": {"Ã": 0, "©": 1, "Ġa": 2}, "merges": []}
    }"#;
    for t in [
        tok(spec),
        tok(&spec.replace(
            r#"{"type": "ByteLevel"}"#,
            r#"{"type":"Sequence","decoders":[{"type":"ByteLevel"}]}"#,
        )),
    ] {
        assert_eq!(t.decode(&[2, 3, 0, 1, 0], false).unwrap(), " aĠa 語é�");
        assert_eq!(t.decode(&[0, 3, 77, 1], true).unwrap(), "é");
        assert_eq!(t.decode(&[], false).unwrap(), "");
    }
}

#[test]
fn merges_borrow_plain_text_and_decode_json_escapes() {
    use models::MergeJson;
    use std::borrow::Cow;
    let MergeJson(a, b) = serde_json::from_str(r#""a b""#).unwrap();
    assert!(matches!(a, Cow::Borrowed("a")));
    assert!(matches!(b, Cow::Borrowed("b")));
    let MergeJson(a, b) = serde_json::from_str(r#"["ab","\u0061"]"#).unwrap();
    assert!(matches!(a, Cow::Borrowed("ab")));
    assert!(matches!(b, Cow::Owned(ref text) if text == "a"));

    let spec = r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"ab":3,"aba":4,"abac":5},
        "merges":["a b",["ab","\u0061"],"aba \u0063"]}}"#;
    let mut value: Value = serde_json::from_str(spec).unwrap();
    for t in [tok(spec), from_value(&value).unwrap()] {
        assert_eq!(t.encode_literal("abacaba").unwrap(), [5, 4]);
    }
    for invalid in [
        serde_json::json!("a b c"),
        serde_json::json!(["a"]),
        serde_json::json!(["a", "b", "c"]),
    ] {
        value["model"]["merges"][0] = invalid;
        assert!(Tokenizer::from_bytes(value.to_string()).is_err());
        assert!(from_value(&value).is_err());
    }
}

#[test]
fn ranked_vocabulary_matches_all_splits_in_export() {
    use serde_json::json;
    // Every binary word up to nine letters is an ordinary token. The
    // second letter takes two UTF-8 bytes in the ByteLevel alphabet.
    let mut vocab = HashMap::new();
    for n in 2..=1025u32 {
        let s: String = (0..n.ilog2()).rev().map(|i| if n >> i & 1 == 0 { 'a' } else { 'Ġ' }).collect();
        vocab.insert(s, n + 10);
    }
    // Only ordinary tokens are eligible as either side or the result.
    vocab.insert("a#".into(), 1036);
    vocab.insert("#".into(), 1);
    vocab.insert("Ġ".repeat(10), 2);
    let bpe = |ids| BpeSpec {
        settings: json!({"model":{"type":"BPE","rank_by_id":true}}),
        vocab: vocab.clone(),
        merges: BpeMerges::Ranked(ids),
    };
    let ids = 12..=1036;
    let direct = bpe(ids.clone().collect()).build().unwrap();
    let sparse = bpe(ids.clone().rev().collect()).build().unwrap();
    let exported = from_value(&bpe(ids.collect()).into_json()).unwrap();
    let mut rnd = 27u32;
    let mut text = String::new();
    let check = |s: &str| {
        let expect = exported.encode_literal(s).unwrap();
        assert_eq!(direct.encode_literal(s).unwrap(), expect, "{s:?}");
        assert_eq!(sparse.encode_literal(s).unwrap(), expect, "{s:?}");
    };
    for _ in 0..16 {
        text.clear();
        for n in 0..96 {
            rnd = rnd.wrapping_mul(1664525).wrapping_add(1013904223);
            text.push(if rnd >> 31 == 0 { 'a' } else { 'Ġ' });
            if n % 3 == 0 {
                check(&text);
            }
        }
    }
    for s in ["a#", "a🦀a", "ĠĠĠĠĠĠĠĠĠĠ", "aĠĠĠĠa#a", "aaaaaaaaaaaa"] {
        check(s);
    }
}

#[test]
fn large_bpe_tables_keep_merge_order_across_batches() {
    let build = |merges, by_id| {
        BpeSpec {
            settings: serde_json::json!({"model":{"type":"BPE","rank_by_id":by_id}}),
            vocab: ["a", "b", "c", "ab", "bc", "cc"]
                .into_iter()
                .enumerate()
                .map(|(i, s)| (s.to_owned(), i as u32))
                .collect(),
            merges: BpeMerges::Text(merges),
        }
        .build()
    };
    // Exercise the worker path when the test host has multiple threads.
    let _ = crate::pool::get();
    let mut merges = vec!["c c"; 32_769];
    merges[0] = "a b";
    merges[8192] = "b c";
    merges[32_768] = "a b";
    for (by_id, expected) in [(false, [0, 4]), (true, [3, 2])] {
        let tokenizer = build(merges.clone(), by_id).unwrap();
        assert_eq!(tokenizer.encode("abc", false).unwrap().get_ids(), expected);
    }
    merges[8191] = "a x";
    merges[8192] = "bad";
    let err = build(merges, false).err().unwrap();
    assert!(format!("{err:#}").contains("merge token \"x\""), "{err:#}");
}

#[test]
fn short_bpe_matches_the_heap_for_both_ranking_rules() {
    // Identical merge graphs on two alphabets. Greek letters are beyond
    // the ByteLevel table so the second always uses the general heap.
    let word = |n: u32, alphabet: [char; 2]| -> String { (0..n.ilog2()).rev().map(|i| alphabet[(n >> i & 1) as usize]).collect() };
    let tokenizer = |alphabet, by_id| {
        let mut vocab = HashMap::new();
        let mut merges = Vec::new();
        for n in 2..64 {
            let s = word(n, alphabet);
            for (i, _) in s.char_indices().skip(1) {
                let (a, b) = s.split_at(i);
                merges.push((a.to_owned(), b.to_owned()));
            }
            vocab.insert(s, (41 * n) % 127);
        }
        tok(&serde_json::json!({"model":{"type":"BPE","vocab":vocab,"merges":merges,"rank_by_id":by_id}}).to_string())
    };
    let latin = ['a', 'b'];
    let greek = ['α', 'β'];
    for by_id in [false, true] {
        let fast = tokenizer(latin, by_id);
        let general = tokenizer(greek, by_id);
        for n in (2..512).chain((512..16384).step_by(29)) {
            assert_eq!(
                fast.encode_literal(&word(n, latin)).unwrap(),
                general.encode_literal(&word(n, greek)).unwrap()
            );
        }
    }
}

#[test]
fn byte_level_ranges_match_individual_pre_tokenized_pieces() {
    use serde_json::json;
    let mut vocab: HashMap<String, u32> = pretok::bytes_char()
        .iter()
        .enumerate()
        .map(|(i, c)| (c.to_string(), i as u32))
        .collect();
    for (i, s) in ["ab", "Ġab", "Ġa", "aba"].iter().enumerate() {
        vocab.insert(s.to_string(), 256 + i as u32);
    }
    let text = "Ab🦇!\naba aB-語́\t 17\0".repeat(50) + " <tag>  abAB<tag>🎉ab";
    for pre in [
        json!({"type":"ByteLevel","add_prefix_space":false,"use_regex":true}),
        json!({"type":"Sequence","pretokenizers":[
            {"type":"Split","pattern":{"Regex":r" ?ab|\p{N}+|(?=語)"},"behavior":"Isolated","invert":true},
            {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}
        ]}),
    ] {
        for whole in [true, false] {
            let t = tok(&json!({
                "normalizer":{"type":"Lowercase"},
                "pre_tokenizer":pre,
                "added_tokens":[{"id":260,"content":"<tag>","normalized":false,"special":true,"lstrip":true,"rstrip":true}],
                "model":{"type":"BPE","vocab":vocab,"merges":["a b","Ġ ab","Ġ a"],"ignore_merges":whole}
            })
            .to_string());
            assert!(t.pre_tokenizer.as_ref().unwrap().byte_level_split().is_some());
            for literal in [true, false] {
                let mut segs = Vec::new();
                t.splits(&text, literal, t.pre_tokenizer.as_ref(), &mut segs);
                let mut individual = Vec::new();
                for seg in segs {
                    match seg {
                        Seg::Token(id) => individual.push(id),
                        Seg::Text(p) => t.model.tokenize(&p.s, &mut individual).unwrap(),
                    }
                }
                let ids = if literal {
                    t.encode_literal(&text).unwrap()
                } else {
                    t.encode(text.as_str(), false).unwrap().get_ids().to_vec()
                };
                assert_eq!(ids, individual);
            }
        }
    }
}

#[test]
fn repeated_bpe_pieces_use_their_own_output_ranges() {
    let spec = r#"{
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "added_tokens": [{"id": 3, "content": "<end>", "special": true, "normalized": false}],
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]}
    }"#;
    let t = tok(spec);
    assert!(t.model.cache_pieces(false));
    // A single token, multiple tokens, a piece with no known symbols and an added token.
    let text = "ab ba xx <end> ".repeat(100);
    let mut out = vec![57];
    t.tokenize(&text, false, None, &mut out).unwrap();
    assert_eq!(out[0], 57);
    assert_eq!(out[1..], [2, 1, 0, 3].repeat(100));
    assert_eq!(t.encode_literal(&text).unwrap(), [2, 1, 0].repeat(100));
    for (setting, raw) in [(r#""dropout": 0.25"#, false), (r#""ignore_merges": true"#, true)] {
        let other = tok(&spec.replace(r#""merges":"#, &format!(r#"{setting}, "merges":"#)));
        assert!(!other.model.cache_pieces(false));
        assert_eq!(other.model.cache_pieces(true), raw);
    }
}

#[test]
fn template_post_processor_and_truncation() {
    let mut t = tok(r#"{
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": {"type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
            "pair": [],
            "special_tokens": {"<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]}, "</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}}},
        "model": {"type": "WordLevel", "vocab": {"<s>": 0, "</s>": 1, "<unk>": 2, "x": 3, "y": 4}, "unk_token": "<unk>"}
    }"#);
    let e = t.encode("x y z", true).unwrap();
    assert_eq!(t.encode_ids(vec![3, 4, 2]).unwrap(), e);
    assert_eq!(e.get_ids(), [0, 3, 4, 2, 1]);
    assert_eq!(e.get_special_tokens_mask(), [1, 0, 0, 0, 1]);
    t.with_truncation(Some(TruncationParams {
        max_length: 4,
        ..Default::default()
    }))
    .unwrap();
    assert_eq!(t.encode("x y z", true).unwrap().get_ids(), [0, 3, 4, 1]);
    assert_eq!(t.encode_ids(vec![3, 4, 2]).unwrap().get_ids(), [0, 3, 4, 1]);
    assert_eq!(t.encode("x y z", false).unwrap().get_ids(), [3, 4, 2]);
}

#[test]
fn wordpiece_with_bert_components() {
    let t = tok(r###"{
        "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": null, "lowercase": true},
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
        "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100,
                  "vocab": {"[UNK]": 0, "hello": 1, "wor": 2, "##ld": 3, "!": 4, "café": 5, "cafe": 6}}
    }"###);
    let e = t.encode("Héllo, World!", false).unwrap();
    // "héllo" loses its accent (strip_accents follows lowercase), "," is unknown.
    assert_eq!(e.get_ids(), [1, 0, 2, 3, 4]);
    assert_eq!(t.decode(&[1, 2, 3, 4], false).unwrap(), "hello world!");
}

#[test]
fn unigram_metaspace_and_byte_fallback() {
    let t = tok(r#"{
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        "decoder": {"type": "Sequence", "decoders": [{"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true}, {"type": "ByteFallback"}]},
        "model": {"type": "Unigram", "unk_id": 0, "byte_fallback": true, "vocab": [
            ["<unk>", 0.0], ["▁he", -1.0], ["llo", -1.5], ["▁hello", -2.0], ["▁", -3.0], ["h", -4.0], ["<0xC3>", -5.0], ["<0xA9>", -5.0]]}
    }"#);
    let e = t.encode("hello hé", false).unwrap();
    assert_eq!(e.get_ids(), [3, 4, 5, 6, 7]);
    assert_eq!(t.decode(e.get_ids(), false).unwrap(), "hello hé");
}

#[test]
fn gemma_style_bpe_byte_fallback() {
    let t = tok(r#"{
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
        "decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}]},
        "model": {"type": "BPE", "byte_fallback": true, "fuse_unk": true, "unk_token": "<unk>",
                  "vocab": {"<unk>": 0, "a": 1, "▁": 2, "▁a": 3, "<0xE2>": 4, "<0x82>": 5, "<0xAC>": 6},
                  "merges": [["▁", "a"]]}
    }"#);
    let e = t.encode("a a€", false).unwrap();
    assert_eq!(e.get_ids(), [1, 3, 4, 5, 6]);
    assert_eq!(t.decode(e.get_ids(), false).unwrap(), "a a€");
}

/// A `tokenizer_config.json` listing added tokens the `tokenizer.json` lacks (Qwen3.5-4B-Base:
/// `<think>` and `</think>`): they become tokens under the ids transformers gives them.
#[test]
fn config_tokens_missing_from_the_file_are_added() {
    let file = r#"{
        "added_tokens": [{"id": 6, "content": "<|end|>", "special": true, "normalized": false}],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "<": 2, ">": 3, "t": 4, "/": 5}, "merges": []}
    }"#;
    let cfg: Value = serde_json::from_str(
        r#"{"added_tokens_decoder": {
            "8": {"content": "</t>", "special": false, "normalized": false},
            "6": {"content": "<|end|>", "special": true, "normalized": false},
            "7": {"content": "<t>", "special": false, "normalized": false},
            "0": {"content": "a", "special": false}}}"#,
    )
    .unwrap();
    let mut t = tok(file);
    assert_eq!(t.encode("<t>a</t>", false).unwrap().get_ids(), [2, 4, 3, 0, 2, 5, 4, 3]);
    assert_eq!(t.add_config_tokens(&cfg), 2);
    assert_eq!(t.encode("<t>a</t><|end|>", false).unwrap().get_ids(), [7, 0, 8, 6]);
    assert_eq!(t.decode(&[7, 0, 8, 6], true).unwrap(), "<t>a</t>");
    assert_eq!(t.get_vocab_size(true), 9);
    // Again: nothing left to add.
    assert_eq!(t.add_config_tokens(&cfg), 0);

    // A listed id that numbering after the last id does not give: nothing is added from there on.
    let gap: Value = serde_json::from_str(
        r#"{"added_tokens_decoder": {"9": {"content": "<t>", "special": false}, "10": {"content": "</t>", "special": false}}}"#,
    )
    .unwrap();
    let mut t = tok(file);
    assert_eq!(t.add_config_tokens(&gap), 0);
    assert_eq!(t.token_to_id("<t>"), None);
    // No listing at all.
    assert_eq!(t.add_config_tokens(&Value::Null), 0);
}

/// Added tokens that read the same once normalized (`<X>` and `<x>` under a lowercasing
/// normalizer): the text is the one listed first, specials before the others, as HF
/// tokenizers' trie of the added tokens takes the first of equal patterns. It was the one the
/// hash order of the added tokens put last, which changed from one load to the next.
#[test]
fn added_tokens_that_read_the_same_take_the_first() {
    for (first, second, want) in [(false, false, 5), (true, true, 5), (false, true, 6)] {
        let spec = format!(
            r#"{{
            "normalizer": {{"type": "Lowercase"}},
            "added_tokens": [
                {{"id": 5, "content": "<X>", "special": {first}, "normalized": true}},
                {{"id": 6, "content": "<x>", "special": {second}, "normalized": true}}],
            "model": {{"type": "BPE", "vocab": {{"a": 0, "<": 1, ">": 2, "x": 3, "X": 4}}, "merges": []}}
        }}"#
        );
        for _ in 0..32 {
            let t = tok(&spec);
            assert_eq!(
                t.encode("a<X>a<x>", false).unwrap().get_ids(),
                [0, want, 0, want],
                "{first} {second}"
            );
        }
    }
}

#[test]
fn decoding_tracks_added_tokens_at_both_ends_and_in_the_model() {
    let mut t = tok(r#"{
        "decoder": {"type":"ByteLevel"},
        "model":{"type":"BPE","vocab":{"a":1,"b":2,"c":4},"merges":[]}
    }"#);
    let ids = [0, 1, 2, 3, 4, u32::MAX];
    assert_eq!(t.decode(&ids, false).unwrap(), "abc");
    t.add_special_tokens_at(&[("b", 2)]).unwrap();
    assert_eq!(t.decode(&ids, true).unwrap(), "ac");
    t.add_special_tokens_at(&[("<end>", u32::MAX), ("<start>", 0)]).unwrap();
    assert_eq!(t.id_to_token(3), None);
    assert_eq!(t.decode(&ids, false).unwrap(), "<start>abc<end>");
    assert_eq!(t.decode(&ids, true).unwrap(), "ac");
}

#[test]
fn reverse_lookup_keeps_holes_empty_tokens_and_sparse_ids() {
    for (id, missing) in [(3, 4), (u32::MAX, u32::MAX - 1)] {
        let json = format!(r#"{{"model":{{"type":"BPE","vocab":{{"":0,"a":2,"語":{id}}},"merges":[]}}}}"#);
        let t = tok(&json);
        assert_eq!(t.id_to_token(0).as_deref(), Some(""));
        assert_eq!(t.id_to_token(1), None);
        assert_eq!(t.id_to_token(2).as_deref(), Some("a"));
        assert_eq!(t.id_to_token(id).as_deref(), Some("語"));
        assert_eq!(t.id_to_token(missing), None);
    }
    // JSON vocabulary maps use the final entry. Checkpoint BPE
    // construction has always rejected ambiguous ids instead.
    let t = tok(r#"{"model":{"type":"WordLevel","vocab":{"a":0,"b":0}}}"#);
    assert_eq!(t.id_to_token(0).as_deref(), Some("b"));
    for id in [1, u32::MAX] {
        let spec = BpeSpec {
            settings: serde_json::json!({"model":{"type":"BPE"}}),
            vocab: HashMap::from([("a".to_owned(), id), ("b".to_owned(), id)]),
            merges: BpeMerges::Pairs(Vec::new()),
        };
        assert!(spec.build().err().unwrap().to_string().contains("duplicate BPE token id"));
    }
}

#[test]
fn ids_past_the_limit_are_refused() {
    let mut t = tok(r#"{
        "added_tokens": [{"id": 4, "content": "<|end|>", "special": true, "normalized": false}],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "Ġ": 2, "ab": 3}, "merges": ["a b"]}
    }"#);
    assert_eq!(t.encode("ab<|end|>", false).unwrap().get_ids(), [3, 4]);
    t.set_id_limit(Some(4));
    assert_eq!(t.encode("ab", false).unwrap().get_ids(), [3]);
    assert!(t.encode_ids(vec![3, 4]).is_err());
    assert!(t.encode_literal("ab").is_ok());
    assert_eq!(t.token_to_id("<|end|>"), None);
    assert_eq!(t.added_token_to_id("<|end|>"), None);
    assert_eq!(t.token_to_id("ab"), Some(3));
    t.set_id_limit(Some(3));
    assert!(t.encode_literal("ab").is_err());
    assert!(t.encode("ab", false).is_err());
    t.set_id_limit(None);
    assert_eq!(t.token_to_id("<|end|>"), Some(4));
    assert!(check_ids(&[0, 5], 6, "x").is_ok());
    assert!(check_ids(&[6], 6, "x").is_err());
}
