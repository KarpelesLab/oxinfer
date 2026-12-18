//! A float32 checkpoint whose embedding table is tied to its LM head, loaded in `q8` or
//! `q4`: the table's rows are read from the bf16 copy made of the float tensor, and the head
//! is quantized from the same copy. Until December 2026 the copy was freed once the head was
//! quantized (`ModelFiles::forget_converted`), with the table still pointing at it: the
//! tokens were embedded with whatever the allocator had put there since, so that the tiny
//! Gemma gave logits of one value on most loads, other logits on others, and a reply that
//! went by what the process had loaded before.

mod isolate;

use oxinfer::engine::{Engine, EngineOptions};

fn logits(dir: &std::path::Path, quant: &str, prompts: &[Vec<u32>]) -> Vec<Vec<f32>> {
    let mut o = EngineOptions::default();
    o.set("device", "cpu").unwrap();
    o.set("quant", quant).unwrap();
    o.set("lookup", "0").unwrap();
    o.prompt_cache = None;
    let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
    prompts
        .iter()
        .map(|p| e.next_logits_ids(std::slice::from_ref(p)).unwrap().remove(0))
        .collect()
}

#[test]
fn a_tied_table_of_a_float_checkpoint_outlives_its_quantized_head() {
    let dir = oxinfer::testdir::path("float-checkpoint-quant");
    let _ = std::fs::remove_dir_all(&dir);
    oxinfer::cellgemma::tiny::write_tiny_sharp(&dir, 3).unwrap();
    let prompts = [
        vec![258u32],
        vec![84],
        vec![258, 84, 104],
        (0..300u32).map(|i| 3 + (i * 37 + 20) % 197).collect(),
    ];
    let top = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let exact = logits(&dir, "bf16", &prompts);
    for quant in ["q8", "q4"] {
        let mut first: Option<Vec<Vec<f32>>> = None;
        // Each load after the previous one was dropped, with loads of the other formats in
        // between: the allocator hands the freed blocks out again.
        for round in 0..6 {
            if round % 2 == 1 {
                drop(logits(&dir, if round == 1 { "bf16" } else { "q8" }, &prompts[..1]));
            }
            let got = logits(&dir, quant, &prompts);
            for (i, l) in got.iter().enumerate() {
                assert!(l.iter().all(|v| v.is_finite()), "{quant}, load {round}, prompt {i}: not a number");
                let spread = oxinfer::devcheck::spread(l);
                assert!(
                    spread > 0.5,
                    "{quant}, load {round}, prompt {i}: logits of one value (spread {spread})"
                );
                // The quantized head and the exact one name the same token (these logits are
                // sharp: the first is 9 above the second in bf16).
                assert_eq!(top(l), top(&exact[i]), "{quant}, load {round}, prompt {i}");
            }
            match &first {
                None => first = Some(got),
                Some(want) => {
                    let bits = |v: &[Vec<f32>]| v.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&got), bits(want), "{quant}: load {round} gives other logits than the first");
                }
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}
