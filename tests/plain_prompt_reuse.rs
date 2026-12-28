//! A conversation whose first prompt was read beside other requests keeps that prompt on its next
//! turn, on the CPU, for the drafters that skip their work on such a prompt
//! (`oxinfer::dspark::plain_prompts`): Qwen3.5's DSpark draft and MTP layer, Qwen4's MTP layer
//! and Inkling-2's drafter, the tiny random checkpoints. Four conversations start together on
//! a pool of four sessions, each on its own, beside one more member of the pool's group (all
//! their prompts read as beside other requests, however fast the replies are, their replies in
//! batched plain steps), then each next turn comes alone on the session that holds its
//! conversation: it keeps the whole first prompt but its last token (`cached_tokens`), as a
//! session that read it alone does, and its reply is the one of a session that held nothing.
//! The prompt read beside the others had its drafter's work left pending, not the target's: a
//! session that went back to where that prompt starts and read it again kept less.
//!
//! With a prompt cache, the sessions' snapshots are written as they read those prompts: a new
//! engine on the cache as the first turns left it keeps the first prompt too.

use oxinfer::batch::BatchOptions;
use oxinfer::engine::{Delta, Engine, EngineOptions, EnginePool, Message};
use oxinfer::generate::Flow;

fn quiet(_: &Delta) -> Flow {
    Flow::Continue
}

fn first(i: usize) -> Vec<Message> {
    vec![
        Message::system("You answer briefly. ".repeat(3)),
        Message::user(format!(
            "Conversation number {i}, {} hello there.",
            "the river and the lantern ".repeat(i + 1)
        )),
    ]
}

fn second(i: usize, reply: &str) -> Vec<Message> {
    let mut m = first(i);
    m.push(Message::assistant(reply));
    m.push(Message::user("And then what happened?"));
    m
}

const ROWS: usize = 4;

/// The check on the engines `load` makes (`cache`: their prompt cache).
fn keeps_its_prompt(name: &str, load: &dyn Fn(Option<&std::path::Path>) -> Engine, cache: Option<&std::path::Path>) {
    // Each conversation alone: its replies, its first prompt's length, what the next turn keeps.
    let alone: Vec<_> = (0..ROWS)
        .map(|i| {
            let mut e = load(None);
            let a = e.chat(&first(i), &mut quiet).unwrap();
            let b = e.chat(&second(i, &a.text), &mut quiet).unwrap();
            let fresh = load(None).chat(&second(i, &a.text), &mut quiet).unwrap();
            assert_eq!(fresh.tokens, b.tokens, "{name}: conversation {i} alone");
            assert_eq!(b.stats.cached_tokens, a.stats.prompt_tokens - 1, "{name}: conversation {i} alone");
            (a.text.clone(), a.tokens.clone(), b.tokens.clone(), a.stats.prompt_tokens)
        })
        .collect();
    let before = oxinfer::dspark::plain_prompt_passes();
    let pool = EnginePool::new(load(cache), ROWS, BatchOptions::default());
    let every = std::time::Duration::from_millis(20);
    // (Another request all along, which reads nothing: each prompt is read as beside it.
    // Each conversation takes its session before any starts: one that ended first would
    // leave its session to the next, which shares its system prompt.)
    let other = oxinfer::batch::join(pool.group(), 0);
    let start = std::sync::Barrier::new(ROWS);
    let got: Vec<_> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..ROWS)
            .map(|i| {
                let (pool, start) = (&pool, &start);
                s.spawn(move || {
                    let m = first(i);
                    let mut g = pool.acquire(&m, every, &mut || true).unwrap();
                    start.wait();
                    let r = g.chat(&m, &mut quiet).unwrap();
                    g.remember(&m);
                    r.tokens
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    drop(other);
    let passes = oxinfer::dspark::plain_prompt_passes() - before;
    assert!(passes > 0, "{name}: no prompt read beside the others without the drafter");
    for (i, (g, a)) in got.iter().zip(&alone).enumerate() {
        assert_eq!(*g, a.1, "{name}: conversation {i} beside the others is not the one alone");
    }
    // (The snapshots the first turns wrote, before the next turns write their own.)
    let firsts = cache.map(|dir| {
        let to = dir.with_extension("firsts");
        let _ = std::fs::remove_dir_all(&to);
        copy_dir(dir, &to);
        to
    });
    for (i, (text, _, want, len)) in alone.iter().enumerate() {
        let m = second(i, text);
        let mut g = pool.acquire(&m, every, &mut || true).unwrap();
        let r = g.chat(&m, &mut quiet).unwrap();
        g.remember(&m);
        assert_eq!(
            r.stats.cached_tokens,
            len - 1,
            "{name}: conversation {i}'s next turn keeps its prompt"
        );
        assert_eq!(r.tokens, *want, "{name}: conversation {i}'s next turn is not the one alone");
    }
    drop(pool);
    // The snapshots of the prompts read beside the others: a new engine keeps them too.
    if let Some(dir) = firsts {
        for (i, (text, _, want, len)) in alone.iter().enumerate() {
            let r = load(Some(&dir)).chat(&second(i, text), &mut quiet).unwrap();
            assert_eq!(
                r.stats.cached_tokens,
                len - 1,
                "{name}: conversation {i}'s next turn from the prompt cache"
            );
            assert_eq!(r.tokens, *want, "{name}: conversation {i}'s next turn from the prompt cache");
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}

fn copy_dir(from: &std::path::Path, to: &std::path::Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let dest = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_dir(&e.path(), &dest);
        } else {
            std::fs::copy(e.path(), dest).unwrap();
        }
    }
}

/// An engine on `dir` with `keys`, on the CPU, greedy, its rounds' lengths fixed, without
/// prompt lookup.
fn engine(dir: &std::path::Path, keys: &[(&str, &str)], cache: Option<&std::path::Path>) -> Engine {
    let mut o = EngineOptions::default();
    for (k, v) in [("device", "cpu"), ("lookup", "0"), ("draft_fixed", "1"), ("prefill_chunk", "48")]
        .iter()
        .chain(keys)
    {
        o.set(k, v).unwrap();
    }
    o.prompt_cache = cache.map(|c| c.to_path_buf());
    o.prompt_cache_min_tokens = Some(16);
    let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
    e.config_mut().max_tokens = 16;
    e
}

#[test]
fn qwen35_dspark_and_mtp_keep_the_prompt_read_under_load() {
    let dir = oxinfer::testdir::path("plain-reuse-q35");
    let _ = std::fs::remove_dir_all(&dir);
    oxinfer::qwen::tiny::write(&dir, false, true).unwrap();
    let draft = dir.join("dspark-draft");
    oxinfer::qwen::tiny::write_draft(&draft, 11).unwrap();
    let d = draft.to_str().unwrap();
    for (name, keys) in [
        (
            "Qwen3.5 with a DSpark draft",
            vec![("mtp", "0"), ("draft", d), ("draft_device", "cpu")],
        ),
        ("Qwen3.5 with its MTP layer", vec![("mtp", "1"), ("draft", "none")]),
    ] {
        let cache = dir.join(format!("cache-{}", keys[0].1));
        let _ = std::fs::remove_dir_all(&cache);
        std::fs::create_dir_all(&cache).unwrap();
        keeps_its_prompt(name, &|c| engine(&dir, &keys, c), Some(&cache));
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn qwen4_mtp_keeps_the_prompt_read_under_load() {
    let dir = oxinfer::testdir::path("plain-reuse-q4");
    let _ = std::fs::remove_dir_all(&dir);
    oxinfer::qwen::tiny::write_qwen4(&dir, false).unwrap();
    // (No snapshots of Qwen4-Exp sessions.)
    keeps_its_prompt(
        "Qwen4 with its MTP layer",
        &|c| engine(&dir, &[("mtp", "1"), ("fast_verify", "0")], c),
        None,
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn inkling_drafter_keeps_the_prompt_read_under_load() {
    let dir = oxinfer::testdir::path("plain-reuse-ink");
    let _ = std::fs::remove_dir_all(&dir);
    oxinfer::inkling::tiny::write_tiny(&dir, 5).unwrap();
    oxinfer::inkling::tiny::write_tiny_mtp(&dir, 9, &[0, 2]).unwrap();
    let cache = dir.join("cache");
    std::fs::create_dir_all(&cache).unwrap();
    keeps_its_prompt(
        "Inkling-2 with its drafter",
        &|c| engine(&dir, &[("mtp", "1"), ("draft_device", "cpu")], c),
        Some(&cache),
    );
    std::fs::remove_dir_all(&dir).ok();
}
