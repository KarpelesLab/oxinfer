//! The placement's scorer over synthetic clusters: no socket, no server. The members are
//! modelled on the cluster this was written for (two machines of 121 GB unified memory on a
//! direct 200 Gb/s link, a Mac, a PC with a discrete GPU and much RAM, a machine behind a NAT),
//! with figures that are plausible, not measured: what is asserted is the choice, not a speed.

use super::*;
use serde_json::json;

const GB: u64 = 1_000_000_000;

/// CPU rates of a machine that streams `x` times what the reference CPU does.
fn rates(x: f64) -> Option<[f64; 7]> {
    Some(advisor::REF_CPU_RATES.map(|r| r * x))
}

fn member(id: &str, name: &str) -> Node {
    Node {
        id: id.to_string(),
        name: name.to_string(),
        usable: true,
        version: "0.0.28".into(),
        hosts: true,
        ..Node::default()
    }
}

/// A machine of 121 GB unified memory with a CUDA GPU in it.
fn spark(id: &str, name: &str) -> Node {
    Node {
        gpu: Some(GpuKind::Cuda),
        gpu_name: "NVIDIA GB10".into(),
        unified: true,
        gpu_mem: Some(121 * GB),
        budget: Some(100 * GB),
        free: Some(100 * GB),
        cores: 20,
        cpu_rates: rates(1.3),
        ..member(id, name)
    }
}

fn mac() -> Node {
    Node {
        gpu: Some(GpuKind::Metal),
        gpu_name: "Apple M5 Max".into(),
        unified: true,
        gpu_mem: Some(128 * GB),
        budget: Some(100 * GB),
        free: Some(100 * GB),
        cores: 16,
        cpu_rates: rates(1.1),
        ..member("3c", "mac")
    }
}

/// A PC with a discrete 48 GB GPU and 270 GB of slow RAM.
fn pc() -> Node {
    Node {
        gpu: Some(GpuKind::Cuda),
        gpu_name: "NVIDIA RTX PRO 6000".into(),
        gpu_mem: Some(48 * GB),
        budget: Some(216 * GB),
        free: Some(216 * GB),
        cores: 16,
        cpu_rates: rates(0.3),
        ..member("4d", "pc")
    }
}

/// A machine on another network: tens of milliseconds, a megabyte a second, reverse links.
fn far() -> Node {
    Node {
        budget: Some(100 * GB),
        free: Some(100 * GB),
        cores: 16,
        cpu_rates: rates(1.0),
        ..member("5e", "far")
    }
}

fn link(nodes: &mut [Node], a: usize, b: usize, rtt_us: u64, bps: u64, reverse: bool) {
    let l = Link {
        rtt_us,
        bps: Some(bps),
        reverse,
    };
    let (ia, ib) = (nodes[a].id.clone(), nodes[b].id.clone());
    nodes[a].links.push((ib, l));
    nodes[b].links.push((ia, l));
}

/// spark-a, spark-b, mac, pc, far, with their links: the two sparks on a direct cable, the
/// rest on a LAN, the last one far away.
fn cluster() -> Vec<Node> {
    let mut n = vec![spark("1a", "spark-a"), spark("2b", "spark-b"), mac(), pc(), far()];
    link(&mut n, 0, 1, 200, 1_500_000_000, false);
    for (a, b) in [(0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
        link(&mut n, a, b, 800, 110_000_000, false);
    }
    for a in 0..4 {
        link(&mut n, a, 4, 40_000, 1_250_000, true);
    }
    n
}

fn with_files(nodes: &mut [Node], which: &[usize], bytes: u64) {
    for n in nodes.iter_mut() {
        n.files = None;
    }
    for &i in which {
        nodes[i].files = Some(bytes);
    }
}

fn chat(source: &str, gb: u64) -> Model {
    Model::new(source, Some("chat"), &[], gb * GB, gb * GB, true)
}

fn pick(m: &Model, nodes: &[Node], me: usize, purpose: Purpose) -> (Vec<Opt>, String) {
    let opts = rank(m, nodes, me, purpose, &POLICY);
    let l = line(m, &opts, nodes, &POLICY);
    eprintln!("  [{} asked, {purpose:?}] {l}", nodes[me].name);
    (opts, l)
}

/// The members of the placement chosen, by name.
fn place_of(opts: &[Opt], nodes: &[Node]) -> Vec<String> {
    let o = chosen(opts).expect("a placement");
    std::iter::once(o.at).chain(o.with).map(|i| nodes[i].name.clone()).collect()
}

/// A model that fits a discrete GPU on a member without its files, and only the CPU of a
/// member that has them: the download is weighed against the slower inference. A request
/// stays with the files unless the member that has them is very slow; a load by hand, which
/// stands for more work, goes to the GPU.
#[test]
fn a_download_to_a_faster_member_is_weighed() {
    let m = chat("org/dense-20b", 20);
    assert_eq!(m.class, Class::Llm);
    let mut n = vec![pc(), far()];
    link(&mut n, 0, 1, 800, 110_000_000, false);
    with_files(&mut n, &[1], 20 * GB);
    // The member that has the files is a decent CPU: a request is answered there, now.
    let (opts, l) = pick(&m, &n, 0, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["far"], "{l}");
    assert!(
        l.starts_with("far (cpu)") && l.contains("alternative pc (cuda)") && l.contains("download"),
        "{l}"
    );
    // A load by hand: the GPU, after the download, and the line says both.
    let (opts, l) = pick(&m, &n, 0, Purpose::Load);
    assert_eq!(place_of(&opts, &n), ["pc"], "{l}");
    assert!(
        l.starts_with("pc (cuda)") && l.contains("20 GB download") && l.contains("alternative far (cpu)"),
        "{l}"
    );
    let o = chosen(&opts).unwrap();
    assert!(o.how == How::Download && o.fetch == 20 * GB && o.ready_s > 400.0 && o.device == "cuda");
    // The same request when the member that has the files is slow: the download pays.
    n[1].cpu_rates = rates(0.15);
    let (opts, l) = pick(&m, &n, 0, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["pc"], "{l}");
    // A path is not fetched: only where it is.
    let path = Model::new("/models/dense-20b", Some("chat"), &[], 20 * GB, 20 * GB, false);
    let (opts, l) = pick(&path, &n, 0, Purpose::Load);
    assert_eq!(place_of(&opts, &n), ["far"], "{l}");
    assert!(opts.iter().any(|o| o.at == 0 && o.how == How::Missing && !o.feasible));
}

/// Two members have the files and the room: the faster one for this model, which is not the
/// same member for every model (a DeepSeek V4.1 decodes on the CPU of a CUDA machine, on the
/// GPU of a Mac; so did a Nemotron-H until CUDA's plans took its Mamba-2 blocks).
#[test]
fn the_faster_member_for_this_model() {
    let mut n = vec![mac(), pc()];
    link(&mut n, 0, 1, 800, 110_000_000, false);
    // bf16 safetensors, 20 GB: the discrete GPU.
    let dense = chat("org/dense-20b", 20);
    with_files(&mut n, &[0, 1], 20 * GB);
    for me in 0..2 {
        let (opts, l) = pick(&dense, &n, me, Purpose::Request);
        assert_eq!(place_of(&opts, &n), ["pc"], "{l}");
        assert_eq!(chosen(&opts).unwrap().device, "cuda");
    }
    // A GGUF of the same size: both GPUs decode it, the discrete one faster.
    let gguf = chat("org/dense-20b-GGUF:Q4_K_M", 20);
    let (opts, l) = pick(&gguf, &n, 0, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["pc"], "{l}");
    assert!(l.starts_with("pc (cuda)") && l.contains("alternative mac (metal)"), "{l}");
    // A family CUDA has no decode plan for: Metal decodes it, the PC's CPU would.
    let gguf = chat("org/DeepSeek-V4.1-dense-20b-GGUF:Q4_K_M", 20);
    for me in 0..2 {
        let (opts, l) = pick(&gguf, &n, me, Purpose::Request);
        assert_eq!(place_of(&opts, &n), ["mac"], "{l}");
        assert!(l.starts_with("mac (metal)") && l.contains("alternative pc (cpu)"), "{l}");
        let on_pc = opts.iter().find(|o| o.at == 1).unwrap();
        assert!(on_pc.why.contains("cuda has no GPU decode plan for this model"), "{}", on_pc.why);
    }
    // Larger than the card's memory: the PC decodes it on its CPU, and the Mac takes it.
    let big = chat("org/dense-60b", 60);
    with_files(&mut n, &[0, 1], 60 * GB);
    let (opts, l) = pick(&big, &n, 1, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["mac"], "{l}");
    assert!(opts.iter().any(|o| o.at == 1 && o.device == "cpu"), "{l}");
    // Its `device=cpu` option is kept: no GPU is counted on, anywhere.
    let pinned = Model::new(
        "org/dense-20b",
        Some("chat"),
        &[("device".into(), "cpu".into())],
        20 * GB,
        20 * GB,
        true,
    );
    with_files(&mut n, &[0, 1], 20 * GB);
    let (opts, _) = pick(&pinned, &n, 0, Purpose::Request);
    assert!(opts.iter().all(|o| o.device == "cpu"));
    assert_eq!(place_of(&opts, &n), ["mac"]);
    // What was seen of the model on a member counts before any estimate.
    n[0].observed = Some(3.0);
    let (opts, l) = pick(&gguf, &n, 0, Purpose::Request);
    assert!(
        opts.iter().any(|o| o.at == 0 && o.basis == Basis::Observed && o.speed == 3.0),
        "{l}"
    );
}

/// A model too large for any member: every pair that has the files is considered, whoever is
/// asked, and the pair with the best link between its two members is taken. A member far away
/// is half of a split only when nothing else can run the model.
#[test]
fn a_split_takes_the_pair_with_the_best_link() {
    let m = chat("ggml-org/GLM-5.3-Flash-GGUF:Q4_K", 181);
    assert!(m.decode.known && m.decode.moe && m.splittable);
    let mut n = cluster();
    // On the two sparks and on the far machine; the PC could hold it whole and has no files.
    with_files(&mut n, &[0, 1, 4], 181 * GB);
    n[2].hosts = false;
    n[3].hosts = false;
    let mut fronts = Vec::new();
    for me in 0..5 {
        let (opts, l) = pick(&m, &n, me, Purpose::Request);
        let o = chosen(&opts).unwrap();
        let mut pair = place_of(&opts, &n);
        fronts.push(pair[0].clone());
        pair.sort();
        assert_eq!(pair, ["spark-a", "spark-b"], "asked of {}: {l}", n[me].name);
        assert!(
            l.contains("spark-a") && l.contains("spark-b") && l.contains("181 GB over a 12.0 Gb/s link"),
            "{l}"
        );
        let (hop, link, measured) = o.link.unwrap();
        assert!(measured && link.rtt_us == 200 && hop < 0.002, "{hop}");
        assert!((o.share - 0.5).abs() < 0.01, "two equal machines: half each ({})", o.share);
        // The far member is an alternative, and a worse one.
        let other = opts
            .iter()
            .find(|x| x.feasible && x.with.is_some_and(|w| w == 4 || x.at == 4))
            .unwrap();
        assert!(
            other.speed < o.speed / 3.0 && other.link.unwrap().1.reverse,
            "{} vs {}",
            other.speed,
            o.speed
        );
    }
    // The front: the member asked when it is one of the two, else the lower node id.
    assert_eq!(fronts, ["spark-a", "spark-b", "spark-a", "spark-a", "spark-a"]);
    // Without the second spark, the far member is the only other half: taken, and said.
    with_files(&mut n, &[0, 4], 181 * GB);
    let (opts, l) = pick(&m, &n, 0, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["spark-a", "far"], "{l}");
    assert!(l.contains("reverse"), "{l}");
}

/// A split is compared with one member that holds the model whole, by the same figure: a pair
/// on a slow link loses to a slower member alone; a pair on a fast link wins over it only when
/// it is faster by more than what a split gives up.
#[test]
fn a_split_against_one_slower_member() {
    let m = chat("ggml-org/GLM-5.3-Flash-GGUF:Q4_K", 181);
    let mut n = cluster();
    // The PC has the files too, and the RAM for all of it (on its CPU: a GGUF, and far more
    // than its card).
    with_files(&mut n, &[0, 3, 4], 181 * GB);
    let (opts, l) = pick(&m, &n, 2, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["pc"], "{l}");
    assert!(l.starts_with("pc (cpu)") && l.contains("alternative spark-a + far"), "{l}");
    // With both sparks: the pair on the direct link, and the PC as the alternative.
    with_files(&mut n, &[0, 1, 3], 181 * GB);
    let (opts, l) = pick(&m, &n, 2, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["spark-a", "spark-b"], "{l}");
    assert!(l.contains("alternative pc (cpu)"), "{l}");
    let (split, whole) = (chosen(&opts).unwrap(), opts.iter().find(|o| o.at == 3 && o.with.is_none()).unwrap());
    assert!(
        split.speed > whole.speed * POLICY.split_handicap,
        "{} vs {}",
        split.speed,
        whole.speed
    );
    // A PC about as fast as the pair: the whole model on one member, which decodes with
    // everything a split does without.
    n[3].cpu_rates = rates(1.2);
    let (opts, l) = pick(&m, &n, 2, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["pc"], "{l}");
    // A member that holds it whole is never half of a split.
    assert!(opts.iter().all(|o| o.with.is_none() || (o.at != 3 && o.with != Some(3))));
}

/// The split point: what each member's memory allows first, then the share at which both
/// halves take the same time.
#[test]
fn the_split_point() {
    let g = |x: u64| Some(x * GB);
    // Two equal members: half each.
    assert_eq!(share_of(180 * GB, g(100), g(100), 1.0, 1.0), Some(0.5));
    // The faster member takes more, within its memory.
    let s = share_of(180 * GB, g(170), g(170), 1.0, 3.0).unwrap();
    assert!((s - 0.75).abs() < 1e-9, "{s}");
    let s = share_of(180 * GB, g(100), g(170), 1.0, 3.0).unwrap();
    assert!((s - 100.0 / 180.0).abs() < 1e-9, "{s}");
    // Memory first: a front of 100 GB and 300 GB to hold takes a third, whatever the speeds.
    let s = share_of(300 * GB, g(100), g(250), 1.0, 1.0).unwrap();
    assert!((s - 1.0 / 3.0).abs() < 1e-9, "{s}");
    // Together they cannot hold it.
    assert_eq!(share_of(300 * GB, g(100), g(150), 1.0, 1.0), None);
    // A member that says nothing of its memory is not limited.
    assert_eq!(share_of(300 * GB, None, None, 1.0, 1.0), Some(0.5));
    // In a ranking: 300 GB on a spark (100 GB) and the PC (216 GB), which neither holds.
    let m = chat("org/huge-GGUF:Q4_K_M", 300);
    let mut n = vec![spark("1a", "spark-a"), pc()];
    link(&mut n, 0, 1, 800, 1_100_000_000, false);
    with_files(&mut n, &[0, 1], 300 * GB);
    let (opts, l) = pick(&m, &n, 0, Purpose::Request);
    let o = chosen(&opts).unwrap();
    assert!(
        o.with == Some(1) && o.share <= 100.0 / 300.0 + 1e-9 && o.share >= 1.0 - 216.0 / 300.0 - 1e-9,
        "{l}"
    );
    // The layer: the cut within both limits that is nearest to the share.
    let layers = [10u64; 10];
    assert_eq!(
        crate::split::share_cut(&crate::split::Cuts::bytes(0, &layers, 0), 0.5, None, None),
        Some(5)
    );
    assert_eq!(
        crate::split::share_cut(&crate::split::Cuts::bytes(0, &layers, 0), 0.5, Some(30), None),
        Some(3)
    );
    assert_eq!(
        crate::split::share_cut(&crate::split::Cuts::bytes(0, &layers, 0), 0.72, None, None),
        Some(7)
    );
    assert_eq!(
        crate::split::share_cut(&crate::split::Cuts::bytes(20, &layers, 0), 0.5, None, None),
        Some(4)
    );
    assert_eq!(
        crate::split::share_cut(&crate::split::Cuts::bytes(0, &layers, 0), 0.5, Some(30), Some(60)),
        None
    );
}

/// Memory: what is free now less the loads in progress, what idle models would give back, a
/// member whose memory is held by models in use.
#[test]
fn memory_is_counted() {
    let m = chat("org/dense-40b-GGUF:Q4_K_M", 40);
    let state = |free: u64, models: serde_json::Value| {
        json!({
            "version": "0.0.28",
            "node": {"name": "x"},
            "device": {"backend": "cpu", "cores": 32},
            "memory": {"budget": 100 * GB, "free": free, "total": 128 * GB},
            "load": {"requests": 0},
            "models": models,
        })
    };
    let of = |id: &str, raw: &serde_json::Value| {
        let mut n = Node::of(id, raw, true);
        n.name = id.to_string();
        n.hosts = true;
        n.files = Some(40 * GB);
        n.cpu_rates = rates(1.0);
        n
    };
    // 50 GB free, but a load of 40 GB runs there: not in `free` yet, counted all the same.
    let racing = state(
        50 * GB,
        json!([{"id": "other", "loaded": false, "state": "loading", "need": 40 * GB, "memory": 0, "requests": 0}]),
    );
    let a = of("1a", &racing);
    assert_eq!((a.reserved, a.room()), (40 * GB, Some(10 * GB)));
    // 45 GB free, nothing else.
    let b = of("2b", &state(45 * GB, json!([])));
    let (opts, l) = pick(&m, &[a.clone(), b.clone()], 0, Purpose::Request);
    assert_eq!(place_of(&opts, &[a.clone(), b.clone()]), ["2b"], "{l}");
    let on_a = opts.iter().find(|o| o.at == 0).unwrap();
    assert!(
        on_a.no_room && on_a.evict == 30 * GB && on_a.ready_s > POLICY.busy_wait_s,
        "nothing idle to unload there"
    );
    // An idle model there would be unloaded for it: possible, behind a member with the room.
    let idle = state(
        10 * GB,
        json!([{"id": "idle", "loaded": true, "memory": 60 * GB, "requests": 0}, {"id": "busy", "loaded": true, "memory": 30 * GB, "requests": 2}]),
    );
    let c = of("3c", &idle);
    assert_eq!(c.evictable, 60 * GB);
    let n = [c, b];
    let (opts, l) = pick(&m, &n, 0, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["2b"], "{l}");
    let on_c = opts.iter().find(|o| o.at == 0).unwrap();
    assert!(on_c.feasible && on_c.no_room && on_c.ready_s < POLICY.busy_wait_s && on_c.why.contains("idle models are unloaded"));
    // Unloading idle models on the better member is taken before loading on a much worse one.
    let mut slow = n[1].clone();
    slow.cpu_rates = rates(0.2);
    let n = [n[0].clone(), slow];
    let (opts, l) = pick(&m, &n, 1, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["3c"], "{l}");
    assert!(l.contains("idle models unloaded"), "{l}");
    // More than its budget: never there, and said.
    let mut small = n[1].clone();
    small.budget = Some(30 * GB);
    let n = [n[0].clone(), small];
    let (opts, _) = pick(&m, &n, 1, Purpose::Request);
    let o = opts.iter().find(|o| o.at == 1).unwrap();
    assert!(!o.feasible && o.never && o.why.contains("more than its memory"));
    // The model's own entry is not counted against itself.
    let own = state(
        50 * GB,
        json!([{"id": "m", "loaded": false, "state": "loading", "need": 40 * GB, "memory": 0, "requests": 0}]),
    );
    let entry = own["models"][0].clone();
    let d = Node::of("4d", &own, true).with_entry(Some(&entry), &own, "m");
    assert!(d.loading && d.reserved == 0);
}

/// A loaded model is never moved, and a load in progress is joined, not started again.
#[test]
fn loaded_and_loading_come_first() {
    let m = chat("org/dense-20b", 20);
    let mut n = vec![mac(), pc(), far()];
    link(&mut n, 0, 1, 800, 110_000_000, false);
    link(&mut n, 0, 2, 40_000, 1_250_000, true);
    link(&mut n, 1, 2, 40_000, 1_250_000, true);
    with_files(&mut n, &[0, 1, 2], 20 * GB);
    // Loaded on the slowest and farthest member: used, from every member.
    n[2].loaded = true;
    for me in 0..3 {
        let (opts, l) = pick(&m, &n, me, Purpose::Request);
        assert_eq!(place_of(&opts, &n), ["far"], "{l}");
        assert!(l.starts_with("far: loaded"), "{l}");
    }
    // A load of it runs there: joined.
    n[2].loaded = false;
    n[2].loading = true;
    for me in 0..3 {
        let (opts, l) = pick(&m, &n, me, Purpose::Request);
        assert_eq!(place_of(&opts, &n), ["far"], "{l}");
        assert!(l.starts_with("far: being loaded"), "{l}");
    }
    // A split's front that has it loaded stands for the pair.
    let big = chat("ggml-org/GLM-5.3-Flash-GGUF:Q4_K", 181);
    let mut n = cluster();
    with_files(&mut n, &[0, 1, 3], 181 * GB);
    n[1].loaded = true;
    n[1].split_with = Some("1a".into());
    n[1].observed = Some(7.1);
    let (opts, l) = pick(&big, &n, 3, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["spark-b", "spark-a"], "{l}");
    assert!(l.starts_with("spark-b + spark-a: split, loaded"), "{l}");
    // A member that is draining is used only when no other can take it.
    let mut n = vec![mac(), pc()];
    with_files(&mut n, &[0, 1], 20 * GB);
    n[1].draining = true;
    let (opts, l) = pick(&m, &n, 0, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["mac"], "{l}");
    n[0].usable = false;
    let (opts, _) = pick(&m, &n, 1, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["pc"]);
    assert!(opts.iter().any(|o| o.at == 0 && !o.feasible && o.why == "it does not answer"));
}

/// The same figures give the same answer on every member, and figures that move a little
/// between two polls do not move the model.
#[test]
fn every_member_gives_the_same_answer() {
    let models = [
        (chat("org/dense-20b", 20), vec![0usize, 1, 2, 3]),
        (chat("org/dense-60b-GGUF:Q4_K_M", 60), vec![0, 1, 3]),
        (chat("ggml-org/GLM-5.3-Flash-GGUF:Q4_K", 181), vec![0, 1, 4]),
    ];
    for (m, files) in &models {
        let mut n = cluster();
        with_files(&mut n, files, m.files);
        let key = |opts: &[Opt], n: &[Node]| {
            let mut p = place_of(opts, n);
            p.sort();
            p
        };
        let want = key(&pick(m, &n, 0, Purpose::Request).0, &n);
        for me in 1..5 {
            assert_eq!(key(&pick(m, &n, me, Purpose::Request).0, &n), want, "{} asked", n[me].name);
        }
        // Every figure moved by a few percent, differently on each member that looks.
        for seed in 0..40u64 {
            let mut j = n.clone();
            let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut jitter = move || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                0.97 + (x % 1000) as f64 / 1000.0 * 0.06
            };
            for node in &mut j {
                node.cpu_rates = node.cpu_rates.map(|r| r.map(|v| v * jitter()));
                node.free = node.free.map(|f| (f as f64 * jitter().min(1.0)) as u64);
                for (_, l) in &mut node.links {
                    l.rtt_us = (l.rtt_us as f64 * jitter()) as u64;
                    l.bps = l.bps.map(|b| (b as f64 * jitter()) as u64);
                }
            }
            let got = key(&rank(m, &j, (seed % 5) as usize, Purpose::Request, &POLICY), &j);
            assert_eq!(got, want, "seed {seed}");
        }
    }
    // Two equal members, both with the files: the lower node id, whoever is asked.
    let m = chat("org/dense-20b-GGUF:Q4_K_M", 20);
    let mut n = vec![spark("2b", "spark-b"), spark("1a", "spark-a")];
    link(&mut n, 0, 1, 200, 1_500_000_000, false);
    with_files(&mut n, &[0, 1], 20 * GB);
    for me in 0..2 {
        assert_eq!(place_of(&pick(&m, &n, me, Purpose::Request).0, &n), ["spark-a"]);
    }
    // The newest oxinfer before the node id, and before the member asked for a small model:
    // an older member is left idle, and updates.
    n[0].version = "0.0.29".into();
    assert_eq!(place_of(&pick(&m, &n, 1, Purpose::Request).0, &n), ["spark-b"]);
    let small = chat("bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M", 1);
    with_files(&mut n, &[0, 1], GB);
    assert_eq!(place_of(&pick(&small, &n, 1, Purpose::Request).0, &n), ["spark-b"]);
}

/// A small model is bound by latency: the member that was asked when it has the files, else
/// the nearest that has them; nothing is downloaded while a member has it.
#[test]
fn a_small_model_stays_near() {
    let m = chat("bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M", 1);
    assert_eq!(m.class, Class::Small);
    let mut n = cluster();
    with_files(&mut n, &[0, 1, 2, 3, 4], GB);
    for me in 0..5 {
        let (opts, l) = pick(&m, &n, me, Purpose::Request);
        assert_eq!(place_of(&opts, &n), [n[me].name.clone()], "{l}");
    }
    // Not on the member asked: the nearest that has it (for a spark, the other one), not a
    // download here.
    with_files(&mut n, &[1, 3, 4], GB);
    let (opts, l) = pick(&m, &n, 0, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["spark-b"], "{l}");
    let (opts, l) = pick(&m, &n, 2, Purpose::Request);
    assert!(["spark-b", "pc"].contains(&place_of(&opts, &n)[0].as_str()), "{l}");
    // A member too slow for it passes it to one that is fast enough, however near it is (the
    // PC without its GPU here: a slow CPU alone).
    with_files(&mut n, &[0, 1, 2, 3, 4], GB);
    n[3].cpu_rates = rates(0.05);
    let gpu = n[3].gpu.take();
    let (opts, l) = pick(&m, &n, 3, Purpose::Request);
    assert_ne!(place_of(&opts, &n), ["pc"], "{l}");
    n[3].cpu_rates = rates(0.3);
    n[3].gpu = gpu;
    // Only far away: still there rather than fetched, for a request.
    with_files(&mut n, &[4], GB);
    let (opts, l) = pick(&m, &n, 0, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["far"], "{l}");
    // The classes: by kind and size.
    assert_eq!(Class::of(Some("chat"), 30 * GB), Class::Llm);
    assert_eq!(Class::of(Some("image"), GB), Class::Small);
    assert_eq!(Class::of(Some("image"), 12 * GB), Class::Compute);
    assert_eq!(Class::of(Some("video"), 30 * GB), Class::Compute);
    assert_eq!(Class::of(Some("transcription"), GB), Class::Small);
    assert_eq!(Class::of(Some("embedding"), GB / 10), Class::Small);
    assert_eq!(Class::of(None, 0), Class::Llm);
    for c in [Class::Llm, Class::Compute, Class::Small] {
        assert_eq!(c.rule().class, c);
    }
}

/// A compute-bound model goes to a GPU that holds it, a download included for a load by hand.
#[test]
fn a_compute_bound_model_wants_a_gpu() {
    let m = Model::new("org/diffusion-12b", Some("image"), &[], 24 * GB, 24 * GB, true);
    assert_eq!(m.class, Class::Compute);
    let mut n = vec![pc(), far()];
    link(&mut n, 0, 1, 40_000, 1_250_000, true);
    with_files(&mut n, &[0, 1], 24 * GB);
    let (opts, l) = pick(&m, &n, 1, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["pc"], "{l}");
    assert!(l.contains("x a reference CPU") && !l.contains("tok/s"), "{l}");
    with_files(&mut n, &[1], 24 * GB);
    let (opts, l) = pick(&m, &n, 1, Purpose::Load);
    assert_eq!(place_of(&opts, &n), ["pc"], "{l}");
    // Never split.
    assert!(opts.iter().all(|o| o.with.is_none()));
}

/// Members of oxinfer 0.0.27 and before publish neither their rates nor their links: they are
/// estimated from their hardware, the link between two of them from this member's own links
/// to each, and the ranking goes on.
#[test]
fn older_members_without_figures() {
    let old = |name: &str, cores: u64| {
        json!({
            "version": "0.0.27",
            "node": {"name": name, "draining": false},
            "device": {"backend": "cuda", "name": "NVIDIA GB10", "unified": true, "cores": cores},
            "memory": {"budget": 100 * GB, "free": 100 * GB, "total": 121 * GB},
            "load": {"requests": 0},
            "models": [],
        })
    };
    let m = chat("ggml-org/GLM-5.3-Flash-GGUF:Q4_K", 181);
    let mut me = mac();
    me.hosts = false;
    me.links = vec![
        (
            "1a".into(),
            Link {
                rtt_us: 800,
                bps: Some(110_000_000),
                reverse: false,
            },
        ),
        (
            "2b".into(),
            Link {
                rtt_us: 900,
                bps: Some(100_000_000),
                reverse: false,
            },
        ),
    ];
    let mut n = vec![me];
    for (id, name) in [("1a", "spark-a"), ("2b", "spark-b")] {
        let mut x = Node::of(id, &old(name, 20), true);
        assert!(x.cpu_rates.is_none() && x.links.is_empty() && x.gpu == Some(GpuKind::Cuda) && x.unified);
        assert_eq!((x.name.as_str(), x.gpu_mem), (name, Some(121 * GB)));
        x.hosts = true;
        x.files = Some(181 * GB);
        n.push(x);
    }
    let (opts, l) = pick(&m, &n, 0, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["spark-a", "spark-b"], "{l}");
    let o = chosen(&opts).unwrap();
    let (_, link, measured) = o.link.unwrap();
    // (The way through this member: both round trips, the slower rate.)
    assert!(!measured && link.rtt_us == 1700 && link.bps == Some(100_000_000));
    assert_eq!(o.basis, Basis::Estimated);
    assert_eq!(opt_json(&m, o, &n, 0)["link"]["measured"], false);
    // One of the two says its link to the other: that is used.
    n[1].links.push((
        "2b".into(),
        Link {
            rtt_us: 200,
            bps: Some(1_500_000_000),
            reverse: false,
        },
    ));
    let (opts, _) = pick(&m, &n, 0, Purpose::Request);
    assert!(chosen(&opts).unwrap().link.unwrap().2);
    // What a newer member publishes is read.
    let mut new = old("spark-a", 20);
    new["speed"] = json!({"cpu_gbps": [90.0, 95.0, 110.0, 100.0, 115.0, 115.0, 115.0]});
    new["links"] = json!([{"id": "2b", "rtt_us": 210, "bytes_per_sec": 1_400_000_000u64, "reverse": false}]);
    let x = Node::of("1a", &new, true);
    assert_eq!(x.cpu_rates.unwrap()[4], 115.0);
    assert_eq!(x.link_to("2b").unwrap().rtt_us, 210);
    // Members of two versions are not paired: both halves must compute the same.
    n[2].version = "0.0.26".into();
    let (opts, _) = pick(&m, &n, 0, Purpose::Request);
    assert!(chosen(&opts).is_none() && line(&m, &opts, &n, &POLICY) == "no member can run it now");
}

/// A pair one member of which would first have to download the files is shown, as something
/// to do by hand, and never chosen.
#[test]
fn what_needs_a_hand_is_not_chosen() {
    let m = chat("ggml-org/GLM-5.3-Flash-GGUF:Q4_K", 181);
    let mut n = cluster();
    with_files(&mut n, &[0, 3], 181 * GB);
    let (opts, l) = pick(&m, &n, 2, Purpose::Load);
    assert_eq!(place_of(&opts, &n), ["pc"], "{l}");
    let by_hand: Vec<&Opt> = opts.iter().filter(|o| o.manual).collect();
    assert!(
        by_hand
            .iter()
            .any(|o| o.at == 0 && o.with == Some(1) && o.why.starts_with("after a download on spark-b"))
    );
    let report = report(&m, &opts, &n, 2, &POLICY);
    assert_eq!(report["class"], "llm");
    assert_eq!(report["options"][0]["members"][0]["name"], "pc");
    assert!(report["options"].as_array().unwrap().iter().any(|o| o["by_hand"] == true));
    assert!(report["line"].as_str().unwrap().starts_with("pc (cpu)"));
    // The figures of the chosen placement, as JSON.
    let o = &report["options"][0];
    assert!(o["tokens_per_sec"].as_f64().unwrap() > 0.0 && o["ready_secs"].as_f64().unwrap() > 0.0);
    assert!(o["basis"] == "measured" && o["device"] == "cpu" && o["how"] == "load", "{o}");
}

/// Amazon Ergo's 626 GB of files are mapped, never loaded, but the figure a member is asked
/// for is their size: no member of this cluster takes it, alone or split with another, even
/// the one that has its files, and each says why.
#[test]
fn a_model_larger_than_every_member() {
    let m = chat("Amazon-FMR/Ergo", 626);
    let mut n = cluster();
    with_files(&mut n, &[0], 626 * GB);
    for purpose in [Purpose::Request, Purpose::Load] {
        let (opts, l) = pick(&m, &n, 0, purpose);
        assert!(chosen(&opts).is_none() && opts.iter().all(|o| !o.feasible), "{l}");
        let there = opts.iter().find(|o| o.at == 0 && o.with.is_none()).unwrap();
        assert!(there.never && there.why.contains("more than its memory"), "{}", there.why);
    }
}

// ---- the cluster this was tuned on --------------------------------------------------------------
//
// The members as they describe themselves, from their hardware as read on 2026-12-05
// (`nvidia-smi`, `free -b`, `nproc`, `sysctl`) and the CPU rates three of them measured
// (their `speed.json`); gpujp's from its member list (no access to it). Their states are built
// as a member sends them, so that what is read of them is checked too.

const MIB: u64 = 1 << 20;

/// What `calibrate` gave on shiro (96 threads of a Threadripper PRO 9995WX) and on a DGX Spark.
const SHIRO_RATES: [f64; 7] = [112.9, 100.3, 118.9, 110.7, 64.7, 113.0, 130.5];
const SPARK_RATES: [f64; 7] = [127.5, 136.1, 148.2, 133.0, 136.0, 138.1, 132.3];

/// A member's state (`GET /v1/cluster`) as oxinfer 0.0.34 sends it: its device, its memory (the
/// budget is 80% of it), its CPU rates when it measured them, and its loaded models.
fn state(name: &str, backend: &str, gpu: (&str, u64, bool), cores: u64, total: u64, rates: Option<[f64; 7]>) -> serde_json::Value {
    let budget = total / 10 * 8;
    let (gname, vram, unified) = gpu;
    let own = (!unified).then_some(vram);
    json!({
        "version": "0.0.34",
        "node": {"name": name, "draining": false},
        "device": {
            "backend": backend,
            "name": gname,
            "unified": unified,
            "vram_total": own,
            "vram_free": own.map(|v| v - 2 * GB),
            "cores": cores,
            "bandwidth_gbps": advisor::gpu_bandwidth(gname),
        },
        "memory": {"budget": budget, "free": budget, "total": total, "held": 0, "limit": total - 4 * GB},
        "load": {"requests": 0},
        "speed": rates.map(|r| json!({"cpu_gbps": r})),
        "models": [],
    })
}

fn real(id: &str, raw: &serde_json::Value) -> Node {
    let mut n = Node::of(id, raw, true);
    n.hosts = true;
    n
}

/// shiro, spark-06e0, spark-4361, gpujp, the Mac Studio, mizuki: their states.
fn real_states() -> Vec<(&'static str, serde_json::Value)> {
    vec![
        (
            "a1",
            state(
                "shiro",
                "cuda",
                ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 97_887 * MIB, false),
                192,
                269_526_294_528,
                Some(SHIRO_RATES),
            ),
        ),
        (
            "b2",
            state(
                "spark-06e0",
                "cuda",
                ("NVIDIA GB10", 0, true),
                20,
                130_663_002_112,
                Some(SPARK_RATES),
            ),
        ),
        (
            "c3",
            state(
                "spark-4361",
                "cuda",
                ("NVIDIA GB10", 0, true),
                20,
                130_663_231_488,
                Some(SPARK_RATES),
            ),
        ),
        // (Its member list: CUDA, an L40S of 48 GB, 48 cores, 135 GB, 108 GB for models.)
        (
            "d4",
            state("gpujp", "cuda", ("NVIDIA L40S", 46_068 * MIB, false), 48, 135 * GB, None),
        ),
        (
            "e5",
            state("Marks-Mac-Studio", "metal", ("Apple M3 Ultra", 0, true), 32, 103_079_215_104, None),
        ),
        // (The machine the CPU estimates were fitted on: its rates are the reference's.)
        (
            "f6",
            state(
                "mizuki",
                "cuda",
                ("NVIDIA GeForce RTX 5080", 16_303 * MIB, false),
                64,
                134_368_776_192,
                Some(advisor::REF_CPU_RATES),
            ),
        ),
    ]
}

/// Their links: shiro, the Sparks, the Mac and mizuki on one LAN (the Sparks also on their own
/// cable), gpujp far away and reached only by the links it opens itself.
fn real_links(n: &mut [Node]) {
    link(n, 1, 2, 200, 1_500_000_000, false);
    for (a, b) in [(0, 1), (0, 2), (0, 4), (0, 5), (1, 4), (1, 5), (2, 4), (2, 5), (4, 5)] {
        link(n, a, b, 400, 1_100_000_000, false);
    }
    for a in [0, 1, 2, 4, 5] {
        link(n, a, 3, 30_000, 12_000_000, true);
    }
}

fn real_cluster_of(states: &[(&str, serde_json::Value)], files: u64) -> Vec<Node> {
    let mut n: Vec<Node> = states.iter().map(|(id, raw)| real(id, raw)).collect();
    real_links(&mut n);
    for x in &mut n {
        x.files = Some(files);
    }
    n
}

fn real_cluster(files: u64) -> Vec<Node> {
    real_cluster_of(&real_states(), files)
}

#[test]
fn glimmer_placement_never_compares_a_batch_peak_to_one_session() {
    let model = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q8_0";
    let bytes = 29_612_982_752;
    let m = Model::new(model, Some("chat"), &[], bytes, bytes, true);
    let mut nodes = real_cluster(bytes);
    let mut raw = json!({"load": {"models": {model: {"peak_tokens_per_sec": 150.7}}}});
    let loaded = json!({"loaded": true});
    nodes[0] = nodes[0].clone().with_entry(Some(&loaded), &raw, model);
    assert!(nodes[0].observed.is_none());
    let opts = rank(&m, &nodes, 0, Purpose::Request, &POLICY);
    let (s, l) = (est(&opts, &nodes, "shiro"), est(&opts, &nodes, "gpujp"));
    assert!((45.0..55.0).contains(&s) && (24.0..28.0).contains(&l), "{s} {l}");
    raw["load"]["models"][model]["session_tokens_per_sec"] = json!(47.2);
    nodes[0] = nodes[0].clone().with_entry(Some(&loaded), &raw, model);
    let opts = rank(&m, &nodes, 0, Purpose::Request, &POLICY);
    assert_eq!(est(&opts, &nodes, "shiro"), 47.2);
    assert_eq!(est(&opts, &nodes, "gpujp"), l);
}

#[test]
fn a_cached_glimmer_copy_can_use_an_idle_l40s_early() {
    use super::super::auto::{REPLICAS, replica_pick};
    let model = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q8_0";
    let bytes = 29_612_982_752;
    let m = Model::new(model, Some("chat"), &[], bytes, bytes, true);
    let cluster = real_cluster(bytes);
    let mut shiro = cluster[0].clone();
    shiro.loaded = true;
    shiro.observed = Some(150.7);
    shiro.requests = 5;
    let gpujp = cluster[3].clone();
    let pick = |peer: &Node, waited| replica_pick(&m, &mut [shiro.clone(), peer.clone()], &REPLICAS, waited);
    let early = REPLICAS.cached_after;
    assert!(pick(&gpujp, std::time::Duration::ZERO).is_none());
    let o = pick(&gpujp, early).unwrap();
    assert_eq!((o.at, o.device, o.fetch, o.evict), (1, "cuda", 0, 0));
    assert!((24.0..28.0).contains(&o.speed));
    // The early path never starts a download or competes with other work.
    let mut other = gpujp.clone();
    other.files = None;
    other.hub_bps = Some(200e6);
    assert!(pick(&other, early).is_none());
    assert!(pick(&other, REPLICAS.after).is_some_and(|o| o.fetch == bytes));
    other = gpujp.clone();
    other.requests = 1;
    assert!(pick(&other, early).is_none());
    other = gpujp.clone();
    other.free = Some(20 * GB);
    other.evictable = 20 * GB;
    assert!(pick(&other, early).is_none());
    other = gpujp.clone();
    other.vram_free = Some(20 * GB);
    other.vram_idle = 20 * GB;
    assert!(pick(&other, early).is_none());
    other = gpujp.clone();
    other.draining = true;
    assert!(pick(&other, REPLICAS.after).is_none());
    assert!(pick(&cluster[1], REPLICAS.after).is_none(), "keep the speed floor for slower GPUs");
}

/// The estimate of the whole model on member `name`.
fn est(opts: &[Opt], nodes: &[Node], name: &str) -> f64 {
    opts.iter()
        .find(|o| o.with.is_none() && nodes[o.at].name == name)
        .map_or(0.0, |o| o.speed)
}

fn on<'a>(opts: &'a [Opt], nodes: &[Node], name: &str) -> &'a Opt {
    opts.iter().find(|o| o.with.is_none() && nodes[o.at].name == name).unwrap()
}

fn dense_32b_q8() -> Model {
    Model::new(
        "Qwen/Qwen3-32B",
        Some("chat"),
        &[("quant".into(), "q8".into())],
        66 * GB,
        35 * GB,
        true,
    )
}

/// A member that measured its GPU's bandwidth: the placement takes that figure before the
/// table's, and says so. The figures are what `membench gpu-bandwidth` gave on shiro (1468
/// GB/s of the RTX PRO 6000's 1792 published) and the Mac Studio (795 of the M3 Ultra's 819);
/// a member that does not say (an older one) keeps the table's.
#[test]
fn a_measured_gpu_bandwidth() {
    let m = Model::new(
        "Qwen/Qwen3-8B",
        Some("chat"),
        &[("quant".into(), "q8".into())],
        17 * GB,
        9 * GB,
        true,
    );
    let mut states = real_states();
    let before = real_cluster_of(&states, 17 * GB);
    let (opts, _) = pick(&m, &before, 5, Purpose::Load);
    let table = |name: &str| est(&opts, &before, name);
    let (shiro_table, mac_table, gpujp_table) = (table("shiro"), table("Marks-Mac-Studio"), table("gpujp"));
    for (_, raw) in &mut states {
        match raw["node"]["name"].as_str() {
            // (As a member that started its GPU names its backend.)
            Some("shiro") => {
                raw["device"]["measured_gbps"] = json!(1468.0);
                raw["device"]["backend"] = json!("cuda (sm_120)");
            }
            Some("Marks-Mac-Studio") => raw["device"]["measured_gbps"] = json!(795.0),
            // (A device that measures far below its table: the measured figure wins.)
            Some("gpujp") => raw["device"]["measured_gbps"] = json!(400.0),
            _ => {}
        }
    }
    let n = real_cluster_of(&states, 17 * GB);
    assert_eq!(n[0].gpu_measured, Some(1468.0));
    let (opts, l) = pick(&m, &n, 5, Purpose::Load);
    let o = on(&opts, &n, "shiro");
    assert_eq!((o.device, o.basis), ("cuda", Basis::Measured));
    assert!(o.why.contains("bandwidth measured there: 1468 GB/s"), "{}", o.why);
    // (Measured figures are brought to the table's scale: about the same estimates.)
    for (name, table) in [("shiro", shiro_table), ("Marks-Mac-Studio", mac_table)] {
        let r = est(&opts, &n, name) / table;
        assert!((0.9..1.1).contains(&r), "{name}: {r}");
    }
    let r = est(&opts, &n, "gpujp") / gpujp_table;
    assert!(r < 0.6, "{r}");
    // The reference device rests on its own rates; a member that says nothing, on its table.
    assert_eq!(on(&opts, &n, "mizuki").basis, Basis::Reference);
    assert_eq!(on(&opts, &n, "spark-06e0").basis, Basis::Bandwidth);
    // The line names the measured figure of the member chosen.
    assert!(l.starts_with("shiro (cuda, measured 1468 GB/s)"), "{l}");
}

/// The GPUs' figures: the bandwidth table names each of these devices, and the estimates go as
/// the bandwidths go (a Spark is not taken for a desktop card, an RTX PRO 6000 not for a 5080).
#[test]
fn the_real_devices_by_bandwidth() {
    for (name, want) in [
        ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 1792.0),
        ("NVIDIA GB10", 273.0),
        ("NVIDIA L40S", 864.0),
        ("NVIDIA GeForce RTX 5080", 960.0),
        ("Apple M3 Ultra", 819.0),
        ("Apple M5 Max", 614.0),
        ("NVIDIA L4", 300.0),
        ("NVIDIA RTX 6000 Ada Generation", 960.0),
        ("NVIDIA A10", 600.0),
        ("NVIDIA A100-SXM4-80GB", 1935.0),
    ] {
        assert_eq!(advisor::gpu_bandwidth(name), Some(want), "{name}");
    }
    assert_eq!(advisor::gpu_bandwidth("Some New Card"), None);
    // A dense 8B in Q8 that every GPU holds: the order is the bandwidths' order.
    let m = Model::new(
        "Qwen/Qwen3-8B",
        Some("chat"),
        &[("quant".into(), "q8".into())],
        17 * GB,
        9 * GB,
        true,
    );
    let n = real_cluster(17 * GB);
    let (opts, l) = pick(&m, &n, 5, Purpose::Load);
    let s = |x: &str| est(&opts, &n, x);
    assert!(
        s("shiro") > s("mizuki") && s("mizuki") > s("gpujp") && s("gpujp") > s("spark-06e0"),
        "{l}"
    );
    assert!(s("Marks-Mac-Studio") > s("spark-06e0"), "{l}");
    // (Roughly the bandwidths' ratio, the layers' fixed cost aside.)
    let r = s("shiro") / s("mizuki");
    assert!((1.3..1.9).contains(&r), "{r}");
    let o = on(&opts, &n, "shiro");
    assert_eq!((o.device, o.basis), ("cuda", Basis::Bandwidth));
    // mizuki's 5080 is the reference device itself.
    assert_eq!(on(&opts, &n, "mizuki").basis, Basis::Reference);
    // Qwen3-8B Q4_K_M on the RTX PRO 6000 was measured at 220.8 tok/s (169 at commit e7c05c3):
    // the estimate from its table bandwidth is within 15% of it (it was held within a third).
    let q = chat("Qwen/Qwen3-8B-GGUF:Q4_K_M", 5);
    let n = real_cluster(5 * GB);
    let (opts, _) = pick(&q, &n, 0, Purpose::Load);
    let s = est(&opts, &n, "shiro");
    assert!((s / 220.8 - 1.0).abs() < 0.15, "{s}");
}

/// The runs the estimates were fitted on and checked against (docs/cluster.md, "The
/// estimates against runs"): 512 greedy tokens each, the CLI's decode rate, the better of two
/// runs. GPUs with the bandwidth their members measured, in the default decoding (the MTP
/// draft on Qwen3.5-4B / 9B) or plain (`--no-draft`); CPUs with the rates `calibrate` gave
/// them that day. Every GPU estimate is within 12% of its run, every CPU one within 20%.
#[test]
fn the_estimates_against_runs() {
    let gpu = |name: &str, backend: &str, dev: (&str, u64, bool), measured: Option<f64>| {
        let mut raw = state(name, backend, dev, 20, 130 * GB, None);
        if let Some(g) = measured {
            raw["device"]["measured_gbps"] = json!(g);
        }
        real(name, &raw)
    };
    let mizuki = gpu("mizuki", "cuda", ("NVIDIA GeForce RTX 5080", 16_303 * MIB, false), Some(816.0));
    let shiro = gpu(
        "shiro",
        "cuda",
        ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 97_887 * MIB, false),
        Some(1472.0),
    );
    let spark = gpu("spark", "cuda", ("NVIDIA GB10", 0, true), Some(245.0));
    let mac = gpu("mac", "metal", ("Apple M3 Ultra", 0, true), Some(784.0));
    // (model, memory GB, MTP default or plain, member, tokens per second measured)
    let runs: &[(&str, u64, bool, &Node, f64)] = &[
        ("Qwen/Qwen3.5-0.8B", 2, false, &mizuki, 369.1),
        ("Qwen/Qwen3.5-4B", 9, false, &mizuki, 88.4),
        ("Qwen/Qwen3.5-4B", 9, true, &mizuki, 106.7),
        ("bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M", 1, false, &mizuki, 695.6),
        ("Qwen/Qwen3-8B-GGUF:Q4_K_M", 5, false, &mizuki, 134.1),
        ("Qwen/Qwen3.5-0.8B", 2, false, &shiro, 496.4),
        ("Qwen/Qwen3.5-4B", 9, false, &shiro, 141.9),
        ("Qwen/Qwen3.5-4B", 9, true, &shiro, 164.6),
        ("bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M", 1, false, &shiro, 929.7),
        ("Qwen/Qwen3-8B-GGUF:Q4_K_M", 5, false, &shiro, 220.8),
        ("Qwen/Qwen3.5-9B", 19, false, &shiro, 83.4),
        ("Qwen/Qwen3.5-9B", 19, true, &shiro, 111.8),
        ("Qwen/Qwen3.5-0.8B", 2, false, &spark, 131.0),
        ("Qwen/Qwen3.5-9B", 19, false, &spark, 13.9),
        ("Qwen/Qwen3.5-9B", 19, true, &spark, 20.0),
        ("bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M", 1, false, &spark, 246.2),
        ("Qwen/Qwen3.5-0.8B", 2, false, &mac, 308.6),
        ("Qwen/Qwen3.5-4B", 9, false, &mac, 78.4),
        ("Qwen/Qwen3.5-4B", 9, true, &mac, 86.2),
        ("Qwen/Qwen3.5-9B", 19, false, &mac, 45.2),
        ("Qwen/Qwen3.5-9B", 19, true, &mac, 53.0),
        ("bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M", 1, false, &mac, 436.6),
        ("Qwen/Qwen3-8B-GGUF:Q4_K_M", 5, false, &mac, 105.2),
    ];
    let speed = |source: &str, gb: u64, mtp: bool, n: &Node, options: &[(String, String)]| {
        let mut m = Model::new(source, Some("chat"), options, gb * GB, gb * GB, true);
        // (The MTP draft is the default of Qwen3.5-4B and 9B, not of the others.)
        assert_eq!(m.decode.mtp, source.contains("Qwen3.5-4B") || source.contains("Qwen3.5-9B"));
        m.decode.mtp = mtp;
        speed_on(&m, n, gb * GB, &POLICY)
    };
    for &(source, gb, mtp, n, seen) in runs {
        let (s, device, _) = speed(source, gb, mtp, n, &[]);
        assert_ne!(device, "cpu", "{source} on {}", n.name);
        assert!(
            (s / seen - 1.0).abs() < 0.12,
            "{source} (mtp {mtp}) on {}: est. {s:.1}, seen {seen}",
            n.name
        );
    }
    // The CPUs: a DGX Spark's Grace and a Threadripper 9970X (with other jobs on it).
    let cpu = |name: &str, rates: [f64; 7]| Node {
        cpu_rates: Some(rates),
        ..member(name, name)
    };
    let grace = cpu("grace", [130.0, 137.0, 149.0, 133.0, 140.0, 139.0, 143.0]);
    let tr = cpu("threadripper", [75.0, 80.0, 96.0, 80.0, 89.0, 81.0, 92.0]);
    let q = |x: &str| vec![("quant".to_string(), x.to_string())];
    // (model, memory GB, load options, MTP default or plain, member, tokens per second)
    type CpuRun<'a> = (&'a str, u64, &'a [(String, String)], bool, &'a Node, f64);
    let cpu_runs: &[CpuRun] = &[
        ("Qwen/Qwen3.5-0.8B", 2, &[], false, &grace, 60.8),
        ("Qwen/Qwen3.5-0.8B", 2, &q("q8"), false, &grace, 110.2),
        ("Qwen/Qwen3.5-0.8B", 2, &q("q4"), false, &grace, 171.8),
        ("Qwen/Qwen3.5-9B", 19, &[], false, &grace, 7.6),
        ("Qwen/Qwen3.5-9B", 19, &[], true, &grace, 11.3),
        ("Qwen/Qwen3.5-9B", 10, &q("q8"), false, &grace, 13.5),
        ("Qwen/Qwen3.5-9B", 6, &q("q4"), false, &grace, 24.2),
        ("bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M", 1, &[], false, &grace, 116.0),
        ("bartowski/Llama-3.2-1B-Instruct-GGUF:Q8_0", 1, &[], false, &grace, 78.9),
        ("Qwen/Qwen3.5-0.8B", 2, &[], false, &tr, 37.6),
        ("Qwen/Qwen3.5-0.8B", 2, &q("q8"), false, &tr, 62.2),
        ("Qwen/Qwen3.5-0.8B", 2, &q("q4"), false, &tr, 98.6),
        ("Qwen/Qwen3.5-4B", 9, &[], false, &tr, 7.2),
        ("Qwen/Qwen3.5-4B", 9, &[], true, &tr, 8.9),
        ("Qwen/Qwen3.5-9B", 19, &[], false, &tr, 4.2),
        ("Qwen/Qwen3.5-9B", 10, &q("q8"), false, &tr, 7.3),
        ("Qwen/Qwen3.5-9B", 6, &q("q4"), false, &tr, 13.7),
        ("bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M", 1, &[], false, &tr, 73.8),
        ("bartowski/Llama-3.2-1B-Instruct-GGUF:Q8_0", 1, &[], false, &tr, 44.0),
    ];
    for &(source, gb, options, mtp, n, seen) in cpu_runs {
        let (s, device, _) = speed(source, gb, mtp, n, options);
        assert_eq!(device, "cpu");
        assert!(
            (s / seen - 1.0).abs() < 0.2,
            "{source} {options:?} (mtp {mtp}) on {}: est. {s:.1}, seen {seen}",
            n.name
        );
    }
}

/// A 35 GB model: shiro's GPU, whoever is asked, and the rest in the order of their speeds;
/// what is shown names the device and what the figure rests on.
#[test]
fn a_35_gb_model_goes_to_the_rtx_pro_6000() {
    let m = dense_32b_q8();
    let n = real_cluster(66 * GB);
    for me in 0..n.len() {
        for purpose in [Purpose::Request, Purpose::Load] {
            let (opts, l) = pick(&m, &n, me, purpose);
            assert_eq!(place_of(&opts, &n), ["shiro"], "{l}");
            assert!(l.starts_with("shiro (cuda)"), "{l}");
        }
    }
    let (opts, l) = pick(&m, &n, 0, Purpose::Load);
    let s = |x: &str| est(&opts, &n, x);
    // gpujp's L40S holds it too, at half the bandwidth; mizuki's 5080 does not (its CPU).
    assert!(s("gpujp") < s("shiro") / 1.6 && s("gpujp") > s("spark-06e0"), "{l}");
    let mizuki = on(&opts, &n, "mizuki");
    assert!(
        mizuki.device == "cpu" && mizuki.why.contains("larger than its GPU's memory"),
        "{}",
        mizuki.why
    );
    let r = report(&m, &opts, &n, 0, &POLICY);
    assert_eq!(r["options"][0]["basis"], "bandwidth");
    assert_eq!(r["options"][0]["device"], "cuda");
}

/// shiro's GPU holds an 80 GB model a request uses: a 35 GB model goes to the next fastest
/// (the Mac's M3 Ultra or gpujp's L40S, which hold it, within 15% of each other by the
/// estimates: neither was run with such a model), and shiro's row says why. Once the 80 GB model is idle,
/// shiro again (it would be unloaded), at a cost when it was used a moment ago.
#[test]
fn a_busy_rtx_pro_6000_passes_to_the_next() {
    let m = dense_32b_q8();
    let mut states = real_states();
    {
        let shiro = &mut states[0].1;
        shiro["models"] = json!([{"id": "big", "loaded": true, "memory": 80 * GB, "vram": 80 * GB, "requests": 1, "idle_secs": 0}]);
        shiro["device"]["vram_free"] = json!(97_887 * MIB - 82 * GB);
        let budget = shiro["memory"]["budget"].as_u64().unwrap();
        shiro["memory"]["free"] = json!(budget - 80 * GB);
        shiro["memory"]["held"] = json!(80 * GB);
    }
    let n = real_cluster_of(&states, 66 * GB);
    assert!(n[0].gpu_held(35 * GB, &POLICY));
    for me in 0..n.len() {
        let (opts, l) = pick(&m, &n, me, Purpose::Request);
        let to = place_of(&opts, &n);
        assert!(to == ["gpujp"] || to == ["Marks-Mac-Studio"], "{l}");
        assert!(l.starts_with("gpujp (cuda)") || l.starts_with("Marks-Mac-Studio (metal)"), "{l}");
    }
    let (opts, _) = pick(&m, &n, 0, Purpose::Request);
    let (mac, l40s) = (est(&opts, &n, "Marks-Mac-Studio"), est(&opts, &n, "gpujp"));
    assert!((mac / l40s - 1.0).abs() < 0.15, "{mac} {l40s}");
    let o = on(&opts, &n, "shiro");
    assert!(
        o.device == "cpu" && o.why.contains("its GPU's memory is held by models in use"),
        "{}",
        o.why
    );
    // The 80 GB model is idle now: unloaded for it, shiro again.
    states[0].1["models"][0]["requests"] = json!(0);
    states[0].1["models"][0]["idle_secs"] = json!(3600);
    states[0].1["memory"]["held"] = json!(0);
    let n = real_cluster_of(&states, 66 * GB);
    assert!(!n[0].gpu_held(35 * GB, &POLICY) && n[0].vram_idle == 80 * GB && n[0].recent == 0);
    let (opts, l) = pick(&m, &n, 3, Purpose::Request);
    assert_eq!(place_of(&opts, &n), ["shiro"], "{l}");
    // Idle, but used a minute ago: unloading it costs its user a reload, which counts.
    states[0].1["models"][0]["idle_secs"] = json!(60);
    let n2 = real_cluster_of(&states, 66 * GB);
    assert_eq!(n2[0].recent, 80 * GB);
    let (opts2, l2) = pick(&m, &n2, 3, Purpose::Request);
    let (a, b) = (on(&opts, &n, "shiro"), on(&opts2, &n2, "shiro"));
    assert!(
        b.ready_s >= a.ready_s + POLICY.recent_evict_s,
        "{} vs {}: {l2}",
        b.ready_s,
        a.ready_s
    );
}

/// A model of 120 GB: no GPU of the cluster holds it whole (shiro's 96 GB card; a Spark's
/// device copy beside the host's), so it decodes on a CPU or across two members, and no
/// estimate counts on a GPU that does not hold it.
#[test]
fn a_120_gb_model_is_on_a_cpu_or_split() {
    let m = chat("org/dense-120b", 120);
    let mut n = real_cluster(120 * GB);
    let (opts, l) = pick(&m, &n, 0, Purpose::Request);
    let o = chosen(&opts).expect("a placement");
    assert!(o.device == "cpu" || o.with.is_some(), "{l}");
    for x in opts.iter().filter(|x| x.feasible && x.with.is_none()) {
        assert_eq!(x.device, "cpu", "{}: {}", n[x.at].name, x.why);
    }
    // The Sparks hold it as a pair (104 GB each for models): with the others away, the split.
    for i in [0, 3, 4, 5] {
        n[i].usable = false;
    }
    let (opts, l) = pick(&m, &n, 1, Purpose::Request);
    let mut pair = place_of(&opts, &n);
    pair.sort();
    assert_eq!(pair, ["spark-06e0", "spark-4361"], "{l}");
}

/// A family CUDA has no decode plan for (GLM-5.3: prompt matmuls only) is not estimated at a
/// CUDA GPU's speed, even where it fits: shiro's figure is its CPU's, and the Mac, whose Metal
/// has no plan for it either, is a CPU too.
#[test]
fn a_family_without_a_cuda_plan_is_a_cpu_figure() {
    let m = chat("zai-org/GLM-5.3-Air-GGUF:Q4_K_M", 40);
    let n = real_cluster(40 * GB);
    let (opts, l) = pick(&m, &n, 0, Purpose::Request);
    for o in opts.iter().filter(|o| o.with.is_none()) {
        assert_eq!(o.device, "cpu", "{}: {l}", n[o.at].name);
    }
    let o = on(&opts, &n, "shiro");
    assert!(o.why.contains("cuda has no GPU decode plan"), "{}", o.why);
    // By the architecture a member says, whatever the name: a GLM-5.3 checkpoint does not
    // decode on the GPU, a Qwen3 one does.
    let mut named = Model::new("/models/mystery", Some("chat"), &[], 40 * GB, 40 * GB, false);
    named.arch = Some("glm_moe_dsa".into());
    let (opts, _) = pick(&named, &n, 0, Purpose::Request);
    assert_eq!(on(&opts, &n, "shiro").device, "cpu");
    named.arch = Some("qwen3".into());
    let (opts, _) = pick(&named, &n, 0, Purpose::Request);
    assert_eq!(on(&opts, &n, "shiro").device, "cuda");
    // Qwen4 decodes on CUDA since 7245034, Nemotron-H since its Mamba-2 kernel. Vulkan takes dense Qwen3.
    assert_eq!(advisor::family_decodes(GpuKind::Cuda, Some("qwen4_moe"), ""), Some(true));
    assert_eq!(advisor::family_decodes(GpuKind::Cuda, Some("nemotron_h"), ""), Some(true));
    assert_eq!(
        advisor::family_decodes(GpuKind::Cuda, None, "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"),
        Some(true)
    );
    assert_eq!(advisor::family_decodes(GpuKind::Cuda, Some("deepseek_v41"), ""), Some(false));
    assert_eq!(advisor::family_decodes(GpuKind::Metal, Some("nemotron_h"), ""), Some(true));
    assert_eq!(advisor::family_decodes(GpuKind::Vulkan, Some("qwen3"), ""), Some(true));
    assert_eq!(advisor::family_decodes(GpuKind::Vulkan, Some("qwen3_5_moe"), ""), Some(false));
    assert_eq!(advisor::family_decodes(GpuKind::Cuda, None, "org/brand-new-arch"), None);
}

/// A small model stays on the member asked, whichever it is: it is fast enough everywhere.
#[test]
fn a_small_model_stays_where_asked_on_the_real_cluster() {
    let m = chat("bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M", 1);
    let n = real_cluster(GB);
    for me in 0..n.len() {
        let (opts, l) = pick(&m, &n, me, Purpose::Request);
        assert_eq!(place_of(&opts, &n), [n[me].name.clone()], "{l}");
    }
}

/// The table of what each member is chosen for, printed (`--nocapture`) for the docs: each
/// model, with what a request holds on shiro's GPU.
#[test]
fn the_real_cluster_decisions() {
    let cases: Vec<(&str, Model, u64)> = vec![
        ("8B bf16 (17 GB)", chat("Qwen/Qwen3-8B", 17), 0),
        ("32B q8 (35 GB)", dense_32b_q8(), 0),
        ("32B q8, shiro's GPU busy", dense_32b_q8(), 80 * GB),
        ("GLM-5.3 Air Q4_K_M (40 GB)", chat("zai-org/GLM-5.3-Air-GGUF:Q4_K_M", 40), 0),
        (
            "Gemma 4 26B-A4B 4-bit (15 GB)",
            chat("mlx-community/gemma-4-26b-a4b-it-4bit", 15),
            0,
        ),
        (
            "dense 70B q8 (75 GB)",
            Model::new(
                "org/llama-3.3-70b",
                Some("chat"),
                &[("quant".into(), "q8".into())],
                140 * GB,
                75 * GB,
                true,
            ),
            0,
        ),
        ("dense 120B bf16", chat("org/dense-120b", 120), 0),
        ("GLM-5.3-Flash Q4_K (181 GB)", chat("ggml-org/GLM-5.3-Flash-GGUF:Q4_K", 181), 0),
    ];
    for (label, m, busy) in cases {
        let mut states = real_states();
        if busy > 0 {
            let s = &mut states[0].1;
            s["models"] = json!([{"id": "big", "loaded": true, "memory": busy, "vram": busy, "requests": 1}]);
            s["device"]["vram_free"] = json!(s["device"]["vram_total"].as_u64().unwrap().saturating_sub(busy + 2 * GB));
            s["memory"]["held"] = json!(busy);
        }
        let n = real_cluster_of(&states, m.files);
        let opts = rank(&m, &n, 0, Purpose::Request, &POLICY);
        eprintln!("| {label} | {} |", line(&m, &opts, &n, &POLICY));
        assert!(chosen(&opts).is_some(), "{label}");
    }
}

/// [`watch_gpu`] on a clock of its own: the GPU runs from `gpu_at` on, no request runs from
/// `idle_at` on (None: never), the measurements give `figures` in turn (then the last one
/// again), and the watch is ended at `end`. What was published (when, GB/s, measured busy),
/// and when each measurement was taken.
fn watch(busy: Option<f64>, gpu_at: u64, idle_at: Option<u64>, figures: &[Option<f64>], end: u64) -> (Vec<(u64, f64, bool)>, Vec<u64>) {
    let t = std::cell::Cell::new(0u64);
    let (mut published, mut taken) = (Vec::new(), Vec::new());
    let mut next = figures.iter().copied();
    let mut last = None;
    watch_gpu(
        &GPU_WATCH,
        busy,
        &mut || match t.get() {
            x if x >= end => OnGpu::No,
            x if x >= gpu_at => OnGpu::Yes,
            _ => OnGpu::NotYet,
        },
        &mut || idle_at.is_some_and(|i| t.get() >= i),
        &mut || {
            taken.push(t.get());
            last = next.next().unwrap_or(last);
            last
        },
        &mut |g, b| published.push((t.get(), g, b)),
        &mut |d| t.set(t.get() + d.as_secs()),
    );
    (published, taken)
}

/// The GPU's bandwidth is measured at the first moment nothing runs once the process runs on
/// it; a member busy the whole time publishes the best of the figures it measured busy, from
/// the fifth on, after 10 minutes, raises it with the later ones, and replaces it with one
/// measured idle when such a moment comes; a busy figure kept from before is published at
/// once (by the start) and only raised; a GPU the process does not run on is never measured;
/// measurements that keep failing are given up.
#[test]
fn a_busy_member_publishes_its_gpu_bandwidth() {
    // Idle at once: measured when the GPU runs, not before.
    let (p, taken) = watch(None, 20, Some(0), &[Some(800.0)], 10_000);
    assert_eq!((p, taken), (vec![(20, 800.0, false)], vec![20]));
    // Busy all the time: nothing for 10 minutes, then once a minute; published from the
    // fifth, the best so far.
    let figures = [400.0, 700.0, 500.0, 650.0, 600.0, 720.0, 300.0].map(Some);
    let (p, taken) = watch(None, 0, None, &figures, 1100);
    assert_eq!(taken, vec![600, 660, 720, 780, 840, 900, 960, 1020, 1080]);
    assert_eq!(p[..3], [(840, 700.0, true), (900, 720.0, true), (960, 720.0, true)]);
    // ... until a moment without requests: measured then, and that is the figure.
    let (p, _) = watch(
        None,
        0,
        Some(1000),
        &figures.iter().copied().chain([Some(810.0)]).collect::<Vec<_>>(),
        5000,
    );
    assert_eq!(p.last(), Some(&(1000, 810.0, false)));
    assert_eq!(p.iter().filter(|x| !x.2).count(), 1);
    // A figure measured busy at an earlier start: only raised by the busy ones.
    let (p, _) = watch(Some(650.0), 0, None, &[Some(500.0), Some(700.0)], 700);
    assert_eq!(p, vec![(600, 650.0, true), (660, 700.0, true)]);
    // The process runs its models elsewhere: nothing is measured.
    let (p, taken) = watch(None, 0, Some(0), &[Some(800.0)], 0);
    assert!(p.is_empty() && taken.is_empty());
    // No memory to spare for the buffers, ever: given up after 10 tries.
    let (p, taken) = watch(None, 0, Some(0), &[None], 1_000_000);
    assert!(p.is_empty());
    assert_eq!(taken.len(), 10);
}

/// `OXINFER_CLUSTER_GPU_BUSY` (for a run on real machines): `AFTER[,EVERY]` seconds in place
/// of the 10 minutes and the minute; anything else leaves them.
#[test]
fn the_busy_watch_times_of_the_environment() {
    let s = Duration::from_secs;
    let d = gpu_watch(None);
    assert_eq!((d.busy_after, d.busy_every, d.busy_samples), (s(600), s(60), 5));
    let w = gpu_watch(Some("60,20"));
    assert_eq!((w.busy_after, w.busy_every, w.busy_samples, w.look), (s(60), s(20), 5, d.look));
    let w = gpu_watch(Some("90"));
    assert_eq!((w.busy_after, w.busy_every), (s(90), s(60)));
    let w = gpu_watch(Some("x,0"));
    assert_eq!((w.busy_after, w.busy_every), (s(600), s(60)));
}

/// What `speed.json` keeps of the GPU: its figure for that device, and whether it was
/// measured busy (a file of before says nothing of it: idle).
#[test]
fn the_kept_gpu_figure() {
    let v = json!({"gpu": {"device": "cuda|x|16", "gbps": 816.0}});
    assert_eq!(saved_gpu(&v, "cuda|x|16"), Some((816.0, false)));
    assert_eq!(saved_gpu(&v, "cuda|y|16"), None);
    let v = json!({"gpu": {"device": "cuda|x|16", "gbps": 700.0, "busy": true}});
    assert_eq!(saved_gpu(&v, "cuda|x|16"), Some((700.0, true)));
}

/// When a loaded model moves to a faster member ([`super::super::auto::move_pays`]): twice
/// the speed at least, and time saved on the expected work at least the load's.
#[test]
fn when_a_move_pays() {
    use super::super::auto::{MIGRATE, move_pays};
    // An answer's worth of work (2,000 tokens), a model that loads in a second.
    assert!(
        !move_pays(10.0, 15.0, 1.0, 2_000.0, &MIGRATE),
        "1.5 times: within what the estimates can be off by"
    );
    assert!(move_pays(10.0, 20.0, 1.0, 2_000.0, &MIGRATE));
    // Fast already, a large load: 12 s saved on an answer does not pay 60 s of loading ...
    assert!(!move_pays(100.0, 250.0, 60.0, 2_000.0, &MIGRATE));
    // ... 20,000 tokens of use within the half hour do (120 s).
    assert!(move_pays(100.0, 250.0, 60.0, 20_000.0, &MIGRATE));
    // Slow here: a long load pays on one answer (200 s here, 50 s there).
    assert!(move_pays(10.0, 40.0, 120.0, 2_000.0, &MIGRATE));
}

/// What a download is taken to take: the member's own measured rate (the median of its last
/// downloads), else the median of the others' measured rates, else the policy's guess; and how
/// a download's progress becomes a rate (bytes it fetched, not what was there before; small
/// downloads not counted; the last five kept).
#[test]
fn download_rates_measured_and_shared() {
    const MB: f64 = 1e6;
    let m = chat("org/dense-20b", 20);
    let mut n = vec![pc(), far()];
    link(&mut n, 0, 1, 800, 110_000_000, false);
    with_files(&mut n, &[1], 20 * GB);
    let ready = |n: &[Node]| {
        let opts = rank(&m, n, 0, Purpose::Load, &POLICY);
        opts.iter().find(|o| o.at == 0 && o.how == How::Download).unwrap().ready_s
    };
    let disk = 20e9 / POLICY.disk_bps;
    // Nobody measured: 20 GB at the policy's rate, and reading 20 GB from the disk.
    assert!((ready(&n) - (20e9 / POLICY.hub_bps + disk)).abs() < 1e-6, "{}", ready(&n));
    assert_eq!(hub_rate(&n, 0, &POLICY), POLICY.hub_bps);
    // The other member measured 10 MB/s: the pc, which measured nothing, is taken to as well.
    n[1].hub_bps = Some(10.0 * MB);
    assert_eq!(hub_rate(&n, 0, &POLICY), 10.0 * MB);
    assert!((ready(&n) - (2000.0 + disk)).abs() < 1e-6, "{}", ready(&n));
    // Its own measurement comes first: 100 MB/s.
    n[0].hub_bps = Some(100.0 * MB);
    assert!((ready(&n) - (200.0 + disk)).abs() < 1e-6, "{}", ready(&n));
    // Of several others, their median.
    let mut three = vec![pc(), far(), far(), far()];
    for (i, r) in [(1, 5.0), (2, 30.0), (3, 12.0)] {
        three[i].hub_bps = Some(r * MB);
    }
    assert_eq!(hub_rate(&three, 0, &POLICY), 12.0 * MB);
    // The state's figure is read.
    let raw = json!({"speed": {"hub_bps": 12_700_000u64}});
    assert_eq!(Node::of("x", &raw, true).hub_bps, Some(12.7 * MB));
    assert_eq!(Node::of("x", &json!({"speed": null}), true).hub_bps, None);
    // A meter: a file resumed at 100 MB and one already whole count for what they grew by.
    let mut meter = DownloadMeter::default();
    meter.report("a.safetensors", 100_000_000);
    meter.report("b.safetensors", 50_000_000);
    meter.report("a.safetensors", 400_000_000);
    meter.report("b.safetensors", 50_000_000);
    assert_eq!(meter.bytes(), 300_000_000);
    // A tiny download never affects the rates, even when finished twice.
    let mut tiny = DownloadMeter::default();
    tiny.report("config.json", 0);
    tiny.report("config.json", 1024);
    let before = hub_bps();
    tiny.finish();
    tiny.finish();
    assert_eq!(hub_bps(), before);
    // The rates kept: the last five, their median published; a small download is not counted.
    set_hub_rates(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    assert_eq!(hub_bps(), Some(5.0));
    note_download(HUB_RATES.min_bytes - 1, 1.0);
    assert_eq!(hub_bps(), Some(5.0));
    note_download(1 << 30, 0.0);
    assert_eq!(hub_bps(), Some(5.0));
    // (Two downloads of 1 GiB in 10 s, 107 MB/s each: with 5, 6 and 7 left, the median is 7.)
    note_download(1 << 30, 10.0);
    note_download(1 << 30, 10.0);
    assert_eq!(hub_bps(), Some(7.0));
    assert_eq!(speed_json()["hub_bps"], 7);
    set_hub_rates(Vec::new());
    assert_eq!(hub_bps(), None);
}

/// The DGX Spark as the slower side of a move (docs/cluster.md, "The Spark as the slower side
/// of a move"), with the figures their members measured: the Spark's GB10 at 245 GB/s and its
/// Grace CPU's rates, shiro's RTX PRO 6000 at 1472 GB/s and its CPU's. Qwen3.5-9B, which both
/// decode on the GPU (19.3 GB; the Spark keeps a device copy beside the host's), loaded on the
/// Spark: it moves to shiro, idle, which runs it 4.7 times as fast by the estimates (5.6 times
/// by the runs: 20.0 and 111.8 tokens/s). The same with `device=cpu` (both CPUs) does not move,
/// nor when shiro would have to download it first, nor ever from shiro to the Spark.
#[test]
fn the_spark_as_the_slower_side_of_a_move() {
    use super::super::auto::{MIGRATE, migrate_pick};
    let mut spark = state("spark", "cuda", ("NVIDIA GB10", 0, true), 20, 130_663_002_112, None);
    spark["device"]["measured_gbps"] = json!(245.0);
    spark["speed"] = json!({"cpu_gbps": [130.0, 137.0, 149.0, 133.0, 140.0, 139.0, 143.0]});
    let mut shiro = state(
        "shiro",
        "cuda",
        ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 97_887 * MIB, false),
        192,
        269_526_294_528,
        None,
    );
    shiro["device"]["measured_gbps"] = json!(1472.0);
    shiro["speed"] = json!({"cpu_gbps": [159.0, 166.0, 194.0, 166.0, 203.0, 193.0, 238.0]});
    // (Where the model is loaded is the first node: the member that decides.)
    let pair = |first: &serde_json::Value, second: &serde_json::Value, files: [bool; 2]| {
        let mut n = vec![real("a1", first), real("b2", second)];
        link(&mut n, 0, 1, 400, 1_100_000_000, false);
        n[0].loaded = true;
        for (x, has) in n.iter_mut().zip(files) {
            x.files = has.then_some(19_300_000_000);
        }
        n
    };
    let nine = |options: &[(String, String)]| Model::new("Qwen/Qwen3.5-9B", Some("chat"), options, 19_300_000_000, 19_300_000_000, true);
    let work = POLICY.horizon_request;
    // On the GPUs: 21.9 tok/s on the Spark (15.2 plain, the MTP draft's 1.44 in unified memory),
    // 102 on shiro (83.1 plain, 1.23): far past the factor of 2, and 72 s saved on an answer
    // for a load of 13 s.
    let m = nine(&[]);
    let (here, to) = migrate_pick(&m, pair(&spark, &shiro, [true, true]), &MIGRATE, work).expect("it moves to shiro");
    assert_eq!((to.at, to.device), (1, "cuda"));
    assert!(
        (here / 20.0 - 1.0).abs() < 0.12 && (to.speed / 111.8 - 1.0).abs() < 0.12,
        "{here} {}",
        to.speed
    );
    assert!((4.0..5.5).contains(&(to.speed / here)), "{here} {}", to.speed);
    assert!(
        to.ready_s < 15.0 && work / here - work / to.speed > 5.0 * to.ready_s,
        "{}",
        to.ready_s
    );
    // Without the files there, shiro downloads them first: 19.3 GB at the 20 MB/s nobody
    // measured is 16 minutes, past the 5 a move may take; at the 29 MB/s shiro measured, 11
    // minutes: still too long.
    assert!(migrate_pick(&m, pair(&spark, &shiro, [true, false]), &MIGRATE, work).is_none());
    let mut fast_dl = pair(&spark, &shiro, [true, false]);
    fast_dl[1].hub_bps = Some(29e6);
    assert!(migrate_pick(&m, fast_dl, &MIGRATE, work).is_none());
    // On the CPUs (`device=cpu`): the Spark's Grace at 7.4 tok/s plain, shiro's CPU at 9.0 by
    // its own rates (the MTP draft's gain on both alike): 1.2 times, no move.
    let cpu = nine(&[("device".into(), "cpu".into())]);
    let n = pair(&spark, &shiro, [true, true]);
    let opts = rank(&cpu, &n, 0, Purpose::Load, &POLICY);
    let (s0, s1) = (est(&opts, &n, "spark"), est(&opts, &n, "shiro"));
    assert!(s1 / s0 < MIGRATE.factor && s1 > s0, "{s0} {s1}");
    assert!(migrate_pick(&cpu, n, &MIGRATE, work).is_none());
    // Loaded on shiro, the Spark is never where it goes.
    assert!(migrate_pick(&m, pair(&shiro, &spark, [true, true]), &MIGRATE, work).is_none());
    assert!(migrate_pick(&m, pair(&shiro, &spark, [true, true]), &MIGRATE, 1e6).is_none());
}

/// The JSON pointers of the scalars of `v`.
fn leaves(v: &serde_json::Value, at: String, out: &mut Vec<String>) {
    match v {
        serde_json::Value::Object(m) => m.iter().for_each(|(k, v)| leaves(v, format!("{at}/{k}"), out)),
        serde_json::Value::Array(a) => a.iter().enumerate().for_each(|(i, v)| leaves(v, format!("{at}/{i}"), out)),
        _ => out.push(at),
    }
}

/// A member's state is another machine's word: any value of any field of it, its models' rows
/// and its links (the largest numbers, 0, negative ones, the wrong types) is read and ranked
/// without a panic (a debug build checks the arithmetic).
#[test]
fn hostile_member_states_are_read_and_ranked() {
    let mut states = real_states();
    for (_, s) in &mut states {
        s["models"] = json!([{
            "id": "Qwen/Qwen3-32B", "loaded": true, "requests": 0, "memory": 30 * GB, "vram": 30 * GB,
            "need": 30 * GB, "idle_secs": 5.0, "state": "loaded", "arch": "qwen3", "split": {"worker": "b2"},
        }]);
        s["load"]["models"] = json!({"Qwen/Qwen3-32B": {"peak_tokens_per_sec": 30.0, "session_tokens_per_sec": 20.0}});
        s["links"] = json!([{"id": "b2", "rtt_us": 300, "bytes_per_sec": 1_000_000_000u64, "reverse": false}]);
        s["cache"] = json!({"free": 100 * GB});
    }
    let values = [
        json!(u64::MAX),
        json!(0),
        json!(-1),
        json!(i64::MIN),
        json!(1e308),
        json!(-1e308),
        json!("x"),
        json!(null),
        json!(true),
    ];
    let m = dense_32b_q8();
    let mut leaves_of = Vec::new();
    leaves(&states[0].1, String::new(), &mut leaves_of);
    let mut bad = Vec::new();
    for p in &leaves_of {
        for v in &values {
            let mut st = states.clone();
            // The same value on every member: sums over the members too.
            for (_, s) in &mut st {
                if let Some(x) = s.pointer_mut(p) {
                    *x = v.clone();
                }
            }
            let r = std::panic::catch_unwind(|| {
                let mut nodes: Vec<Node> = st
                    .iter()
                    .map(|(id, raw)| real(id, raw).with_entry(raw["models"].get(0), raw, "Qwen/Qwen3-32B"))
                    .collect();
                for x in &mut nodes {
                    x.files = Some(66 * GB);
                }
                for purpose in [Purpose::Request, Purpose::Load] {
                    let opts = rank(&m, &nodes, 0, purpose, &POLICY);
                    let _ = line(&m, &opts, &nodes, &POLICY);
                }
                let _ = arch_in(&st[0].1, "Qwen/Qwen3-32B", "Qwen/Qwen3-32B");
                let _ = layer_work_in(&st[0].1, "Qwen/Qwen3-32B", "Qwen/Qwen3-32B");
            });
            if r.is_err() {
                bad.push(format!("{p} = {v}"));
            }
        }
    }
    assert!(bad.is_empty(), "{} panics: {}", bad.len(), bad.join(", "));
}

/// GLM-5.4's layers as a split weighs them: 78 of `layer` bytes, the embeddings on the front
/// and the head on the worker (2 GB each), the 28 looped layers from 26 run twice.
fn loop_cuts(layer: u64) -> crate::split::Cuts {
    let held = vec![layer; 78];
    let work = (0..78).map(|l| if (26..54).contains(&l) { 2 * layer } else { layer }).collect();
    crate::split::Cuts {
        front: 2 * GB,
        tail: 2 * GB,
        held,
        work,
        whole: Some(26..54),
    }
}

/// A loop model's estimate counts its layer slots: a token reads the looped layers once per
/// cycle (106 slots of 78 layers), so it is slower than the bytes held say, on one member and
/// split; a split's share is of that work, at a cut outside the loop, and each member holds
/// the bytes of its side of that cut.
#[test]
fn a_loop_model_counts_its_layer_slots() {
    // 150 GB: 78 layers of 1.87 GB and 4 GB of embeddings and head; a token reads 202 GB.
    let layer = 146 * GB / 78;
    let plain = chat("org/loop-model", 150);
    assert!(!plain.decode.known && plain.layer_work.is_none());
    let looped = plain.clone().with_layer_work(Some(loop_cuts(layer)));
    let (held, work) = (4 * GB + 78 * layer, 4 * GB + 106 * layer);
    let ratio = work as f64 / held as f64;
    assert_eq!(looped.decode.layers, 106);
    assert!((looped.decode.token_gb / plain.decode.token_gb - ratio).abs() < 1e-9);
    // Layers that each run once change nothing.
    let once = plain
        .clone()
        .with_layer_work(Some(crate::split::Cuts::bytes(2 * GB, &[layer; 78], 2 * GB)));
    assert!(once.layer_work.is_none() && once.decode.layers == plain.decode.layers);
    // The loader's figure (measured, the catalog's) already counts the slots: only the layers'
    // fixed cost moves to the slots.
    let mut known = plain.clone();
    known.decode.known = true;
    let known = known.with_layer_work(Some(loop_cuts(layer)));
    assert_eq!(known.decode.token_gb, plain.decode.token_gb);
    assert_eq!(known.decode.layers, 106);
    // One member that holds it whole (the PC, on its CPU): slower by about the work's ratio.
    let pc = pc();
    let (s0, _, _) = speed_on(&plain, &pc, 150 * GB, &POLICY);
    let (s1, _, _) = speed_on(&looped, &pc, 150 * GB, &POLICY);
    assert!(s1 < s0 / ratio * 1.02 && s1 > s0 / ratio * 0.8, "{s1} against {s0} / {ratio}");
    // Split across two equal CPU members of 100 GB: the plain model at half, the loop model cut
    // before its loop (the only cut both can hold: 26 layers and the embeddings, 51 GB, on the
    // front, the rest on the worker), the front doing a quarter of a token's work.
    let cpu = |id: &str, name: &str| Node {
        id: id.into(),
        name: name.into(),
        ..far()
    };
    let mut n = vec![cpu("1a", "cpu-a"), cpu("2b", "cpu-b")];
    link(&mut n, 0, 1, 200, 1_500_000_000, false);
    with_files(&mut n, &[0, 1], 150 * GB);
    let (opts, l) = pick(&plain, &n, 0, Purpose::Request);
    let p = chosen(&opts).unwrap().clone();
    assert!(p.with == Some(1) && (p.share - 0.5).abs() < 0.01, "{l}");
    let (opts, l) = pick(&looped, &n, 0, Purpose::Request);
    let o = chosen(&opts).unwrap();
    let front_work = (2 * GB + 26 * layer) as f64 / work as f64;
    assert!(o.with == Some(1) && (o.share - front_work).abs() < 1e-9, "{l}");
    assert!(o.why.contains("51 GB here, 99 GB there"), "{}", o.why);
    // Both halves are as fast: a token takes the whole model's time at the work's ratio.
    assert!(
        o.speed < p.speed / ratio * 1.02 && o.speed > p.speed / ratio * 0.8,
        "{} against {}",
        o.speed,
        p.speed
    );
    eprintln!("[split speed {:.4} against {:.4}: {:.3}]", o.speed, p.speed, o.speed / p.speed);
    // The cut the split makes from that share is the one the estimate counted.
    let c = loop_cuts(layer);
    assert_eq!(crate::split::share_cut(&c, o.share, Some(100 * GB), Some(100 * GB)), Some(26));
    // A cut inside the loop is never counted: with room for anything, equal members still cut
    // at its edge (26: a quarter of the work; 54 would be three quarters).
    assert_eq!(
        work_share(&c, 150 * GB, None, None, 1.0, 1.0).map(|s| (s.0 * 1e3).round()),
        Some(250.0)
    );
}

/// A member that has a loop model's files says its layer work with the model's row
/// (`models[].layer_work`, `disk[].layer_work`): a member without them reads it back and
/// estimates the model as the one with its files does. A member that does not say it (an
/// older one) leaves the model estimated from its bytes held, and what is not a layer work
/// is not read as one.
#[test]
fn a_loop_models_layer_work_is_said_to_the_members() {
    let layer = 146 * GB / 78;
    let c = loop_cuts(layer);
    let said = layer_work_json(&c);
    let back = layer_work_from(&said).expect("it reads back");
    assert_eq!(
        (back.front, back.tail, &back.held, &back.work, &back.whole),
        (c.front, c.tail, &c.held, &c.work, &c.whole)
    );
    // From a listed model's row, else from the cache's row of its files.
    let id = "zai-org/GLM-5.4";
    let listed = json!({"models": [{"id": "other", "layer_work": said}, {"id": id, "arch": "glm_loop", "layer_work": said}]});
    assert!(layer_work_in(&listed, id, id).is_some());
    assert!(layer_work_in(&listed, "another", "another").is_none());
    let cached = json!({"models": [], "disk": [{"model": id, "arch": "glm_loop", "layer_work": said}]});
    assert!(layer_work_in(&cached, "glm", id).is_some());
    // An older member's state: nothing.
    let old = json!({"models": [{"id": id, "arch": "glm_loop"}], "disk": [{"model": id}]});
    assert!(layer_work_in(&old, id, id).is_none());
    // What is not one.
    let bad = |f: &dyn Fn(&mut Value)| {
        let mut v = said.clone();
        f(&mut v);
        layer_work_from(&v).is_none()
    };
    assert!(bad(&|v| v["work"] = json!([1, 2])));
    assert!(bad(&|v| v["held"] = json!([])));
    assert!(bad(&|v| v["work"][3] = json!(-1)));
    assert!(bad(&|v| v["whole"] = json!([54, 26])));
    assert!(bad(&|v| v["whole"] = json!([26, 79])));
    assert!(bad(&|v| v["whole"] = json!("26..54")));
    assert!(bad(&|v| v["front"] = json!(null)));
    assert!(bad(&|v| v["held"] = json!(vec![1; 5000])));
    assert!(!bad(&|v| v["whole"] = json!(null)));
    // The model as read from a member's state is estimated as from its files: the same split.
    let plain = chat("org/loop-model", 150);
    let here = plain.clone().with_layer_work(Some(c));
    let there = plain.clone().with_layer_work(layer_work_in(&listed, id, id));
    let none = plain.clone().with_layer_work(layer_work_in(&old, id, id));
    assert!(none.layer_work.is_none() && none.decode.layers == plain.decode.layers);
    let cpu = |id: &str, name: &str| Node {
        id: id.into(),
        name: name.into(),
        ..far()
    };
    let mut n = vec![cpu("1a", "cpu-a"), cpu("2b", "cpu-b")];
    link(&mut n, 0, 1, 200, 1_500_000_000, false);
    with_files(&mut n, &[0, 1], 150 * GB);
    let (a, _) = pick(&here, &n, 0, Purpose::Load);
    let (b, l) = pick(&there, &n, 0, Purpose::Load);
    let (a, b) = (chosen(&a).unwrap(), chosen(&b).unwrap());
    assert!(a.with == b.with && a.share == b.share && a.speed == b.speed, "{l}");
    assert!(b.why.contains("51 GB here, 99 GB there"), "{}", b.why);
}

/// The layer work a member says of a loop model's files it has: GLM-5.4's (a tiny one: a
/// layer, two looped twice, a layer), from its headers, kept once read; none of GLM-5.3's.
#[test]
fn a_member_reads_a_loop_models_layer_work_from_its_files() {
    let dir = crate::testdir::path("place-layer-work");
    std::fs::create_dir_all(&dir).unwrap();
    crate::glm5::tiny::write_engine_loop_model_with(&dir, json!({}));
    let c = layer_work_cached(&dir).expect("GLM-5.4's layer work");
    assert_eq!(c.whole, Some(1..3));
    assert_eq!(c.held.len(), 4);
    let twice: Vec<u64> = c
        .held
        .iter()
        .enumerate()
        .map(|(l, &h)| if l == 1 || l == 2 { 2 * h } else { h })
        .collect();
    assert_eq!(c.work, twice);
    let again = layer_work_cached(&dir).unwrap();
    assert_eq!((again.held, again.work), (c.held.clone(), c.work.clone()));
    let said = layer_work_from(&layer_work_json(&c)).unwrap();
    assert_eq!((said.front, said.tail, said.whole), (c.front, c.tail, c.whole));
    let plain = crate::testdir::path("place-layer-work-53");
    std::fs::create_dir_all(&plain).unwrap();
    crate::glm5::tiny::write_engine_model_with(&plain, false, json!({}));
    assert!(layer_work_cached(&plain).is_none());
}

/// The tensors of the checkpoint in `dir`: their bytes, all of them (embeddings, head, norm,
/// gates, MTP layer).
fn checkpoint_tensor_bytes(dir: &std::path::Path) -> u64 {
    let files = crate::safetensors::ModelFiles::open(dir, false).unwrap();
    let names: Vec<String> = files.names().map(|n| n.to_string()).collect();
    names.iter().filter_map(|n| files.info(n)).map(|i| (i.end - i.start) as u64).sum()
}

/// What the catalog computes of a GLM layout from its configuration alone
/// ([`crate::glm5::weight_params`]) is what the loader reads from the files' headers
/// ([`crate::glm5::weight_bytes`]): on tiny float32 checkpoints of GLM-5.3-Flash (KDA layers,
/// hyper-connections, pools), GLM-5.3 (a layer without an indexer) and GLM-5.4 (its loop, an
/// MTP layer), four bytes a parameter, layer by layer.
#[test]
fn the_catalogs_layer_bytes_are_the_loaders() {
    for (name, write) in [("place-params-flash", 0), ("place-params-53", 1), ("place-params-54", 2)] {
        let dir = crate::testdir::path(name);
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = match write {
            0 => crate::glm5::tiny::tiny_checkpoint(&dir, true, 4),
            1 => crate::glm5::tiny::tiny_checkpoint(&dir, false, 4),
            _ => crate::glm5::tiny::write_engine_loop_model_with(&dir, json!({})),
        };
        let files = crate::safetensors::ModelFiles::open(&dir, false).unwrap();
        let b = crate::glm5::weight_bytes(&files, &cfg).unwrap();
        let p = crate::glm5::weight_params(&cfg);
        assert_eq!(
            (4 * p.embed, p.layers.iter().map(|x| 4 * x).collect::<Vec<_>>(), 4 * p.head),
            (b.embed, b.layers.clone(), b.head),
            "{name}"
        );
    }
}

/// A catalog entry of a loop model that no member has the files of is estimated with the layer
/// work the loader computes from the files: a tiny GLM-5.4 given as a catalog entry (its
/// `config.json`, its parameters and its download) is cut, per layer, as its files are
/// ([`layer_work`]), and placed the same: the same slots, the same split, the same speeds.
#[test]
fn a_catalog_loop_model_is_cut_as_its_files_are() {
    let dir = crate::testdir::path("place-catalog-loop");
    std::fs::create_dir_all(&dir).unwrap();
    crate::glm5::tiny::write_engine_loop_model_with(&dir, json!({}));
    let loader = layer_work(&dir).expect("GLM-5.4's layer work");
    let bytes = checkpoint_tensor_bytes(&dir);
    let mut entry = *advisor::lookup("zai-org/GLM-5.4").unwrap();
    entry.config = Box::leak(std::fs::read_to_string(dir.join("config.json")).unwrap().into_boxed_str());
    entry.params_b = (bytes / 4) as f64 / 1e9;
    entry.download_gb = bytes as f64 / 1e9;
    let catalog = advisor::layer_cuts(&entry).expect("the catalog's layer work");
    assert_eq!(
        (catalog.front, catalog.tail, &catalog.held, &catalog.work, &catalog.whole),
        (loader.front, loader.tail, &loader.held, &loader.work, &loader.whole)
    );
    // Placed as a model of 150 GB of these proportions: from its files and from the catalog,
    // the same estimate (whole and split).
    let scale = |c: &crate::split::Cuts| {
        let k = 150 * GB / bytes;
        crate::split::Cuts {
            front: c.front * k,
            tail: c.tail * k,
            held: c.held.iter().map(|x| x * k).collect(),
            work: c.work.iter().map(|x| x * k).collect(),
            whole: c.whole.clone(),
        }
    };
    let plain = chat("org/loop-model", 150);
    let from_files = plain.clone().with_layer_work(Some(scale(&loader)));
    let from_catalog = plain.clone().with_layer_work(Some(scale(&catalog)));
    assert_eq!(from_catalog.decode, from_files.decode);
    assert_eq!(from_catalog.decode.layers, 6, "a layer, two looped twice, a layer");
    let cpu = |id: &str, name: &str| Node {
        id: id.into(),
        name: name.into(),
        ..far()
    };
    let mut n = vec![cpu("1a", "cpu-a"), cpu("2b", "cpu-b")];
    link(&mut n, 0, 1, 200, 1_500_000_000, false);
    with_files(&mut n, &[0, 1], 150 * GB);
    let (a, _) = pick(&from_files, &n, 0, Purpose::Load);
    let (b, l) = pick(&from_catalog, &n, 0, Purpose::Load);
    let (a, b) = (chosen(&a).unwrap(), chosen(&b).unwrap());
    assert!(a.with == b.with && a.share == b.share && a.speed == b.speed, "{l}");
    // A second call (the files' work, said by a member) replaces the catalog's, not on top of it.
    let twice = from_catalog.clone().with_layer_work(Some(scale(&loader)));
    assert_eq!(twice.decode, from_files.decode);
}

/// GLM-5.4 as the catalog has it, with no member holding its files: each release is estimated
/// by its 106 layer slots and the loader's bytes per token (in its own format, not as bf16),
/// takes its download in memory (it no longer fits anything at 0 bytes), and is cut before its
/// loop, as the files would be.
#[test]
fn the_catalogs_glm54_counts_its_loop() {
    for repo in [
        "zai-org/GLM-5.4",
        "zai-org/GLM-5.4-BF16",
        "RadixArk/GLM-5.4-INT8",
        "RadixArk/GLM-5.4-MXFP4-FP8",
        "RadixArk/GLM-5.4-NVFP4",
    ] {
        let e = advisor::lookup(repo).unwrap();
        let m = Model::new(repo, None, &[], 0, 0, true);
        let dl = (e.download_gb * 1e9) as u64;
        assert_eq!((m.files, m.need, m.class), (dl, dl, Class::Llm), "{repo}");
        assert!(
            m.decode.known && m.decode.token_gb == e.token_gb && m.decode.layers == 106,
            "{repo}: {:?}",
            m.decode
        );
        let c = m.layer_work.as_ref().expect("the loop's layer work");
        assert_eq!((c.held.len(), c.whole.clone(), slots(c)), (78, Some(26..54), 106), "{repo}");
        // The decoder's 78 layers, the embeddings and the head: the download but the MTP layer
        // and the vision tower (1.3% of 754B).
        let (held, work) = totals(c);
        let share = held as f64 / dl as f64;
        assert!(share > 0.98 && share < 0.995, "{repo}: {share}");
        // A token reads the 28 looped layers twice: 1.37 times what is held (the 3 dense
        // layers are small, the embeddings and the head run once).
        let ratio = work as f64 / held as f64;
        assert!(ratio > 1.35 && ratio < 1.38, "{repo}: {ratio}");
        // The planner's cut is at an edge of the loop (54: the front's 3 dense layers are
        // small, so 26 layers and the loop's 56 slots do a little less than the 80 after 26).
        let cut = crate::split::balanced_cut(c);
        eprintln!(
            "[{repo}: layers {:.2} / {:.2} GB (dense / MoE), front {:.2}, tail {:.2}, held {:.1}, work {:.1} GB, cut {cut:?}]",
            c.held[0] as f64 / 1e9,
            c.held[40] as f64 / 1e9,
            c.front as f64 / 1e9,
            c.tail as f64 / 1e9,
            held as f64 / 1e9,
            work as f64 / 1e9
        );
        assert!(matches!(cut, Some(26 | 54)), "{repo}: {cut:?}");
        // On the PC (216 GB): the download is counted, and it takes more than its memory.
        let mut n = vec![pc()];
        with_files(&mut n, &[], 0);
        let (opts, l) = pick(&m, &n, 0, Purpose::Load);
        assert!(opts[0].never && opts[0].fetch == dl, "{repo}: {l}");
    }
    // The decode's format is the release's: FP8 / MXFP8 read at the 8-bit rate.
    let d = advisor::decode_of("zai-org/GLM-5.4", None, 780.2);
    assert_eq!((d.format, d.known), (advisor::Format::Q8, true));
}
