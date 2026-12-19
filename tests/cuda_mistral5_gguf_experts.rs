//! The routed experts of a Mistral 5 GGUF conversion on a CUDA device that reads the host's
//! memory (a DGX Spark): quantized ggml matrices, computed by the device where the host has
//! them (`gpu::Backend::matvec_inplace`), their pages locked.
//!
//! - a pass of up to 7 tokens has the bits of its tokens' steps, a step of several sessions
//!   those of each session's own, and several sessions' prompts as one pass those of each
//!   session's own pass;
//! - the device's states are those of the CPU over the same experts' values held in
//!   float32 (the host's own kernels round a step's activations to int8 for a quantized
//!   matrix, the device sums in float32);
//! - the experts' pages are locked while the model lives and given back when it goes;
//! - a lock the system cannot give (no room: `cuda::set_lock_room`) leaves the experts to
//!   the host, says so, and the reply goes on;
//! - the products are counted with the device's and made wrong with them
//!   (`gpu::inject_wrong`, `OXINFER_CUDA_WRONG=1`), so the load's check covers them.
//!
//! On a card with memory of its own the experts stay on the host: the bit rules hold there
//! too, and nothing is locked. Skipped without an NVIDIA GPU. Its own test binary: it
//! installs the process-wide GPU backend and lowers its floors.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::ggml::{GgmlType, GgufMatrix};
use oxinfer::mistral5::{Mistral5Config, Mistral5Model, tiny};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;
use serde_json::json;

fn launches() -> u64 {
    oxinfer::gpu::device_products().unwrap_or(0)
}

fn bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

#[test]
fn mistral5_gguf_experts_on_the_device() {
    // SAFETY: the only test of this binary, nothing else runs yet.
    unsafe {
        std::env::set_var("OXINFER_CUDA_MIN_T", "2");
        std::env::set_var("OXINFER_CUDA_MIN_FLOPS", "0");
        std::env::set_var("OXINFER_MISTRAL5_DEVICE_STEP_MIN", "0");
        // (A prompt's long passes on the device's experts too: a switch, the default leaves
        // them to the host's grouped GEMM.)
        std::env::set_var("OXINFER_MISTRAL5_DEVICE_EXPERTS", "all");
        std::env::set_var("OXINFER_MISTRAL5_DEVICE_INDEX", "1");
        std::env::set_var("OXINFER_MISTRAL5_DEVICE_INDEX_MIN", "0");
        // (The locks are this test's to count: none taken ahead on another thread.)
        std::env::set_var("OXINFER_MISTRAL5_PRELOCK", "0");
    }
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(be)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let in_place = be.takes_inplace(GgmlType::Q4_K, 256);
    eprintln!("the device reads GGUF experts in place: {in_place}");

    // The products themselves: counted, the definition's, and wrong when a test asks.
    if in_place {
        let (n_out, n_in) = (64usize, 256usize);
        let mut seed = 11;
        let bytes = oxinfer::ggml::random_blocks(GgmlType::Q4_K, n_out * n_in / 256, &mut seed);
        let m = GgufMatrix::from_bytes(GgmlType::Q4_K, &bytes, n_out, n_in).unwrap();
        let x: Vec<f32> = (0..2 * n_in).map(|i| ((i * 13 + 5) % 31) as f32 / 9.0 - 1.5).collect();
        let run = || {
            let mut y = vec![0f32; 2 * n_out];
            let mut jobs = [oxinfer::gpu::InplaceJob {
                w: &m,
                t: 2,
                x: &x,
                y: &mut y,
            }];
            assert!(be.matvec_inplace(&mut jobs));
            y
        };
        let before = launches();
        let sound = run();
        assert!(launches() > before, "a product read in place is not counted");
        let mut dense = vec![0f32; n_out * n_in];
        m.dequantize_rows(0, n_out, &mut dense);
        for j in 0..2 {
            for o in 0..n_out {
                let (row, xr) = (&dense[o * n_in..(o + 1) * n_in], &x[j * n_in..(j + 1) * n_in]);
                let v: f64 = row.iter().zip(xr).map(|(&a, &b)| a as f64 * b as f64).sum();
                let s: f64 = row.iter().zip(xr).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum();
                assert!((sound[j * n_out + o] as f64 - v).abs() < 2e-6 * (s + 1e-3), "row {j}, output {o}");
            }
        }
        oxinfer::gpu::inject_wrong(true);
        let wrong = run();
        oxinfer::gpu::inject_wrong(false);
        assert!(
            diff(&wrong, &sound) > 1e-3,
            "a wrong device's products read in place are the sound ones"
        );
        assert!(bits(&run(), &sound));
        be.unlock_inplace(&[(m.data.as_ptr() as usize, m.data.len())]);
        assert_eq!(be.locked_inplace(), 0);
    }

    let dir = oxinfer::testdir::path("cuda-mistral5-gguf-experts");
    let ids: Vec<u32> = (0..96u32).map(|i| 40 + (i * 37 + 5) % 250).collect();
    // (Q4_0 at the tiny model's own widths; the formats whose rows the device reads a
    // superblock of 256 values at a time at widths of 256.)
    for (kind, wide) in [
        (GgmlType::Q4_0, 128usize),
        (GgmlType::Q8_0, 256),
        (GgmlType::Q4_K, 256),
        (GgmlType::Q6_K, 256),
    ] {
        let latent = if wide == 128 { 64 } else { 256 };
        let in_place = in_place && be.takes_inplace(kind, latent);
        let mut p = tiny::tiny_params(
            tiny::TINY_VOCAB,
            json!({"dim": 64, "head_dim": 16, "hidden_dim": 128, "max_position_embeddings": 4096}),
        );
        p["moe"]["expert_hidden_dim"] = json!(wide);
        p["moe"]["expert_latent_dim"] = json!(latent);
        p["moe"]["experts_fake_quant"] = serde_json::Value::Null;
        p["gdp"]["qk_head_dim"] = json!(32);
        p["gdp"]["v_head_dim"] = json!(32);
        let _ = std::fs::remove_dir_all(&dir);
        tiny::write_tiny(&dir, &p).unwrap();
        // (A file name a format: what is known of a GGUF is kept by its path.)
        let path = dir.join(format!("experts-{kind}.gguf"));
        tiny::write_tiny_gguf_as(&dir, &path, false, Some(kind)).unwrap();
        let files = ModelFiles::open(&path, true).unwrap();
        let m = Mistral5Model::load(Mistral5Config::load(&path).unwrap(), &files, Quant::Bf16).unwrap();
        let h = m.cfg.dim;
        let run = |chunk: usize, n: usize| {
            let mut s = m.new_session();
            ids[..n]
                .chunks(chunk)
                .flat_map(|c| m.forward_hidden(&mut s, c))
                .collect::<Vec<f32>>()
        };
        assert_eq!(be.locked_inplace(), 0, "{kind}: locked before a pass");
        let before = launches();
        let alone = run(1, 21);
        let n = launches() - before;
        let locked = be.locked_inplace();
        if in_place {
            assert!(locked > 0, "{kind}: the experts' pages are not locked: they stayed on the host");
        } else {
            assert_eq!(locked, 0);
        }
        // Held against the CPU's steps over the same experts' values stored in float32
        // (the host's kernels round a step's activations to int8 for a quantized matrix,
        // which moves a tiny random model's routes: no measure of the device).
        let plain = dir.join(format!("experts-{kind}-f32.gguf"));
        tiny::write_tiny_gguf_dequantized(&dir, &plain, false, kind).unwrap();
        let cpu = {
            let files = ModelFiles::open(&plain, true).unwrap();
            let m = Mistral5Model::load(Mistral5Config::load(&plain).unwrap(), &files, Quant::Bf16).unwrap();
            oxinfer::gpu::on_cpu(|| {
                let mut s = m.new_session();
                ids[..21].iter().flat_map(|&t| m.forward_hidden(&mut s, &[t])).collect::<Vec<f32>>()
            })
        };
        let scale = cpu.iter().fold(0f32, |a, b| a.max(b.abs()));
        let d = diff(&alone, &cpu);
        eprintln!(
            "{kind}: steps within {d:.2e} of the CPU's over the same values (states up to {scale:.2}), {n} submissions, {locked} bytes \
             locked"
        );
        let quantized = oxinfer::gpu::on_cpu(|| run(1, 21));
        eprintln!(
            "{kind}: the CPU's steps over the format are {:.2e} from its steps over the values, {:.2e} from the device's",
            diff(&quantized, &cpu),
            diff(&quantized, &alone)
        );
        if in_place {
            assert!(d <= 3e-3 * scale, "{kind}: the steps differ from the CPU's by {d} (up to {scale})");
        } else {
            // The experts are the host's (a card with its own memory, a row length the
            // kernels do not read whole): its kernels over the format, as on the CPU.
            let d = diff(&quantized, &alone);
            assert!(
                d <= 3e-3 * scale,
                "{kind}: with the experts on the host the steps are {d} from the CPU's (up to {scale})"
            );
        }
        // Passes of up to 7 tokens are their tokens' steps.
        for k in [2usize, 5, 7] {
            assert!(bits(&run(k, 21), &alone), "{kind}: passes of {k} tokens are not their steps' bits");
        }
        // A prompt's long pass: near its steps, and the same whatever it is read with.
        let whole = run(40, 80);
        let steps80 = run(1, 80);
        let d = diff(&whole, &steps80);
        eprintln!("{kind}: passes of 40 tokens within {d:.2e} of their steps");
        // (With the experts on the host a long pass and a step are two of its kernels, the
        // step's with activations rounded to int8: a GGUF model's known distance, which on a
        // tiny random model moves the routes. Not this test's subject.)
        assert!(
            !in_place || d <= 1e-3 * scale,
            "{kind}: a pass of 40 tokens is {d} from its steps (up to {scale})"
        );
        assert!(whole.iter().all(|x| x.is_finite()));
        // Several sessions' steps as one pass, and several sessions' prompts as one pass.
        for n in [2usize, 5, 9] {
            let fresh = || -> Vec<_> {
                (0..n)
                    .map(|i| {
                        let mut s = m.new_session();
                        m.forward_hidden(&mut s, &ids[..1 + i % 4]);
                        s
                    })
                    .collect()
            };
            let (mut a, mut b) = (fresh(), fresh());
            let toks: Vec<u32> = (0..n).map(|i| ids[20 + i]).collect();
            let want: Vec<f32> = a.iter_mut().zip(&toks).flat_map(|(s, &t)| m.forward_hidden(s, &[t])).collect();
            let mut refs: Vec<&mut _> = b.iter_mut().collect();
            assert!(
                bits(&m.forward_rows(&mut refs, &toks), &want),
                "{kind}: a step of {n} sessions is not the sessions' own steps"
            );
            let prompts: Vec<Vec<u32>> = (0..n)
                .map(|i| (0..9 + 7 * i).map(|j| ids[(j + i * 11) % ids.len()]).collect())
                .collect();
            let want: Vec<Vec<f32>> = a.iter_mut().zip(&prompts).map(|(s, p)| m.forward_hidden(s, p)).collect();
            let mut rs: Vec<(&mut _, &[u32])> = b.iter_mut().zip(&prompts).map(|(s, p)| (s, &p[..])).collect();
            for (i, (g, w)) in m.forward_runs(&mut rs).iter().zip(&want).enumerate() {
                assert_eq!(g.len(), prompts[i].len() * h);
                assert!(bits(g, w), "{kind}: {n} prompts as one pass: prompt {i} is not its own pass's bits");
            }
        }
        // No room for another lock: the experts not yet locked are the host's from then on,
        // it is said, and the passes go on.
        if in_place {
            let lost = oxinfer::batch::host_fallbacks().0;
            oxinfer::cuda::set_lock_room(Some(0));
            let far: Vec<u32> = (0..64u32).map(|i| 40 + (i * 101 + 17) % 250).collect();
            let mut s = m.new_session();
            let hs = m.forward_hidden(&mut s, &far);
            oxinfer::cuda::set_lock_room(None);
            assert!(hs.iter().all(|x| x.is_finite()));
            if oxinfer::batch::host_fallbacks().0 > lost {
                assert!(!be.takes_inplace(kind, 256), "{kind}: read in place after a refused lock");
                // (The experts are the host's now, the trunk still the device's.)
                let before = launches();
                let host = m.forward_hidden(&mut m.new_session(), &far);
                assert!(launches() > before && host.iter().all(|x| x.is_finite()));
            } else {
                eprintln!("{kind}: every expert of the pass was locked already: no lock was asked for");
            }
        }
        drop(m);
        assert_eq!(be.locked_inplace(), 0, "{kind}: locked memory outlived its model");
        if in_place {
            assert!(
                be.takes_inplace(kind, 256),
                "{kind}: not read in place again once its model gave the memory back"
            );
        }
        drop(files);
    }
    std::fs::remove_dir_all(&dir).ok();
}
