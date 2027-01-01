//! FP8 E4M3 weights on CUDA ([`CudaBackend::upload_fp8`], the `K_F8` kernels) against the CPU
//! path, one layout at a time: no scales, one scale for the matrix (ComfyUI's "scaled" FP8,
//! ModelOpt's and compressed-tensors' per-tensor `weight_scale`), one per output row
//! (compressed-tensors' `FP8_DYNAMIC` / per-channel), 128 x 128 and 64 x 64 blocks
//! (`weight_scale_inv`: DeepSeek, Qwen's and Mistral's FP8 releases, with partial blocks at the
//! edges), blocks that all hold one value, and MXFP8's runs of 32 (f32 scales, and E8M0 bytes
//! kept as stored). Each through the prompt GEMM ([`Backend::matmul`]), the few-row matvecs
//! ([`Backend::matvec_rows`], alone and as a gate / up pair) and the routed experts of a
//! streamed prompt ([`Backend::moe`]), against `crate::model::linear` on the CPU and against
//! the dequantized rows in f64; a layout the kernels cannot take is declined (no device copy),
//! so the CPU runs it.
//!
//! The kernels read each E4M3 value exactly as a half and the activations as pairs of halves,
//! with f32 sums and the scales applied in f32, so the device is within float32 rounding of the
//! CPU. They install no backend for the process and run with `OXINFER_FP8_CUDA_TEST=1` only
//! (`cargo test --lib cuda::fp8_tests`), passing without an NVIDIA GPU.

use super::*;
use crate::ggml::{GgmlType, GgufMatrix};
use crate::gpu::{MoeAct, RowsJob};
use crate::quant::{PageVec, QBuf};

fn backend() -> Option<CudaBackend> {
    std::env::var_os("OXINFER_FP8_CUDA_TEST")?;
    let plat = crate::platform::detect();
    let g = plat.gpus.iter().find(|g| g.kind == crate::platform::GpuKind::Cuda)?;
    match CudaBackend::new(g.index) {
        Ok(b) => Some(b),
        Err(e) if e.to_string().starts_with("libnvrtc") => None,
        Err(e) => panic!("{e}"),
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    /// In [-1, 1).
    fn f(&mut self) -> f32 {
        (self.next() as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
}

fn qb<T: Copy + Default>(v: &[T]) -> QBuf<T> {
    let mut p = PageVec::<T>::zeroed(v.len());
    p.copy_from_slice(v);
    p.into()
}

/// How a matrix's scales are laid out.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Layout {
    /// No scales (a "scaled" file without its scale tensor: 1).
    Bare,
    /// One scale for the matrix.
    Tensor,
    /// One scale per output row.
    Rows,
    /// Square blocks of this side, random scales.
    Blocks(usize),
    /// 128 x 128 blocks that all hold one value (the factor on the outputs).
    BlocksSame,
    /// MXFP8: a power of two per row and 32 inputs, as f32.
    Mx,
    /// MXFP8 with the E8M0 bytes as stored.
    MxE8,
}

const LAYOUTS: [Layout; 8] = [
    Layout::Bare,
    Layout::Tensor,
    Layout::Rows,
    Layout::Blocks(128),
    Layout::Blocks(64),
    Layout::BlocksSame,
    Layout::Mx,
    Layout::MxE8,
];

/// A random FP8 matrix in `layout` (no NaN codes; scales near `scale`), and its rows as the CPU
/// dequantizes them.
fn fp8(layout: Layout, n_out: usize, n_in: usize, scale: f32, rng: &mut Rng) -> (GgufMatrix, Vec<f32>) {
    let data: Vec<u8> = (0..n_out * n_in)
        .map(|_| {
            let b = rng.next() as u8;
            if b & 0x7F == 0x7F { b ^ 1 } else { b }
        })
        .collect();
    // (E4M3's values reach 448: a scale of `scale / 64` keeps the products near `scale`.)
    let s0 = scale / 64.0;
    let sv = |n: usize, rng: &mut Rng| -> Vec<f32> { (0..n).map(|_| s0 * (0.5 + rng.f().abs())).collect() };
    let pow2 = |n: usize, rng: &mut Rng| -> Vec<u8> {
        let e = (s0.log2().round() as i32 + 127) as u8;
        (0..n).map(|_| e - 2 + (rng.next() % 4) as u8).collect()
    };
    let m = match layout {
        Layout::Bare => GgufMatrix::new(GgmlType::F8E4M3, qb(&data), n_out, n_in).unwrap(),
        Layout::Tensor => GgufMatrix::fp8(qb(&data), qb(&sv(1, rng)), n_out, n_in, (n_out, n_in)).unwrap(),
        Layout::Rows => GgufMatrix::fp8(qb(&data), qb(&sv(n_out, rng)), n_out, n_in, (1, n_in)).unwrap(),
        Layout::Blocks(b) => {
            let s = sv(n_out.div_ceil(b) * n_in.div_ceil(b), rng);
            GgufMatrix::fp8(qb(&data), qb(&s), n_out, n_in, (b, b)).unwrap()
        }
        Layout::BlocksSame => {
            let s = vec![s0 * 1.3; n_out.div_ceil(128) * n_in.div_ceil(128)];
            GgufMatrix::fp8(qb(&data), qb(&s), n_out, n_in, (128, 128)).unwrap()
        }
        Layout::Mx => {
            let s: Vec<f32> = pow2(n_out * n_in / 32, rng).into_iter().map(crate::ggml::e8m0_to_f32).collect();
            GgufMatrix::fp8(qb(&data), qb(&s), n_out, n_in, (1, 32)).unwrap()
        }
        Layout::MxE8 => GgufMatrix::fp8_e8m0(qb(&data), qb(&pow2(n_out * n_in / 32, rng)), n_out, n_in, (1, 32)).unwrap(),
    };
    let mut d = vec![0f32; n_out * n_in];
    m.dequantize_rows(0, n_out, &mut d);
    (m, d)
}

/// `[t, n_out]` products with dense rows `w`, in f64, and each output's sum of magnitudes.
fn reference(w: &[f32], n_out: usize, n_in: usize, x: &[f32], t: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut y, mut mag) = (vec![0f64; t * n_out], vec![0f64; t * n_out]);
    for j in 0..t {
        let xr = &x[j * n_in..(j + 1) * n_in];
        for o in 0..n_out {
            let row = &w[o * n_in..(o + 1) * n_in];
            y[j * n_out + o] = row.iter().zip(xr).map(|(&a, &b)| a as f64 * b as f64).sum();
            mag[j * n_out + o] = row.iter().zip(xr).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum();
        }
    }
    (y, mag)
}

/// The largest difference of `y` from `r`, over each output's sum of magnitudes.
fn worst(y: &[f32], r: &[f64], mag: &[f64]) -> f64 {
    assert_eq!(y.len(), r.len());
    y.iter()
        .zip(r)
        .zip(mag)
        .map(|((&a, &b), &m)| {
            assert!(a.is_finite(), "a non-finite output");
            (a as f64 - b).abs() / (m + 1e-6)
        })
        .fold(0f64, f64::max)
}

/// The same, against the CPU's float32 outputs.
fn worst32(y: &[f32], c: &[f32], mag: &[f64]) -> f64 {
    let c: Vec<f64> = c.iter().map(|&v| v as f64).collect();
    worst(y, &c, mag)
}

fn cpu_linear(m: &crate::model::Lin, n_out: usize, n_in: usize, x: &[f32], t: usize) -> Vec<f32> {
    let mut y = vec![0f32; t * n_out];
    crate::gpu::on_cpu(|| crate::model::linear(m, n_out, n_in, x, t, &mut y));
    y
}

/// Every layout through the prompt GEMM and the few-row matvecs (alone and as a gate / up
/// pair), at two shapes: 192 x 352 (a partial 128-row block, columns that end inside a 128 and
/// a 64 block) and 128 x 1024.
#[test]
fn fp8_products_match_cpu() {
    let Some(be) = backend() else { return };
    assert!(be.bind());
    let mut rng = Rng(5);
    for (n_out, n_in) in [(192usize, 352usize), (128, 1024)] {
        for layout in LAYOUTS {
            let (m, d) = fp8(layout, n_out, n_in, 0.05, &mut rng);
            let (m2, d2) = fp8(layout, n_out, n_in, 0.05, &mut rng);
            let (lin, lin2) = (crate::model::Lin::gguf(m), crate::model::Lin::gguf(m2));
            let dev = be
                .upload(&lin.as_ref(), n_out, n_in)
                .unwrap_or_else(|| panic!("{layout:?} {n_out}x{n_in}: no device copy"));
            let dev2 = be.upload(&lin2.as_ref(), n_out, n_in).unwrap();
            let what = format!("{layout:?} {n_out}x{n_in}");
            // The prompt GEMM: whole tiles, a partial tile, fewer rows than a tile.
            for t in [64usize, 150, 37, 1] {
                let x: Vec<f32> = (0..t * n_in).map(|_| rng.f() * 2.0).collect();
                let mut y = vec![f32::NAN; t * n_out];
                let mut jobs = [Job {
                    w: lin.as_ref(),
                    dev: &dev,
                    n_out,
                    y: &mut y,
                }];
                assert!(be.matmul(&x, t, n_in, &mut jobs), "{what}: matmul declined");
                let (r, mag) = reference(&d, n_out, n_in, &x, t);
                let c = cpu_linear(&lin, n_out, n_in, &x, t);
                let (er, ec) = (worst(&y, &r, &mag), worst32(&y, &c, &mag));
                eprintln!("{what} matmul t {t}: {er:.2e} from f64, {ec:.2e} from the CPU");
                assert!(er < 2e-6 && ec < 4e-6, "{what} matmul t {t}: {er:.2e} / {ec:.2e}");
            }
            // The few-row matvecs.
            for t in [1usize, 3, 8] {
                let x: Vec<f32> = (0..t * n_in).map(|_| rng.f() * 2.0).collect();
                let (mut y0, mut y1) = (vec![f32::NAN; t * n_out], vec![f32::NAN; t * n_out]);
                let mut jobs = [
                    RowsJob {
                        w: lin.as_ref(),
                        dev: &dev,
                        up: None,
                        n_out,
                        y: &mut y0,
                    },
                    RowsJob {
                        w: lin.as_ref(),
                        dev: &dev,
                        up: Some((lin2.as_ref(), &dev2)),
                        n_out,
                        y: &mut y1,
                    },
                ];
                assert!(be.matvec_rows(&x, t, n_in, &mut jobs), "{what}: matvec_rows declined {t} rows");
                let (r, mag) = reference(&d, n_out, n_in, &x, t);
                let c = cpu_linear(&lin, n_out, n_in, &x, t);
                let (er, ec) = (worst(&y0, &r, &mag), worst32(&y0, &c, &mag));
                eprintln!("{what} matvec t {t}: {er:.2e} from f64, {ec:.2e} from the CPU");
                assert!(er < 2e-6 && ec < 4e-6, "{what} matvec t {t}: {er:.2e} / {ec:.2e}");
                let (u, magu) = reference(&d2, n_out, n_in, &x, t);
                let cu = cpu_linear(&lin2, n_out, n_in, &x, t);
                let mut e_pair = 0f64;
                for i in 0..t * n_out {
                    let silu = |g: f64| g / (1.0 + (-g).exp());
                    // (The CPU's pair: its two products, then the activation in f64.)
                    let want = silu(c[i] as f64) * cu[i] as f64;
                    let exact = silu(r[i]) * u[i];
                    let scale = (mag[i] + 1e-6) * (magu[i] + 1e-6);
                    assert!(y1[i].is_finite());
                    e_pair = e_pair.max((y1[i] as f64 - exact).abs() / scale);
                    e_pair = e_pair.max((y1[i] as f64 - want).abs() / scale);
                }
                eprintln!("{what} gate / up t {t}: {e_pair:.2e}");
                assert!(e_pair < 4e-6, "{what} gate / up t {t}: {e_pair:.2e}");
            }
        }
    }
}

/// On a device that reads weights in place ([`weights_in_place`]: a DGX Spark's GB10), every
/// layout's view ([`CudaBackend::view_weight`]: the E4M3 bytes and the f32 scales where the host
/// has them, MXFP8's E8M0 scales expanded on the device) gives the copy's outputs bit for bit,
/// through the prompt GEMM and the matvecs (alone and as a gate / up pair). Elsewhere it checks
/// nothing.
#[test]
fn fp8_views_match_copies() {
    let Some(be) = backend() else { return };
    assert!(be.bind());
    if !weights_in_place() {
        eprintln!("this device does not read weights in place: skipped");
        return;
    }
    let mut rng = Rng(11);
    let boxed = |cw: CudaWeight, ranges: Option<Vec<(usize, usize)>>, owned: u64| -> crate::gpu::DeviceWeight {
        Box::new(CudaWeightBox(cw, be.cu.clone(), be.ctx, ranges, owned, Default::default()))
    };
    for (n_out, n_in) in [(192usize, 352usize), (128, 1024)] {
        for layout in LAYOUTS {
            let what = format!("{layout:?} {n_out}x{n_in}");
            let (m, _) = fp8(layout, n_out, n_in, 0.05, &mut rng);
            let (m2, _) = fp8(layout, n_out, n_in, 0.05, &mut rng);
            let (lin, lin2) = (crate::model::Lin::gguf(m), crate::model::Lin::gguf(m2));
            let copy = |l: &crate::model::Lin| boxed(be.upload_weight(&l.as_ref()).unwrap(), None, 0);
            let view = |l: &crate::model::Lin| {
                let (cw, ranges, owned) = be.view_weight(&l.as_ref()).unwrap_or_else(|| panic!("{what}: no view"));
                let crate::gpu::WeightRef::Gguf(g) = l.as_ref() else {
                    unreachable!()
                };
                assert_eq!(cw.data, g.data.as_ptr() as u64, "{what}: the bytes are not read in place");
                assert_eq!(owned != 0, layout == Layout::MxE8, "{what}: scales copied {owned:#x}");
                boxed(cw, Some(ranges), owned)
            };
            let (c1, c2, v1, v2) = (copy(&lin), copy(&lin2), view(&lin), view(&lin2));
            for t in [64usize, 37, 1] {
                let x: Vec<f32> = (0..t * n_in).map(|_| rng.f() * 2.0).collect();
                let run = |dev: &crate::gpu::DeviceWeight| {
                    let mut y = vec![f32::NAN; t * n_out];
                    let mut jobs = [Job {
                        w: lin.as_ref(),
                        dev,
                        n_out,
                        y: &mut y,
                    }];
                    assert!(be.matmul(&x, t, n_in, &mut jobs), "{what}: matmul declined");
                    y.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
                };
                assert_eq!(run(&v1), run(&c1), "{what} matmul t {t}");
            }
            for t in [1usize, 3, 8] {
                let x: Vec<f32> = (0..t * n_in).map(|_| rng.f() * 2.0).collect();
                let run = |a: &crate::gpu::DeviceWeight, b: &crate::gpu::DeviceWeight| {
                    let (mut y0, mut y1) = (vec![f32::NAN; t * n_out], vec![f32::NAN; t * n_out]);
                    let mut jobs = [
                        RowsJob {
                            w: lin.as_ref(),
                            dev: a,
                            up: None,
                            n_out,
                            y: &mut y0,
                        },
                        RowsJob {
                            w: lin.as_ref(),
                            dev: a,
                            up: Some((lin2.as_ref(), b)),
                            n_out,
                            y: &mut y1,
                        },
                    ];
                    assert!(be.matvec_rows(&x, t, n_in, &mut jobs), "{what}: matvec_rows declined {t} rows");
                    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
                    (bits(&y0), bits(&y1))
                };
                assert_eq!(run(&v1, &v2), run(&c1, &c2), "{what} matvec / gate-up t {t}");
            }
            eprintln!("{what}: the view gives the copy's bits");
        }
    }
}

/// What the kernels cannot take is declined (no device copy: the CPU runs it): blocks narrower
/// than 32 columns, rows that are not whole blocks of 32 values, data shorter than the matrix.
#[test]
fn fp8_layouts_without_kernels_are_declined() {
    let Some(be) = backend() else { return };
    assert!(be.bind());
    let mut rng = Rng(9);
    let (n_out, n_in) = (64usize, 256usize);
    let data: Vec<u8> = (0..n_out * n_in).map(|_| (rng.next() as u8) & 0x5F).collect();
    // 16 x 16 blocks with random scales.
    let s: Vec<f32> = (0..(n_out / 16) * (n_in / 16)).map(|_| 0.01 + rng.f().abs() * 0.01).collect();
    let m = GgufMatrix::fp8(qb(&data), qb(&s), n_out, n_in, (16, 16)).unwrap();
    assert!(be.upload_weight(&WeightRef::Gguf(&m)).is_none(), "16 x 16 blocks were taken");
    // The same with one value in every block: one factor, taken.
    let m = GgufMatrix::fp8(qb(&data), qb(&vec![0.02; s.len()]), n_out, n_in, (16, 16)).unwrap();
    let cw = be
        .upload_weight(&WeightRef::Gguf(&m))
        .expect("a 16 x 16 grid of one value was declined");
    assert_eq!(cw.gg.unwrap().2, 0.02);
    be.free_weight(&cw);
    // 48 inputs: not whole blocks of 32.
    let d48: Vec<u8> = data[..n_out * 48].to_vec();
    let m = GgufMatrix::fp8(qb(&d48), qb(&[0.02]), n_out, 48, (n_out, 48)).unwrap();
    assert!(be.upload_weight(&WeightRef::Gguf(&m)).is_none(), "48 inputs were taken");
}

/// FP8 routed experts (DeepSeek's 128 x 128 blocks, MXFP8 runs, one scale per row) on the
/// streamed prompt's expert GEMMs, fused and split gate / up, against the definition in f64
/// over the CPU's dequantized rows.
#[test]
fn fp8_experts_match_definition() {
    let Some(be) = backend() else { return };
    assert!(be.bind());
    let (n_exp, h, mi, lim) = (4usize, 256usize, 192usize, 10f32);
    let mut rng = Rng(23);
    for (layout, split) in [(Layout::Blocks(128), false), (Layout::MxE8, true), (Layout::Rows, true)] {
        let mut mat = |n_out: usize, n_in: usize| fp8(layout, n_out, n_in, 0.08, &mut rng);
        let g_rows = if split { mi } else { 2 * mi };
        let gs: Vec<_> = (0..n_exp).map(|_| mat(g_rows, h)).collect();
        let us: Vec<_> = (0..if split { n_exp } else { 0 }).map(|_| mat(mi, h)).collect();
        let ds: Vec<_> = (0..n_exp).map(|_| mat(h, mi)).collect();
        let gate_up: Vec<WeightRef> = gs.iter().map(|(m, _)| WeightRef::Gguf(m)).collect();
        let up: Vec<WeightRef> = us.iter().map(|(m, _)| WeightRef::Gguf(m)).collect();
        let down: Vec<WeightRef> = ds.iter().map(|(m, _)| WeightRef::Gguf(m)).collect();
        let upo = split.then_some(&up[..]);
        let dev = be
            .upload_moe_transient(&gate_up, upo, &down, h, mi, MoeAct::SiluClamp(lim))
            .unwrap_or_else(|| panic!("{layout:?}: experts declined"));
        let t = 90;
        let routes: Vec<Vec<(usize, f32)>> = (0..t)
            .map(|i| {
                let a = if i < 70 { 0 } else { 1 + i % 3 };
                let b = 1 + (i / 3) % 3;
                let b = if a == b { 1 + (b % 3) } else { b };
                vec![(a, 0.25 + rng.f().abs()), (b, 0.1 + rng.f().abs())]
            })
            .collect();
        let x: Vec<f32> = (0..t * h).map(|_| rng.f() * 4.0).collect();
        let y0: Vec<f32> = (0..t * h).map(|_| rng.f()).collect();
        let mut y = y0.clone();
        assert!(be.moe(&x, t, h, mi, &routes, &dev, &mut y), "{layout:?}: moe declined");
        let dot = |m: &[f32], row: usize, n: usize, v: &[f64]| -> f64 { (0..n).map(|c| m[row * n + c] as f64 * v[c]).sum() };
        let mut e = 0f64;
        for ti in 0..t {
            let xv: Vec<f64> = x[ti * h..(ti + 1) * h].iter().map(|&v| v as f64).collect();
            let mut acc: Vec<f64> = y0[ti * h..(ti + 1) * h].iter().map(|&v| v as f64).collect();
            let mut mag = vec![0f64; h];
            for &(ex, w) in &routes[ti] {
                let a: Vec<f64> = (0..mi)
                    .map(|j| {
                        let (g, u) = if split {
                            (dot(&gs[ex].1, j, h, &xv), dot(&us[ex].1, j, h, &xv))
                        } else {
                            (dot(&gs[ex].1, j, h, &xv), dot(&gs[ex].1, mi + j, h, &xv))
                        };
                        let l = lim as f64;
                        let g = g.min(l);
                        g / (1.0 + (-g).exp()) * u.clamp(-l, l)
                    })
                    .collect();
                for (c, o) in acc.iter_mut().enumerate() {
                    *o += w as f64 * dot(&ds[ex].1, c, mi, &a);
                    mag[c] += (w as f64 * (0..mi).map(|j| (ds[ex].1[c * mi + j] as f64 * a[j]).abs()).sum::<f64>()).abs();
                }
            }
            for c in 0..h {
                e = e.max((y[ti * h + c] as f64 - acc[c]).abs() / (mag[c] + 1.0));
            }
        }
        eprintln!("{layout:?} experts (split {split}): {e:.2e}");
        assert!(e < 1e-4, "{layout:?} experts: {e:.2e}");
    }
}

/// The first FP8 uploads of a backend from several threads at once (the kernels compiled by
/// each, `OXINFER_KERNEL_CACHE=0` for no cached module), then their products and frees from
/// those threads: each thread's results are its own matrix's.
#[test]
fn fp8_first_uploads_from_threads() {
    let Some(be) = backend() else { return };
    let (n_out, n_in, t) = (128usize, 512usize, 70usize);
    std::thread::scope(|s| {
        for i in 0..8u64 {
            let be = &be;
            s.spawn(move || {
                assert!(be.bind());
                let mut rng = Rng(100 + i);
                let layout = LAYOUTS[i as usize % LAYOUTS.len()];
                let (m, d) = fp8(layout, n_out, n_in, 0.05, &mut rng);
                let lin = crate::model::Lin::gguf(m);
                for round in 0..4 {
                    let dev = be.upload(&lin.as_ref(), n_out, n_in).expect("no device copy");
                    let x: Vec<f32> = (0..t * n_in).map(|_| rng.f()).collect();
                    let mut y = vec![f32::NAN; t * n_out];
                    let mut jobs = [Job {
                        w: lin.as_ref(),
                        dev: &dev,
                        n_out,
                        y: &mut y,
                    }];
                    assert!(be.matmul(&x, t, n_in, &mut jobs), "{layout:?}: matmul declined");
                    let (r, mag) = reference(&d, n_out, n_in, &x, t);
                    let e = worst(&y, &r, &mag);
                    assert!(e < 2e-6, "thread {i} {layout:?} round {round}: {e:.2e}");
                }
            });
        }
    });
}

/// How a tiny checkpoint's matrices are written as FP8 ([`fp8_checkpoint`]).
#[derive(Clone, Copy, Debug)]
enum Ckpt {
    /// DeepSeek / Qwen FP8 releases: `weight_scale_inv`, f32, one per 128 x 128 block.
    Blocks128,
    /// compressed-tensors' `FP8_DYNAMIC` (the Qwen3.8-27B-Heretic-FP8 release): a bf16
    /// `weight_scale` `[n_out, 1]`.
    Rows,
    /// ModelOpt / compressed-tensors per-tensor: a scalar f32 `weight_scale` and an `input_scale`
    /// (not read).
    Tensor,
    /// MXFP8: `weight_scale_inv` as E8M0 bytes `[n_out, n_in / 32]`.
    Mx,
}

/// Rewrites the checkpoint in `dir` (`model.safetensors`) with its layers' projections as FP8
/// E4M3 in `ckpt`'s layout, every other tensor as stored.
fn fp8_checkpoint(dir: &std::path::Path, ckpt: Ckpt) {
    let path = dir.join("model.safetensors");
    let files = crate::safetensors::ModelFiles::open(dir, true).unwrap();
    let mut names: Vec<String> = files.names().cloned().collect();
    names.sort();
    let mut out: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut quantized = 0;
    for n in &names {
        let info = files.info(n).unwrap();
        let shape = info.shape.clone();
        let proj = n.contains(".layers.")
            && n.ends_with("_proj.weight")
            && !n.contains("in_proj_a")
            && !n.contains("in_proj_b")
            && shape.len() == 2
            && shape[1].is_multiple_of(32);
        if !proj {
            out.push((n.clone(), info.dtype.clone(), shape, files.bytes(n).unwrap().to_vec()));
            continue;
        }
        quantized += 1;
        let (o, i) = (shape[0], shape[1]);
        let w = files.f32(n).unwrap();
        let base = n.strip_suffix(".weight").unwrap();
        // (scale of each weight, the scale tensors)
        let amax = |r: std::ops::Range<usize>, c: std::ops::Range<usize>| {
            let mut m = 0f32;
            for rr in r {
                for cc in c.clone() {
                    m = m.max(w[rr * i + cc].abs());
                }
            }
            m.max(1e-12)
        };
        let mut sc = vec![0f32; o * i];
        match ckpt {
            Ckpt::Blocks128 => {
                let (br, bc) = (o.div_ceil(128), i.div_ceil(128));
                let mut s = Vec::with_capacity(br * bc);
                for a in 0..br {
                    for b in 0..bc {
                        let (r, c) = (a * 128..((a + 1) * 128).min(o), b * 128..((b + 1) * 128).min(i));
                        let v = amax(r.clone(), c.clone()) / 448.0;
                        for rr in r {
                            sc[rr * i + c.start..rr * i + c.end].fill(v);
                        }
                        s.push(v);
                    }
                }
                let bytes = s.iter().flat_map(|v| v.to_le_bytes()).collect();
                out.push((format!("{base}.weight_scale_inv"), "F32".into(), vec![br, bc], bytes));
            }
            Ckpt::Rows => {
                let mut bytes = Vec::with_capacity(2 * o);
                for r in 0..o {
                    // (bf16 scales, as the release stores them: the rounded value is the scale.)
                    let v = half::bf16::from_f32(amax(r..r + 1, 0..i) / 448.0);
                    sc[r * i..(r + 1) * i].fill(v.to_f32());
                    bytes.extend(v.to_le_bytes());
                }
                out.push((format!("{base}.weight_scale"), "BF16".into(), vec![o, 1], bytes));
            }
            Ckpt::Tensor => {
                let v = amax(0..o, 0..i) / 448.0;
                sc.fill(v);
                out.push((format!("{base}.weight_scale"), "F32".into(), vec![], v.to_le_bytes().to_vec()));
                out.push((format!("{base}.input_scale"), "F32".into(), vec![], 0.05f32.to_le_bytes().to_vec()));
            }
            Ckpt::Mx => {
                let mut bytes = Vec::with_capacity(o * i / 32);
                for r in 0..o {
                    for b in 0..i / 32 {
                        // The power of two that puts the run's largest value at or below 448.
                        let e = (amax(r..r + 1, 32 * b..32 * b + 32) / 448.0).log2().ceil() as i32;
                        let e = e.clamp(-126, 127);
                        sc[r * i + 32 * b..r * i + 32 * b + 32].fill((2f32).powi(e));
                        bytes.push((e + 127) as u8);
                    }
                }
                out.push((format!("{base}.weight_scale_inv"), "F8_E8M0".into(), vec![o, i / 32], bytes));
            }
        }
        let q = w.iter().zip(&sc).map(|(&x, &s)| crate::mistral5::e4m3_from_f32(x / s)).collect();
        out.push((n.clone(), "F8_E4M3".into(), shape, q));
    }
    assert!(quantized > 0);
    drop(files);
    write_st(&path, &out);
}

/// A safetensors file of `tensors` (name, dtype, shape, bytes): the header's length, the
/// header, the data in its order.
fn write_st(path: &std::path::Path, tensors: &[(String, String, Vec<usize>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut off = 0usize;
    for (n, dt, shape, b) in tensors {
        header.insert(
            n.clone(),
            serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [off, off + b.len()]}),
        );
        off += b.len();
    }
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut f = Vec::with_capacity(8 + h.len() + off);
    f.extend((h.len() as u64).to_le_bytes());
    f.extend(h);
    for (_, _, _, b) in tensors {
        f.extend(b);
    }
    std::fs::write(path, f).unwrap();
}

/// A random Qwen3-MoE checkpoint at sizes whose FP8 blocks are many per matrix (width 1024:
/// eight 128-wide column blocks; experts of 384: three row blocks), every layer routed (8
/// experts, 2 a token), in float32 for [`fp8_checkpoint`], with the tiny models' tokenizer.
fn write_moe_wide(dir: &std::path::Path) -> anyhow::Result<()> {
    use crate::qwen::tiny::{SPECIAL, SPECIAL_BASE, VOCAB};
    std::fs::create_dir_all(dir)?;
    let (h, heads, kv, hd, layers, ne, k, mi) = (1024usize, 8usize, 4usize, 128usize, 2usize, 8usize, 2usize, 384usize);
    let config = serde_json::json!({
        "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
        "hidden_size": h, "intermediate_size": 2 * mi, "num_hidden_layers": layers,
        "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd, "vocab_size": VOCAB,
        "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "hidden_act": "silu", "attention_bias": false,
        "max_position_embeddings": 4096, "tie_word_embeddings": false, "eos_token_id": SPECIAL_BASE + 2,
        "num_experts": ne, "num_experts_per_tok": k, "moe_intermediate_size": mi,
        "norm_topk_prob": true, "decoder_sparse_step": 1, "mlp_only_layers": [],
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
    let tok = crate::inkling::tiny::byte_tokenizer(&SPECIAL, SPECIAL_BASE);
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;
    let mut rng = Rng(31);
    let mut out: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, bias: f32| {
        let n: usize = shape.iter().product();
        let b: Vec<u8> = (0..n).flat_map(|_| (bias + scale * 0.5 * rng.f()).to_le_bytes()).collect();
        out.push((name, "F32".into(), shape.to_vec(), b));
    };
    let s = |n: usize| 2.0 / (n as f32).sqrt();
    add("model.embed_tokens.weight".into(), &[VOCAB, h], 0.6, 0.0);
    add("lm_head.weight".into(), &[VOCAB, h], s(h), 0.0);
    add("model.norm.weight".into(), &[h], 0.4, 1.0);
    for l in 0..layers {
        let p = format!("model.layers.{l}.");
        for (n, o, i) in [
            ("self_attn.q_proj", heads * hd, h),
            ("self_attn.k_proj", kv * hd, h),
            ("self_attn.v_proj", kv * hd, h),
            ("self_attn.o_proj", h, heads * hd),
        ] {
            add(format!("{p}{n}.weight"), &[o, i], s(i), 0.0);
        }
        add(format!("{p}self_attn.q_norm.weight"), &[hd], 0.4, 1.0);
        add(format!("{p}self_attn.k_norm.weight"), &[hd], 0.4, 1.0);
        add(format!("{p}mlp.gate.weight"), &[ne, h], 4.0 * s(h), 0.0);
        for e in 0..ne {
            for (n, o, i) in [("gate", mi, h), ("up", mi, h), ("down", h, mi)] {
                add(format!("{p}mlp.experts.{e}.{n}_proj.weight"), &[o, i], s(i), 0.0);
            }
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            add(format!("{p}{n}.weight"), &[h], 0.4, 1.0);
        }
    }
    write_st(&dir.join("model.safetensors"), &out);
    Ok(())
}

/// Installs the CUDA backend for the process (the engine's loads take it), None without one.
/// Only in a process of its own ([`in_own_process`]).
fn install_cuda() -> Option<()> {
    std::env::var_os("OXINFER_FP8_CUDA_TEST")?;
    if !crate::gpu::initialized() {
        let plat = crate::platform::detect();
        let g = plat.gpus.iter().find(|g| g.kind == crate::platform::GpuKind::Cuda)?;
        match CudaBackend::new(g.index) {
            Ok(b) => crate::gpu::install(Some(Box::new(b))),
            Err(e) if e.to_string().starts_with("libnvrtc") => return None,
            Err(e) => panic!("{e}"),
        }
    }
    crate::gpu::active().map(|_| ())
}

/// Set in the process [`in_own_process`] starts.
const OWN_PROCESS: &str = "OXINFER_FP8_CUDA_TEST_OWN_PROCESS";

/// True in a process of `test` alone; elsewhere runs this test binary again with `test`
/// alone (its output then printed, its failure this one's) and returns false.
fn in_own_process(test: &str) -> bool {
    if std::env::var_os(OWN_PROCESS).is_some() {
        return true;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture", "--test-threads=1"])
        .env(OWN_PROCESS, "1")
        .output()
        .unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    eprintln!("{text}");
    assert!(out.status.success(), "{test} in a process of its own failed");
    assert!(text.contains("1 passed"), "{test}: no such test in its own process");
    false
}

/// Tiny Qwen3, Qwen3-MoE and Qwen3.5 checkpoints with their projections in each FP8 layout,
/// loaded on CUDA (decode plans over the FP8 rows: attention, MLPs, routed experts, Gated
/// DeltaNet) and compared with the CPU by `oxinfer doctor`'s report (`devcheck::report`): a
/// short and a long prompt and their decode steps.
///
/// The backend it installs and `devcheck::set_mode` are the process's: it runs in a process
/// of its own ([`in_own_process`]), so that the module's other tests and the binary's keep the
/// CPU. Beside them it once ran a CPU test's tiny NVFP4 Muse Glimmer prompt on CUDA's fast
/// prompt plan and half caches (1.78 of 3.96 from its passes of 7 on the CPU,
/// `glimmer::tests::the_nvfp4_layout_reads_as_stored`), and the engine's `device=cpu` loads
/// failed ("this process already runs on cuda", `engine::tests::glimmer_reads_pictures`).
#[test]
pub(crate) fn fp8_tiny_models_match_cpu() {
    if std::env::var_os("OXINFER_FP8_CUDA_TEST").is_none() || !in_own_process("cuda::fp8_tests::fp8_tiny_models_match_cpu") {
        return;
    }
    if install_cuda().is_none() {
        return;
    }
    type Writer = fn(&std::path::Path) -> anyhow::Result<()>;
    let cases: [(&str, Writer, Ckpt); 7] = [
        ("qwen3-moe-blocks", crate::qwen::tiny::write_qwen3_moe, Ckpt::Blocks128),
        ("qwen3-moe-wide-blocks", write_moe_wide, Ckpt::Blocks128),
        ("qwen3-moe-wide-mx", write_moe_wide, Ckpt::Mx),
        ("qwen3-mx", |d| crate::qwen::tiny::write_dense_device(d, false), Ckpt::Mx),
        ("qwen3-tensor", |d| crate::qwen::tiny::write_dense_device(d, false), Ckpt::Tensor),
        ("qwen35-rows", |d| crate::qwen::tiny::write(d, false, false), Ckpt::Rows),
        ("qwen35-moe-blocks", |d| crate::qwen::tiny::write(d, true, false), Ckpt::Blocks128),
    ];
    for (name, write, ckpt) in cases {
        let dir = crate::testdir::path(&format!("cuda-fp8-{name}"));
        let _ = std::fs::remove_dir_all(&dir);
        write(&dir).unwrap();
        fp8_checkpoint(&dir, ckpt);
        let mut o = crate::engine::EngineOptions::default();
        o.set("device", "cuda").unwrap();
        o.set("lookup", "0").unwrap();
        o.prompt_cache = None;
        crate::devcheck::set_mode(crate::devcheck::Mode::Off);
        let e = crate::engine::Engine::load(dir.to_str().unwrap(), &o).unwrap_or_else(|e| panic!("{name}: {e:#}"));
        assert!(e.info().device.starts_with("cuda"), "{name}: {}", e.info().device);
        let (report, ok) = crate::devcheck::report(&e).unwrap();
        eprintln!("== {name} ({ckpt:?})\n{report}");
        assert!(ok, "{name}: the device does not compute the model as the CPU does");
        let rows: Vec<(f64, f64)> = report
            .lines()
            .filter(|l| l.contains("nats apart"))
            .map(|l| {
                let num = |key: &str| -> f64 {
                    let at = l.find(key).unwrap();
                    let s = if key == " nats apart" {
                        l[..at].rsplit(' ').next().unwrap()
                    } else {
                        l[at + key.len()..].split([',', ':']).next().unwrap().trim()
                    };
                    s.parse().unwrap()
                };
                (num(" nats apart"), num("largest logit difference "))
            })
            .collect();
        assert!(report.contains("  step "), "{name}: no decode step compared");
        let worst = rows.iter().fold(0f64, |m, r| m.max(r.0));
        let logits = rows.iter().fold(0f64, |m, r| m.max(r.1));
        // (Rounding moves these logits by 0.004 at most; an up matrix read with its gate's
        // block scales moved the wide MXFP8 experts' steps by 0.14.)
        assert!(
            !rows.is_empty() && worst < 1e-4 && logits < 0.02,
            "{name}: {worst} nats, logits {logits}"
        );
        drop(e);
        std::fs::remove_dir_all(&dir).ok();
    }
}
