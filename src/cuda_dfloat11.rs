//! Losslessly compressed BF16 projections on CUDA. The model holds an
//! immutable DFloat11 stream. Each plan reuses space in its own arena to
//! reconstruct one matrix (or a gate/up pair) for the usual BF16 kernels.

use super::{CudaBackend, CudaWeight, DevBlock, DeviceWeight, WeightRef};
use crate::dfloat11::{BYTES_PER_BLOCK, BYTES_PER_THREAD, THREADS_PER_BLOCK, encode_parallel};
use std::ffi::c_void;

const _: () = assert!(THREADS_PER_BLOCK == 512 && BYTES_PER_THREAD == 8);

/// One allocation owned by the layer, distinct from a raw CudaWeightBox.
/// Only a consumer that knows how to unpack it can use this weight.
pub(super) struct Packed {
    _storage: DevBlock,
    pub launch: Launch,
    pub original: usize,
    pub stored: usize,
}

impl Packed {
    pub(super) fn matches(&self, w: &WeightRef, n_out: usize, n_in: usize) -> bool {
        matches!(w, WeightRef::Bf16(v) if Some(v.len()) == n_out.checked_mul(n_in) && v.len() * 2 == self.original)
    }

    /// Outside a plan, the caller keeps a lock on staging through the
    /// product and provides a workspace of at least `original` bytes.
    pub(super) fn unpack(&self, be: &CudaBackend, data: u64) -> Option<CudaWeight> {
        self.launch.run(be, data).then_some(CudaWeight {
            data,
            ..CudaWeight::default()
        })
    }
}

/// Matches DFloat11 in cuda_dfloat11.cu.
#[repr(C)]
#[derive(Clone, Copy)]
struct Descriptor {
    bits: u64,
    positions: u64,
    root: u64,
    sm: u64,
    gaps: u64,
    lut: u64,
    bytes: u32,
    rows: u32,
}

#[derive(Clone, Copy)]
pub(super) struct Launch {
    kernel: usize,
    q: Descriptor,
    shared: u32,
}

impl Launch {
    pub(super) fn run(self, be: &CudaBackend, dst: u64) -> bool {
        let grid = (self.q.bytes.div_ceil(BYTES_PER_BLOCK as u32), 1, 1);
        be.launch_shm(
            self.kernel as *mut c_void,
            grid,
            THREADS_PER_BLOCK as u32,
            self.shared,
            &mut [&self.q as *const _ as *mut c_void, &dst as *const _ as *mut c_void],
        )
    }
}

/// Decode up to three complete short codes per eight-bit lookup. The high
/// byte records bits consumed and symbols produced, the low bytes their
/// exponents in output order. An empty entry needs the full tables.
fn fast_root(lut: &[u8]) -> [u32; 256] {
    let lengths = &lut[lut.len() - 256..];
    std::array::from_fn(|i| {
        let (mut bits, mut count, mut v) = (0, 0, 0);
        while count < 3 && bits < 8 {
            let x = lut[(i << bits) & 255];
            let n = u32::from(lengths[x as usize]);
            if x >= 240 || n == 0 || bits + n > 8 {
                break;
            }
            v |= u32::from(x) << (8 * count);
            count += 1;
            bits += n;
        }
        v | (count << 24) | (bits << 26)
    })
}

/// Encoding projections during upload can cost tens of decode steps.
pub(super) fn setting(value: Option<&str>, limit: Option<usize>) -> Option<bool> {
    match value {
        None | Some("auto") => limit.filter(|&tokens| tokens <= 64).map(|_| false),
        Some(v) => Some(v == "1"),
    }
}

fn eligible(len: usize, n_out: usize, n_in: usize) -> bool {
    (1 << 18..=1 << 25).contains(&len) && n_out < 65536 && n_in.is_multiple_of(32) && n_in.checked_mul(n_out) == Some(len)
}

/// Workspaces for the step, prompt and verification plans can be reused
/// between matrices. Both members of a fused product must coexist.
fn workspaces(bytes: usize, index: usize) -> u64 {
    3 * (bytes.next_multiple_of(256) * (index + 1)) as u64
}

/// Try candidates in order. The callback owns each tentative upload until
/// the whole selection is accepted. Declining drops them all. `need` already
/// excludes resident weights and includes the probe's workspaces.
fn select<T>(
    sizes: &[(usize, usize)],
    need: u64,
    prepaid: u64,
    forced: bool,
    free: impl Fn() -> Option<u64>,
    mut pack: impl FnMut(usize) -> Option<(T, usize)>,
) -> Option<Vec<T>> {
    let short = need.checked_sub(free()?).filter(|&n| n != 0)?;
    // Real BF16 projections saved 29-32%. Avoid encoding a model when
    // even one third off its eligible bytes cannot cover a full layout.
    let mut potential = 0;
    let mut reserve = 0;
    let possible = sizes.iter().any(|&(bytes, index)| {
        potential += bytes as u64;
        reserve = reserve.max(workspaces(bytes, index));
        potential / 3 >= short + reserve.saturating_sub(prepaid)
    });
    if !possible {
        return None;
    }
    let mut trial = Vec::new();
    let (mut raw, mut saved, mut workspace) = (0u64, 0u64, 0u64);
    for (i, &(bytes, index)) in sizes.iter().enumerate() {
        let (weight, stored) = pack(i)?;
        raw += bytes as u64;
        saved += bytes.checked_sub(stored)? as u64;
        workspace = workspace.max(workspaces(bytes, index));
        trial.push(weight);
        let extra = workspace.saturating_sub(prepaid);
        if saved >= short + extra && (!forced || trial.len() == sizes.len()) {
            // Other processes can allocate while we encode. Compare the
            // remaining native bytes with the live budget after the uploads.
            if free()? < (need + extra).saturating_sub(raw) {
                return None;
            }
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!(
                    "[DFloat11: saving {} MiB of weights for {} MiB of additional workspace]",
                    saved >> 20,
                    extra >> 20
                );
            }
            return Some(trial);
        }
    }
    None
}

/// Auto is deliberately local to one model. No process-wide switch as
/// other loads, adapters and media encoders can be running concurrently.
/// The caller holds the model's split build lock and has measured both a
/// decode and a prefill plan. The normal uncompressed layout did not fit.
pub(crate) fn fits_whole<'s, 'a: 's>(
    backend: &dyn crate::gpu::Backend,
    room: &crate::gpu::decode::HybridRoom,
    layers: &[u64],
    head: &crate::model::Lin,
    weights: impl Iterator<Item = &'s crate::model::Lin<'a>>,
    graph: impl FnOnce() -> Option<crate::gpu::decode::Graph<'s>>,
) -> bool {
    use crate::gpu::decode::{Op, card_scope};
    let Some(be) = backend.as_any().and_then(|a| a.downcast_ref::<CudaBackend>()) else {
        return false;
    };
    if be.dfloat11 == Some(false) || be.integrated || !be.bind() {
        return false;
    }
    let mut held = head.resident_bytes() as u64;
    let mut pending = std::collections::HashMap::new();
    for lin in weights {
        let WeightRef::Bf16(w) = lin.as_ref() else { return false };
        let resident = lin.resident_bytes();
        held += resident as u64;
        if resident == 0 && pending.insert((w.as_ptr(), w.len()), lin).is_some() {
            // Shared host spans do not identify a unique device slot.
            return false;
        }
    }
    if pending.is_empty() {
        return false;
    }
    let need = room.with_layers(layers).iter().sum::<u64>() + room.margin + head.bytes() as u64;
    // Collect exact projection shapes without uploading weights or
    // reading the embedding table. Do not touch routed or streamed weights.
    let Some(g) = card_scope(graph) else { return false };
    let mut candidates = Vec::new();
    for op in &g.ops {
        let Op::Linear { w, w2, n_out, n_in, .. } = op else { continue };
        for (index, wr) in std::iter::once(w).chain(w2.iter().map(|(w, _)| w)).enumerate() {
            if let WeightRef::Bf16(v) = wr
                && eligible(v.len(), *n_out, *n_in)
                && let Some(lin) = pending.remove(&(v.as_ptr(), v.len()))
            {
                candidates.push((index, lin, *v));
            }
        }
    }
    // Start with the largest matrices, deferring the second matrix
    // of each pair to keep the maximum simultaneous workspace small.
    candidates.sort_by_key(|&(index, _, v)| (index, std::cmp::Reverse(v.len())));
    let sizes: Vec<_> = candidates.iter().map(|&(index, _, v)| (std::mem::size_of_val(v), index)).collect();
    let trial = select(
        &sizes,
        need.saturating_sub(held),
        room.workspace,
        be.dfloat11 == Some(true),
        || backend.device_memory().map(|(f, _)| f),
        |i| {
            let (_, lin, v) = candidates[i];
            let p = be.pack_dfloat11(v, true)?;
            let stored = p.stored;
            Some(((lin, p), stored))
        },
    );
    let Some(trial) = trial else { return false };
    let n = trial.len();
    for (lin, p) in trial {
        lin.preload_device(Box::new(p));
    }
    eprintln!("[device: DFloat11 on {n} additional BF16 projections keeps all layers on CUDA]");
    true
}

impl CudaBackend {
    /// Keep small matrices and very large output heads in their original
    /// format. This bounds the per-plan workspace at 128 MiB for a pair.
    pub(super) fn try_dfloat11(&self, w: &[u16], n_out: usize, n_in: usize) -> Option<DeviceWeight> {
        if !eligible(w.len(), n_out, n_in) {
            return None;
        }
        Some(Box::new(self.pack_dfloat11(w, true)?))
    }

    fn pack_dfloat11(&self, w: &[u16], require_savings: bool) -> Option<Packed> {
        let kernel = (*self.dfloat11_kernel.get_or_init(|| {
            let module = self
                .cached_module(include_str!("cuda_dfloat11.cu"), "dfloat11-{sm}", "dfloat11.cu")
                .ok()?;
            self.module_kernel(module, "dfloat11").map(|f| f as usize)
        }))?;
        // Only accept freshly encoded streams. The kernel trusts restart
        // positions, links and lengths produced by the encoder.
        let s = encode_parallel(w, crate::pool::get()).ok()?;
        let original = std::mem::size_of_val(w);
        let bytes = s.encoded_exponent.len();
        // One 32-bit lookahead after the last 64-bit region. Place all
        // word arrays first, then the byte arrays and the gap guard byte.
        let positions = bytes.next_multiple_of(8) + 4;
        let root = positions + s.output_positions.len() * 4;
        let lut = root + 256 * 4;
        let sm = lut + s.luts.len();
        let gaps = sm + s.sign_mantissa.len();
        let stored = gaps + s.gaps.len() + 1;
        if bytes == 0 || (require_savings && stored >= original) {
            return None;
        }
        // The largest block's exponent bytes, plus space for any
        // speculative symbols in the final 64-bit window and alignment.
        let max_block = s.output_positions.windows(2).map(|p| p[1] - p[0]).max()?;
        let shared = max_block + (BYTES_PER_THREAD * 8) as u32 + 4;
        // Copy the encoder's buffers straight into their final offsets.
        // Reassembling a second copy of the entire matrix on one CPU
        // thread cost more than the extra driver calls for large weights.
        let ptr = self.alloc_weight(stored)?;
        let storage = DevBlock {
            cu: self.cu.clone(),
            ctx: self.ctx,
            ptr,
        };
        let mut index = s.output_positions;
        index.extend(fast_root(&s.luts));
        if !self.htod(ptr, &s.encoded_exponent)
            || !self.htod(ptr + bytes as u64, &[0u8; 12][..positions - bytes])
            || !self.htod(ptr + positions as u64, &index)
            || !self.htod(ptr + lut as u64, &s.luts)
            || !self.htod(ptr + sm as u64, &s.sign_mantissa)
            || !self.htod(ptr + gaps as u64, &s.gaps)
            || !self.htod(ptr + stored as u64 - 1, &[0u8])
        {
            return None;
        }
        let q = Descriptor {
            bits: ptr,
            positions: ptr + positions as u64,
            root: ptr + root as u64,
            sm: ptr + sm as u64,
            gaps: ptr + gaps as u64,
            lut: ptr + lut as u64,
            bytes: bytes as u32,
            rows: s.luts.len() as u32 / 256 - 1,
        };
        Some(Packed {
            _storage: storage,
            launch: Launch { kernel, q, shared },
            original,
            stored,
        })
    }
}

#[test]
fn compression_is_scoped_to_eligible_projections() {
    assert_eq!(setting(None, None), None);
    assert_eq!(setting(Some("auto"), None), None);
    assert_eq!(setting(Some("1"), None), Some(true));
    assert_eq!(setting(Some("0"), None), Some(false));
    assert_eq!(setting(Some("invalid"), None), Some(false));
    assert_eq!(setting(None, Some(64)), Some(false));
    assert_eq!(setting(None, Some(65)), None);
    assert_eq!(setting(Some("1"), Some(1)), Some(true));
    assert!(eligible(512 * 512, 512, 512));
    assert!(!eligible(256 * 512, 256, 512));
    assert!(!eligible(65536 * 512, 65536, 512));
    assert!(!eligible(513 * 513, 513, 513));
    assert!(!eligible(512 * 512, 1024, 512));
}

#[test]
fn only_compress_when_it_buys_a_whole_plan() {
    use std::cell::Cell;
    const MB: usize = 1 << 20;
    const UNIT: u64 = MB as u64;
    let mut sizes = [(4 * MB, 0); 24];
    sizes[16..].fill((4 * MB, 1));
    let quota = Cell::new(0);
    let run = |need: u64, prepaid: u64, forced: bool, shrink: u64| {
        quota.set(128 * UNIT);
        select(
            &sizes,
            need * UNIT,
            prepaid * UNIT,
            forced,
            || Some(quota.get()),
            |i| {
                quota.set(quota.get() - 3 * UNIT - shrink);
                Some((i, 3 * MB))
            },
        )
    };
    // No split, or even the optimistic saving cannot pay for the workspaces.
    assert!(run(128, 0, false, 0).is_none());
    assert_eq!(quota.get(), 128 * UNIT);
    assert!(run(145, 0, false, 0).is_none());
    assert_eq!(quota.get(), 128 * UNIT);
    // Four MiB short. Sixteen saved, twelve used by the three plans.
    assert_eq!(run(132, 0, false, 0).unwrap(), (0..16).collect::<Vec<_>>());
    // The probe already reserved space for a pair. Forced mode takes all.
    assert_eq!(run(132, 24, false, 0).unwrap().len(), 4);
    assert_eq!(run(132, 24, true, 0).unwrap().len(), 24);
    // A second member doubles the workspaces and erases the net benefit.
    assert!(run(133, 0, false, 0).is_none());
    // A competing allocation, unknown capacity, and an encoder failure.
    assert!(run(132, 0, false, 1).is_none());
    assert!(select::<()>(&sizes, 132 * UNIT, 0, false, || None, |_| unreachable!()).is_none());
    assert!(select::<()>(&sizes, 132 * UNIT, 0, false, || Some(128 * UNIT), |_| None).is_none());
}

#[test]
fn decodes_every_bf16_pattern_and_stream_tails() {
    let Some(be) = super::tests::backend() else { return };
    let check = |w: &[u16]| {
        let compressed = be.pack_dfloat11(w, false).unwrap();
        let mut out = vec![0x5a5au16; w.len() + 32];
        let p = be.upload_bytes(out.as_ptr().cast(), out.len() * 2).unwrap();
        assert!(compressed.launch.run(&be, p));
        // SAFETY: out and p cover the same number of bytes. The copy
        // waits for the kernel before either allocation can be released.
        assert_eq!(unsafe { be.cu.cuMemcpyDtoH_v2(out.as_mut_ptr().cast(), p, out.len() * 2) }, 0);
        super::mem_free(&be.cu, p);
        assert_eq!(&out[w.len()..], &[0x5a5a; 32]);
        if let Some(i) = w.iter().zip(&out).position(|(a, b)| a != b) {
            panic!("DFloat11 at {i}/{}: {:04x} != {:04x}", w.len(), w[i], out[i]);
        }
    };
    for n in [1, 2, 3, 4, 5, 63, 64, 65, 32767, 32768, 32769, 32770, 32771] {
        check(&vec![0xff80; n]);
        check(&vec![0x3f80; n]);
    }
    // The final root lookup can contain one, two or three symbols
    // owned by this thread. Shift a mix of short codes through every
    // bit offset, including the boundary between two whole blocks.
    let short: Vec<u16> = (0..100_000u32)
        .map(|i| ((120 + (i % 13).trailing_zeros().min(4) as u16) << 7) | (i as u16 & 0x807f))
        .collect();
    for skip in 0..8 {
        check(&short[skip..]);
    }
    let mut all: Vec<u16> = (0..=u16::MAX).map(|x| x.wrapping_mul(47279)).collect();
    check(&all);
    // Short and long codes interleaved, with restarts inside codes.
    for i in 0..300_000u32 {
        let x = i.wrapping_mul(2654435761);
        all.push((((x.leading_zeros() + 110) << 7) | (x & 0x807f)) as u16);
    }
    check(&all);
}

#[test]
fn compressed_bf16_graph_matches_the_same_graph_with_native_weights() {
    use super::{Backend, CudaWeightBox};
    use crate::gpu::decode::{DecodePlan, Graph, LinMode, Op, Slot, Step};
    use crate::gpu::{ConvGeom, Job, RowsJob};
    let Some(mut be) = super::tests::backend() else { return };
    const H: usize = 512;
    const N: usize = H * H;
    be.dfloat11 = Some(true);
    // High entropy and small matrices stay native.
    let noise: Vec<u16> = (0..N).map(|i| (i as u16).wrapping_mul(47279)).collect();
    assert!(be.upload(&WeightRef::Bf16(&noise), H, H).unwrap().is::<CudaWeightBox>());
    assert!(be.upload(&WeightRef::Bf16(&[0; H]), 1, H).unwrap().is::<CudaWeightBox>());
    let mut state = 37u64;
    let mut rnd = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 40) as f32 * (1.0 / 16777216.0) - 0.5
    };
    let xs: Vec<_> = (0..64 * H).map(|_| rnd()).collect();
    let ws: [Vec<u16>; 3] = std::array::from_fn(|_| (0..N).map(|_| half::bf16::from_f32(rnd() * 0.2).to_bits()).collect());
    let wr = |i: usize| WeightRef::Bf16(&ws[i]);
    let run = |be: &mut CudaBackend, packed: [bool; 3]| {
        let devs: [DeviceWeight; 3] = std::array::from_fn(|i| {
            be.dfloat11 = Some(packed[i]);
            let d = be.upload(&wr(i), H, H).unwrap();
            assert_eq!(packed[i], d.is::<Packed>());
            d
        });
        let mut g = Graph::new();
        let x = g.buf(H);
        let act = g.buf(H);
        let y = g.buf(H);
        (g.input, g.hidden, g.n_hidden) = (x, y, H);
        g.ops.push(Op::Linear {
            w: wr(0),
            dev: &devs[0],
            w2: Some((wr(1), &devs[1])),
            n_out: H,
            n_in: H,
            x,
            y: act,
            mode: LinMode::SiluPair,
        });
        g.ops.push(Op::Linear {
            w: wr(2),
            dev: &devs[2],
            w2: None,
            n_out: H,
            n_in: H,
            x: act,
            y,
            mode: LinMode::Store,
        });
        g.head_from = g.ops.len();
        let mut bits = Vec::new();
        for t in [1, 9, 64] {
            let plan = if t == 64 { be.build_plan_pf(&g, t) } else { be.build_plan(&g, t) }.unwrap();
            let mut slot = Slot(None);
            // Repeated steps cover submission and CUDA graph replay.
            for i in 0..4 {
                let mut out = vec![0.0; t * H];
                assert!(plan.step(
                    &mut slot,
                    Step {
                        pos: i * t,
                        t,
                        x: &xs[..t * H],
                        x2: &[],
                        rope_cs: &[],
                        kv: &mut [],
                        states: &mut [],
                        hidden: &mut out,
                        logits: None,
                        params: None,
                        capture: None,
                        scratch: false,
                        states_kept: false,
                    }
                ));
                assert!(out.iter().all(|v| v.is_finite()) && out.iter().any(|&v| v != 0.0));
                bits.extend(out.into_iter().map(f32::to_bits));
            }
        }
        // Products outside a graph may use the very same device weights.
        let mut out = vec![0.0; xs.len()];
        let mut job = Job {
            w: wr(0),
            dev: &devs[0],
            n_out: H,
            y: &mut out,
        };
        assert!(be.matmul(&xs, 64, H, std::slice::from_mut(&mut job)));
        bits.extend(job.y.iter().map(|x| x.to_bits()));
        let conv = ConvGeom {
            h: 8,
            w: 8,
            cin: H,
            k: 1,
            stride: 1,
            pad: 0,
            oh: 8,
            ow: 8,
        };
        assert!(be.conv2d(&xs, &conv, None, &mut job));
        bits.extend(job.y.iter().map(|x| x.to_bits()));
        if crate::qwen::prefill_gpu(usize::MAX, "plan") {
            let job = RowsJob {
                w: wr(0),
                dev: &devs[0],
                up: Some((wr(1), &devs[1])),
                n_out: H,
                y: &mut out[..4 * H],
            };
            assert!(be.matvec_rows(&xs, 4, H, &mut [job]));
            bits.extend(out[..4 * H].iter().map(|x| x.to_bits()));
        }
        bits
    };
    let reference = run(&mut be, [false; 3]);
    for packed in [[true; 3], [false, true, true], [true, false, false]] {
        let got = run(&mut be, packed);
        assert!(got == reference, "changed BF16 results for {packed:?}");
    }
}
