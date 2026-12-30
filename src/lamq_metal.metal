// LookAtMyQuant packs decoding on Metal (lamq_metal.rs): the table-code matvecs of the dense
// linears and of the head's buckets, the Hadamard transforms of their inputs, and the routed
// experts (read in place or from the device's cold-expert cache) as a few dispatches a layer.
//
// Weight kinds (`K`): 1-4 row trellis codes (rtr1-rtr4: weight c of a row of n is the 12-bit
// window at bit (n - 1 - c) K of the row's little-endian bit stream, zero past its end), 100 +
// bits for the Lloyd-Max codes (lm4 / lm5 / lm6 / lm8: a forward bit stream of `bits`-bit
// indices), each an index into the kind's table; 200 bf16, 201 f16, 202 f32 rows. Rows are
// whole 32-bit words (n a multiple of 32) at any address (read from the word before).
#include <metal_stdlib>
// The SIMD-groups and threads of the threadgroups that the kernels dispatched with 256
// threads are written for: 8 and 256, or fewer in the library compiled for a device that
// takes fewer threads of one of them (`metal_guard.rs`, NARROW).
#ifndef OX_SG
#define OX_SG 8
#endif
#define OX_NT (OX_SG * 32)
// The sum and the maximum of a value a SIMD-group (`r[0 .. OX_SG]`).
#if OX_SG == 8
#define OX_SUM(r) (((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7])))
#define OX_MAX(r) max(max(max(r[0], r[1]), max(r[2], r[3])), max(max(r[4], r[5]), max(r[6], r[7])))
#elif OX_SG == 4
#define OX_SUM(r) ((r[0] + r[1]) + (r[2] + r[3]))
#define OX_MAX(r) max(max(r[0], r[1]), max(r[2], r[3]))
#elif OX_SG == 2
#define OX_SUM(r) (r[0] + r[1])
#define OX_MAX(r) max(r[0], r[1])
#else
#define OX_SUM(r) (r[0])
#define OX_MAX(r) (r[0])
#endif
using namespace metal;

// 64 bits of a row of `nbits` bits from bit `bit` on, zero past its end; the row starts `boff`
// bits into the word at `w` (a row at an address that is not a multiple of 4).
inline ulong lq_rd(device const uint* w, uint boff, uint bit, uint nbits) {
    uint a = boff + bit, wi = a >> 5, sh = a & 31u, nw = (boff + nbits + 31u) >> 5;
    uint w0 = wi < nw ? w[wi] : 0u, w1 = wi + 1 < nw ? w[wi + 1] : 0u;
    ulong v = ((ulong(w1) << 32) | ulong(w0)) >> sh;
    if (sh != 0u) {
        uint w2 = wi + 2 < nw ? w[wi + 2] : 0u;
        v |= ulong(w2) << (64u - sh);
    }
    uint rem = nbits - bit;
    if (rem < 64u) v &= (ulong(1) << rem) - 1ul;
    return v;
}

// A row's address as a word-aligned pointer and the bit its first byte is at.
struct LqRow { device const uint* w; uint boff; };
inline LqRow lq_row(device const uchar* q) {
    ulong a = (ulong)q;
    return LqRow{ (device const uint*)(q - (a & 3ul)), uint(a & 3ul) * 8u };
}

inline uint lq_bits(uint k) { return k <= 4u ? k : k - 100u; }

// Bytes of a row of n weights of kind k.
inline uint lq_row_bytes(uint k, uint n) {
    if (k == 200u || k == 201u) return 2u * n;
    if (k == 202u) return 4u * n;
    return n * lq_bits(k) / 8u;
}

inline float4 lq_ld4(device const float* p) { return *(device const float4*)p; }
inline float4 lq_ld4(threadgroup const float* p) { return *(threadgroup const float4*)p; }

// One lane's part of the dot product of a row (`q`, rb bytes, n weights: table values, or raw
// values for the float kinds) with x: the groups of 8 weights g0, g0 + gs, ... (the caller sums
// the lanes).
template <typename XT, typename TT>
inline float lq_dot(uint k, device const uchar* q, uint rb, uint n, TT tab, XT x, uint g0, uint gs) {
    float acc = 0.f;
    uint ng = n / 8u;
    if (k <= 4u) {
        LqRow rw = lq_row(q);
        for (uint g = g0; g < ng; g += gs) {
            // The group's last column is the lowest window.
            ulong v = lq_rd(rw.w, rw.boff, (n - 8u - 8u * g) * k, rb * 8u);
            float4 a = lq_ld4(x + 8u * g), b = lq_ld4(x + 8u * g + 4u);
            float4 ta = float4(tab[uint(v >> (7u * k)) & 4095u], tab[uint(v >> (6u * k)) & 4095u],
                               tab[uint(v >> (5u * k)) & 4095u], tab[uint(v >> (4u * k)) & 4095u]);
            float4 tb = float4(tab[uint(v >> (3u * k)) & 4095u], tab[uint(v >> (2u * k)) & 4095u],
                               tab[uint(v >> k) & 4095u], tab[uint(v) & 4095u]);
            acc += dot(ta, a) + dot(tb, b);
        }
    } else if (k < 200u) {
        LqRow rw = lq_row(q);
        uint b = k - 100u, mask = (1u << b) - 1u;
        for (uint g = g0; g < ng; g += gs) {
            ulong v = lq_rd(rw.w, rw.boff, 8u * b * g, rb * 8u);
            float4 xa = lq_ld4(x + 8u * g), xb = lq_ld4(x + 8u * g + 4u);
            float4 ta = float4(tab[uint(v) & mask], tab[uint(v >> b) & mask], tab[uint(v >> (2u * b)) & mask],
                               tab[uint(v >> (3u * b)) & mask]);
            float4 tb = float4(tab[uint(v >> (4u * b)) & mask], tab[uint(v >> (5u * b)) & mask],
                               tab[uint(v >> (6u * b)) & mask], tab[uint(v >> (7u * b)) & mask]);
            acc += dot(ta, xa) + dot(tb, xb);
        }
    } else if (k == 200u) {
        device const ushort* r = (device const ushort*)q;
        for (uint g = g0; g < ng; g += gs) {
            float t[8];
            for (uint u = 0; u < 8u; u++) t[u] = as_type<float>(uint(r[8u * g + u]) << 16);
            acc += dot(float4(t[0], t[1], t[2], t[3]), lq_ld4(x + 8u * g)) + dot(float4(t[4], t[5], t[6], t[7]), lq_ld4(x + 8u * g + 4u));
        }
    } else if (k == 201u) {
        device const half* r = (device const half*)q;
        for (uint g = g0; g < ng; g += gs) {
            float t[8];
            for (uint u = 0; u < 8u; u++) t[u] = float(r[8u * g + u]);
            acc += dot(float4(t[0], t[1], t[2], t[3]), lq_ld4(x + 8u * g)) + dot(float4(t[4], t[5], t[6], t[7]), lq_ld4(x + 8u * g + 4u));
        }
    } else {
        device const float4* r = (device const float4*)q;
        for (uint g = g0; g < ng; g += gs) {
            acc += dot(r[2u * g], lq_ld4(x + 8u * g)) + dot(r[2u * g + 1u], lq_ld4(x + 8u * g + 4u));
        }
    }
    return acc;
}

// The normalized Sylvester Walsh-Hadamard transform's butterflies over blocks of `block` of
// v[0 .. n) (powers of two), in the CPU's order (`hadamard::fwht`, without its final scale); every
// thread calls it.
// Three of the transform's stages (bits b .. b + r - 1 of the index, r <= 3) a pass: each
// thread takes groups of 2^r values 2^b apart and does their stages in registers in the same
// ascending order (the same arithmetic as one stage a barrier, a third of the barriers).
// A fixed trip count lets the compiler keep the butterflies in registers.
template<uint R>
inline void lq_pass(threadgroup float* v, uint n, uint b, uint tid, uint nt) {
    constexpr uint m = 1u << R;
    uint lo = (1u << b) - 1u;
    for (uint gi = tid; gi < n >> R; gi += nt) {
        uint base = ((gi >> b) << (b + R)) | (gi & lo);
        float t[m];
        #pragma unroll
        for (uint j = 0; j < m; j++) t[j] = v[base + (j << b)];
        #pragma unroll
        for (uint h = 1; h < m; h *= 2u) {
            #pragma unroll
            for (uint j = 0; j < m; j++) {
                if ((j & h) == 0u) {
                    float u = t[j], w = t[j + h];
                    t[j] = u + w;
                    t[j + h] = u - w;
                }
            }
        }
        #pragma unroll
        for (uint j = 0; j < m; j++) v[base + (j << b)] = t[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
inline void lq_fwht_blocks(threadgroup float* v, uint n, uint block, uint tid, uint nt) {
    uint lb = ctz(max(block, 1u));
    uint b = 0;
    for (; b + 3u <= lb; b += 3u) lq_pass<3>(v, n, b, tid, nt);
    if (lb - b == 2u) lq_pass<2>(v, n, b, tid, nt);
    if (lb - b == 1u) lq_pass<1>(v, n, b, tid, nt);
}
inline void lq_fwht(threadgroup float* v, uint n, uint tid, uint nt) { lq_fwht_blocks(v, n, n, tid, nt); }

// ---- y = W x of a dense linear, 256 threads a threadgroup: KS SIMD-groups a row (splitting its
// groups of 8 weights), NR rows a SIMD-group, 8 NR / KS rows a threadgroup. `sc`: the row scales
// then the table (table-code kinds). Modes: 0 store, 1 add, 2 add sigmoid(gate[0]) times (a gated
// shared expert). With `has_idx`, row r's output goes to y[idx[r]] (a head bucket's rows). With
// `fold` (n_in <= 4096) the input transform of a folded weight (`hadamard::Fold::apply`: the signs,
// then the transform over blocks of `block`, times `fscale`) is computed first, in threadgroup
// memory (each threadgroup its own copy).
struct MVP { uint n_out; uint n_in; uint kind; uint mode; uint rb; uint has_idx; uint has_scale; uint ks;
             uint fold; uint block; uint has_signs; float fscale; uint lr; uint lnch; uint _p0; uint _p1; };
// The runtime LoRA update of row r, added to its product (`lr` > 0): sum_k u_k S[sc[k]] bt[k, r],
// u_k the sum of the `lnch` chunks of `lora_down`'s partial sums (u[c lr + k]).
struct LqLora { device const float* u; device const float* bt; device const uint* sc; device const float* str; };
// (Every lane of the SIMD-group calls it: lane k takes component k, lanes past lr step by 32.)
inline float lq_lora(constant MVP& p, LqLora l, uint r, uint lane) {
    float a = 0.f;
    for (uint k = lane; k < p.lr; k += 32u) {
        float uk = 0.f;
        for (uint c = 0; c < p.lnch; c++) uk += l.u[c * p.lr + k];
        a += uk * l.str[l.sc[k]] * l.bt[(ulong)k * p.n_out + r];
    }
    return simd_sum(a);
}
template <uint NR>
inline void lq_mv_body(device const uchar* w, device const float* sc, device const float* x, device float* y, constant MVP& p,
                       device const float* gate, device const uint* idx, device const float* signs, LqLora lo, uint tg, uint tid,
                       uint sg, uint lane, threadgroup float* xs, threadgroup float* red) {
    // (A row's SIMD-groups: p.ks, at most the threadgroup's.)
#if OX_SG == 8
    uint ks = p.ks, n = p.n_in;
#else
    uint ks = min(p.ks, uint(OX_SG)), n = p.n_in;
#endif
    uint rpt = uint(OX_SG) / ks * NR;
    uint r0 = tg * rpt + (sg / ks) * NR, part = sg % ks;
    float acc[NR];
    if (p.fold != 0u) {
        for (uint i = tid; i < n; i += OX_NT) {
            float a = x[i];
            xs[i] = p.has_signs != 0u ? a * signs[i] : a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lq_fwht_blocks(xs, n, p.block, tid, OX_NT);
        for (uint i = tid; i < n; i += OX_NT) xs[i] *= p.fscale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < NR; j++) {
            uint r = min(r0 + j, p.n_out - 1u);
            acc[j] = lq_dot(p.kind, w + (ulong)r * p.rb, p.rb, n, sc + p.n_out, (threadgroup const float*)xs, part * 32u + lane, 32u * ks);
        }
    } else {
        for (uint j = 0; j < NR; j++) {
            uint r = min(r0 + j, p.n_out - 1u);
            acc[j] = lq_dot(p.kind, w + (ulong)r * p.rb, p.rb, n, sc + p.n_out, x, part * 32u + lane, 32u * ks);
        }
    }
    for (uint j = 0; j < NR; j++) acc[j] = simd_sum(acc[j]);
    if (ks > 1u) {
        if (lane == 0u)
            for (uint j = 0; j < NR; j++) red[sg * NR + j] = acc[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part != 0u) return;
        for (uint j = 0; j < NR; j++) {
            float s = 0.f;
            for (uint q = 0; q < ks; q++) s += red[(sg + q) * NR + j];
            acc[j] = s;
        }
    }
    float lt[NR];
    for (uint j = 0; j < NR; j++) lt[j] = p.lr != 0u ? lq_lora(p, lo, min(r0 + j, p.n_out - 1u), lane) : 0.f;
    if (lane != 0u) return;
    for (uint j = 0; j < NR; j++) {
        uint r = r0 + j;
        if (r >= p.n_out) break;
        float d = acc[j];
        if (p.has_scale != 0u) d *= sc[r];
        if (p.lr != 0u) d += lt[j];
        uint o = p.has_idx != 0u ? idx[r] : r;
        if (p.mode == 0u) y[o] = d;
        else if (p.mode == 1u) y[o] += d;
        else if (p.mode == 2u) y[o] += d / (1.0f + exp(-gate[0]));
        else y[o] = d / (1.0f + exp(-gate[0]));
    }
}
#define LQ_MV(NAME, NR) \
kernel void NAME(device const uchar* w [[buffer(0)]], device const float* sc [[buffer(1)]], device const float* x [[buffer(2)]], \
                 device float* y [[buffer(3)]], constant MVP& p [[buffer(4)]], device const float* gate [[buffer(5)]], \
                 device const uint* idx [[buffer(6)]], device const float* signs [[buffer(7)]], \
                 device const float* lu [[buffer(8)]], device const float* lbt [[buffer(9)]], device const uint* lsc [[buffer(10)]], \
                 device const float* lstr [[buffer(11)]], \
                 uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float xs[4096]; threadgroup float red[16]; \
    lq_mv_body<NR>(w, sc, x, y, p, gate, idx, signs, LqLora{ lu, lbt, lsc, lstr }, tg, tid, sg, lane, xs, red); }
LQ_MV(lq_mv, 1)
LQ_MV(lq_mv2, 2)

// ---- lq_mv with the kind's table in threadgroup memory (`tl` values: table lookups from there
// rather than from device memory): a SIMD-group a row, NR rows a SIMD-group, 8 NR rows a
// threadgroup of 256 threads. No fused input transform, no split rows.
template <uint NR>
inline void lq_mvt_body(device const uchar* w, device const float* sc, device const float* x, device float* y, constant MVP& p,
                        device const float* gate, device const uint* idx, LqLora lo, uint tg, uint tid, uint sg, uint lane,
                        threadgroup float* tab) {
    uint tl = p.kind <= 4u ? 4096u : (p.kind < 200u ? (1u << (p.kind - 100u)) : 0u);
    for (uint i = tid; i < tl; i += OX_NT) tab[i] = sc[p.n_out + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = (tg * OX_SG + sg) * NR;
    float acc[NR];
    for (uint j = 0; j < NR; j++) {
        uint r = min(r0 + j, p.n_out - 1u);
        acc[j] = simd_sum(lq_dot(p.kind, w + (ulong)r * p.rb, p.rb, p.n_in, (threadgroup const float*)tab, x, lane, 32u));
    }
    float lt[NR];
    for (uint j = 0; j < NR; j++) lt[j] = p.lr != 0u ? lq_lora(p, lo, min(r0 + j, p.n_out - 1u), lane) : 0.f;
    if (lane != 0u) return;
    for (uint j = 0; j < NR; j++) {
        uint r = r0 + j;
        if (r >= p.n_out) break;
        float d = acc[j];
        if (p.has_scale != 0u) d *= sc[r];
        if (p.lr != 0u) d += lt[j];
        uint o = p.has_idx != 0u ? idx[r] : r;
        if (p.mode == 0u) y[o] = d;
        else if (p.mode == 1u) y[o] += d;
        else if (p.mode == 2u) y[o] += d / (1.0f + exp(-gate[0]));
        else y[o] = d / (1.0f + exp(-gate[0]));
    }
}
#define LQ_MVT(NAME, NR) \
kernel void NAME(device const uchar* w [[buffer(0)]], device const float* sc [[buffer(1)]], device const float* x [[buffer(2)]], \
                 device float* y [[buffer(3)]], constant MVP& p [[buffer(4)]], device const float* gate [[buffer(5)]], \
                 device const uint* idx [[buffer(6)]], device const float* lu [[buffer(8)]], device const float* lbt [[buffer(9)]], \
                 device const uint* lsc [[buffer(10)]], device const float* lstr [[buffer(11)]], \
                 uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float tab[4096]; \
    lq_mvt_body<NR>(w, sc, x, y, p, gate, idx, LqLora{ lu, lbt, lsc, lstr }, tg, tid, sg, lane, tab); }
LQ_MVT(lq_mvt1, 1)
LQ_MVT(lq_mvt2, 2)
LQ_MVT(lq_mvt4, 4)
LQ_MVT(lq_mvt8, 8)

// ---- A folded weight's input transform (`hadamard::Fold::apply`, no permutation): out = H (D x)
// over blocks of `block` (<= 8192) values, a threadgroup a block; `scale` = 1 / sqrt(block);
// `has_signs` 2: the signs of one block for every block (rows of tokens).
struct FP { uint n; uint block; uint has_signs; float scale; };
kernel void lq_fold(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], device const float* signs [[buffer(2)]],
                    constant FP& p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float v[8192];
    uint b0 = tg * p.block;
    for (uint i = tid; i < p.block; i += nt) {
        float a = x[b0 + i];
        v[i] = p.has_signs != 0u ? a * signs[p.has_signs == 2u ? i : b0 + i] : a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lq_fwht(v, p.block, tid, nt);
    for (uint i = tid; i < p.block; i += nt) out[b0 + i] = v[i] * p.scale;
}

// ---- Routed experts: per slot s of the layer's chosen experts (in ascending expert order), a
// descriptor per expert: per side (gate/up `g*`, down `d*`) the codes, the f16 row
// scales, the input and output signs (bits, a set bit +1; null: none), the kind, the table offset
// in `tabs`; and the routing weight. An `nvfp4r` side (kind 300: E2M1 codes low nibble first, E4M3
// scales per 16) has its block scales in `*s`, its 16 int8 block signs in `*si` (its input is the
// unrotated one, rotated per block of 16) and its tensor-wide factor (f32) at `*so`.
struct XD {
    device const uchar* gq; device const uchar* gs; device const uchar* gsi; device const uchar* gso;
    device const uchar* dq; device const uchar* ds; device const uchar* dsi; device const uchar* dso;
    uint gk; uint dk; uint gt; uint dt; float w; uint _p;
};
// All experts resident. Preserve the host's stable ascending expert order
// for the weighted sum. A malformed selection fails the step after the
// device has completed, with no out-of-bounds descriptor access.
kernel void lq_route(device const XD* all [[buffer(0)]], device const uint* sel [[buffer(1)]],
                     device XD* chosen [[buffer(2)]], constant uint2& shape [[buffer(3)]],
                     device atomic_uint* bad [[buffer(4)]], uint j [[thread_index_in_threadgroup]]) {
    uint n = shape.x, k = shape.y;
    if (j >= k) return;
    uint id = sel[j], rank = 0;
    for (uint i = 0; i < k; ++i) {
        uint other = sel[i];
        rank += uint(other < id || (other == id && i < j));
    }
    if (id >= n) atomic_store_explicit(bad, 1u, memory_order_relaxed);
    XD d = all[id < n ? id : 0u];
    d.w = as_type<float>(sel[k + j]);
    chosen[rank] = d;
}

// n_out / n_in of the stage's matrices, the slots, `add` (lq_xsum), and the transforms' scales:
// 1 / sqrt(2 inter), 1 / sqrt(inter), 1 / sqrt(h).
struct XP { uint n_out; uint n_in; uint k; uint add; float s_gu; float s_in; float s_out; uint _p; };

constant uint LQ_NV = 300u;

inline float lq_sign(device const uchar* b, uint i) { return ((b[i >> 3] >> (i & 7u)) & 1u) != 0u ? 1.f : -1.f; }
inline float lq_sign8(device const uchar* b, uint i) { return as_type<char>(b[i & 15u]) < 0 ? -1.f : 1.f; }

// E4M3 as the reference decodes it (`e4m3_table_np`: the NaN codes read as 0).
inline float lq_e4m3(uint b) {
    float s = (b & 0x80u) != 0u ? -1.f : 1.f;
    uint e = (b >> 3) & 15u, m = b & 7u;
    if (e == 15u && m == 7u) return 0.f;
    if (e == 0u) return s * (float(m) / 8.f) * 0.015625f;
    return s * (1.f + float(m) / 8.f) * exp2(float(int(e) - 7));
}
constant float LQ_E2M1[16] = { 0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f };

inline float4 lq_nv4(uint v) {
    return float4(LQ_E2M1[v & 15u], LQ_E2M1[(v >> 4) & 15u],
                  LQ_E2M1[(v >> 8) & 15u], LQ_E2M1[(v >> 12) & 15u]);
}

// The SIMD-group's dot product of an nvfp4r row (`q`: n / 2 code bytes, `bs`: n / 16 scales) with x.
inline float lq_dot_nv(device const uchar* q, device const uchar* bs, uint n, float outer, device const float* x, uint lane) {
    float acc = 0.f;
    LqRow rw = lq_row(q);
    for (uint g = lane; g < n / 8u; g += 32u) {
        uint v = uint(lq_rd(rw.w, rw.boff, 32u * g, n * 4u));
        device const float4* x4 = (device const float4*)(x + 8u * g);
        float4 a = lq_nv4(v), b = lq_nv4(v >> 16);
        acc += (dot(a, x4[0]) + dot(b, x4[1])) * (lq_e4m3(bs[g / 2u]) * outer);
    }
    return simd_sum(acc);
}

inline void lq_nv_fold(device const uchar* signs, device const float* x, device float* xn) {
    float v[16];
    for (uint i = 0; i < 16u; i++) v[i] = x[i] * lq_sign8(signs, i);
    for (uint hh = 1; hh < 16u; hh *= 2u)
        for (uint i = 0; i < 8u; i++) {
            uint a = (i / hh) * 2u * hh + i % hh;
            float u = v[a], w = v[a + hh];
            v[a] = u + w;
            v[a + hh] = u - w;
        }
    for (uint i = 0; i < 16u; i++) xn[i] = v[i] * 0.25f;
}

// The gate/up inputs of the slots whose gate/up side is nvfp4r: x rotated per block of 16 with the
// side's signs, into xn[s] (others: nothing). Grid (h / 16 / 64, k), 64 threads: a thread a block.
kernel void lq_xnv(device const XD* xt [[buffer(0)]], device const float* x [[buffer(1)]], device float* xn [[buffer(2)]],
                   constant XP& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint s = tg.y, b = tg.x * 64u + tid, h = p.n_in;
    device const XD& e = xt[s];
    if (e.gk != LQ_NV || b >= h / 16u) return;
    lq_nv_fold(e.gsi, x + 16u * b, xn + s * h + 16u * b);
}

// A prompt can use the same token with several experts and different
// block signs. Write one rotated row per (expert, token) pair.
kernel void lq_pnv_fold(device const XD* xt [[buffer(0)]], device const float* x [[buffer(1)]], device float* xn [[buffer(2)]],
                        constant XP& p [[buffer(3)]], device const uint* ptok [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint s = tg.y, b = tg.x * 64u + tid, h = p.n_in;
    device const XD& e = xt[s];
    if (e.gk != LQ_NV || b >= h / 16u) return;
    lq_nv_fold(e.gsi, x + (ulong)ptok[s] * h + 16u * b, xn + (ulong)s * h + 16u * b);
}

// A float / half at any address (the parts of an expert's entry need not be aligned).
inline float lq_f32u(device const uchar* b) { return as_type<float>(uint(b[0]) | uint(b[1]) << 8 | uint(b[2]) << 16 | uint(b[3]) << 24); }
inline float lq_f16u(device const uchar* b) { return float(as_type<half>(ushort(uint(b[0]) | uint(b[1]) << 8))); }

// One side's rows of slot s for the expert kernels: 256 threads, LQ_XR rows a SIMD-group, 8 LQ_XR
// rows a threadgroup, the side's table in threadgroup memory. out[s, r] = scale_r * (row r . x[s]).
constant uint LQ_XR = 4u;
inline void lq_xrows(uint k, device const uchar* q, device const uchar* scl, device const uchar* nvs, device const float* tab,
                     device const float* x, device float* out, uint n_out, uint n_in, uint s, uint tgx, uint tid, uint sg, uint lane,
                     threadgroup float* tt) {
    uint tl = k <= 4u ? 4096u : (k < 200u ? (1u << (k - 100u)) : 0u);
    for (uint i = tid; i < tl; i += OX_NT) tt[i] = tab[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = (tgx * OX_SG + sg) * LQ_XR;
    for (uint j = 0; j < LQ_XR; j++) {
        uint r = r0 + j;
        if (r >= n_out) break;
        float d;
        if (k == LQ_NV) {
            d = lq_dot_nv(q + (ulong)r * (n_in / 2u), scl + (ulong)r * (n_in / 16u), n_in, lq_f32u(nvs), x, lane);
        } else {
            uint rb = lq_row_bytes(k, n_in);
            d = simd_sum(lq_dot(k, q + (ulong)r * rb, rb, n_in, (threadgroup const float*)tt, x, lane, 32u)) * lq_f16u(scl + 2ul * r);
        }
        if (lane == 0u) out[s * n_out + r] = d;
    }
}

// g[s] = the gate/up rows of slot s over x (the shared rotated input, or xn[s] for an nvfp4r
// side): grid (2 inter / (8 LQ_XR), k), 256 threads.
kernel void lq_xgu(device const XD* xt [[buffer(0)]], device const float* tabs [[buffer(1)]], device const float* x [[buffer(2)]],
                   device float* g [[buffer(3)]], constant XP& p [[buffer(4)]], device const float* xn [[buffer(5)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tt[4096];
    uint s = tg.y;
    device const XD& e = xt[s];
    lq_xrows(e.gk, e.gq, e.gs, e.gso, tabs + e.gt, e.gk == LQ_NV ? xn + s * p.n_in : x, g, p.n_out, p.n_in, s, tg.x, tid, sg, lane, tt);
}

// Per slot (a threadgroup each): the gate/up output transform (`Fold::unfold`: H then the signs),
// silu(gate) * up, then the down projection's input transform (`Fold::apply`; an nvfp4r down
// side's: per block of 16 with its signs): a[s] (inter values). p.n_out = inter (2 inter <= 2048).
kernel void lq_xmid(device const XD* xt [[buffer(0)]], device const float* g [[buffer(1)]], device float* a [[buffer(2)]],
                    constant XP& p [[buffer(3)]], uint s [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint nt [[threads_per_threadgroup]]) {
    threadgroup float v[2048];
    threadgroup float w[1024];
    uint mi = p.n_out, m = 2u * mi;
    device const XD& e = xt[s];
    for (uint i = tid; i < m; i += nt) v[i] = g[s * m + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e.gk != LQ_NV && e.gso != nullptr) {
        lq_fwht(v, m, tid, nt);
        for (uint i = tid; i < m; i += nt) v[i] = v[i] * p.s_gu * lq_sign(e.gso, i);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool nv = e.dk == LQ_NV;
    for (uint i = tid; i < mi; i += nt) {
        float gv = v[i];
        float t = gv / (1.0f + exp(-gv)) * v[mi + i];
        w[i] = t * (nv ? lq_sign8(e.dsi, i) : lq_sign(e.dsi, i));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // (The butterflies of blocks of 16 only, for an nvfp4r side.)
    if (!nv) {
        lq_fwht(w, mi, tid, nt);
    } else {
        for (uint hh = 1; hh < 16u; hh *= 2u) {
            for (uint i = tid; i < mi / 2u; i += nt) {
                uint b = (i / 8u) * 16u, j = i % 8u;
                uint c = b + (j / hh) * 2u * hh + j % hh;
                float u = w[c], x = w[c + hh];
                w[c] = u + x;
                w[c + hh] = u - x;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    float sc = nv ? 0.25f : p.s_in;
    for (uint i = tid; i < mi; i += nt) a[s * mi + i] = w[i] * sc;
}

// d[s] = the down rows of slot s over a[s]: grid (h / (8 LQ_XR), k), 256 threads.
kernel void lq_xdn(device const XD* xt [[buffer(0)]], device const float* tabs [[buffer(1)]], device const float* a [[buffer(2)]],
                   device float* d [[buffer(3)]], constant XP& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tt[4096];
    uint s = tg.y;
    device const XD& e = xt[s];
    lq_xrows(e.dk, e.dq, e.ds, e.dso, tabs + e.dt, a + s * p.n_in, d, p.n_out, p.n_in, s, tg.x, tid, sg, lane, tt);
}

// Per slot: the down output transform (H then the signs) of d[s] in place (h <= 4096 values).
kernel void lq_xunf(device const XD* xt [[buffer(0)]], device float* d [[buffer(1)]], constant XP& p [[buffer(2)]],
                    uint s [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint nt [[threads_per_threadgroup]]) {
    threadgroup float v[4096];
    device const XD& e = xt[s];
    if (e.dk == LQ_NV || e.dso == nullptr) return;
    uint h = p.n_out;
    device float* ds = d + s * h;
    for (uint i = tid; i < h; i += nt) v[i] = ds[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lq_fwht(v, h, tid, nt);
    for (uint i = tid; i < h; i += nt) ds[i] = v[i] * p.s_out * lq_sign(e.dso, i);
}

// y = (y +) sum over the slots in order of w_s d[s]: p.n_out = h.
kernel void lq_xsum(device const XD* xt [[buffer(0)]], device const float* d [[buffer(1)]], device float* y [[buffer(2)]],
                    constant XP& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    uint h = p.n_out;
    if (i >= h) return;
    float acc = p.add != 0u ? y[i] : 0.f;
    for (uint s = 0; s < p.k; s++) acc += xt[s].w * d[s * h + i];
    y[i] = acc;
}

// ---- Qwen4's hyper-connection read, fused (see lamq_metal.rs `hc_a` / `hc_b`).
// lq_hca, one threadgroup of 1024 threads over the hc streams of h (hc h <= 8192 values, E = hc h /
// 1024 a thread): with `post`, the write of the layer before (`x[s h + i] += y[i] 2 sigmoid(inj[s] /
// hc)`, written back); the per-stream RMSNorms (`xn`, written: the inject and the up projection's
// read take it), then the down projection's input transform (signs, the transform over all hc h
// values, times `fscale`) into `xf`.
struct HCA { uint h; uint hc; uint post; float eps; float fscale; uint block; uint _p1; uint _p2; };
kernel void lq_hca(device float* xw [[buffer(0)]], device const float* y [[buffer(1)]], device const float* inj [[buffer(2)]],
                   device const float* w [[buffer(3)]], device const float* signs [[buffer(4)]], device float* xn [[buffer(5)]],
                   device float* xf [[buffer(6)]], constant HCA& p [[buffer(7)]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                   uint nt [[threads_per_threadgroup]]) {
    threadgroup float v[8192];
    if (nt != 1024u) {
        // A device that takes fewer threads of this kernel: `nt` of them (a multiple of 32),
        // thread t the values t, t + nt, ... of every stream (hc <= 8), each stream's sum over
        // the SIMD-groups in their order (another order than the 1024 threads': within
        // rounding), the values read back from `xw` where the 1024 hold theirs.
        const uint n = p.h * p.hc, nsg = nt / 32u;
        float ss[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        for (uint i = tid; i < n; i += nt) {
            uint s = i / p.h;
            float a = xw[i];
            if (p.post != 0u) {
                a += y[i - s * p.h] * (2.0f / (1.0f + precise::exp(-inj[s] * (1.0f / float(p.hc)))));
                xw[i] = a;
            }
            ss[s] += a * a;
        }
        for (uint s = 0; s < p.hc; s++) {
            float t = simd_sum(ss[s]);
            if (lane == 0u) v[sg * 8u + s] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k[8];
        for (uint s = 0; s < p.hc; s++) {
            float tot = 0.f;
            for (uint q = 0; q < nsg; q++) tot += v[q * 8u + s];
            k[s] = rsqrt(tot / float(p.h) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n; i += nt) {
            float a = xw[i] * k[i / p.h] * w[i];
            xn[i] = a;
            v[i] = a * signs[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lq_fwht_blocks(v, n, p.block, tid, nt);
        for (uint i = tid; i < n; i += nt) xf[i] = v[i] * p.fscale;
        return;
    }
    const uint n = p.h * p.hc, na = min(1024u, n), e = n / na;
    const bool on = tid < na;
    const uint i0 = on ? tid * e : 0u, s = i0 / p.h;
    float x[8];
    float ss = 0.f;
    float g = p.post != 0u ? 2.0f / (1.0f + precise::exp(-inj[s] * (1.0f / float(p.hc)))) : 0.f;
    for (uint j = 0; j < (on ? e : 0u); j++) {
        float a = xw[i0 + j];
        if (p.post != 0u) {
            a += y[(i0 + j) - s * p.h] * g;
            xw[i0 + j] = a;
        }
        x[j] = a;
        ss += a * a;
    }
    ss = simd_sum(ss);
    if (lane == 0u) v[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // (A stream is h / e threads: h / e / 32 SIMD-groups.)
    uint per = p.h / e / 32u;
    float tot = 0.f;
    for (uint q = 0; q < per; q++) tot += v[s * per + q];
    float k = rsqrt(tot / float(p.h) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < (on ? e : 0u); j++) {
        float a = x[j] * k * w[i0 + j];
        xn[i0 + j] = a;
        v[i0 + j] = a * signs[i0 + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lq_fwht_blocks(v, n, p.block, tid, 1024u);
    for (uint j = 0; j < (on ? e : 0u); j++) xf[i0 + j] = v[i0 + j] * p.fscale;
}

// lq_hcb: the rest of the read after the down projection (`lo`, lr values): silu(lo / hc), the up
// projection's input transform (signs, blocks of `block`, times `fscale`; each threadgroup its own
// copy), the up projection's rows s h + i of every stream s for output i (one output a SIMD-group,
// 8 a threadgroup), then out[i] = (1 / hc) sum_s sigmoid(g_s) xn[s h + i] (`dec_ew` mode 4's
// arithmetic). `sc`: the up projection's row scales then table (table-code kinds).
struct HCB { uint h; uint hc; uint lr; uint kind; uint rb; uint has_scale; uint block; uint has_signs; float fscale; float act;
             uint _p0; uint _p1; };
kernel void lq_hcb(device const uchar* wq [[buffer(0)]], device const float* sc [[buffer(1)]], device const float* lo [[buffer(2)]],
                   device const float* xn [[buffer(3)]], device float* out [[buffer(4)]], device const float* signs [[buffer(5)]],
                   constant HCB& p [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[1024];
    threadgroup float tab[4096];
    uint tl = p.kind <= 4u ? 4096u : (p.kind < 200u ? (1u << (p.kind - 100u)) : 0u);
    uint n_out = p.h * p.hc;
    for (uint i = tid; i < tl; i += OX_NT) tab[i] = sc[n_out + i];
    for (uint i = tid; i < p.lr; i += OX_NT) {
        float u = lo[i] * p.act;
        float a = u / (1.0f + precise::exp(-u));
        xs[i] = p.has_signs != 0u ? a * signs[i] : a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lq_fwht_blocks(xs, p.lr, p.block, tid, OX_NT);
    for (uint i = tid; i < p.lr; i += OX_NT) xs[i] *= p.fscale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint i = tg * OX_SG + sg;
    if (i >= p.h) return;
    float acc = 0.f;
    for (uint s = 0; s < p.hc; s++) {
        uint r = s * p.h + i;
        float d = simd_sum(lq_dot(p.kind, wq + (ulong)r * p.rb, p.rb, p.lr, (threadgroup const float*)tab, (threadgroup const float*)xs, lane, 32u));
        if (p.has_scale != 0u) d *= sc[r];
        acc += xn[s * p.h + i] / (1.0f + precise::exp(-d));
    }
    if (lane == 0u) out[i] = acc * (1.0f / float(p.hc));
}

// lq_hca in two stages for hc h > 1024 (the transform over all hc h values): lq_hca1, a threadgroup
// of 1024 threads a block of 1024 values (stream s = the block's): the write of the layer before
// (`post`) on the fly (xw is written by lq_hca2: another threadgroup reads this block's stream
// too), the stream's RMSNorm (xn, written), the signs and the transform's stages within the block
// (bits 0-9) into xf; lq_hca2, a thread a position i of the blocks: the stages across the blocks
// (bits 10 and up) of the values i + 1024 b, times `fscale`, in place, and the write of xw.
kernel void lq_hca1(device const float* xw [[buffer(0)]], device const float* y [[buffer(1)]], device const float* inj [[buffer(2)]],
                    device const float* w [[buffer(3)]], device const float* signs [[buffer(4)]], device float* xn [[buffer(5)]],
                    device float* xf [[buffer(6)]], constant HCA& p [[buffer(7)]], uint b [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float v[1024];
    threadgroup float red[32];
    // (1024 threads, a value of the block each; or the multiple of 32 a device takes of this
    // kernel, thread t the values t, t + nt, ...: the stream's sum then in another order.)
    const uint s = (b * 1024u) / p.h, s0 = s * p.h;
    float g = p.post != 0u ? 2.0f / (1.0f + precise::exp(-inj[s] * (1.0f / float(p.hc)))) : 0.f;
    // The stream's sum of squares (its h values, h / 1024 a thread).
    float ss = 0.f;
    for (uint j = tid; j < p.h; j += nt) {
        float a = xw[s0 + j];
        if (p.post != 0u) a += y[j] * g;
        ss += a * a;
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    for (uint q = 0; q < nt / 32u; q++) tot += red[q];
    float k = rsqrt(tot / float(p.h) + p.eps);
    for (uint e = tid; e < 1024u; e += nt) {
        const uint i = b * 1024u + e;
        float a = xw[i];
        if (p.post != 0u) a += y[i - s0] * g;
        float o = a * k * w[i];
        xn[i] = o;
        v[e] = o * signs[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lq_fwht_blocks(v, 1024u, min(p.block, 1024u), tid, nt);
    for (uint e = tid; e < 1024u; e += nt) xf[b * 1024u + e] = v[e];
}
kernel void lq_hca2(device float* xw [[buffer(0)]], device const float* y [[buffer(1)]], device const float* inj [[buffer(2)]],
                    device float* xf [[buffer(6)]], constant HCA& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    const uint n = p.h * p.hc, nb = n / 1024u, bb = p.block / 1024u;
    if (i >= 1024u) return;
    float t[8];
    for (uint b = 0; b < nb; b++) t[b] = xf[b * 1024u + i];
    for (uint h = 1; h < bb; h *= 2u)
        for (uint b = 0; b < nb; b++)
            if ((b & h) == 0u) {
                float u = t[b], q = t[b + h];
                t[b] = u + q;
                t[b + h] = u - q;
            }
    for (uint b = 0; b < nb; b++) xf[b * 1024u + i] = t[b] * p.fscale;
    if (p.post != 0u) {
        for (uint b = 0; b < nb; b++) {
            uint e = b * 1024u + i, s = e / p.h;
            float g = 2.0f / (1.0f + precise::exp(-inj[s] * (1.0f / float(p.hc))));
            xw[e] += y[e - s * p.h] * g;
        }
    }
}

// ---- The routed experts of a prompt pass (lamq_metal.rs `experts_prompt`): the (expert, token)
// pairs of a layer grouped by expert, a descriptor per pair (the expert's, `XD`).
// The 8 table values (no scale) of group g of a row of kind k (a table-code kind).
template <typename TT>
inline void lq_dec8(uint k, LqRow rw, uint rb, uint n, TT tab, uint g, thread float* w) {
    if (k <= 4u) {
        ulong v = lq_rd(rw.w, rw.boff, (n - 8u - 8u * g) * k, rb * 8u);
        for (uint u = 0; u < 8u; u++) w[u] = tab[uint(v >> ((7u - u) * k)) & 4095u];
    } else {
        uint b = k - 100u, mask = (1u << b) - 1u;
        ulong v = lq_rd(rw.w, rw.boff, 8u * b * g, rb * 8u);
        for (uint u = 0; u < 8u; u++) w[u] = tab[uint(v >> (b * u)) & mask];
    }
}

// out[p, r] = scale_r * (row r of side `side` (0 gate/up, 1 down) of pair p's expert . x of pair
// p) for the pairs of a tile (up to 8 consecutive pairs of one expert: `tiles` holds the first
// pair and the count): each row's codes decoded once for the tile's pairs. x of pair p: row
// `ptok[p]` of x (by_pair 0) or row p (1). Grid (n_out / 32, tiles), 256 threads, 4 rows a
// SIMD-group; the expert's table in threadgroup memory. Table-code kinds only.
struct PG { uint n_out; uint n_in; uint side; uint by_pair; };
kernel void lq_pgemm(device const XD* xd [[buffer(0)]], device const float* tabs [[buffer(1)]], device const float* x [[buffer(2)]],
                     device float* out [[buffer(3)]], constant PG& p [[buffer(4)]], device const uint* tiles [[buffer(5)]],
                     device const uint* ptok [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tt[4096];
    const uint p0 = tiles[2 * tg.y], cnt = tiles[2 * tg.y + 1];
    device const XD& e = xd[p0];
    const uint k = p.side == 0u ? e.gk : e.dk;
    if (k == LQ_NV) return;
    device const uchar* q = p.side == 0u ? e.gq : e.dq;
    device const uchar* scl = p.side == 0u ? e.gs : e.ds;
    device const float* tab = tabs + (p.side == 0u ? e.gt : e.dt);
    uint tl = k <= 4u ? 4096u : (1u << (k - 100u));
    for (uint i = tid; i < tl; i += OX_NT) tt[i] = tab[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = p.n_in, rb = lq_row_bytes(k, n);
    device const float* xs[8];
    for (uint c = 0; c < 8u; c++) {
        uint pc = p0 + min(c, cnt - 1u);
        xs[c] = x + (ulong)(p.by_pair != 0u ? pc : ptok[pc]) * n;
    }
    for (uint j = 0; j < 4u; j++) {
        uint r = (tg.x * OX_SG + sg) * 4u + j;
        if (r >= p.n_out) break;
        LqRow rw = lq_row(q + (ulong)r * rb);
        float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        for (uint g = lane; g < n / 8u; g += 32u) {
            float w[8];
            lq_dec8(k, rw, rb, n, (threadgroup const float*)tt, g, w);
            float4 wa = float4(w[0], w[1], w[2], w[3]), wb = float4(w[4], w[5], w[6], w[7]);
            for (uint c = 0; c < 8u; c++) {
                if (c >= cnt) break;
                acc[c] += dot(wa, lq_ld4(xs[c] + 8u * g)) + dot(wb, lq_ld4(xs[c] + 8u * g + 4u));
            }
        }
        float s = lq_f16u(scl + 2ul * r);
        for (uint c = 0; c < 8u; c++) {
            float d = simd_sum(acc[c]);
            if (lane == 0u && c < cnt) out[(ulong)(p0 + c) * p.n_out + r] = d * s;
        }
    }
}

// Both nvfp4r projections read rotated inputs by pair. One decode
// serves up to eight tokens. Scale each group of eight as in lq_dot_nv.
kernel void lq_pnv(device const XD* xd [[buffer(0)]], device const float* x [[buffer(1)]], device float* out [[buffer(2)]],
                   constant PG& p [[buffer(3)]], device const uint* tiles [[buffer(4)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    const uint p0 = tiles[2 * tg.y], cnt = tiles[2 * tg.y + 1];
    device const XD& e = xd[p0];
    if ((p.side == 0u ? e.gk : e.dk) != LQ_NV) return;
    device const uchar* q = p.side == 0u ? e.gq : e.dq;
    device const uchar* scl = p.side == 0u ? e.gs : e.ds;
    float outer = lq_f32u(p.side == 0u ? e.gso : e.dso);
    const uint n = p.n_in;
    for (uint j = 0; j < 4u; j++) {
        uint r = (tg.x * OX_SG + sg) * 4u + j;
        if (r >= p.n_out) break;
        LqRow rw = lq_row(q + (ulong)r * (n / 2u));
        device const uchar* bs = scl + (ulong)r * (n / 16u);
        float acc[8] = {};
        for (uint g = lane; g < n / 8u; g += 32u) {
            uint v = uint(lq_rd(rw.w, rw.boff, 32u * g, n * 4u));
            float4 a = lq_nv4(v), b = lq_nv4(v >> 16);
            float scale = lq_e4m3(bs[g / 2u]) * outer;
            for (uint c = 0; c < 8u; c++) {
                if (c >= cnt) break;
                device const float* t = x + (ulong)(p0 + c) * n + 8u * g;
                acc[c] += (dot(a, lq_ld4(t)) + dot(b, lq_ld4(t + 4u))) * scale;
            }
        }
        for (uint c = 0; c < 8u; c++) {
            float d = simd_sum(acc[c]);
            if (lane == 0u && c < cnt) out[(ulong)(p0 + c) * p.n_out + r] = d;
        }
    }
}

// y[t] += sum over token t's pairs (`tp`: k pair indices, in ascending expert order, then their k
// routing weights) of w d[pair] (`h` values a row): grid (h / 256, tokens).
struct PC { uint h; uint k; uint _p0; uint _p1; };
kernel void lq_pcomb(device const float* d [[buffer(0)]], device float* y [[buffer(1)]], device const uint* tp [[buffer(2)]],
                     constant PC& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x, t = gid.y;
    if (i >= p.h) return;
    device const uint* l = tp + (ulong)t * 2u * p.k;
    float acc = y[(ulong)t * p.h + i];
    for (uint j = 0; j < p.k; j++) {
        uint pr = l[j];
        if (pr == 0xffffffffu) continue;
        acc += as_type<float>(l[p.k + j]) * d[(ulong)pr * p.h + i];
    }
    y[(ulong)t * p.h + i] = acc;
}
