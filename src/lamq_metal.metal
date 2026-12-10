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
inline void lq_fwht_blocks(threadgroup float* v, uint n, uint block, uint tid, uint nt) {
    for (uint h = 1; h < block; h *= 2u) {
        for (uint i = tid; i < n / 2u; i += nt) {
            uint a = (i / h) * 2u * h + i % h;
            float u = v[a], w = v[a + h];
            v[a] = u + w;
            v[a + h] = u - w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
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
             uint fold; uint block; uint has_signs; float fscale; };
template <uint NR>
inline void lq_mv_body(device const uchar* w, device const float* sc, device const float* x, device float* y, constant MVP& p,
                       device const float* gate, device const uint* idx, device const float* signs, uint tg, uint tid, uint sg,
                       uint lane, threadgroup float* xs, threadgroup float* red) {
    uint ks = p.ks, n = p.n_in;
    uint rpt = 8u / ks * NR;
    uint r0 = tg * rpt + (sg / ks) * NR, part = sg % ks;
    float acc[NR];
    if (p.fold != 0u) {
        for (uint i = tid; i < n; i += 256u) {
            float a = x[i];
            xs[i] = p.has_signs != 0u ? a * signs[i] : a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lq_fwht_blocks(xs, n, p.block, tid, 256u);
        for (uint i = tid; i < n; i += 256u) xs[i] *= p.fscale;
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
    if (lane != 0u) return;
    for (uint j = 0; j < NR; j++) {
        uint r = r0 + j;
        if (r >= p.n_out) break;
        float d = acc[j];
        if (p.has_scale != 0u) d *= sc[r];
        uint o = p.has_idx != 0u ? idx[r] : r;
        if (p.mode == 0u) y[o] = d;
        else if (p.mode == 1u) y[o] += d;
        else y[o] += d / (1.0f + exp(-gate[0]));
    }
}
#define LQ_MV(NAME, NR) \
kernel void NAME(device const uchar* w [[buffer(0)]], device const float* sc [[buffer(1)]], device const float* x [[buffer(2)]], \
                 device float* y [[buffer(3)]], constant MVP& p [[buffer(4)]], device const float* gate [[buffer(5)]], \
                 device const uint* idx [[buffer(6)]], device const float* signs [[buffer(7)]], \
                 uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float xs[4096]; threadgroup float red[16]; \
    lq_mv_body<NR>(w, sc, x, y, p, gate, idx, signs, tg, tid, sg, lane, xs, red); }
LQ_MV(lq_mv, 1)
LQ_MV(lq_mv2, 2)

// ---- lq_mv with the kind's table in threadgroup memory (`tl` values: table lookups from there
// rather than from device memory): a SIMD-group a row, NR rows a SIMD-group, 8 NR rows a
// threadgroup of 256 threads. No fused input transform, no split rows.
template <uint NR>
inline void lq_mvt_body(device const uchar* w, device const float* sc, device const float* x, device float* y, constant MVP& p,
                        device const float* gate, device const uint* idx, uint tg, uint tid, uint sg, uint lane,
                        threadgroup float* tab) {
    uint tl = p.kind <= 4u ? 4096u : (p.kind < 200u ? (1u << (p.kind - 100u)) : 0u);
    for (uint i = tid; i < tl; i += 256u) tab[i] = sc[p.n_out + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = (tg * 8u + sg) * NR;
    float acc[NR];
    for (uint j = 0; j < NR; j++) {
        uint r = min(r0 + j, p.n_out - 1u);
        acc[j] = simd_sum(lq_dot(p.kind, w + (ulong)r * p.rb, p.rb, p.n_in, (threadgroup const float*)tab, x, lane, 32u));
    }
    if (lane != 0u) return;
    for (uint j = 0; j < NR; j++) {
        uint r = r0 + j;
        if (r >= p.n_out) break;
        float d = acc[j];
        if (p.has_scale != 0u) d *= sc[r];
        uint o = p.has_idx != 0u ? idx[r] : r;
        if (p.mode == 0u) y[o] = d;
        else if (p.mode == 1u) y[o] += d;
        else y[o] += d / (1.0f + exp(-gate[0]));
    }
}
#define LQ_MVT(NAME, NR) \
kernel void NAME(device const uchar* w [[buffer(0)]], device const float* sc [[buffer(1)]], device const float* x [[buffer(2)]], \
                 device float* y [[buffer(3)]], constant MVP& p [[buffer(4)]], device const float* gate [[buffer(5)]], \
                 device const uint* idx [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float tab[4096]; \
    lq_mvt_body<NR>(w, sc, x, y, p, gate, idx, tg, tid, sg, lane, tab); }
LQ_MVT(lq_mvt1, 1)
LQ_MVT(lq_mvt2, 2)
LQ_MVT(lq_mvt4, 4)
LQ_MVT(lq_mvt8, 8)

// ---- A folded weight's input transform (`hadamard::Fold::apply`, no permutation): out = H (D x)
// over blocks of `block` (<= 8192) values, a threadgroup a block; `scale` = 1 / sqrt(block).
struct FP { uint n; uint block; uint has_signs; float scale; };
kernel void lq_fold(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], device const float* signs [[buffer(2)]],
                    constant FP& p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float v[8192];
    uint b0 = tg * p.block;
    for (uint i = tid; i < p.block; i += nt) {
        float a = x[b0 + i];
        v[i] = p.has_signs != 0u ? a * signs[b0 + i] : a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lq_fwht(v, p.block, tid, nt);
    for (uint i = tid; i < p.block; i += nt) out[b0 + i] = v[i] * p.scale;
}

// ---- Routed experts: per slot s of the layer's chosen experts (in ascending expert order), a
// descriptor written by the host: per side (gate/up `g*`, down `d*`) the codes, the f16 row
// scales, the input and output signs (bits, a set bit +1; null: none), the kind, the table offset
// in `tabs`; and the routing weight. An `nvfp4r` side (kind 300: E2M1 codes low nibble first, E4M3
// scales per 16) has its block scales in `*s`, its 16 int8 block signs in `*si` (its input is the
// unrotated one, rotated per block of 16) and its tensor-wide factor (f32) at `*so`.
struct XD {
    device const uchar* gq; device const uchar* gs; device const uchar* gsi; device const uchar* gso;
    device const uchar* dq; device const uchar* ds; device const uchar* dsi; device const uchar* dso;
    uint gk; uint dk; uint gt; uint dt; float w; uint _p;
};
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

// The SIMD-group's dot product of an nvfp4r row (`q`: n / 2 code bytes, `bs`: n / 16 scales) with x.
inline float lq_dot_nv(device const uchar* q, device const uchar* bs, uint n, float outer, device const float* x, uint lane) {
    float acc = 0.f;
    LqRow rw = lq_row(q);
    for (uint g = lane; g < n / 8u; g += 32u) {
        uint v = uint(lq_rd(rw.w, rw.boff, 32u * g, n * 4u));
        device const float4* x4 = (device const float4*)(x + 8u * g);
        float4 a = float4(LQ_E2M1[v & 15u], LQ_E2M1[(v >> 4) & 15u], LQ_E2M1[(v >> 8) & 15u], LQ_E2M1[(v >> 12) & 15u]);
        float4 b = float4(LQ_E2M1[(v >> 16) & 15u], LQ_E2M1[(v >> 20) & 15u], LQ_E2M1[(v >> 24) & 15u], LQ_E2M1[v >> 28]);
        acc += (dot(a, x4[0]) + dot(b, x4[1])) * (lq_e4m3(bs[g / 2u]) * outer);
    }
    return simd_sum(acc);
}

// The gate/up inputs of the slots whose gate/up side is nvfp4r: x rotated per block of 16 with the
// side's signs, into xn[s] (others: nothing). Grid (h / 16 / 64, k), 64 threads: a thread a block.
kernel void lq_xnv(device const XD* xt [[buffer(0)]], device const float* x [[buffer(1)]], device float* xn [[buffer(2)]],
                   constant XP& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint s = tg.y, b = tg.x * 64u + tid, h = p.n_in;
    device const XD& e = xt[s];
    if (e.gk != LQ_NV || b >= h / 16u) return;
    float v[16];
    for (uint i = 0; i < 16u; i++) v[i] = x[16u * b + i] * lq_sign8(e.gsi, i);
    for (uint hh = 1; hh < 16u; hh *= 2u)
        for (uint i = 0; i < 8u; i++) {
            uint a = (i / hh) * 2u * hh + i % hh;
            float u = v[a], w = v[a + hh];
            v[a] = u + w;
            v[a + hh] = u - w;
        }
    for (uint i = 0; i < 16u; i++) xn[s * h + 16u * b + i] = v[i] * 0.25f;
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
    for (uint i = tid; i < tl; i += 256u) tt[i] = tab[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = (tgx * 8u + sg) * LQ_XR;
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
