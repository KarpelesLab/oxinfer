// Mistral 5 steps on Metal (metal_mistral5.rs): what a step computes between its matrix
// products (those run on the decode matvec kernels of metal_decode.metal). f32 throughout, the
// transcendental functions the precise ones. Every kernel either takes its element from the
// thread's position in the grid (any threadgroup size computes the same) or runs in
// threadgroups of one SIMD-group (32 threads, which every pipeline takes), and every output
// row is computed from its own input row alone: a token's values do not depend on the rows
// beside it.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// The kernels that norm a row share one layout: 1024 "places" a row, place v holding the
// elements v, v + 1024, ...; 32 places a SIMD-group's lanes (the squares of a group's places
// added by `simd_sum`), and the 32 sums added in order. A threadgroup of fewer than 32
// SIMD-groups gives each several groups of places in turn: the same values with any size of
// threadgroup (a multiple of 32 threads), and a thread reads few elements one after the other.
#define M5_PLACES 1024

// ---- The read of the residual streams: out = rms_norm(sum_s w[s] x[s]) * norm, a row of `h`
// from `ns` streams of `h`. One threadgroup a row (grid (1, rows)).
struct M5Read { uint h; uint ns; uint xs; uint os; float eps; uint _p0; uint _p1; uint _p2; };
kernel void m5_read(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device const float* norm [[buffer(2)]],
                    device float* out [[buffer(3)]], constant M5Read& p [[buffer(4)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint2 nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp contract(off)
    threadgroup float part[32];
    const uint G = nt.x / 32;
    device const float* xr = x + (ulong)tg.y * p.xs;
    device float* o = out + (ulong)tg.y * p.os;
    float ws[8];
    for (uint s = 0; s < 8; s++) ws[s] = s < p.ns ? w[s] : 0.f;
    for (uint g = sg; g < 32; g += G) {
        float ss = 0.f;
        for (uint i = g * 32 + lane; i < p.h; i += M5_PLACES) {
            float v = 0.f;
            for (uint s = 0; s < p.ns; s++) v += ws[s] * xr[s * p.h + i];
            o[i] = v;
            ss += v * v;
        }
        ss = simd_sum(ss);
        if (lane == 0) part[g] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    for (uint g = 0; g < 32; g++) tot += part[g];
    float r = 1.0f / precise::sqrt(tot / float(p.h) + p.eps);
    for (uint g = sg; g < 32; g += G)
        for (uint i = g * 32 + lane; i < p.h; i += M5_PLACES) o[i] = o[i] * (r * norm[i]);
}

// ---- A write back and the reads after it as one kernel: xo[s] = keep[s] xi[s] + write[s]
// (y + y2), then for each of `nr` (1 or 2) reads out_g = rms_norm(sum_s w_g[s] xo[s]) *
// norm_g (m5_read's arithmetic). `c` holds keep, write, then each read's weights (`ns` each).
// A threadgroup a row and read (grid (nr, rows)); the first read's stores xo.
struct M5Wr { uint h; uint ns; uint xs; uint ys; uint has2; uint y2s; uint os0; uint os1; float eps; uint _p0; uint _p1; uint _p2; };
kernel void m5_wr(device const float* xi [[buffer(0)]], device const float* y [[buffer(1)]], device const float* y2 [[buffer(2)]],
                  device const float* c [[buffer(3)]], device float* xo [[buffer(4)]], device const float* norm0 [[buffer(5)]],
                  device float* out0 [[buffer(6)]], device const float* norm1 [[buffer(7)]], device float* out1 [[buffer(8)]],
                  constant M5Wr& p [[buffer(9)]], uint2 tg [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint2 nt [[threads_per_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp contract(off)
    threadgroup float part[32];
    const uint G = nt.x / 32;
    const ulong row = tg.y;
    const bool first = tg.x == 0;
    device const float* norm = first ? norm0 : norm1;
    device float* o = first ? out0 + row * p.os0 : out1 + row * p.os1;
    float ws[8], kp[8], wt[8];
    for (uint s = 0; s < 8; s++) {
        bool ok = s < p.ns;
        kp[s] = ok ? c[s] : 0.f;
        wt[s] = ok ? c[p.ns + s] : 0.f;
        ws[s] = ok ? c[(2 + tg.x) * p.ns + s] : 0.f;
    }
    for (uint g = sg; g < 32; g += G) {
        float ss = 0.f;
        for (uint i = g * 32 + lane; i < p.h; i += M5_PLACES) {
            float u = y[row * p.ys + i];
            if (p.has2 != 0) u += y2[row * p.y2s + i];
            float v = 0.f;
            for (uint s = 0; s < p.ns; s++) {
                ulong at = row * p.xs + s * p.h + i;
                float xn = kp[s] * xi[at] + wt[s] * u;
                if (first) xo[at] = xn;
                v += ws[s] * xn;
            }
            o[i] = v;
            ss += v * v;
        }
        ss = simd_sum(ss);
        if (lane == 0) part[g] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    for (uint g = 0; g < 32; g++) tot += part[g];
    float r = 1.0f / precise::sqrt(tot / float(p.h) + p.eps);
    for (uint g = sg; g < 32; g += G)
        for (uint i = g * 32 + lane; i < p.h; i += M5_PLACES) o[i] = o[i] * (r * norm[i]);
}

// ---- A router's logits: out[e] = w[e] . x over `h` (a multiple of 4), a SIMD-group an expert
// (grid (ne, rows)): lane l adds the products of elements 4 l .. 4 l + 3, 4 (l + 32) .., and
// the lanes' sums are added.
struct M5Router { uint h; uint ne; uint xs; uint os; };
kernel void m5_router(device const float* w [[buffer(0)]], device const float* x [[buffer(1)]], device float* out [[buffer(2)]],
                      constant M5Router& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint e = tg.x;
    device const float4* wr = (device const float4*)(w + (ulong)e * p.h);
    device const float4* xr = (device const float4*)(x + (ulong)tg.y * p.xs);
    float4 a = 0.f;
    uint n = p.h / 4;
    for (uint i = lane; i < n; i += 32) a = fma(wr[i], xr[i], a);
    float v = simd_sum((a.x + a.y) + (a.z + a.w));
    if (lane == 0) out[(ulong)tg.y * p.os + e] = v;
}

// ---- A token's routes: the `k` (at most 16) experts of `ne` (at most 1024) with the largest
// sigmoid(logit) + bias (or logit + bias with `on_logits`), ties to the lower index, each
// weighted by its sigmoid over the sum of the chosen ones' (added in the order chosen) times
// `scale`. To `sel`: the `k` ids in ascending order, then their weights. One SIMD-group a
// token, lane l holding experts l, l + 32, ...
struct M5Route { uint ne; uint k; uint ls; uint ss; float scale; uint on_logits; uint _p0; uint _p1; };
template <uint PER>
inline void m5_route_body(device const float* logits, device const float* bias, device uint* sel,
                          constant M5Route& p, uint2 tg, uint lane) {
#pragma clang fp contract(off)
    device const float* lg = logits + (ulong)tg.y * p.ls;
    float sc[PER], v[PER];
    for (uint i = 0; i < PER; i++) {
        uint e = lane + 32 * i;
        bool ok = e < p.ne;
        float l = ok ? lg[e] : 0.f;
        sc[i] = 1.0f / (1.0f + precise::exp(-l));
        float score = ok ? (p.on_logits != 0 ? l : sc[i]) + bias[e] : 0.f;
        // Reserve -infinity for masked entries. Even a nonfinite score
        // must never let an invalid index through to an expert's table.
        v[i] = ok ? (score > -INFINITY ? score : -FLT_MAX) : -INFINITY;
    }
    // Keep the j-th winner in lane j. Every lane adds the weights in
    // selection order, then finds its own rank in file order.
    uint chosen = 0xffffffffu;
    float weight = 0.f, tot = 0.f;
    for (uint j = 0; j < p.k; j++) {
        // This lane's best (the lowest index among equals), then the SIMD-group's.
        float b = -INFINITY;
        uint bi = 0xffffffffu;
        for (uint i = 0; i < PER; i++)
            if (v[i] > b) { b = v[i]; bi = lane + 32 * i; }
        float m = simd_max(b);
        uint idx = simd_min(b == m ? bi : 0xffffffffu);
        float s = 0.f;
        for (uint i = 0; i < PER; i++) {
            if (lane + 32 * i == idx) {
                v[i] = -INFINITY;
                s = sc[i];
            }
        }
        s = simd_sum(s);
        if (lane == j) {
            chosen = idx;
            weight = s;
        }
        tot += s;
    }
    uint slot = 0;
    for (uint j = 0; j < p.k; j++) slot += uint(simd_broadcast(chosen, j) < chosen);
    if (lane >= p.k) return;
    device uint* o = sel + (ulong)tg.y * p.ss;
    o[slot] = chosen;
    o[p.k + slot] = as_type<uint>(weight / tot * p.scale);
}

kernel void m5_route(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]], device uint* sel [[buffer(2)]],
                     constant M5Route& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    if (p.ne <= 512) m5_route_body<16>(logits, bias, sel, p, tg, lane);
    else m5_route_body<32>(logits, bias, sel, p, tg, lane);
}

// ---- The routed experts of a release where the file stores them: MXFP4, two E2M1 codes a
// byte (values 2 b and 2 b + 1 of a row in byte b's low and high nibbles), an E8M0 scale byte
// per 32 values, `n_out` rows of `n_in` an expert. `base` is the part of the mapped file that
// holds a mixture's experts and `tab` where each one's tensors start in it (expert e: its
// codes at tab[2 e], its scales at tab[2 e + 1], in bytes; with the top bit set, in `base1`:
// a mixture over two files). y[slot][r] = row r of the slot's
// expert (its id in `sel`) times the slot's input row, with `act` through the activation. A
// SIMD-group `nr` (at most 4) rows (grid x), a slot a grid row, a token a grid layer: lane l
// adds a row's blocks of 32 values l, l + 32, ..., and the lanes' sums are added. `mxfp4_h[b]`
// is byte b's two values as halves (doubled, the scale halved: ggml's table).
struct M5Xp { uint n_out; uint n_in; uint xs; uint xrs; uint yrs; uint ss; float clamp; float inv; uint act; uint nr; uint mma; uint _p; };

// Four consecutive E2M1 values, doubled as in mxfp4_h. Put codes
// 0, 2, 1, 3 in the low nibbles of separate bytes. Adding seven
// sets bit 3 only for nonzero magnitudes, keeping both zeros positive.
inline float4 m5_codes(uchar2 b) {
    uint u = uint(as_type<ushort>(b));
    uint v = u | (u << 12);
    uint mag = v & 0x07070707u;
    uint sign = v & (mag + 0x07070707u) & 0x08080808u;
    uint q = mag | (sign << 3);
    // Move the signs and magnitudes into half format, restoring
    // code order. The half exponent bias contributes a factor of 2^-15.
    uint2 h = uint2((q & 0x00ff00ffu) << 9, (q & 0xff00ff00u) << 1);
    return float4(as_type<half4>(h)) * 32768.f;
}

template <uint ROWS, uint BLOCKS>
inline void m5_xp_rows(device const uchar* codes, device const uchar* scales, device const float4* xv, device float* y,
                       constant M5Xp& p, uint group, uint lane) {
#pragma clang fp contract(off)
    uint nr = ROWS != 0 ? ROWS : p.nr;
    uint nb = BLOCKS != 0 ? BLOCKS : p.n_in / 32;
    // At most one 32-value block per lane. Read its input once
    // across all four rows, including a partial last group.
    float4 x[8];
    if (ROWS == 4 && lane < nb)
        for (uint i = 0; i < 8; i++) x[i] = xv[8 * lane + i];
    for (uint j = 0; j < nr; j++) {
        uint r = group * nr + j;
        bool ok = r < p.n_out;
        float acc = 0.f;
        if (ok) {
            device const uchar* C = codes + (ulong)r * (p.n_in / 2);
            device const uchar* S = scales + (ulong)r * nb;
            for (uint c = lane; c < nb; c += 32) {
                uint e8 = S[c];
                float d = e8 < 2 ? as_type<float>(0x00200000u << e8) : as_type<float>((e8 - 1) << 23);
                float4 s = 0.f, t = 0.f;
                for (uint i = 0; i < 4; i++) {
                    uchar4 b = uchar4(*(device const packed_uchar4*)(C + 16 * c + 4 * i));
                    float4 a0 = ROWS == 4 ? x[2 * i] : xv[8 * c + 2 * i];
                    float4 a1 = ROWS == 4 ? x[2 * i + 1] : xv[8 * c + 2 * i + 1];
                    s = fma(m5_codes(b.xy), a0, s);
                    t = fma(m5_codes(b.zw), a1, t);
                }
                s += t;
                acc += d * ((s.x + s.y) + (s.z + s.w));
            }
        }
        acc = simd_sum(acc);
        if (p.act != 0) {
            float q = p.clamp * precise::tanh(max(acc, 0.f) * p.inv);
            acc = q * q;
        }
        if (ok && lane == 0) y[r] = acc;
    }
}

kernel void m5_xp(device const uchar* base [[buffer(0)]], device const ulong* tab [[buffer(1)]], device const float* x [[buffer(2)]],
                  device float* y [[buffer(3)]], device const uint* sel [[buffer(4)]], constant M5Xp& p [[buffer(5)]],
                  device const uchar* base1 [[buffer(6)]],
                  uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp contract(off)
    uint slot = tg.y;
    ulong row = tg.z;
    uint e = sel[row * p.ss + slot];
    device const float4* xv = (device const float4*)(x + row * p.xrs + (ulong)slot * p.xs);
    const ulong tc = tab[2 * e], ts = tab[2 * e + 1], low = 0x7fffffffffffffffUL;
    device const uchar* codes = ((tc >> 63) != 0 ? base1 : base) + (tc & low);
    device const uchar* scales = ((ts >> 63) != 0 ? base1 : base) + (ts & low);
    y += row * p.yrs + (ulong)slot * p.n_out;
    if (p.nr == 4 && p.n_in <= 1024) m5_xp_rows<4, 0>(codes, scales, xv, y, p, tg.x, lane);
    else if (p.nr == 1 && p.n_in == 4096) m5_xp_rows<1, 128>(codes, scales, xv, y, p, tg.x, lane);
    else m5_xp_rows<0, 0>(codes, scales, xv, y, p, tg.x, lane);
}

// ---- The same products for the many tokens of a prompt's pass, an expert read once for up to
// M5_PAIRS of the (token, slot) pairs that chose it: an item of `items` (`is` uints) is the expert,
// the number of its pairs and each pair's token and slot. A thread computes `nr` whole rows
// of the expert (32 threads a threadgroup along grid x): a block of 32 weights decoded once
// and multiplied with each pair's input. Each (token, slot, row) is summed alone, block after
// block, in one order whatever the item and the pass it is in. (m5_xp spreads one row over a
// SIMD-group to have a step's few rows soon, and reads the expert once a token.)
#define M5_PAIRS 8
struct M5Xg { uint n_out; uint n_in; uint xs; uint xrs; uint yrs; uint is; float clamp; float inv; uint act; uint nr; uint mma; uint _p; };
// With a runtime pair count the innermost loop dynamically indexed
// both the input offsets and the independent f32 accumulators. Give
// each group size a constant bound, with no reads of padded pairs.
template <uint M>
inline void m5_xpg_body(device const uchar* base, device const ulong* tab, device const float* x, device float* y,
                        device const uint* it, constant M5Xg& p, device const uchar* base1, uint ti, uint2 tg) {
#pragma clang fp contract(off)
    const uint e = it[0];
    ulong xo[M], yo[M];
    for (uint q = 0; q < M; q++) {
        uint row = it[2 + 2 * q], slot = it[3 + 2 * q];
        xo[q] = (ulong)row * p.xrs + (ulong)slot * p.xs;
        yo[q] = (ulong)row * p.yrs + (ulong)slot * p.n_out;
    }
    const uint nb = p.n_in / 32;
    const ulong tc = tab[2 * e], ts = tab[2 * e + 1], low = 0x7fffffffffffffffUL;
    for (uint j = 0; j < p.nr; j++) {
        uint r = (tg.x * 32 + ti) * p.nr + j;
        if (r >= p.n_out) return;
        device const uchar* C = ((tc >> 63) != 0 ? base1 : base) + (tc & low) + (ulong)r * (p.n_in / 2);
        device const uchar* S = ((ts >> 63) != 0 ? base1 : base) + (ts & low) + (ulong)r * (p.n_in / 32);
        float acc[M];
        for (uint q = 0; q < M; q++) acc[q] = 0.f;
        for (uint c = 0; c < nb; c++) {
            uint e8 = S[c];
            float d = e8 < 2 ? as_type<float>(0x00200000u << e8) : as_type<float>((e8 - 1) << 23);
            float4 w[8];
            for (uint i = 0; i < 4; i++) {
                uchar4 b = uchar4(*(device const packed_uchar4*)(C + 16 * c + 4 * i));
                w[2 * i] = float4(as_type<half4>(uint2(mxfp4_h[b.x], mxfp4_h[b.y])));
                w[2 * i + 1] = float4(as_type<half4>(uint2(mxfp4_h[b.z], mxfp4_h[b.w])));
            }
            for (uint q = 0; q < M; q++) {
                device const float4* xv = (device const float4*)(x + xo[q]) + 8 * c;
                float4 s = 0.f, t = 0.f;
                for (uint i = 0; i < 4; i++) {
                    s = fma(w[2 * i], xv[2 * i], s);
                    t = fma(w[2 * i + 1], xv[2 * i + 1], t);
                }
                s += t;
                acc[q] += d * ((s.x + s.y) + (s.z + s.w));
            }
        }
        for (uint q = 0; q < M; q++) {
            float v = acc[q];
            if (p.act != 0) {
                float g = p.clamp * precise::tanh(max(v, 0.f) * p.inv);
                v = g * g;
            }
            y[yo[q] + r] = v;
        }
    }
}

// A partial sum for two pairs of one row. On a GPU with verified
// fused chains (mma_chains), zero-padding the 4 products to 8 gives
// the same partial as m5_xpg_body's four fma instructions.
inline float2 m5_xpg_sum(float2 w, float2 x) {
    simdgroup_float8x8 a, b, c(0.f);
    a.thread_elements()[0] = w.x;
    a.thread_elements()[1] = w.y;
    b.thread_elements()[0] = x.x;
    b.thread_elements()[1] = x.y;
    simdgroup_multiply_accumulate(c, a, b, c);
    return float2(c.thread_elements()[0], c.thread_elements()[1]);
}

// Eight output rows by eight (token, slot) pairs in one SIMD-group.
// A 32-weight block contributes eight independent four-term chains.
// Preserve their reduction order and apply the exponent only at the end.
inline void m5_xpg_matrix(device const uchar* base, device const ulong* tab, device const float* x, device float* y,
                          device const uint* it, constant M5Xg& p, device const uchar* base1, uint lane, uint tg) {
#pragma clang fp contract(off)
    uint fr = (lane / 16) * 4 + (lane % 8) / 2, fc = ((lane / 8) % 2) * 4 + (lane % 2) * 2;
    uint row = tg * 8 + fr, e = it[0], nb = p.n_in / 32;
    // Extra columns read the last valid pair. Only live columns store.
    uint j = min(fc, it[1] - 1), k = min(fc + 1, it[1] - 1);
    uint2 token(it[2 + 2 * j], it[2 + 2 * k]), slot(it[3 + 2 * j], it[3 + 2 * k]);
    // The two halves of the inner matrix dimension hold the
    // even and odd float4s of a block, in the order used by
    // m5_xpg_body. Each lane reads only its own half.
    ulong2 xo = ulong2(token) * p.xrs + ulong2(slot) * p.xs + 8 * (fr % 4) + 4 * (fr / 4);
    ulong2 yo = ulong2(token) * p.yrs + ulong2(slot) * p.n_out + row;
    ulong tc = tab[2 * e], ts = tab[2 * e + 1], low = 0x7fffffffffffffffUL;
    device const uchar* C = ((tc >> 63) != 0 ? base1 : base) + (tc & low) + (ulong)row * (p.n_in / 2) + 4 * (fc % 4) + 2 * (fc / 4);
    device const uchar* S = ((ts >> 63) != 0 ? base1 : base) + (ts & low) + (ulong)row * nb;
    float2 acc = 0.f;
    for (uint c = 0; c < nb; c++) {
        uint e8 = S[c];
        float d = e8 < 2 ? as_type<float>(0x00200000u << e8) : as_type<float>((e8 - 1) << 23);
        uchar2 a = uchar2(*(device const packed_uchar2*)(C + 16 * c));
        uchar2 b = uchar2(*(device const packed_uchar2*)(C + 16 * c + 4));
        float4 xa = *(device const float4*)(x + xo.x + 32 * c);
        float4 xb = *(device const float4*)(x + xo.y + 32 * c);
        float4 u = float4(as_type<half4>(uint2(mxfp4_h[a.x], mxfp4_h[a.y])));
        float4 t = float4(as_type<half4>(uint2(mxfp4_h[b.x], mxfp4_h[b.y])));
        // Reuse the weights for both four-term sums. Zeroing
        // alternate halves of the input keeps the sums separate.
        float2 v[4];
#pragma unroll
        for (uint m = 0; m < 4; m++) {
            float2 w = float2(u[m], t[m]), z = float2(xa[m], xb[m]);
            v[m] = m5_xpg_sum(w, fr < 4 ? z : float2(0.f)) + m5_xpg_sum(w, fr >= 4 ? z : float2(0.f));
        }
        acc += d * ((v[0] + v[1]) + (v[2] + v[3]));
    }
    if (p.act != 0) {
        float2 g = p.clamp * precise::tanh(max(acc, 0.f) * p.inv);
        acc = g * g;
    }
    if (fc < it[1]) y[yo.x] = acc.x;
    if (fc + 1 < it[1]) y[yo.y] = acc.y;
}

kernel void m5_xpg(device const uchar* base [[buffer(0)]], device const ulong* tab [[buffer(1)]], device const float* x [[buffer(2)]],
                   device float* y [[buffer(3)]], device const uint* items [[buffer(4)]], constant M5Xg& p [[buffer(5)]],
                   device const uchar* base1 [[buffer(6)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint ti [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    device const uint* it = items + (ulong)tg.y * p.is;
    if (p.mma != 0 && it[1] >= 5) {
        m5_xpg_matrix(base, tab, x, y, it, p, base1, ti, tg.x);
        return;
    }
    if (tg.x * 32 * p.nr >= p.n_out) return;
    switch (it[1]) {
#define M5_CASE(M) case M: m5_xpg_body<M>(base, tab, x, y, it, p, base1, ti, tg); break;
        M5_CASE(1) M5_CASE(2) M5_CASE(3) M5_CASE(4)
        M5_CASE(5) M5_CASE(6) M5_CASE(7) M5_CASE(M5_PAIRS)
#undef M5_CASE
    }
}

// ---- A token's experts added and normed: y = rms_norm(sum_s weight[s] o[s]) * norm over `l`,
// the slots in `sel`'s order. One threadgroup a token (the layout of m5_read).
struct M5XSum { uint l; uint k; uint os; uint ys; uint ss; float eps; uint _p0; uint _p1; };
kernel void m5_xsum(device const float* o [[buffer(0)]], device const uint* sel [[buffer(1)]], device const float* norm [[buffer(2)]],
                    device float* y [[buffer(3)]], constant M5XSum& p [[buffer(4)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint2 nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp contract(off)
    threadgroup float part[32];
    const uint G = nt.x / 32;
    device const float* orow = o + (ulong)tg.y * p.os;
    device const uint* sr = sel + (ulong)tg.y * p.ss;
    device float* yr = y + (ulong)tg.y * p.ys;
    float ws[16];
    for (uint s = 0; s < 16; s++) ws[s] = s < p.k ? as_type<float>(sr[p.k + s]) : 0.f;
    for (uint g = sg; g < 32; g += G) {
        float ss = 0.f;
        for (uint i = g * 32 + lane; i < p.l; i += M5_PLACES) {
            float v = 0.f;
            for (uint s = 0; s < p.k; s++) v += ws[s] * orow[s * p.l + i];
            yr[i] = v;
            ss += v * v;
        }
        ss = simd_sum(ss);
        if (lane == 0) part[g] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    for (uint g = 0; g < 32; g++) tot += part[g];
    float r = 1.0f / precise::sqrt(tot / float(p.l) + p.eps);
    for (uint g = sg; g < 32; g += G)
        for (uint i = g * 32 + lane; i < p.l; i += M5_PLACES) yr[i] = yr[i] * (r * norm[i]);
}

// ---- A recurrent block between its projections and its output matrix, for `t` consecutive
// tokens of one session (rows `row0 ..` of the buffers): the causal depthwise convolution over
// q | k | v and SiLU, the recurrence (the state decayed, then `r` updates
// s += (v_j - s . k_j) beta_j k_j on unit keys, read with the unit query times dk^-0.5), the
// gate (y silu(gate)) and the RMS norm over a head's values.
//
// A threadgroup a head, of `dv` times L threads (L a power of two up to 16): a row of the
// head's state (dv x dk) has 16 "places", place v holding the elements v, v + 16, ..., and a
// thread of a row holds the places l, l + L, ... (the same values with any L: a product of a
// row is its places' sums added in order). Thread n also owns the head's channels n, n + T,
// ... of the convolution (it alone reads and writes their history, kept as the host keeps it:
// the last `kn - 1` inputs, oldest first). The head's convolved q, k and v, the sums and the
// gated values go through threadgroup memory. `A` is the arena (offsets and row strides in
// floats), `C` the constants: the convolution's kernels [kn][channels], the heads'
// -exp(A_log) and step biases, the norm's weights.
#define M5_MAXDK 256
#define M5_MAXDV 128
#define M5_MAXR 4
#define M5_PL 16
struct M5Gdp {
    uint nh; uint r; uint dk; uint dv;
    uint kn; uint ch; uint t; uint row0;
    uint oq; uint ok; uint ov; uint og; uint od; uint ob; uint oz;
    uint sq; uint sk; uint sv; uint sg; uint sd; uint sb; uint sz;
    uint cw; uint ca; uint cb; uint cn;
    uint update_major; uint has_min; float decay_min; float eps; float qs; uint _p0;
};
// On Nano each of 16 threads per state row owns eight elements. Give
// them fixed places in a small array so the compiler can use registers.
// Elsewhere retain the layout for variable widths and thread counts.
template<bool Nano>
kernel void m5_gdp_impl(device float* hist [[buffer(0)]], device float* state [[buffer(1)]], device float* A [[buffer(2)]],
                   device const float* C [[buffer(3)]], constant M5Gdp& p [[buffer(4)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint2 nt [[threads_per_threadgroup]]) {
#pragma clang fp contract(off)
    threadgroup float gq[M5_MAXDK];
    threadgroup float gk[M5_MAXR * M5_MAXDK];
    threadgroup float gv[M5_MAXR * M5_MAXDV];
    threadgroup float gy[M5_MAXDV];
    // Sums in parts: a vector's squares by element mod 32, a row's product by place.
    threadgroup float pn[(M5_MAXR + 1) * 32];
    threadgroup float gn[M5_MAXR + 2];
    threadgroup float pd[M5_MAXDV * M5_PL];
    const uint hh = tg.x, ch = p.ch;
    const uint dk = Nano ? 128 : p.dk, dv = Nano ? 64 : p.dv;
    const uint r = Nano ? 3 : p.r, kn = Nano ? 4 : p.kn;
    const uint nq = p.nh * dk, nk = p.nh * r * dk;
    const uint per = dk + r * (dk + dv);
    const uint T = nt.x, L = Nano ? M5_PL : T / dv;
    const uint row_ = tid / L, l = tid % L;
    const uint stride = Nano ? M5_PL : 1;
    float s[Nano ? 128 / M5_PL : M5_MAXDK];
    device float* st = state + ((ulong)hh * dv + row_) * dk;
    for (uint v = l; v < M5_PL; v += L)
        for (uint i = v; i < dk; i += M5_PL) s[i / stride] = st[i];
    for (uint ti = 0; ti < p.t; ti++) {
        const ulong row = p.row0 + ti;
        device const float* q = A + p.oq + row * p.sq;
        device const float* k = A + p.ok + row * p.sk;
        device const float* v = A + p.ov + row * p.sv;
        // The convolution of this thread's channels, and their history moved on.
        for (uint n = tid; n < per; n += T) {
            uint c;
            float raw;
            threadgroup float* dst;
            if (n < dk) {
                c = hh * dk + n;
                raw = q[c];
                dst = gq + n;
            } else if (n < dk + r * dk) {
                uint m = n - dk, j = m / dk;
                uint u = p.update_major != 0 ? j * p.nh + hh : hh * r + j;
                uint cc = u * dk + m % dk;
                c = nq + cc;
                raw = k[cc];
                dst = gk + m;
            } else {
                uint m = n - dk - r * dk, j = m / dv;
                uint u = p.update_major != 0 ? j * p.nh + hh : hh * r + j;
                uint cc = u * dv + m % dv;
                c = nq + nk + cc;
                raw = v[cc];
                dst = gv + m;
            }
            float o = 0.f;
            for (uint j = 0; j + 1 < kn; j++) o += C[p.cw + j * ch + c] * hist[(ulong)j * ch + c];
            o += C[p.cw + (kn - 1) * ch + c] * raw;
            *dst = o / (1.0f + precise::exp(-o));
            for (uint j = 0; j + 2 < kn; j++) hist[(ulong)j * ch + c] = hist[(ulong)(j + 1) * ch + c];
            if (kn > 1) hist[(ulong)(kn - 2) * ch + c] = raw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The query's and the keys' norms: vector 0 the query, 1 + j key j.
        if (tid < 32)
            for (uint w = 0; w <= r; w++) {
                threadgroup float* g = w == 0 ? gq : gk + (w - 1) * dk;
                float a = 0.f;
                for (uint i = tid; i < dk; i += 32) a += g[i] * g[i];
                pn[w * 32 + tid] = a;
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid <= r) {
            float a = 0.f;
            for (uint i = 0; i < 32; i++) a += pn[tid * 32 + i];
            gn[tid] = (tid == 0 ? p.qs : 1.0f) / precise::sqrt(a + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The recurrence on this thread's places of its row of the state.
        float x = A[p.od + row * p.sd + hh] + C[p.cb + hh];
        float lg = C[p.ca + hh] * (x > 20.f ? x : precise::log(1.0f + precise::exp(x)));
        if (p.has_min != 0) lg = max(lg, p.decay_min);
        const float eg = precise::exp(lg);
        for (uint j = 0; j < r; j++) {
            threadgroup float* kj = gk + j * dk;
            uint u = p.update_major != 0 ? j * p.nh + hh : hh * r + j;
            const float inv = gn[1 + j];
            const float b = 1.0f / (1.0f + precise::exp(-A[p.ob + row * p.sb + u]));
            for (uint w = l; w < M5_PL; w += L) {
                float d = 0.f;
                for (uint i = w; i < dk; i += M5_PL) {
                    if (j == 0) s[i / stride] = s[i / stride] * eg;
                    d += s[i / stride] * (kj[i] * inv);
                }
                pd[row_ * M5_PL + w] = d;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float d = 0.f;
            for (uint w = 0; w < M5_PL; w++) d += pd[row_ * M5_PL + w];
            d = (gv[j * dv + row_] - d) * b;
            for (uint w = l; w < M5_PL; w += L)
                for (uint i = w; i < dk; i += M5_PL) s[i / stride] += d * (kj[i] * inv);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float qi = gn[0];
        for (uint w = l; w < M5_PL; w += L) {
            float y = 0.f;
            for (uint i = w; i < dk; i += M5_PL) y += s[i / stride] * (gq[i] * qi);
            pd[row_ * M5_PL + w] = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (l == 0) {
            float y = 0.f;
            for (uint w = 0; w < M5_PL; w++) y += pd[row_ * M5_PL + w];
            const float g = A[p.og + row * p.sg + hh * dv + row_];
            gy[row_] = y * (g / (1.0f + precise::exp(-g)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The norm over the head's values.
        if (tid < 32) {
            float a = 0.f;
            for (uint i = tid; i < dv; i += 32) a += gy[i] * gy[i];
            pn[tid] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float a = 0.f;
            for (uint i = 0; i < 32; i++) a += pn[i];
            gn[M5_MAXR + 1] = 1.0f / precise::sqrt(a / float(dv) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (l == 0) A[p.oz + row * p.sz + hh * dv + row_] = gy[row_] * gn[M5_MAXR + 1] * C[p.cn + hh * dv + row_];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint v = l; v < M5_PL; v += L)
        for (uint i = v; i < dk; i += M5_PL) st[i] = s[i / stride];
}

template [[host_name("m5_gdp")]] kernel void m5_gdp_impl<false>(
    device float*, device float*, device float*, device const float*, constant M5Gdp&, uint2, uint, uint2);
template [[host_name("m5_gdp_nano")]] kernel void m5_gdp_impl<true>(
    device float*, device float*, device float*, device const float*, constant M5Gdp&, uint2, uint, uint2);
