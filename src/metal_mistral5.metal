// Mistral 5 steps on Metal (metal_mistral5.rs): what a step computes between its matrix
// products (those run on the decode matvec kernels of metal_decode.metal). f32 throughout, the
// transcendental functions the precise ones. Every kernel either takes its element from the
// thread's position in the grid (any threadgroup size computes the same) or runs in
// threadgroups of one SIMD-group (32 threads, which every pipeline takes), and every output
// row is computed from its own input row alone: a token's values do not depend on the rows
// beside it.
#include <metal_stdlib>
using namespace metal;

// ---- The read of the residual streams: out = rms_norm(sum_s w[s] x[s]) * norm, a row of `h`
// from `ns` streams of `h`. One SIMD-group a row (grid (1, rows)), lane l the elements l,
// l + 32, ...
struct M5Read { uint h; uint ns; uint xs; uint os; float eps; uint _p0; uint _p1; uint _p2; };
kernel void m5_read(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device const float* norm [[buffer(2)]],
                    device float* out [[buffer(3)]], constant M5Read& p [[buffer(4)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp contract(off)
    device const float* xr = x + (ulong)tg.y * p.xs;
    device float* o = out + (ulong)tg.y * p.os;
    float ws[8];
    for (uint s = 0; s < 8; s++) ws[s] = s < p.ns ? w[s] : 0.f;
    float ss = 0.f;
    for (uint i = lane; i < p.h; i += 32) {
        float v = 0.f;
        for (uint s = 0; s < p.ns; s++) v += ws[s] * xr[s * p.h + i];
        o[i] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    float r = 1.0f / precise::sqrt(ss / float(p.h) + p.eps);
    for (uint i = lane; i < p.h; i += 32) o[i] = o[i] * (r * norm[i]);
}

// ---- The write back: xo[s] = keep[s] xi[s] + write[s] (y + y2), `c` holding keep then write.
// A thread an element (grid x), a row of the grid a token.
struct M5Write { uint h; uint ns; uint xs; uint ys; uint has2; uint y2s; uint _p0; uint _p1; };
kernel void m5_write(device const float* xi [[buffer(0)]], device const float* y [[buffer(1)]], device const float* y2 [[buffer(2)]],
                     device const float* c [[buffer(3)]], device float* xo [[buffer(4)]], constant M5Write& p [[buffer(5)]],
                     uint2 gid [[thread_position_in_grid]]) {
#pragma clang fp contract(off)
    uint i = gid.x;
    if (i >= p.h) return;
    ulong row = gid.y;
    float u = y[row * p.ys + i];
    if (p.has2 != 0) u += y2[row * p.y2s + i];
    for (uint s = 0; s < p.ns; s++) {
        ulong at = row * p.xs + s * p.h + i;
        xo[at] = c[s] * xi[at] + c[p.ns + s] * u;
    }
}

// ---- The activation in place: a = (clamp tanh(max(a, 0) / clamp))^2.
struct M5Act { uint n; uint stride; float clamp; float inv; };
kernel void m5_act(device float* a [[buffer(0)]], constant M5Act& p [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {
#pragma clang fp contract(off)
    if (gid.x >= p.n) return;
    device float* v = a + (ulong)gid.y * p.stride + gid.x;
    float r = p.clamp * precise::tanh(max(*v, 0.f) * p.inv);
    *v = r * r;
}

// ---- A router's logits: out[e] = w[e] . x over `h` (a multiple of 4), a thread an expert.
struct M5Router { uint h; uint ne; uint xs; uint os; };
kernel void m5_router(device const float* w [[buffer(0)]], device const float* x [[buffer(1)]], device float* out [[buffer(2)]],
                      constant M5Router& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    uint e = gid.x;
    if (e >= p.ne) return;
    device const float4* wr = (device const float4*)(w + (ulong)e * p.h);
    device const float4* xr = (device const float4*)(x + (ulong)gid.y * p.xs);
    float4 a = 0.f, b = 0.f;
    uint n = p.h / 4;
    for (uint i = 0; i + 1 < n; i += 2) {
        a = fma(wr[i], xr[i], a);
        b = fma(wr[i + 1], xr[i + 1], b);
    }
    if (n % 2 == 1) a = fma(wr[n - 1], xr[n - 1], a);
    a += b;
    out[(ulong)gid.y * p.os + e] = (a.x + a.y) + (a.z + a.w);
}

// ---- A token's routes: the `k` (at most 16) experts of `ne` (at most 1024) with the largest
// sigmoid(logit) + bias (or logit + bias with `on_logits`), ties to the lower index, each
// weighted by its sigmoid over the sum of the chosen ones' (added in the order chosen) times
// `scale`. To `sel`: the `k` ids in ascending order, then their weights. One SIMD-group a
// token, lane l holding experts l, l + 32, ...
struct M5Route { uint ne; uint k; uint ls; uint ss; float scale; uint on_logits; uint _p0; uint _p1; };
kernel void m5_route(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]], device uint* sel [[buffer(2)]],
                     constant M5Route& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp contract(off)
    const uint PER = 32;
    device const float* lg = logits + (ulong)tg.y * p.ls;
    float sc[PER], v[PER];
    for (uint i = 0; i < PER; i++) {
        uint e = lane + 32 * i;
        bool ok = e < p.ne;
        float l = ok ? lg[e] : 0.f;
        sc[i] = 1.0f / (1.0f + precise::exp(-l));
        v[i] = ok ? (p.on_logits != 0 ? l : sc[i]) + bias[e] : -INFINITY;
    }
    uint chosen[16];
    float cs[16];
    for (uint j = 0; j < 16; j++) { chosen[j] = 0; cs[j] = 0.f; }
    for (uint j = 0; j < p.k; j++) {
        // This lane's best (the lowest index among equals), then the SIMD-group's.
        float b = -INFINITY;
        uint bi = 0xffffffffu, bs = 0;
        for (uint i = 0; i < PER; i++)
            if (v[i] > b) { b = v[i]; bi = lane + 32 * i; bs = i; }
        float m = simd_max(b);
        uint idx = simd_min(b == m ? bi : 0xffffffffu);
        if (bi == idx) v[bs] = -INFINITY;
        chosen[j] = idx;
        float s = 0.f;
        for (uint i = 0; i < PER; i++) s = (lane + 32 * i == idx) ? sc[i] : s;
        cs[j] = simd_sum(s);
    }
    if (lane != 0) return;
    float t = 0.f;
    for (uint j = 0; j < p.k; j++) t += cs[j];
    for (uint j = 0; j < p.k; j++) cs[j] = cs[j] / t * p.scale;
    // In the order of the file, as the host adds a token's experts.
    for (uint j = 1; j < p.k; j++) {
        uint e = chosen[j];
        float w = cs[j];
        uint i = j;
        while (i > 0 && chosen[i - 1] > e) { chosen[i] = chosen[i - 1]; cs[i] = cs[i - 1]; i--; }
        chosen[i] = e;
        cs[i] = w;
    }
    device uint* o = sel + (ulong)tg.y * p.ss;
    for (uint j = 0; j < p.k; j++) {
        o[j] = chosen[j];
        o[p.k + j] = as_type<uint>(cs[j]);
    }
}

// ---- The routed experts of a release where the file stores them: MXFP4, two E2M1 codes a
// byte (values 2 b and 2 b + 1 of a row in byte b's low and high nibbles), an E8M0 scale byte
// per 32 values, `n_out` rows of `n_in` an expert. `base` is the part of the mapped file that
// holds a mixture's experts and `tab` where each one's tensors start in it (expert e: its
// codes at tab[2 e], its scales at tab[2 e + 1], in bytes). y[slot][r] = row r of the slot's
// expert (its id in `sel`) times the slot's input row, with `act` through the activation. A
// thread a row (grid x), a slot a grid row, a token a grid layer. `mxfp4_h[b]` is byte b's
// two values as halves (doubled, the scale halved: ggml's table).
struct M5Xp { uint n_out; uint n_in; uint xs; uint xrs; uint yrs; uint ss; float clamp; float inv; uint act; uint _p0; uint _p1; uint _p2; };
kernel void m5_xp(device const uchar* base [[buffer(0)]], device const ulong* tab [[buffer(1)]], device const float* x [[buffer(2)]],
                  device float* y [[buffer(3)]], device const uint* sel [[buffer(4)]], constant M5Xp& p [[buffer(5)]],
                  uint3 gid [[thread_position_in_grid]]) {
#pragma clang fp contract(off)
    uint r = gid.x;
    if (r >= p.n_out) return;
    uint slot = gid.y;
    ulong row = gid.z;
    uint e = sel[row * p.ss + slot];
    device const uchar* C = base + tab[2 * e] + (ulong)r * (p.n_in / 2);
    device const uchar* S = base + tab[2 * e + 1] + (ulong)r * (p.n_in / 32);
    device const float4* xv = (device const float4*)(x + row * p.xrs + (ulong)slot * p.xs);
    float acc = 0.f;
    uint nb = p.n_in / 32;
    for (uint c = 0; c < nb; c++) {
        uint e8 = S[c];
        float d = e8 < 2 ? as_type<float>(0x00200000u << e8) : as_type<float>((e8 - 1) << 23);
        float4 s = 0.f, t = 0.f;
        for (uint i = 0; i < 4; i++) {
            uchar4 b = uchar4(*(device const packed_uchar4*)(C + 16 * c + 4 * i));
            s = fma(float4(as_type<half4>(uint2(mxfp4_h[b.x], mxfp4_h[b.y]))), xv[8 * c + 2 * i], s);
            t = fma(float4(as_type<half4>(uint2(mxfp4_h[b.z], mxfp4_h[b.w]))), xv[8 * c + 2 * i + 1], t);
        }
        s += t;
        acc += d * ((s.x + s.y) + (s.z + s.w));
    }
    if (p.act != 0) {
        float q = p.clamp * precise::tanh(max(acc, 0.f) * p.inv);
        acc = q * q;
    }
    y[row * p.yrs + (ulong)slot * p.n_out + r] = acc;
}

// ---- A token's experts added and normed: y = rms_norm(sum_s weight[s] o[s]) * norm over `l`,
// the slots in `sel`'s order. One SIMD-group a token.
struct M5XSum { uint l; uint k; uint os; uint ys; uint ss; float eps; uint _p0; uint _p1; };
kernel void m5_xsum(device const float* o [[buffer(0)]], device const uint* sel [[buffer(1)]], device const float* norm [[buffer(2)]],
                    device float* y [[buffer(3)]], constant M5XSum& p [[buffer(4)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp contract(off)
    device const float* orow = o + (ulong)tg.y * p.os;
    device const uint* sr = sel + (ulong)tg.y * p.ss;
    device float* yr = y + (ulong)tg.y * p.ys;
    float ws[16];
    for (uint s = 0; s < 16; s++) ws[s] = s < p.k ? as_type<float>(sr[p.k + s]) : 0.f;
    float ss = 0.f;
    for (uint i = lane; i < p.l; i += 32) {
        float v = 0.f;
        for (uint s = 0; s < p.k; s++) v += ws[s] * orow[s * p.l + i];
        yr[i] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    float r = 1.0f / precise::sqrt(ss / float(p.l) + p.eps);
    for (uint i = lane; i < p.l; i += 32) yr[i] = yr[i] * (r * norm[i]);
}
