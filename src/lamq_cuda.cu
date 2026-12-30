// LookAtMyQuant packs decoding on CUDA (lamq_cuda.rs): the plan's kernels, one stream, in order.
// The table-code matvecs and expert kernels follow lamq_metal.metal (the same decoding and the
// same arithmetic, warps for SIMD-groups); the other ops are written from the definitions of
// `crate::gpu::decode::Op` (the CPU path's arithmetic, the sums in another order).
//
// Weight kinds: 1-4 row trellis codes (rtr1-rtr4), 100 + bits Lloyd-Max codes (lm4-lm8), 200
// bf16, 201 f16, 202 f32, 300 nvfp4r (experts only).

typedef unsigned int u32;
typedef unsigned long long u64;
#define LQ_INF __int_as_float(0x7f800000)

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// The sum of v over the block's threads (every thread calls it; red: 32 floats).
__device__ __forceinline__ float block_sum(float v, float* red) {
    u32 lane = threadIdx.x & 31u, w = threadIdx.x >> 5, nw = (blockDim.x + 31u) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0u) red[w] = v;
    __syncthreads();
    float t = 0.f;
    for (u32 i = 0; i < nw; i++) t += red[i];
    return t;
}
__device__ __forceinline__ float bf16f(unsigned short b) { return __uint_as_float((u32)b << 16); }
__device__ __forceinline__ float h2f(unsigned short b) {
    // (IEEE half, by hand: no cuda_fp16.h under NVRTC here.)
    u32 s = (u32)(b & 0x8000u) << 16, e = (b >> 10) & 31u, m = b & 1023u;
    if (e == 0u) {
        if (m == 0u) return __uint_as_float(s);
        float f = (float)m * 5.9604644775390625e-8f;
        return s ? -f : f;
    }
    if (e == 31u) return __uint_as_float(s | 0x7f800000u | (m << 13));
    return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
}
__device__ __forceinline__ float f32u(const unsigned char* b) {
    return __uint_as_float((u32)b[0] | (u32)b[1] << 8 | (u32)b[2] << 16 | (u32)b[3] << 24);
}
__device__ __forceinline__ float f16u(const unsigned char* b) { return h2f((unsigned short)(b[0] | b[1] << 8)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// 64 bits of a row of nbits bits from bit `bit` on, zero past its end; the row starts boff bits
// into the word at w.
__device__ __forceinline__ u64 lq_rd(const u32* w, u32 boff, u32 bit, u32 nbits) {
    u32 a = boff + bit, wi = a >> 5, sh = a & 31u, nw = (boff + nbits + 31u) >> 5;
    u32 w0 = wi < nw ? w[wi] : 0u, w1 = wi + 1 < nw ? w[wi + 1] : 0u;
    u64 v = (((u64)w1 << 32) | (u64)w0) >> sh;
    if (sh != 0u) {
        u32 w2 = wi + 2 < nw ? w[wi + 2] : 0u;
        v |= (u64)w2 << (64u - sh);
    }
    u32 rem = nbits - bit;
    if (rem < 64u) v &= ((u64)1 << rem) - 1ull;
    return v;
}
struct LqRow { const u32* w; u32 boff; };
__device__ __forceinline__ LqRow lq_row(const unsigned char* q) {
    u64 a = (u64)q;
    LqRow r;
    r.w = (const u32*)(q - (a & 3ull));
    r.boff = (u32)(a & 3ull) * 8u;
    return r;
}
__device__ __forceinline__ u32 lq_bits(u32 k) { return k <= 4u ? k : k - 100u; }
__device__ __forceinline__ u32 lq_row_bytes(u32 k, u32 n) {
    if (k == 200u || k == 201u) return 2u * n;
    if (k == 202u) return 4u * n;
    return n * lq_bits(k) / 8u;
}

// Eight trellis values use 7 * bits + 12 consecutive bits in reverse order.
// With 2-4 bit codes, even a three-byte offset fits in two words. Only group
// zero needs padding at the high end of the row.
template <u32 bits>
__device__ __forceinline__ u64 lq_trellis8(LqRow rw, u32 n, u32 g) {
    u32 end = rw.boff + n * bits;
    u32 start = end - 8u * bits * (g + 1u);
    u32 i = start >> 5;
    u32 hi = (i + 1u) * 32u < end ? rw.w[i + 1u] : 0u;
    u64 v = (((u64)hi << 32) | (u64)rw.w[i]) >> (start & 31u);
    return g ? v : v & (~0ull >> (64u - 8u * bits));
}

// Eight Lloyd-Max values occupy exactly 'bits' bytes and need no lookahead.
template <u32 bits>
__device__ __forceinline__ u64 lq_lm8(const unsigned char* p) {
    u64 v = 0;
    #pragma unroll
    for (u32 i = 0; i < bits; i++) v |= (u64)p[i] << (8u * i);
    return v;
}

template <u32 bits, bool trellis>
__device__ __forceinline__ float lq_acc8(float acc, u64 v, const float* tab, float4 a, float4 b) {
    const float in[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    constexpr u32 mask = trellis ? 4095u : (1u << bits) - 1u;
    #pragma unroll
    for (u32 u = 0; u < 8u; u++) {
        u32 shift = (trellis ? 7u - u : u) * bits;
        acc += tab[(u32)(v >> shift) & mask] * in[u];
    }
    return acc;
}

// Two vector loads per stripe with constant code shifts. The accumulation
// order stays the same as in the scalar path below.
template <u32 bits, bool trellis>
__device__ __forceinline__ float lq_dot8(const unsigned char* q, u32 n, const float* tab, const float* x, u32 g0, u32 gs) {
    LqRow rw = lq_row(q);
    float acc = 0.f;
    for (u32 g = g0; g < n / 8u; g += gs) {
        u64 v = trellis ? lq_trellis8<bits>(rw, n, g) : lq_lm8<bits>(q + bits * g);
        const float4* xs = (const float4*)(x + 8u * g);
        acc = lq_acc8<bits, trellis>(acc, v, tab, xs[0], xs[1]);
    }
    return acc;
}

// One lane's part of a row's dot product with x: groups of 8 weights g0, g0 + gs, ...
__device__ __forceinline__ float lq_dot(u32 k, const unsigned char* q, u32 rb, u32 n, const float* tab, const float* x, u32 g0,
                                        u32 gs) {
    if (((u64)x & 15ull) == 0ull) {
        switch (k) {
        case 2: return lq_dot8<2, true>(q, n, tab, x, g0, gs);
        case 3: return lq_dot8<3, true>(q, n, tab, x, g0, gs);
        case 4: return lq_dot8<4, true>(q, n, tab, x, g0, gs);
        case 104: return lq_dot8<4, false>(q, n, tab, x, g0, gs);
        case 105: return lq_dot8<5, false>(q, n, tab, x, g0, gs);
        case 106: return lq_dot8<6, false>(q, n, tab, x, g0, gs);
        case 108: return lq_dot8<8, false>(q, n, tab, x, g0, gs);
        }
    }
    float acc = 0.f;
    u32 ng = n / 8u;
    if (k <= 4u) {
        LqRow rw = lq_row(q);
        for (u32 g = g0; g < ng; g += gs) {
            u64 v = lq_rd(rw.w, rw.boff, (n - 8u - 8u * g) * k, rb * 8u);
            const float* xs = x + 8u * g;
            for (u32 u = 0; u < 8u; u++) acc += tab[(u32)(v >> ((7u - u) * k)) & 4095u] * xs[u];
        }
    } else if (k < 200u) {
        LqRow rw = lq_row(q);
        u32 b = k - 100u, mask = (1u << b) - 1u;
        for (u32 g = g0; g < ng; g += gs) {
            u64 v = lq_rd(rw.w, rw.boff, 8u * b * g, rb * 8u);
            const float* xs = x + 8u * g;
            for (u32 u = 0; u < 8u; u++) acc += tab[(u32)(v >> (b * u)) & mask] * xs[u];
        }
    } else if (k == 200u) {
        const unsigned short* r = (const unsigned short*)q;
        for (u32 g = g0; g < ng; g += gs)
            for (u32 u = 0; u < 8u; u++) acc += bf16f(r[8u * g + u]) * x[8u * g + u];
    } else if (k == 201u) {
        const unsigned short* r = (const unsigned short*)q;
        for (u32 g = g0; g < ng; g += gs)
            for (u32 u = 0; u < 8u; u++) acc += h2f(r[8u * g + u]) * x[8u * g + u];
    } else {
        const float* r = (const float*)q;
        for (u32 g = g0; g < ng; g += gs)
            for (u32 u = 0; u < 8u; u++) acc += r[8u * g + u] * x[8u * g + u];
    }
    return acc;
}

// The transform's butterflies over blocks of `block` of v[0 .. n), three stages a pass, in the
// CPU's ascending order (`hadamard::fwht` without its final scale); every thread calls it.
// Keep each lane's two, four or eight values in registers. With a dynamic size
// the compiler puts t in local memory for every pass, even the full butterflies.
template <u32 levels>
__device__ __forceinline__ void lq_fwht_pass(float* v, u32 n, u32 b) {
    constexpr u32 m = 1u << levels;
    u32 lo = (1u << b) - 1u;
    for (u32 gi = threadIdx.x; gi < (n >> levels); gi += blockDim.x) {
        u32 base = ((gi >> b) << (b + levels)) | (gi & lo);
        float t[m];
        #pragma unroll
        for (u32 j = 0; j < m; j++) t[j] = v[base + (j << b)];
        #pragma unroll
        for (u32 h = 1; h < m; h *= 2u) {
            #pragma unroll
            for (u32 j = 0; j < m; j++)
                if ((j & h) == 0u) {
                    float u = t[j], w = t[j + h];
                    t[j] = u + w;
                    t[j + h] = u - w;
                }
        }
        #pragma unroll
        for (u32 j = 0; j < m; j++) v[base + (j << b)] = t[j];
    }
    __syncthreads();
}
__device__ void lq_fwht(float* v, u32 n, u32 block) {
    u32 lb = 0;
    while ((1u << lb) < block) lb++;
    u32 b = 0;
    for (; b + 3u <= lb; b += 3u) lq_fwht_pass<3>(v, n, b);
    if (b + 2u == lb) lq_fwht_pass<2>(v, n, b);
    else if (b < lb) lq_fwht_pass<1>(v, n, b);
}

// ---- y = W x: 256 threads, ks warps a row (8 / ks rows a block). sc: row scales then table.
// Modes 0 store, 1 add, 2 add sigmoid(gate[0]) times, 3 store that. idx: scattered rows. LoRA
// (lr > 0): + sum_k (sum of the lnch chunks of u_k) str[sc_k] bt[k, r]. The table (tl values) in
// shared memory.
extern "C" __global__ void __launch_bounds__(256) lq_mv(const unsigned char* w, const float* sc, const float* x, float* y, u32 n_out,
                                                        u32 n_in, u32 kind, u32 mode, u32 rb, u32 has_scale, u32 ks,
                                                        const float* gate, const u32* idx, const float* lu, const float* lbt,
                                                        const u32* lsc, const float* lstr, u32 lr, u32 lnch) {
    __shared__ float tab[4096];
    __shared__ float red[16];
    u32 tl = kind <= 4u ? 4096u : (kind < 200u ? (1u << (kind - 100u)) : 0u);
    for (u32 i = threadIdx.x; i < tl; i += 256u) tab[i] = sc[n_out + i];
    __syncthreads();
    u32 wp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    u32 r = blockIdx.x * (8u / ks) + wp / ks, part = wp % ks;
    u32 rr = min(r, n_out - 1u);
    float d = warp_sum(lq_dot(kind, w + (u64)rr * rb, rb, n_in, tab, x, part * 32u + lane, 32u * ks));
    if (ks > 1u) {
        if (lane == 0u) red[wp] = d;
        __syncthreads();
        if (part != 0u) return;
        d = 0.f;
        for (u32 q = 0; q < ks; q++) d += red[wp + q];
    }
    float l = 0.f;
    if (lr != 0u) {
        for (u32 k = lane; k < lr; k += 32u) {
            float uk = 0.f;
            for (u32 c = 0; c < lnch; c++) uk += lu[c * lr + k];
            l += uk * lstr[lsc[k]] * lbt[(u64)k * n_out + rr];
        }
        l = warp_sum(l);
    }
    if (lane != 0u || r >= n_out) return;
    if (has_scale) d *= sc[r];
    d += l;
    u32 o = idx ? idx[r] : r;
    if (mode == 0u) y[o] = d;
    else if (mode == 1u) y[o] += d;
    else if (mode == 2u) y[o] += d * sigm(gate[0]);
    else y[o] = d * sigm(gate[0]);
}

// First five butterfly stages on a warp. The higher lane in each pair
// computes low - high, in the same order as lq_fwht_pass.
__device__ __forceinline__ float lq_fwht32(float x, u32 lane) {
    #pragma unroll
    for (u32 h = 1; h < 32; h *= 2u) {
        float y = __shfl_xor_sync(0xffffffffu, x, h);
        x = (lane & h) ? y - x : x + y;
    }
    return x;
}

// ---- out = H (D x) over blocks of `block` (<= 8192), a block of threads a block; scale = 1 /
// sqrt(block); signs: none (has 0), per value (1), one block's for every block (2).
extern "C" __global__ void lq_fold(const float* x, float* out, const float* signs, u32 block, u32 has, float scale) {
    extern __shared__ float v[];
    // During prompt projection each token has the same signs.
    u64 b0 = ((u64)blockIdx.y * gridDim.x + blockIdx.x) * block;
    if (block == 2048u && blockDim.x == 1024u) {
        // Two 32 x 32 tiles. Transform the rows, transpose through shared
        // memory and transform the columns. The XOR keeps both accesses
        // free of bank conflicts. Each lane owns its two transposed cells
        // until the final butterfly combines the tiles.
        u32 t = threadIdx.x, warp = t >> 5, lane = t & 31u;
        u32 row = warp * 32u + (warp ^ lane), col = lane * 32u + (warp ^ lane);
        float a = x[b0 + t], b = x[b0 + t + 1024u];
        if (has) {
            u32 j = has == 2u ? t : blockIdx.x * block + t;
            a *= signs[j];
            b *= signs[j + 1024u];
        }
        v[row] = lq_fwht32(a, lane);
        v[row + 1024u] = lq_fwht32(b, lane);
        __syncthreads();
        a = lq_fwht32(v[col], lane);
        b = lq_fwht32(v[col + 1024u], lane);
        v[col] = a + b;
        v[col + 1024u] = a - b;
        __syncthreads();
        out[b0 + t] = v[row] * scale;
        out[b0 + t + 1024u] = v[row + 1024u] * scale;
        return;
    }
    for (u32 i = threadIdx.x; i < block; i += blockDim.x) {
        float a = x[b0 + i];
        v[i] = has != 0u ? a * signs[has == 2u ? i : blockIdx.x * block + i] : a;
    }
    __syncthreads();
    lq_fwht(v, block, block);
    for (u32 i = threadIdx.x; i < block; i += blockDim.x) out[b0 + i] = v[i] * scale;
}

// ---- Routed experts (see lamq_metal.metal's XD).
struct XD {
    const unsigned char* gq; const unsigned char* gs; const unsigned char* gsi; const unsigned char* gso;
    const unsigned char* dq; const unsigned char* ds; const unsigned char* dsi; const unsigned char* dso;
    u32 gk, dk, gt, dt; float w; u32 _p;
};
// All experts resident: gather the selected descriptors on the device.
// Match the host's stable ascending expert order for the weighted sum.
extern "C" __global__ void lq_route(const XD* all, const float* sel, XD* tab, u32 n, u32 k, u32* bad) {
    u32 j = threadIdx.x;
    if (j >= k) return;
    u32 id = __float_as_uint(sel[j]);
    u32 rank = 0;
    for (u32 i = 0; i < k; i++) {
        u32 other = __float_as_uint(sel[i]);
        rank += other < id || (other == id && i < j);
    }
    if (id >= n) atomicExch(bad, 1u);
    XD d = all[id < n ? id : 0u];
    d.w = sel[k + j];
    tab[rank] = d;
}
#define LQ_NV 300u
__device__ __forceinline__ float lq_sign(const unsigned char* b, u32 i) { return ((b[i >> 3] >> (i & 7u)) & 1u) ? 1.f : -1.f; }
__device__ __forceinline__ float lq_sign8(const unsigned char* b, u32 i) { return ((signed char)b[i & 15u]) < 0 ? -1.f : 1.f; }
__device__ __forceinline__ float lq_e4m3(u32 b) {
    float s = (b & 0x80u) ? -1.f : 1.f;
    u32 e = (b >> 3) & 15u, m = b & 7u;
    if (e == 15u && m == 7u) return 0.f;
    if (e == 0u) return s * ((float)m / 8.f) * 0.015625f;
    return s * (1.f + (float)m / 8.f) * exp2f((float)((int)e - 7));
}
__constant__ float LQ_E2M1[16] = { 0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f };
__device__ __forceinline__ float lq_dot_nv(const unsigned char* q, const unsigned char* bs, u32 n, float outer, const float* x, u32 lane) {
    float acc = 0.f;
    LqRow rw = lq_row(q);
    for (u32 g = lane; g < n / 8u; g += 32u) {
        u32 v = (u32)lq_rd(rw.w, rw.boff, 32u * g, n * 4u);
        float s = 0.f;
        for (u32 u = 0; u < 8u; u++) s += LQ_E2M1[(v >> (4u * u)) & 15u] * x[8u * g + u];
        acc += s * (lq_e4m3(bs[g / 2u]) * outer);
    }
    return warp_sum(acc);
}
// The four rows a warp computes in a routed expert share one input vector.
template <u32 bits>
__device__ __forceinline__ void lq_x4(const unsigned char* q, const unsigned char* scl, const float* tab, const float* x,
                                      float* out, u32 n_out, u32 n_in, u32 s) {
    u32 wp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    u32 r = (blockIdx.x * 8u + wp) * 4u;
    if (r >= n_out) return;
    u32 rb = n_in * bits / 8u;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (u32 g = lane; g < n_in / 8u; g += 32u) {
        const float4* xs = (const float4*)(x + 8u * g);
        float4 a = xs[0], b = xs[1];
        #pragma unroll
        for (u32 j = 0; j < 4u; j++) {
            LqRow rw = lq_row(q + (u64)(r + j) * rb);
            u64 v = lq_trellis8<bits>(rw, n_in, g);
            acc[j] = lq_acc8<bits, true>(acc[j], v, tab, a, b);
        }
    }
    #pragma unroll
    for (u32 j = 0; j < 4u; j++) {
        float d = warp_sum(acc[j]) * f16u(scl + 2ull * (r + j));
        if (lane == 0u) out[(u64)s * n_out + r + j] = d;
    }
}
// One side's rows of slot s: 256 threads, 4 rows a warp; the side's table in shared memory.
__device__ void lq_xrows(u32 k, const unsigned char* q, const unsigned char* scl, const unsigned char* nvs, const float* tab,
                         const float* x, float* out, u32 n_out, u32 n_in, u32 s, float* tt) {
    u32 tl = k <= 4u ? 4096u : (k < 200u ? (1u << (k - 100u)) : 0u);
    for (u32 i = threadIdx.x; i < tl; i += 256u) tt[i] = tab[i];
    __syncthreads();
    if (((u64)x & 15ull) == 0ull && (n_out & 3u) == 0u) {
        if (k == 2u) return lq_x4<2>(q, scl, tt, x, out, n_out, n_in, s);
        if (k == 3u) return lq_x4<3>(q, scl, tt, x, out, n_out, n_in, s);
        if (k == 4u) return lq_x4<4>(q, scl, tt, x, out, n_out, n_in, s);
    }
    u32 wp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    for (u32 j = 0; j < 4u; j++) {
        u32 r = (blockIdx.x * 8u + wp) * 4u + j;
        if (r >= n_out) break;
        float d;
        if (k == LQ_NV) {
            d = lq_dot_nv(q + (u64)r * (n_in / 2u), scl + (u64)r * (n_in / 16u), n_in, f32u(nvs), x, lane);
        } else {
            u32 rb = lq_row_bytes(k, n_in);
            d = warp_sum(lq_dot(k, q + (u64)r * rb, rb, n_in, tt, x, lane, 32u)) * f16u(scl + 2ull * r);
        }
        if (lane == 0u) out[(u64)s * n_out + r] = d;
    }
}
// Slots with an nvfp4r gate/up side: x rotated per block of 16 with its signs into xn[s].
// During a prompt, slot s uses the input of token ptok[s].
extern "C" __global__ void lq_xnv(const XD* xt, const float* x, float* xn, u32 h, const u32* ptok) {
    u32 s = blockIdx.y, b = blockIdx.x * 64u + threadIdx.x;
    const XD& e = xt[s];
    if (e.gk != LQ_NV || b >= h / 16u) return;
    if (ptok) x += (u64)ptok[s] * h;
    float v[16];
    for (u32 i = 0; i < 16u; i++) v[i] = x[16u * b + i] * lq_sign8(e.gsi, i);
    for (u32 hh = 1; hh < 16u; hh *= 2u)
        for (u32 i = 0; i < 8u; i++) {
            u32 a = (i / hh) * 2u * hh + i % hh;
            float u = v[a], w = v[a + hh];
            v[a] = u + w;
            v[a + hh] = u - w;
        }
    for (u32 i = 0; i < 16u; i++) xn[(u64)s * h + 16u * b + i] = v[i] * 0.25f;
}
extern "C" __global__ void __launch_bounds__(256) lq_xgu(const XD* xt, const float* tabs, const float* x, float* g, u32 n_out, u32 n_in,
                                                         const float* xn) {
    __shared__ float tt[4096];
    u32 s = blockIdx.y;
    const XD& e = xt[s];
    lq_xrows(e.gk, e.gq, e.gs, e.gso, tabs + e.gt, e.gk == LQ_NV ? xn + (u64)s * n_in : x, g, n_out, n_in, s, tt);
}
extern "C" __global__ void __launch_bounds__(256) lq_xdn(const XD* xt, const float* tabs, const float* a, float* d, u32 n_out, u32 n_in) {
    __shared__ float tt[4096];
    u32 s = blockIdx.y;
    const XD& e = xt[s];
    lq_xrows(e.dk, e.dq, e.ds, e.dso, tabs + e.dt, a + (u64)s * n_in, d, n_out, n_in, s, tt);
}
// Per slot: the gate/up output transform, silu(gate) * up, the down input transform: a[s].
extern "C" __global__ void lq_xmid(const XD* xt, const float* g, float* a, u32 mi, float s_gu, float s_in) {
    __shared__ float v[2048];
    __shared__ float w[1024];
    u32 s = blockIdx.x, m = 2u * mi;
    const XD& e = xt[s];
    for (u32 i = threadIdx.x; i < m; i += blockDim.x) v[i] = g[(u64)s * m + i];
    __syncthreads();
    if (e.gk != LQ_NV && e.gso != 0) {
        lq_fwht(v, m, m);
        for (u32 i = threadIdx.x; i < m; i += blockDim.x) v[i] = v[i] * s_gu * lq_sign(e.gso, i);
        __syncthreads();
    }
    bool nv = e.dk == LQ_NV;
    for (u32 i = threadIdx.x; i < mi; i += blockDim.x) {
        float gv = v[i];
        float t = gv / (1.0f + expf(-gv)) * v[mi + i];
        w[i] = t * (nv ? lq_sign8(e.dsi, i) : lq_sign(e.dsi, i));
    }
    __syncthreads();
    lq_fwht(w, mi, nv ? 16u : mi);
    float sc = nv ? 0.25f : s_in;
    for (u32 i = threadIdx.x; i < mi; i += blockDim.x) a[(u64)s * mi + i] = w[i] * sc;
}
// Per slot: the down output transform of d[s] in place.
extern "C" __global__ void lq_xunf(const XD* xt, float* d, u32 h, float s_out) {
    __shared__ float v[4096];
    u32 s = blockIdx.x;
    const XD& e = xt[s];
    if (e.dk == LQ_NV || e.dso == 0) return;
    float* ds = d + (u64)s * h;
    for (u32 i = threadIdx.x; i < h; i += blockDim.x) v[i] = ds[i];
    __syncthreads();
    lq_fwht(v, h, h);
    for (u32 i = threadIdx.x; i < h; i += blockDim.x) ds[i] = v[i] * s_out * lq_sign(e.dso, i);
}
extern "C" __global__ void lq_xsum(const XD* xt, const float* d, float* y, u32 h, u32 k, u32 add) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h) return;
    float acc = add ? y[i] : 0.f;
    for (u32 s = 0; s < k; s++) acc += xt[s].w * d[(u64)s * h + i];
    y[i] = acc;
}

// ---- The hyper-connection read (see lamq_metal.metal's lq_hca1 / lq_hca2 / lq_hcb).
extern "C" __global__ void __launch_bounds__(1024) lq_hca1(const float* xw, const float* y, const float* inj, const float* w,
                                                           const float* signs, float* xn, float* xf, u32 h, u32 hc, u32 post,
                                                           float eps, u32 block) {
    __shared__ float v[1024];
    __shared__ float red[32];
    u32 i = blockIdx.x * 1024u + threadIdx.x, s = i / h, s0 = s * h;
    float g = post ? 2.0f / (1.0f + expf(-inj[s] * (1.0f / (float)hc))) : 0.f;
    float ss = 0.f;
    for (u32 j = threadIdx.x; j < h; j += 1024u) {
        float a = xw[s0 + j];
        if (post) a += y[j] * g;
        ss += a * a;
    }
    float tot = block_sum(ss, red);
    float k = rsqrtf(tot / (float)h + eps);
    float a = xw[i];
    if (post) a += y[i - s0] * g;
    float o = a * k * w[i];
    xn[i] = o;
    v[threadIdx.x] = o * signs[i];
    __syncthreads();
    lq_fwht(v, 1024u, min(block, 1024u));
    xf[i] = v[threadIdx.x];
}
// Resolve the sizes at the call site so the eight-way butterfly of
// Qwen4's four 2048-wide streams can stay entirely in registers.
__device__ __forceinline__ void lq_hca_finish(float* xw, const float* y, const float* inj, float* xf, u32 i, u32 h, u32 hc,
                                             u32 post, u32 nb, u32 bb, float fscale) {
    float t[8];
    for (u32 b = 0; b < nb; b++) t[b] = xf[b * 1024u + i];
    for (u32 hh = 1; hh < bb; hh *= 2u)
        for (u32 b = 0; b < nb; b++)
            if ((b & hh) == 0u) {
                float u = t[b], q = t[b + hh];
                t[b] = u + q;
                t[b + hh] = u - q;
            }
    for (u32 b = 0; b < nb; b++) xf[b * 1024u + i] = t[b] * fscale;
    if (post)
        for (u32 b = 0; b < nb; b++) {
            u32 e = b * 1024u + i, s = e / h;
            xw[e] += y[e - s * h] * (2.0f / (1.0f + expf(-inj[s] * (1.0f / (float)hc))));
        }
}
extern "C" __global__ void lq_hca2(float* xw, const float* y, const float* inj, float* xf, u32 h, u32 hc, u32 post, u32 block,
                                   float fscale) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    u32 n = h * hc, nb = n / 1024u, bb = block / 1024u;
    if (i >= 1024u) return;
    if (h == 2048u && hc == 4u && block == 8192u)
        lq_hca_finish(xw, y, inj, xf, i, 2048u, 4u, post, 8u, 8u, fscale);
    else
        lq_hca_finish(xw, y, inj, xf, i, h, hc, post, nb, bb, fscale);
}
extern "C" __global__ void __launch_bounds__(256) lq_hcb(const unsigned char* wq, const float* sc, const float* lo, const float* xn,
                                                         float* out, const float* signs, u32 h, u32 hc, u32 lr, u32 kind, u32 rb,
                                                         u32 has_scale, u32 block, float fscale, float act) {
    __shared__ float xs[1024];
    __shared__ float tab[4096];
    u32 tl = kind <= 4u ? 4096u : (kind < 200u ? (1u << (kind - 100u)) : 0u);
    u32 n_out = h * hc;
    for (u32 i = threadIdx.x; i < tl; i += 256u) tab[i] = sc[n_out + i];
    for (u32 i = threadIdx.x; i < lr; i += 256u) {
        float u = lo[i] * act;
        xs[i] = u / (1.0f + expf(-u)) * signs[i];
    }
    __syncthreads();
    lq_fwht(xs, lr, block);
    for (u32 i = threadIdx.x; i < lr; i += 256u) xs[i] *= fscale;
    __syncthreads();
    u32 wp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    u32 i = blockIdx.x * 8u + wp;
    if (i >= h) return;
    float acc = 0.f;
    for (u32 s = 0; s < hc; s++) {
        u32 r = s * h + i;
        float d = warp_sum(lq_dot(kind, wq + (u64)r * rb, rb, lr, tab, xs, lane, 32u));
        if (has_scale) d *= sc[r];
        acc += xn[s * h + i] / (1.0f + expf(-d));
    }
    if (lane == 0u) out[i] = acc * (1.0f / (float)hc);
}

// ---- The other ops of the graph.
// RMSNorm of rows (a block a row): out = x pre / rms * w (w: n values, or each row's at r ws).
extern "C" __global__ void k_norm(const float* x, float* out, const float* w, u32 n, float eps, u32 has_w, u32 add, u32 xs, u32 os,
                                  float pre, u32 ws) {
    __shared__ float red[32];
    const float* xr = x + (u64)blockIdx.x * xs;
    float* o = out + (u64)blockIdx.x * os;
    const float* wr = w + (u64)blockIdx.x * ws;
    float s = 0.f;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i] * pre;
        s += v * v;
    }
    float k = rsqrtf(block_sum(s, red) / (float)n + eps);
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i] * pre * k;
        if (has_w) v *= wr[i];
        if (add) o[i] += v; else o[i] = v;
    }
}
// Elementwise (dec_ew's modes): 0 a p0, 2 (a p0 + b p1) p2, 3 silu(a p0), 4 the hyper-connection
// read (p0 streams n apart, times p2), 5 its write (out[s m + i] += a[i] 2 sigmoid(b[s] p1), m =
// p0).
extern "C" __global__ void k_ew(const float* a, const float* b, float* out, u32 n, u32 kind, float p0, float p1, float p2) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (kind == 4u) {
        u32 hc = (u32)p0;
        float s = 0.f;
        for (u32 j = 0; j < hc; j++) s += b[j * n + i] / (1.0f + expf(-a[j * n + i]));
        out[i] = s * p2;
        return;
    }
    if (kind == 5u) {
        u32 m = (u32)p0, s = i / m;
        out[i] += a[i - s * m] * (2.0f / (1.0f + expf(-b[s] * p1)));
        return;
    }
    float v = a[i];
    if (kind == 0u) out[i] = v * p0;
    else if (kind == 3u) {
        float u = v * p0;
        out[i] = u / (1.0f + expf(-u));
    } else out[i] = (v * p0 + b[i] * p1) * p2;
}
extern "C" __global__ void k_glu(const float* g, const float* u, float* out, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = g[i];
    out[i] = a / (1.0f + expf(-a)) * u[i];
}
// The top k of n router logits (ties to the lower index), softmax over them: ids (as bits) then
// weights into sel. One block of threads >= n (<= 1024).
extern "C" __global__ void k_topk(const float* logits, float* sel, u32 n, u32 k) {
    __shared__ float bv[32];
    __shared__ u32 bi[32];
    __shared__ float chosen[32];
    u32 tid = threadIdx.x, lane = tid & 31u, w = tid >> 5, nw = (blockDim.x + 31u) >> 5;
    float v = tid < n ? logits[tid] : -LQ_INF;
    for (u32 j = 0; j < k; j++) {
        float m = warp_max(v);
        u32 idx = v == m ? tid : 0xffffffffu;
        for (int o = 16; o > 0; o >>= 1) idx = min(idx, __shfl_xor_sync(0xffffffffu, idx, o));
        if (lane == 0u) { bv[w] = m; bi[w] = idx; }
        __syncthreads();
        float best = bv[0];
        u32 bidx = bi[0];
        for (u32 i = 1; i < nw; i++)
            if (bv[i] > best || (bv[i] == best && bi[i] < bidx)) { best = bv[i]; bidx = bi[i]; }
        if (tid == bidx) v = -LQ_INF;
        if (tid == 0u) { sel[j] = __uint_as_float(bidx); chosen[j] = best; }
        __syncthreads();
    }
    if (tid == 0u) {
        float m = chosen[0], s = 0.f;
        for (u32 j = 0; j < k; j++) { float e = expf(chosen[j] - m); chosen[j] = e; s += e; }
        for (u32 j = 0; j < k; j++) sel[k + j] = chosen[j] / s;
    }
}
// Partial sums of u = A x over chunks of 1024 inputs: block c r + k writes u[c r + k].
extern "C" __global__ void k_lora_down(const float* a, const float* x, float* u, u32 n_in, u32 r) {
    __shared__ float red[32];
    u32 k = blockIdx.x % r, c = blockIdx.x / r;
    u32 i0 = c * 1024u, i1 = min(i0 + 1024u, n_in);
    const float* ar = a + (u64)k * n_in;
    float s = 0.f;
    for (u32 i = i0 + threadIdx.x; i < i1; i += blockDim.x) s += ar[i] * x[i];
    s = block_sum(s, red);
    if (threadIdx.x == 0u) u[blockIdx.x] = s;
}
// The n-gram gate: per stream s (a block each), a = k_s . q_s / sqrt(n), then out = sigmoid(sign(a)
// sqrt(max(|a|, 1e-6))) v.
extern "C" __global__ void k_ple_gate(const float* k, const float* q, const float* v, float* out, u32 n) {
    __shared__ float red[32];
    u32 s = blockIdx.x;
    const float* ks = k + (u64)s * n;
    const float* qs = q + (u64)s * n;
    float acc = 0.f;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) acc += ks[i] * qs[i];
    float a = block_sum(acc, red) / sqrtf((float)n);
    float m = sqrtf(fmaxf(fabsf(a), 1e-6f));
    float g = a > 0.f ? m : (a < 0.f ? -m : 0.f);
    float sg = 1.0f / (1.0f + expf(-g));
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) out[(u64)s * n + i] = sg * v[i];
}
// Causal depthwise conv of kernel kc with SiLU over dim channels, the state [kc - 1, dim] shifted.
extern "C" __global__ void k_gdn_conv(const float* x, float* out, float* st, const float* w, u32 dim, u32 kc) {
    u32 ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= dim) return;
    float xv = x[ch], s = 0.f;
    for (u32 j = 0; j + 1 < kc; j++) s += w[ch * kc + j] * st[j * dim + ch];
    s += w[ch * kc + kc - 1u] * xv;
    out[ch] = s / (1.0f + expf(-s));
    for (u32 j = 0; j + 2 < kc; j++) st[j * dim + ch] = st[(j + 1) * dim + ch];
    st[(kc - 2u) * dim + ch] = xv;
}
// The gated delta rule of one token, a block per value head (lamq_metal.metal / metal_decode's
// gdn_rule_body: thread (part, j) keeps rows 32 part .. of column j of the head's state), then the
// gated RMSNorm. cst: decay_coef[nv], dt_bias[nv], norm_w[hdv]. flags: 1 tiled, 2 sigmoid gate.
extern "C" __global__ void __launch_bounds__(1024) k_gdn_rule(const float* c, const float* z, const float* b, const float* a, float* out,
                                                              float* state, const float* cst, u32 nk, u32 nv, u32 key_dim, u32 flags,
                                                              float eps, float qscale, u32 hdk, u32 hdv) {
    __shared__ float qs[256], ks[256], red[1024], red2[32];
    u32 hv = blockIdx.x, tid = threadIdx.x, np = hdk / 32u;
    u32 hk = (flags & 1u) ? hv % nk : hv / (nv / nk);
    u32 part = tid / hdv, j = tid % hdv;
    u64 so = (u64)hv * hdk * hdv + (u64)part * 32u * hdv + j;
    float* S = state + so;
    float vj = c[2u * key_dim + hv * hdv + j];
    float zz = tid < hdv ? z[hv * hdv + j] : 0.f;
    float q = 0.f, k = 0.f;
    if (tid < hdk) {
        q = c[hk * hdk + tid];
        k = c[key_dim + hk * hdk + tid];
        qs[tid] = q;
        ks[tid] = k;
    }
    float qq = block_sum(tid < hdk ? q * q : 0.f, red2);
    float kk = block_sum(tid < hdk ? k * k : 0.f, red2);
    float qinv = 1.0f / sqrtf(qq + 1e-6f) * qscale;
    float kinv = 1.0f / sqrtf(kk + 1e-6f);
    float beta = 1.0f / (1.0f + expf(-b[hv]));
    float ga = a[hv] + cst[nv + hv];
    float sp = ga > 20.f ? ga : logf(1.0f + expf(ga));
    float decay = expf(cst[hv] * sp);
    // Load the state only once the decay and gate are ready, limiting register spills.
    float s[32], kv = 0.f;
    for (u32 d = 0; d < 32u; d++) {
        s[d] = S[(u64)d * hdv] * decay;
        kv += s[d] * (ks[part * 32u + d] * kinv);
    }
    red[part * hdv + j] = kv;
    __syncthreads();
    float kvm = 0.f;
    for (u32 i = 0; i < np; i++) kvm += red[i * hdv + j];
    float delta = (vj - kvm) * beta;
    float o = 0.f;
    for (u32 d = 0; d < 32u; d++) {
        s[d] += (ks[part * 32u + d] * kinv) * delta;
        o += s[d] * (qs[part * 32u + d] * qinv);
        S[(u64)d * hdv] = s[d];
    }
    __syncthreads();
    red[part * hdv + j] = o;
    __syncthreads();
    float ov = 0.f;
    if (tid < hdv)
        for (u32 i = 0; i < np; i++) ov += red[i * hdv + j];
    float rr = rsqrtf(block_sum(tid < hdv ? ov * ov : 0.f, red2) / (float)hdv + eps);
    if (tid < hdv) {
        float gt = (flags & 2u) ? 1.0f / (1.0f + expf(-zz)) : zz / (1.0f + expf(-zz));
        out[hv * hdv + j] = ov * rr * cst[2u * nv + j] * gt;
    }
}
// Attention inputs of one token: blocks nh query heads, nkv key heads, nkv value heads, a thread a
// dimension (hd threads): per-head RMSNorm (optional), RoPE (cs: half cos then half sin) of the
// queries into qo and of the keys into the cache at pos; values copied.
extern "C" __global__ void k_qk_rope(const float* qkv, float* qo, float* kc, float* vc, const float* qn, const float* kn, u32 nh, u32 nkv,
                                     u32 hd, u32 half_rot, u32 q_stride, u32 k_off, u32 v_off, u32 pos, u32 has_qn, u32 has_kn, float eps,
                                     const float* cs) {
    __shared__ float buf[512];
    __shared__ float red[32];
    u32 h = blockIdx.x, i = threadIdx.x;
    u32 kind = h < nh ? 0u : (h < nh + nkv ? 1u : 2u);
    u32 hh = kind == 0u ? h : (kind == 1u ? h - nh : h - nh - nkv);
    float v = kind == 0u ? qkv[hh * q_stride + i] : (kind == 1u ? qkv[k_off + hh * hd + i] : qkv[v_off + hh * hd + i]);
    bool norm = kind == 0u ? has_qn != 0u : (kind == 1u ? has_kn != 0u : false);
    float ss = block_sum(v * v, red);
    if (norm) {
        v = v * rsqrtf(ss / (float)hd + eps);
        v *= kind == 0u ? qn[i] : kn[i];
    }
    if (kind == 2u) {
        vc[((u64)pos * nkv + hh) * hd + i] = v;
        return;
    }
    buf[i] = v;
    __syncthreads();
    if (i < 2u * half_rot) {
        u32 j = i % half_rot;
        float co = cs[j], si = cs[half_rot + j];
        float x1 = buf[j], x2 = buf[j + half_rot];
        v = i < half_rot ? x1 * co - x2 * si : x2 * co + x1 * si;
    }
    if (kind == 0u) qo[hh * hd + i] = v;
    else kc[((u64)pos * nkv + hh) * hd + i] = v;
}
// QSA indexer key of one token (one block, a thread a dimension): raw key to row pos; value row
// pos the block's pooled key (mean, RMSNorm, RoPE with the block start's cs) when the token ends a
// block, else zeros.
extern "C" __global__ void k_qsa_key(const float* k, float* kc, float* vc, const float* w, u32 d, u32 r, u32 half_rot, u32 pos, float eps,
                                     const float* cs) {
    __shared__ float m[512];
    __shared__ float red[32];
    u32 i = threadIdx.x;
    float kv = k[i];
    kc[(u64)pos * d + i] = kv;
    float out = 0.f;
    if ((pos + 1u) % r == 0u) {
        float s = 0.f;
        for (u32 q = pos + 1u - r; q < pos; q++) s += kc[(u64)q * d + i];
        s += kv;
        s *= 1.0f / (float)r;
        float ss = block_sum(s * s, red);
        float v = (s * rsqrtf(ss / (float)d + eps)) * w[i];
        m[i] = v;
        __syncthreads();
        out = v;
        if (i < 2u * half_rot) {
            u32 c = i % half_rot;
            float co = cs[c], si = cs[half_rot + c];
            float x1 = m[c], x2 = m[c + half_rot];
            out = i < half_rot ? x1 * co - x2 * si : x2 * co + x1 * si;
        }
    }
    vc[(u64)pos * d + i] = out;
}
// QSA block scores of one token past `top` complete blocks: queries normed and rotated, then
// block b's score = scale sum_h relu(q_h . pooled key b). Blocks of 256 threads.
extern "C" __global__ void k_qsa_score(const float* q, const float* vc, const float* w, float* sc, u32 nh, u32 d, u32 half_rot, u32 r,
                                       u32 top, u32 pos, float eps, float scale, const float* cs) {
    __shared__ float tmp[1024];
    __shared__ float qn[1024];
    __shared__ float qr[8];
    u32 nb = (pos + 1u) / r;
    if (nb <= top) return;
    u32 tid = threadIdx.x, n = nh * d;
    if (tid < nh) {
        float ss = 0.f;
        for (u32 a = 0; a < d; a++) {
            float v = q[tid * d + a];
            ss += v * v;
        }
        qr[tid] = rsqrtf(ss / (float)d + eps);
    }
    __syncthreads();
    for (u32 i = tid; i < n; i += blockDim.x) tmp[i] = (q[i] * qr[i / d]) * w[i % d];
    __syncthreads();
    for (u32 i = tid; i < n; i += blockDim.x) {
        u32 h = i / d, c = i % d;
        float v = tmp[i];
        if (c < 2u * half_rot) {
            u32 e = c % half_rot;
            float co = cs[e], si = cs[half_rot + e];
            float x1 = tmp[h * d + e], x2 = tmp[h * d + e + half_rot];
            v = c < half_rot ? x1 * co - x2 * si : x2 * co + x1 * si;
        }
        qn[i] = v;
    }
    __syncthreads();
    u32 b = blockIdx.x * blockDim.x + tid;
    if (b >= nb) return;
    const float* kb = vc + ((u64)b * r + r - 1u) * d;
    float s = 0.f;
    for (u32 h = 0; h < nh; h++) {
        float dt = 0.f;
        for (u32 a = 0; a < d; a++) dt += qn[h * d + a] * kb[a];
        s += fmaxf(dt, 0.f);
    }
    sc[b] = s * scale;
}
__device__ __forceinline__ u32 qsa_order(float s) {
    u32 b = __float_as_uint(s);
    if (b == 0x80000000u) b = 0;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
// The top `top` blocks of nb scores (ties to the lower block), radix select, one block of 1024:
// their positions in block order, r each, then the incomplete tail up to pos.
extern "C" __global__ void __launch_bounds__(1024) k_qsa_topk(const float* sc, u32* sel, u32 top, u32 r, u32 pos) {
    __shared__ u32 hist[256];
    __shared__ u32 sh[2];
    __shared__ u32 tot[2][32];
    u32 nb = (pos + 1u) / r;
    if (nb <= top) return;
    u32 tid = threadIdx.x, nt = blockDim.x, lane = tid & 31u, wp = tid >> 5;
    u32 prefix = 0, mask = 0, need = top;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (u32 i = tid; i < 256u; i += nt) hist[i] = 0u;
        __syncthreads();
        for (u32 b = tid; b < nb; b += nt) {
            u32 k = qsa_order(sc[b]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0u) {
            u32 acc = 0;
            for (int dg = 255; dg >= 0; dg--) {
                u32 c = hist[dg];
                if (acc + c >= need) {
                    sh[0] = prefix | ((u32)dg << shift);
                    sh[1] = need - acc;
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
        prefix = sh[0];
        need = sh[1];
        mask |= 255u << shift;
        __syncthreads();
    }
    u32 T = prefix;
    u32 ch = (nb + nt - 1u) / nt;
    u32 lo = min(nb, tid * ch), hi = min(nb, lo + ch);
    u32 ngt = 0, neq = 0;
    for (u32 b = lo; b < hi; b++) {
        u32 k = qsa_order(sc[b]);
        ngt += k > T ? 1u : 0u;
        neq += k == T ? 1u : 0u;
    }
    // Exclusive prefix sums over the threads (warp scans, then the warps').
    u32 gx = ngt, ex = neq;
    for (int o = 1; o < 32; o <<= 1) {
        u32 a = __shfl_up_sync(0xffffffffu, gx, o), c = __shfl_up_sync(0xffffffffu, ex, o);
        if (lane >= (u32)o) { gx += a; ex += c; }
    }
    if (lane == 31u) { tot[0][wp] = gx; tot[1][wp] = ex; }
    gx -= ngt;
    ex -= neq;
    __syncthreads();
    for (u32 s = 0; s < wp; s++) { gx += tot[0][s]; ex += tot[1][s]; }
    u32 o = gx + min(ex, need), er = ex;
    for (u32 b = lo; b < hi; b++) {
        u32 k = qsa_order(sc[b]);
        bool take = k > T || (k == T && er < need);
        if (k == T) er++;
        if (take) {
            for (u32 j = 0; j < r; j++) sel[o * r + j] = b * r + j;
            o++;
        }
    }
    u32 tail = nb * r;
    for (u32 q = tail + tid; q <= pos; q += nt) sel[top * r + q - tail] = q;
}
// Attention of one query head (a block of 256 threads) over the cache: positions 0 .. pos, or the
// ones QSA chose (sel, past `top` complete blocks of r), scores scaled, softmax, values summed;
// gate: out *= sigmoid(gate[h gs + i]). The scores in sc (a row of `cap` floats a head).
extern "C" __global__ void __launch_bounds__(256) k_attn(const float* q, const float* kc, const float* vc, float* out, const float* gate,
                                                         u32 gs, u32 has_gate, const u32* sel, u32 nh, u32 nkv, u32 hd, float scale,
                                                         u32 pos, u32 r, u32 top, float* sc, u32 cap) {
    __shared__ float red[32];
    __shared__ float qs[512];
    u32 h = blockIdx.x, kvh = h / (nh / nkv), tid = threadIdx.x, lane = tid & 31u, wp = tid >> 5;
    u32 nb = (pos + 1u) / r;
    bool use_sel = nb > top;
    u32 n = use_sel ? top * r + pos + 1u - nb * r : pos + 1u;
    if (n > cap) n = cap;
    float* s = sc + (u64)h * cap;
    for (u32 i = tid; i < hd; i += 256u) qs[i] = q[h * hd + i] * scale;
    __syncthreads();
    u64 rs = (u64)nkv * hd;
    for (u32 j = wp; j < n; j += 8u) {
        u32 p = use_sel ? sel[j] : j;
        const float* kr = kc + (u64)p * rs + (u64)kvh * hd;
        float d = 0.f;
        for (u32 i = lane; i < hd; i += 32u) d += kr[i] * qs[i];
        d = warp_sum(d);
        if (lane == 0u) s[j] = d;
    }
    __syncthreads();
    float m = -LQ_INF;
    for (u32 j = tid; j < n; j += 256u) m = fmaxf(m, s[j]);
    m = warp_max(m);
    if (lane == 0u) red[wp] = m;
    __syncthreads();
    m = red[0];
    for (u32 i = 1; i < 8u; i++) m = fmaxf(m, red[i]);
    __syncthreads();
    float l = 0.f;
    for (u32 j = tid; j < n; j += 256u) {
        float e = expf(s[j] - m);
        s[j] = e;
        l += e;
    }
    l = block_sum(l, red);
    __syncthreads();
    for (u32 i = tid; i < hd; i += 256u) {
        float acc = 0.f;
        #pragma unroll 8
        for (u32 j = 0; j < n; j++) {
            u32 p = use_sel ? sel[j] : j;
            acc += s[j] * vc[(u64)p * rs + (u64)kvh * hd + i];
        }
        float o = acc / l;
        if (has_gate) o *= 1.0f / (1.0f + expf(-gate[h * gs + i]));
        out[h * hd + i] = o;
    }
}

// ---- A prompt pass's routed experts (see lamq_metal.metal's lq_pgemm / lq_pcomb).
// The prompt arena is 256-byte aligned and the input rows are multiples of eight floats.
__device__ __forceinline__ float lq_pair8(const float* w, const float* x) {
    const float4* xv = (const float4*)x;
    float4 a = xv[0], b = xv[1];
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float d = 0.f;
    #pragma unroll
    for (u32 u = 0; u < 8u; u++) d += w[u] * v[u];
    return d;
}

template <u32 bits>
__device__ __forceinline__ void lq_trellis_weights(float* w, const float* tab, LqRow rw, u32 n, u32 g) {
    u64 v = lq_trellis8<bits>(rw, n, g);
    #pragma unroll
    for (u32 u = 0; u < 8u; u++) w[u] = tab[(u32)(v >> ((7u - u) * bits)) & 4095u];
}

// out[p, r] = scale_r * (row r of side `side` of pair p's expert . x of pair p) for the pairs of
// a tile (up to 8 consecutive pairs of one expert: tiles holds the first pair and the count),
// each row's codes decoded once for the tile. x of pair p: row ptok[p] (by_pair 0) or row p.
// Grid (n_out / 32, tiles), 256 threads, 4 rows a warp. Table-code kinds only.
__device__ __forceinline__ void lq_tile(const unsigned char* q, const unsigned char* scl, const float* scales, const float* tab,
                                       const float* x, float* out, u32 n_out, u32 n_in, u32 k, u32 by_pair,
                                       const u32* ptok, u32 p0, u32 cnt, float* tt) {
    u32 tl = k <= 4u ? 4096u : (1u << (k - 100u));
    for (u32 i = threadIdx.x; i < tl; i += 256u) tt[i] = tab[i];
    __syncthreads();
    const u32 n = n_in, rb = lq_row_bytes(k, n);
    const float* xs[8];
    for (u32 c = 0; c < 8u; c++) {
        u32 pc = p0 + min(c, cnt - 1u);
        xs[c] = x + (u64)(by_pair != 0u ? pc : ptok[pc]) * n;
    }
    u32 wp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    for (u32 j = 0; j < 4u; j++) {
        u32 r = (blockIdx.x * 8u + wp) * 4u + j;
        if (r >= n_out) break;
        LqRow rw = lq_row(q + (u64)r * rb);
        float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        for (u32 g = lane; g < n / 8u; g += 32u) {
            float w[8];
            if (k == 2u) lq_trellis_weights<2>(w, tt, rw, n, g);
            else if (k == 3u) lq_trellis_weights<3>(w, tt, rw, n, g);
            else if (k == 4u) lq_trellis_weights<4>(w, tt, rw, n, g);
            else if (k == 1u) {
                u64 v = lq_rd(rw.w, rw.boff, (n - 8u - 8u * g) * k, rb * 8u);
                for (u32 u = 0; u < 8u; u++) w[u] = tt[(u32)(v >> ((7u - u) * k)) & 4095u];
            } else {
                u32 b = k - 100u, mask = (1u << b) - 1u;
                u64 v = lq_rd(rw.w, rw.boff, 8u * b * g, rb * 8u);
                for (u32 u = 0; u < 8u; u++) w[u] = tt[(u32)(v >> (b * u)) & mask];
            }
            for (u32 c = 0; c < 8u; c++) {
                if (c >= cnt) break;
                acc[c] += lq_pair8(w, xs[c] + 8u * g);
            }
        }
        float s = scales ? scales[r] : f16u(scl + 2ull * r);
        for (u32 c = 0; c < 8u; c++) {
            float d = warp_sum(acc[c]);
            if (lane == 0u && c < cnt) out[(u64)(p0 + c) * n_out + r] = d * s;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) lq_pgemm(const XD* xd, const float* tabs, const float* x, float* out, u32 n_out, u32 n_in,
                                                           u32 side, u32 by_pair, const u32* tiles, const u32* ptok) {
    __shared__ float tt[4096];
    const u32 p0 = tiles[2u * blockIdx.y], cnt = tiles[2u * blockIdx.y + 1u];
    const XD& e = xd[p0];
    const u32 k = side == 0u ? e.gk : e.dk;
    if (k == LQ_NV) return;
    const unsigned char* q = side == 0u ? e.gq : e.dq;
    const unsigned char* scl = side == 0u ? e.gs : e.ds;
    const float* tab = tabs + (side == 0u ? e.gt : e.dt);
    lq_tile(q, scl, nullptr, tab, x, out, n_out, n_in, k, by_pair, ptok, p0, cnt, tt);
}

// Dense prompt projections use the same packed rows as the decode plan.
// The scales are float and the table follows them. Inputs are in token order.
extern "C" __global__ void __launch_bounds__(256) lq_dense(const unsigned char* q, const float* scales, const float* x, float* out,
                                                          u32 n_out, u32 n_in, u32 k, u32 tokens) {
    __shared__ float tt[4096];
    u32 p0 = 8u * blockIdx.y;
    lq_tile(q, nullptr, scales, scales + n_out, x, out, n_out, n_in, k, 1u, nullptr, p0, min(8u, tokens - p0), tt);
}

// Low-rank prompt updates. Each warp writes one component of A x using
// the original input. The up projection reads contiguous rows of B transposed.
extern "C" __global__ void lq_pdown(const float* a, const float* x, float* u, u32 n, u32 r, float scale) {
    u32 k = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (k >= r) return;
    u32 t = blockIdx.y, lane = threadIdx.x & 31u;
    const float4* ax = (const float4*)(a + (u64)k * n);
    const float4* xx = (const float4*)(x + (u64)t * n);
    float acc = 0.f;
    for (u32 i = lane; i < n / 4u; i += 32u) {
        float4 q = ax[i], v = xx[i];
        acc += q.x * v.x;
        acc += q.y * v.y;
        acc += q.z * v.z;
        acc += q.w * v.w;
    }
    float d = warp_sum(acc);
    if (!lane) u[(u64)t * r + k] = d * scale;
}

extern "C" __global__ void lq_pup(const float* bt, const float* u, float* y, u32 n, u32 r) {
    u32 i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    u32 t = blockIdx.y;
    float v = y[(u64)t * n + i];
    for (u32 k = 0; k < r; ++k) v += bt[(u64)k * n + i] * u[(u64)t * r + k];
    y[(u64)t * n + i] = v;
}

// The nvfp4r tiles of the same batch. Both sides take rotated inputs by pair.
// Apply each 16-value block's scale to the two octets as in lq_dot_nv.
extern "C" __global__ void __launch_bounds__(256) lq_pnv(const XD* xd, const float* x, float* out, u32 n_out, u32 n_in,
                                                        u32 side, const u32* tiles) {
    const u32 p0 = tiles[2u * blockIdx.y], cnt = tiles[2u * blockIdx.y + 1u];
    const XD& e = xd[p0];
    if ((side == 0u ? e.gk : e.dk) != LQ_NV) return;
    const unsigned char* q = side == 0u ? e.gq : e.dq;
    const unsigned char* scl = side == 0u ? e.gs : e.ds;
    const float outer = f32u(side == 0u ? e.gso : e.dso);
    u32 wp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    for (u32 j = 0; j < 4u; j++) {
        u32 r = (blockIdx.x * 8u + wp) * 4u + j;
        if (r >= n_out) break;
        LqRow rw = lq_row(q + (u64)r * (n_in / 2u));
        const unsigned char* bs = scl + (u64)r * (n_in / 16u);
        float acc[8] = {};
        for (u32 g = lane; g < n_in / 8u; g += 32u) {
            u32 v = (u32)lq_rd(rw.w, rw.boff, 32u * g, n_in * 4u);
            float scale = lq_e4m3(bs[g / 2u]) * outer;
            float w[8];
            for (u32 u = 0; u < 8u; u++) w[u] = LQ_E2M1[(v >> (4u * u)) & 15u];
            for (u32 c = 0; c < 8u; c++) {
                if (c >= cnt) break;
                acc[c] += lq_pair8(w, x + (u64)(p0 + c) * n_in + 8u * g) * scale;
            }
        }
        for (u32 c = 0; c < 8u; c++) {
            float d = warp_sum(acc[c]);
            if (lane == 0u && c < cnt) out[(u64)(p0 + c) * n_out + r] = d;
        }
    }
}

// y[t] += sum over token t's pairs (tp: k pair indices in ascending expert order, then their k
// routing weights) of w d[pair]: grid (h / 256, tokens).
extern "C" __global__ void lq_pcomb(const float* d, float* y, const u32* tp, u32 h, u32 k) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= h) return;
    const u32* l = tp + (u64)t * 2u * k;
    float acc = y[(u64)t * h + i];
    for (u32 j = 0; j < k; j++) {
        u32 pr = l[j];
        if (pr == 0xffffffffu) continue;
        acc += __uint_as_float(l[k + j]) * d[(u64)pr * h + i];
    }
    y[(u64)t * h + i] = acc;
}
