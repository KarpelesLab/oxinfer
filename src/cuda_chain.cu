// Greedy chains on the device (`CudaPlan::greedy`, `cuda_chain.rs`). Compiled without
// `--use_fast_math` (no flush of subnormals) and with every product and sum an explicit
// `__fmul_rn` / `__fadd_rn` / `__fsub_rn` (no contraction): the host's bits.
typedef unsigned int u32;
typedef unsigned long long u64;

// The input row of a pass whose token the device chose: row `*tok` of a token table,
// dequantized as the host's `Table::row` (the same operations in the same order), times
// `scale` (skipped when it is 1, where the host's product is the value itself), into `out`
// (`n` floats). A thread per 32 values (a block, or a 32-value run of a 256-value K-quant
// super-block). Kinds (`EK_*` in cuda_chain.rs): GGUF rows of `rb` bytes at `q` (F32, F16,
// BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q4_K, Q5_K, Q6_K); oxinfer's int8 rows (`q`, f32
// scales per 32 at `s`); its Q4_0-layout rows (`q`, f16 scales at `s`, bf16 affine offsets per
// `group` at `o`, or none when `o` is 0). As Metal's `dec_embed`.
struct EmP {
    const unsigned char* q;
    const unsigned char* s;
    const unsigned char* o;
    float* out;
    const u32* tok;
    u32 n;
    u32 rb;
    u32 group;
    u32 kind;
    float scale;
    u32 _pad;
};

__device__ __forceinline__ float emb_h(const unsigned char* b) {
    unsigned short v = (unsigned short)(b[0] | (b[1] << 8));
    // (IEEE half to float: exact, subnormals included.)
    u32 sign = (u32)(v & 0x8000) << 16, e = (v >> 10) & 31, m = v & 1023;
    u32 bits;
    if (e == 0) {
        if (m == 0) {
            bits = sign;
        } else {
            // Normalize the subnormal half.
            int sh = 0;
            while ((m & 1024) == 0) {
                m <<= 1;
                sh++;
            }
            m &= 1023;
            bits = sign | ((u32)(127 - 15 + 1 - sh) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = sign | 0x7f800000u | (m << 13);
    } else {
        bits = sign | ((e + 127 - 15) << 23) | (m << 13);
    }
    return __uint_as_float(bits);
}
__device__ __forceinline__ float emb_bf(unsigned short v) { return __uint_as_float((u32)v << 16); }

extern "C" __global__ void chain_embed(EmP p) {
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.n / 32) return;
    u32 row = *p.tok;
    float* y = p.out + c * 32;
    float v[32];
    const unsigned char* R = p.q + (u64)row * p.rb;
    switch (p.kind) {
    case 0: {  // F32 (the bits as stored)
        const unsigned char* b = R + c * 128;
        for (u32 l = 0; l < 32; l++)
            v[l] = __uint_as_float((u32)b[4 * l] | ((u32)b[4 * l + 1] << 8) | ((u32)b[4 * l + 2] << 16) | ((u32)b[4 * l + 3] << 24));
        break;
    }
    case 1: {  // F16
        const unsigned char* b = R + c * 64;
        for (u32 l = 0; l < 32; l++) v[l] = emb_h(b + 2 * l);
        break;
    }
    case 2: {  // BF16
        const unsigned char* b = R + c * 64;
        for (u32 l = 0; l < 32; l++) v[l] = emb_bf((unsigned short)(b[2 * l] | (b[2 * l + 1] << 8)));
        break;
    }
    case 3: {  // Q8_0
        const unsigned char* b = R + c * 34;
        float d = emb_h(b);
        for (u32 l = 0; l < 32; l++) v[l] = __fmul_rn((float)(signed char)b[2 + l], d);
        break;
    }
    case 4: {  // Q4_0
        const unsigned char* b = R + c * 18;
        float d = emb_h(b);
        for (u32 j = 0; j < 16; j++) {
            v[j] = __fmul_rn((float)((int)(b[2 + j] & 15) - 8), d);
            v[j + 16] = __fmul_rn((float)((int)(b[2 + j] >> 4) - 8), d);
        }
        break;
    }
    case 5: {  // Q4_1
        const unsigned char* b = R + c * 20;
        float d = emb_h(b), m = emb_h(b + 2);
        for (u32 j = 0; j < 16; j++) {
            v[j] = __fadd_rn(__fmul_rn((float)(b[4 + j] & 15), d), m);
            v[j + 16] = __fadd_rn(__fmul_rn((float)(b[4 + j] >> 4), d), m);
        }
        break;
    }
    case 6: {  // Q5_0
        const unsigned char* b = R + c * 22;
        float d = emb_h(b);
        u32 qh = (u32)b[2] | ((u32)b[3] << 8) | ((u32)b[4] << 16) | ((u32)b[5] << 24);
        for (u32 j = 0; j < 16; j++) {
            u32 h0 = ((qh >> j) << 4) & 0x10, h1 = (qh >> (j + 12)) & 0x10;
            v[j] = __fmul_rn((float)((int)((b[6 + j] & 15) | h0) - 16), d);
            v[j + 16] = __fmul_rn((float)((int)((b[6 + j] >> 4) | h1) - 16), d);
        }
        break;
    }
    case 7: {  // Q5_1
        const unsigned char* b = R + c * 24;
        float d = emb_h(b), m = emb_h(b + 2);
        u32 qh = (u32)b[4] | ((u32)b[5] << 8) | ((u32)b[6] << 16) | ((u32)b[7] << 24);
        for (u32 j = 0; j < 16; j++) {
            u32 h0 = ((qh >> j) << 4) & 0x10, h1 = (qh >> (j + 12)) & 0x10;
            v[j] = __fadd_rn(__fmul_rn((float)((b[8 + j] & 15) | h0), d), m);
            v[j + 16] = __fadd_rn(__fmul_rn((float)((b[8 + j] >> 4) | h1), d), m);
        }
        break;
    }
    case 8: {  // Q2_K: 32 values = the two 16-value sub-blocks (h = 0, 1) of (n, j)
        const unsigned char* b = R + (c / 8) * 84;
        u32 cc = c % 8, n = cc / 4, j = cc % 4;
        float d = emb_h(b + 80), mn = emb_h(b + 82);
        for (u32 h = 0; h < 2; h++) {
            unsigned char s = b[8 * n + 2 * j + h];
            float dl = __fmul_rn(d, (float)(s & 15)), ml = __fmul_rn(mn, (float)(s >> 4));
            for (u32 l = 0; l < 16; l++) {
                float t = __fmul_rn(dl, (float)((b[16 + 32 * n + 16 * h + l] >> (2 * j)) & 3));
                v[16 * h + l] = __fsub_rn(t, ml);
            }
        }
        break;
    }
    case 9:     // Q4_K
    case 10: {  // Q5_K
        bool five = p.kind == 10;
        const unsigned char* b = R + (c / 8) * (five ? 176 : 144);
        u32 cc = c % 8, j = cc / 2, h = cc % 2;
        const unsigned char* sc = b + 4;
        float d = emb_h(b), mn = emb_h(b + 2);
        u32 s, m;
        if (cc < 4) {
            s = sc[cc] & 63;
            m = sc[cc + 4] & 63;
        } else {
            s = (sc[cc + 4] & 15) | ((sc[cc - 4] >> 6) << 4);
            m = (sc[cc + 4] >> 4) | ((sc[cc] >> 6) << 4);
        }
        float d1 = __fmul_rn(d, (float)s), m1 = __fmul_rn(mn, (float)m);
        const unsigned char* qs = b + (five ? 48 : 16) + 32 * j;
        for (u32 l = 0; l < 32; l++) {
            u32 q = (qs[l] >> (4 * h)) & 15;
            if (five && (b[16 + l] & (1u << cc)) != 0) q += 16;
            float t = __fmul_rn(d1, (float)q);
            v[l] = __fsub_rn(t, m1);
        }
        break;
    }
    case 11: {  // Q6_K: run `part` of the 128-value half `n`
        const unsigned char* b = R + (c / 8) * 210;
        u32 cc = c % 8, n = cc / 4, part = cc % 4;
        const unsigned char* ql = b + 64 * n;
        const unsigned char* qh = b + 128 + 32 * n;
        const unsigned char* sc = b + 192 + 8 * n;
        float d = emb_h(b + 208);
        for (u32 l = 0; l < 32; l++) {
            u32 lo = (part & 1) != 0 ? ql[l + 32] : ql[l];
            lo = (part & 2) != 0 ? lo >> 4 : lo & 15;
            int q = (int)(lo | (((qh[l] >> (2 * part)) & 3) << 4)) - 32;
            float ds = __fmul_rn(d, (float)(signed char)sc[l / 16 + 2 * part]);
            v[l] = __fmul_rn(ds, (float)q);
        }
        break;
    }
    case 20: {  // oxinfer int8
        const signed char* q = (const signed char*)p.q + (u64)row * p.n + c * 32;
        float s = ((const float*)p.s)[(u64)row * (p.n / 32) + c];
        for (u32 l = 0; l < 32; l++) v[l] = __fmul_rn((float)q[l], s);
        break;
    }
    case 21: {  // oxinfer Q4 (Q4_0 layout, optional affine offsets)
        const unsigned char* q = p.q + (u64)row * (p.n / 2) + c * 16;
        float d = emb_h(p.s + 2 * ((u64)row * (p.n / 32) + c));
        float m = 0.f;
        if (p.o != 0) {
            const unsigned char* ob = p.o + 2 * ((u64)row * (p.n / p.group) + c * 32 / p.group);
            m = emb_bf((unsigned short)(ob[0] | (ob[1] << 8)));
        }
        for (u32 j = 0; j < 16; j++) {
            v[j] = __fadd_rn(__fmul_rn((float)((int)(q[j] & 15) - 8), d), m);
            v[j + 16] = __fadd_rn(__fmul_rn((float)((int)(q[j] >> 4) - 8), d), m);
        }
        break;
    }
    default:
        for (u32 l = 0; l < 32; l++) v[l] = 0.f;
    }
    if (p.scale == 1.0f) {
        for (u32 l = 0; l < 32; l++) y[l] = v[l];
    } else {
        for (u32 l = 0; l < 32; l++) y[l] = __fmul_rn(v[l], p.scale);
    }
}

// The argmax of a pass's logits (`n` floats at `x`), the host's rule (`crate::sampler::argmax`):
// the first index of the largest value above -inf, NaNs never win, 0 when nothing does. Each
// block of 256 threads takes 1024 values (4 consecutive a thread) and writes its (value bits,
// index) to `part + 2 blockIdx.x`; `chain_amax_fin` (one block of 1024) then writes the token
// to `tok`.
__device__ __forceinline__ void am_pick(float& bv, u32& bi, float v, u32 i) {
    if (v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
    }
}
__device__ __forceinline__ void am_warp(float& bv, u32& bi) {
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, m);
        u32 oi = __shfl_xor_sync(0xffffffffu, bi, m);
        am_pick(bv, bi, ov, oi);
    }
}
extern "C" __global__ void chain_amax_part(const float* x, u32 n, u32* part) {
    __shared__ float tv[8];
    __shared__ u32 ti[8];
    float bv = -__int_as_float(0x7f800000);
    u32 bi = 0xffffffffu;
    u32 i0 = blockIdx.x * 1024 + threadIdx.x * 4;
    for (u32 j = 0; j < 4; j++) {
        u32 i = i0 + j;
        if (i < n) {
            float v = x[i];
            if (v > bv) {
                bv = v;
                bi = i;
            }
        }
    }
    am_warp(bv, bi);
    u32 w = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) {
        tv[w] = bv;
        ti[w] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (u32 k = 1; k < 8; k++) am_pick(bv, bi, tv[k], ti[k]);
        part[2 * blockIdx.x] = __float_as_uint(bv);
        part[2 * blockIdx.x + 1] = bi;
    }
}
extern "C" __global__ void chain_amax_fin(const u32* part, u32 np, u32* tok) {
    __shared__ float tv[32];
    __shared__ u32 ti[32];
    float bv = -__int_as_float(0x7f800000);
    u32 bi = 0xffffffffu;
    for (u32 k = threadIdx.x; k < np; k += blockDim.x) am_pick(bv, bi, __uint_as_float(part[2 * k]), part[2 * k + 1]);
    am_warp(bv, bi);
    u32 w = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) {
        tv[w] = bv;
        ti[w] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (u32 k = 1; k < blockDim.x / 32; k++) am_pick(bv, bi, tv[k], ti[k]);
        *tok = bi == 0xffffffffu ? 0u : bi;
    }
}

// `n` floats from `src` to `dst` (a chain's copy of the recurrent states before a pass that may
// be undone, and back).
extern "C" __global__ void chain_copy(const float* src, float* dst, u64 n) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// ---- Sampled chains (`CudaPlan::sampled`) ------------------------------------------------------
//
// The token of a pass chosen as the host's `DeviceSampling::pick` chooses it from the logits
// the repetition penalty was applied to and the uniform the host drew for the pass (what
// `Sampler::sample` does): the same operations in the same order, so the same token, bit for
// bit. The temperature draw over the whole vocabulary (`sample_full`): the weights
// `fast_exp((l - max) * inv_t)` with their sums per 1024 in order (`samp_w`), then the first
// token at which `u * total` less the weights in token order (in double precision, rounded
// at each subtraction) is at most 0 (`samp_draw`). A cut draw (top-k, top-p, min-p,
// `cut_candidates`): the candidates ranked, their weights' prefix sums and the cuts, drawn in
// rank order (`samp_cut`), or, past `CCAP` candidates, a flag and the logits copied for the
// host to choose.

#define NEG_INF (-__int_as_float(0x7f800000))

// The host's `crate::kernels::fast_exp`, operation for operation (Rust's `clamp` lets NaN
// through, `round` is half away from zero, `as i32` gives 0 for NaN).
__device__ __forceinline__ float fexp(float x) {
    if (x < -87.0f) x = -87.0f;
    if (x > 88.0f) x = 88.0f;
    float fx = roundf(__fmul_rn(x, 1.44269504088896340736f));
    float r = __fsub_rn(__fsub_rn(x, __fmul_rn(fx, 0.6933594f)), __fmul_rn(fx, -2.1219444e-4f));
    float p = __fadd_rn(0.008333334f, __fmul_rn(r, 0.0013888889f));
    p = __fadd_rn(0.041666668f, __fmul_rn(r, p));
    p = __fadd_rn(0.16666667f, __fmul_rn(r, p));
    p = __fadd_rn(0.5f, __fmul_rn(r, p));
    p = __fadd_rn(1.0f, __fmul_rn(r, p));
    p = __fadd_rn(1.0f, __fmul_rn(r, p));
    int fi = isnan(fx) ? 0 : (int)fx;
    return __fmul_rn(__int_as_float((fi + 127) << 23), p);
}

// The repetition penalty (`apply_repetition_penalty`): a thread per word of the bit set `seen`
// (`nw` words), its tokens below `n`: positive logits divided by `pen`, negative multiplied.
extern "C" __global__ void samp_pen(float* x, u32 n, const u64* seen, u32 nw, float pen) {
    u32 w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= nw) return;
    u64 b = seen[w];
    while (b) {
        u32 t = w * 64 + (u32)(__ffsll((long long)b) - 1);
        b &= b - 1;
        if (t < n) {
            float l = x[t];
            x[t] = l < 0.f ? __fmul_rn(l, pen) : __fdiv_rn(l, pen);
        }
    }
}

// Marks `*tok` in `seen` and clears the flag (a greedy pass with a repetition penalty).
extern "C" __global__ void samp_mark(const u32* tok, u64* seen, u32* flag) {
    u32 t = *tok;
    atomicOr(&seen[t / 64], 1ull << (t % 64));
    *flag = 0;
}

// `full_weights`: each weight into `w` and each 1024's sum, in order, into `csum` (a block of
// 256 threads per 1024 logits). All zero when the largest logit (at `*amax`) is -inf or NaN.
extern "C" __global__ void samp_w(const float* x, u32 n, const u32* amax, float inv_t, float* w, float* csum) {
    __shared__ float sw[1024];
    float mx = x[*amax];
    bool live = !(mx == NEG_INF || isnan(mx));
    u32 base = blockIdx.x * 1024;
    for (u32 j = 0; j < 4; j++) {
        u32 o = threadIdx.x + 256 * j, i = base + o;
        float e = 0.f;
        if (i < n && live) {
            float l = x[i];
            e = l > NEG_INF ? fexp(__fmul_rn(__fsub_rn(l, mx), inv_t)) : 0.f;
        }
        sw[o] = e;
        if (i < n) w[i] = e;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        u32 m = n - base < 1024 ? n - base : 1024;
        float s = 0.f;
        for (u32 k = 0; k < m; k++) s = __fadd_rn(s, sw[k]);
        csum[blockIdx.x] = s;
    }
}

// The total of the 1024s' sums `csum` (`nch`) in double precision, in order (`full_weights`):
// read into shared memory by the block, added by its first thread (a block-wide call).
__device__ double csum_total(const float* csum, u32 nch) {
    __shared__ float sc[1024];
    __shared__ double tot;
    double t = 0.0;
    for (u32 c0 = 0; c0 < nch; c0 += 1024) {
        u32 m = nch - c0 < 1024 ? nch - c0 : 1024;
        __syncthreads();
        for (u32 c = threadIdx.x; c < m; c += blockDim.x) sc[c] = csum[c0 + c];
        __syncthreads();
        if (threadIdx.x == 0)
            for (u32 c = 0; c < m; c++) t = __dadd_rn(t, (double)sc[c]);
    }
    if (threadIdx.x == 0) tot = t;
    __syncthreads();
    t = tot;
    __syncthreads();
    return t;
}

// The first (`last` 0) or last (1) index of a positive value of `w` (`n`), or 0 when none:
// a block of 1024.
__device__ u32 pos_index(const float* w, u32 n, int last) {
    __shared__ u32 best;
    if (threadIdx.x == 0) best = last ? 0u : 0xffffffffu;
    __syncthreads();
    u32 mine = last ? 0u : 0xffffffffu;
    bool any = false;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
        if (w[i] > 0.f) {
            any = true;
            if (last) mine = i;
            else if (i < mine) mine = i;
        }
    }
    if (any) {
        if (last) atomicMax(&best, mine);
        else atomicMin(&best, mine);
    }
    __syncthreads();
    u32 r = best == 0xffffffffu ? 0u : best;
    __syncthreads();
    return r;
}

// A step `S -> RN(S - x)` of the draw's double-precision subtraction while `S` stays in one
// binade (an integer count `V` of its ulp, in [2^52, 2^53)): `V - d`, where `d` is `x` in ulps
// rounded to nearest, and at an exact half the even result: `d0` when `V` is even, `d1` when
// odd. Composed in order (`fcomp`: `a` then `b`), saturated past 2^54 (a value that far below
// the binade ends the run at an earlier step).
struct Fn2 {
    u64 d0, d1;
};
#define SCAP (1ull << 54)
__device__ __forceinline__ u64 fsat(u64 a) { return a > SCAP ? SCAP : a; }
__device__ __forceinline__ Fn2 fcomp(Fn2 a, Fn2 b) {
    Fn2 c;
    c.d0 = fsat(a.d0 + ((a.d0 & 1) ? b.d1 : b.d0));
    c.d1 = fsat(a.d1 + ((a.d1 & 1) ? b.d0 : b.d1));
    return c;
}
// `x` (a weight, 0 when not positive) in ulps of the binade with biased exponent `E`.
__device__ __forceinline__ Fn2 fstep(float x, u32 E) {
    Fn2 f = {0, 0};
    if (!(x > 0.f)) return f;
    u32 xb = __float_as_uint(x), ex = (xb >> 23) & 0xff;
    u64 m = xb & 0x7fffffu;
    int e2 = ex == 0 ? -149 : (int)ex - 150;
    if (ex != 0) m |= 0x800000u;
    int s = e2 - (int)E + 1075;
    if (s >= 0) {
        u64 y = s >= 30 ? (1ull << 53) : m << s;
        if (y > (1ull << 53)) y = 1ull << 53;
        f.d0 = f.d1 = y;
    } else {
        int sh = -s;
        if (sh >= 25) return f;
        u64 y0 = m >> sh, rem = m & ((1ull << sh) - 1), half = 1ull << (sh - 1);
        if (rem > half) {
            f.d0 = f.d1 = y0 + 1;
        } else if (rem < half) {
            f.d0 = f.d1 = y0;
        } else {
            // V - y0 - 1/2 rounds to the even one of V - y0 and V - y0 - 1.
            f.d0 = y0 + (y0 & 1);
            f.d1 = y0 + ((y0 & 1) ^ 1);
        }
    }
    return f;
}
__device__ __forceinline__ double fmake(u32 E, long long v) {
    return __longlong_as_double((long long)(((u64)E << 52) | ((u64)v & ((1ull << 52) - 1))));
}

#define DITEMS 8
// `sample_full`'s draw (`draw_weights`): `r = u * total` (the 1024s' sums `csum`, `nch` of
// them, added in double precision in order), then, over the positive weights of `w` in token
// order, `r -= w` until `r <= 0`: that token (the last positive weight when `r` stays above 0,
// 0 when there is none) into `*tok`. A block of 1024 runs the subtractions 8192 at a time:
// within a binade of `r` they are integer sums of the weights in ulps (`Fn2`, a block scan),
// exactly the rounded steps; the first step that leaves the binade (or reaches 0) is done in
// double precision as it is, and the run goes on after it.
extern "C" __global__ void __launch_bounds__(1024) samp_draw(const float* w, u32 n, const float* csum, u32 nch, const float* uslot, u32* tok,
                                     u32* flag, u64* seen, float pen) {
    __shared__ double sS;
    __shared__ u32 sb, sev, sans;
    __shared__ int smode, sdone;
    __shared__ Fn2 wt[32];
    u32 lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    double t = csum_total(csum, nch);
    if (threadIdx.x == 0) {
        double r = __dmul_rn((double)*uslot, t);
        sS = r;
        sb = 0;
        sdone = 0;
        smode = isnan(r) ? 2 : (r == 0.0 ? 1 : 0);
    }
    __syncthreads();
    u32 ans = 0;
    if (smode == 1) {
        ans = pos_index(w, n, 0);
    } else if (smode == 2) {
        ans = pos_index(w, n, 1);
    } else {
        // The next run's weights, loaded while this one is scanned (`pb`: their first index).
        float xn[DITEMS];
        u32 pb = 0xffffffffu;
        for (;;) {
            double S = sS;
            u32 b = sb;
            if (b >= n) {
                ans = pos_index(w, n, 1);
                break;
            }
            u64 Sb = (u64)__double_as_longlong(S);
            u32 E = (u32)((Sb >> 52) & 0x7ff);
            long long Sm = (long long)((Sb & ((1ull << 52) - 1)) | (1ull << 52));
            u32 i0 = b + threadIdx.x * DITEMS;
            float xv[DITEMS];
            Fn2 f[DITEMS];
            Fn2 acc = {0, 0};
            for (u32 j = 0; j < DITEMS; j++) {
                u32 i = i0 + j;
                xv[j] = b == pb ? xn[j] : (i < n ? w[i] : 0.f);
            }
            pb = b + blockDim.x * DITEMS;
            for (u32 j = 0; j < DITEMS; j++) {
                u32 i = pb + threadIdx.x * DITEMS + j;
                xn[j] = i < n ? w[i] : 0.f;
            }
            for (u32 j = 0; j < DITEMS; j++) {
                f[j] = fstep(xv[j], E);
                acc = j == 0 ? f[0] : fcomp(acc, f[j]);
            }
            // The block's exclusive scan of `acc`.
            Fn2 inc = acc;
            for (int o = 1; o < 32; o <<= 1) {
                Fn2 g;
                g.d0 = __shfl_up_sync(0xffffffffu, inc.d0, o);
                g.d1 = __shfl_up_sync(0xffffffffu, inc.d1, o);
                if ((int)lane >= o) inc = fcomp(g, inc);
            }
            Fn2 exc;
            exc.d0 = __shfl_up_sync(0xffffffffu, inc.d0, 1);
            exc.d1 = __shfl_up_sync(0xffffffffu, inc.d1, 1);
            if (lane == 0) exc.d0 = exc.d1 = 0;
            if (lane == 31) wt[wid] = inc;
            if (threadIdx.x == 0) sev = 0xffffffffu;
            __syncthreads();
            if (wid == 0) {
                Fn2 v = wt[lane];
                for (int o = 1; o < 32; o <<= 1) {
                    Fn2 g;
                    g.d0 = __shfl_up_sync(0xffffffffu, v.d0, o);
                    g.d1 = __shfl_up_sync(0xffffffffu, v.d1, o);
                    if ((int)lane >= o) v = fcomp(g, v);
                }
                Fn2 e;
                e.d0 = __shfl_up_sync(0xffffffffu, v.d0, 1);
                e.d1 = __shfl_up_sync(0xffffffffu, v.d1, 1);
                if (lane == 0) e.d0 = e.d1 = 0;
                wt[lane] = e;
            }
            __syncthreads();
            Fn2 pre = fcomp(wt[wid], exc);
            long long V = Sm - (long long)((Sm & 1) ? pre.d1 : pre.d0);
            int myev = -1;
            for (u32 j = 0; j < DITEMS; j++) {
                u64 d = (V & 1) ? f[j].d1 : f[j].d0;
                long long Vn = V - (long long)d;
                if (xv[j] > 0.f && Vn < (1ll << 52) + 1) {
                    myev = (int)j;
                    break;
                }
                V = Vn;
            }
            if (myev >= 0) atomicMin(&sev, threadIdx.x * DITEMS + (u32)myev);
            __syncthreads();
            u32 ev = sev;
            if (ev == 0xffffffffu) {
                if (threadIdx.x == blockDim.x - 1) {
                    sS = fmake(E, V);
                    sb = b + blockDim.x * DITEMS;
                }
            } else if (myev >= 0 && threadIdx.x * DITEMS + (u32)myev == ev) {
                // V: the value before the step, exact.
                double r = __dsub_rn(fmake(E, V), (double)xv[myev]);
                if (r <= 0.0) {
                    sans = b + ev;
                    sdone = 1;
                } else {
                    sS = r;
                    sb = b + ev + 1;
                }
            }
            __syncthreads();
            if (sdone) {
                ans = sans;
                break;
            }
        }
    }
    if (threadIdx.x == 0) {
        *tok = ans;
        *flag = 0;
        if (pen != 1.0f) atomicOr(&seen[ans / 64], 1ull << (ans % 64));
    }
}

// The rank order of a cut draw (`rank_cmp`): decreasing logit (NaN as -inf, `f32::total_cmp`'s
// order), then increasing token id: the larger key first.
__device__ __forceinline__ u32 ordk(float v) {
    if (isnan(v)) v = NEG_INF;
    u32 b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ u64 rkey(float v, u32 i) { return ((u64)ordk(v) << 32) | (u64)(0xffffffffu - i); }

// One stage (k, j) of a bitonic sort of keys[0 .. P), decreasing, in shared memory (then a
// barrier).
__device__ __forceinline__ void bitonic_stage(u64* keys, u32 P, u32 k, u32 j) {
    for (u32 i = threadIdx.x; i < P; i += blockDim.x) {
        u32 l = i ^ j;
        if (l > i) {
            u64 a = keys[i], b = keys[l];
            bool desc = (i & k) == 0;
            if (desc ? a < b : a > b) {
                keys[i] = b;
                keys[l] = a;
            }
        }
    }
    __syncthreads();
}
// Bitonic sort of keys[0 .. P) (P a power of two, at most CCAP), decreasing: the same
// compare-exchanges in the same order as stage after stage in shared memory, so the same
// result. From 1024 keys (a block of 1024) each warp holds 32 R consecutive keys in registers
// (key 32 r + lane of its run as v[r], R = P / 1024): the stages within a run exchange through
// registers and shuffles, only the longer ones go through shared memory.
__device__ __forceinline__ void bitonic_desc(u64* keys, u32 P) {
    constexpr u32 RM = CCAP / 1024;
    if (P < 1024 || blockDim.x != 1024) {
        for (u32 k = 2; k <= P; k <<= 1)
            for (u32 j = k >> 1; j > 0; j >>= 1) bitonic_stage(keys, P, k, j);
        return;
    }
    u32 R = P / 1024, lane = threadIdx.x & 31, seg = 32 * R, sb = (threadIdx.x >> 5) * seg;
    u64 v[RM];
#pragma unroll
    for (u32 r = 0; r < RM; r++)
        if (r < R) v[r] = keys[sb + 32 * r + lane];
    for (u32 k = 2; k <= P; k <<= 1) {
        u32 j = k >> 1;
        if (j >= seg) {
#pragma unroll
            for (u32 r = 0; r < RM; r++)
                if (r < R) keys[sb + 32 * r + lane] = v[r];
            __syncthreads();
            for (; j >= seg; j >>= 1) bitonic_stage(keys, P, k, j);
#pragma unroll
            for (u32 r = 0; r < RM; r++)
                if (r < R) v[r] = keys[sb + 32 * r + lane];
        }
        for (; j > 0; j >>= 1) {
            if (j >= 32) {
                u32 d = j / 32;
#pragma unroll
                for (u32 dd = 1; dd < RM; dd <<= 1) {
                    if (dd != d) continue;
#pragma unroll
                    for (u32 r = 0; r < RM; r++) {
                        if (r >= R || (r & dd) != 0) continue;
                        u32 i = sb + 32 * r + lane;
                        bool desc = (i & k) == 0;
                        u64 a = v[r], b = v[r ^ dd];
                        if (desc ? a < b : a > b) {
                            v[r] = b;
                            v[r ^ dd] = a;
                        }
                    }
                }
            } else {
                bool low = (lane & j) == 0;
#pragma unroll
                for (u32 r = 0; r < RM; r++) {
                    if (r >= R) continue;
                    u64 a = v[r], b = __shfl_xor_sync(0xffffffffu, a, j);
                    bool desc = ((sb + 32 * r + lane) & k) == 0;
                    u64 hi = a > b ? a : b, lo = a > b ? b : a;
                    v[r] = desc == low ? hi : lo;
                }
            }
        }
    }
#pragma unroll
    for (u32 r = 0; r < RM; r++)
        if (r < R) keys[sb + 32 * r + lane] = v[r];
    __syncthreads();
}
// The prefix sums in rank order of a cut draw's weights `ww[0 .. cnt)` (one thread), on from
// `acc`, into `pw`, eight weights a load. With `stop`, they end at the first cut: the first
// weight below `min_p` (min-p: the cut before it) or the first sum at or above `target`
// (top-p: the cut after it), the host's cuts (`cut_candidates`: the shorter of the two), its
// index in `*m` (the candidates kept) and true; else every sum and false.
__device__ __forceinline__ bool prefix_cut(const float* ww, float* pw, u32 cnt, float& acc, bool stop, float top_p, float target,
                                           float min_p, u32& m) {
    // (Only the sums depend on one another: eight are made, stored, then checked at once.)
    for (u32 j = 0; j < cnt; j += 8) {
        float4 a = ((const float4*)ww)[j / 4], b = ((const float4*)ww)[j / 4 + 1];
        const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float p[8];
        float s = acc;
#pragma unroll
        for (u32 k = 0; k < 8; k++) {
            s = __fadd_rn(s, v[k]);
            p[k] = s;
        }
        ((float4*)pw)[j / 4] = make_float4(p[0], p[1], p[2], p[3]);
        ((float4*)pw)[j / 4 + 1] = make_float4(p[4], p[5], p[6], p[7]);
        u32 nv = cnt - j < 8 ? cnt - j : 8;
        if (stop) {
            bool hit = false;
#pragma unroll
            for (u32 k = 0; k < 8; k++)
                hit |= k < nv && ((min_p > 0.f && v[k] < min_p) || (top_p < 1.0f && p[k] >= target));
            if (hit) {
#pragma unroll
                for (u32 k = 0; k < 8; k++) {
                    if (k >= nv) break;
                    if (min_p > 0.f && v[k] < min_p) {
                        m = j + k;
                        acc = p[k];
                        return true;
                    }
                    if (top_p < 1.0f && p[k] >= target) {
                        m = j + k + 1;
                        acc = p[k];
                        return true;
                    }
                }
            }
        }
#pragma unroll
        for (u32 k = 0; k < 8; k++)
            if (k + 1 == nv) acc = p[k];
    }
    return false;
}
// (`cuda_chain.rs` defines it before the source: 8192, 4096 or 2048, as the device's shared
// memory per block allows `samp_cut`'s 12 bytes a candidate.)
#ifndef CCAP
#define CCAP 2048
#endif
// A cut draw (`cut_candidates`, then `draw_prefix`) of the penalized logits `x` (`n`), with
// `kk` (top-k: `n` for none), `top_p` and `min_p`, in five steps over the scalars `sc` ([0] tau,
// [1] the weights' total as a float, [2] the threshold's 16-bit key, [3] the tokens taken, [4]
// and [5] the candidates found above the threshold and at it):
// - `samp_tau` (without top-k): the total of the weights (`samp_w`'s `w` and `csum`) and the
//   threshold tau: the tokens taken are those whose weight is at least tau;
// - `samp_hist`: the count of the tokens taken per 16 high bits of their rank key (`hist`);
// - `samp_thr`: the largest 16-bit key at or above which `sel` of them are (with top-k
//   `sel` is k; without, `cap`: all of them when they are at most `cap`, else the first
//   `cap` by rank, which serve when a cut falls among them: the prefix sums up to a cut are
//   those of its first tokens alone), and `hist` cleared again;
// - `samp_compact`: those tokens' keys into `cand`, those above the threshold first, those at it
//   from `cand + CCAP` (at most `CCAP` each);
// - `samp_cut`: ranked (a bitonic sort), the first `sel`, their weights' prefix sums in order,
//   the cuts, the draw from `*uslot`. More than `CCAP` candidates: without top-k, those above
//   the threshold alone (the first by rank still). Otherwise (top-k with more than `CCAP`
//   candidates, or no cut among the first): `*flag` set and the logits copied into `stash`
//   (the host chooses).
extern "C" __global__ void samp_tau(const float* csum, u32 nch, u32 n, float top_p, float min_p, u32* sc) {
    double t = csum_total(csum, nch);
    if (threadIdx.x == 0) {
        float tau = min_p > 0.f ? min_p : 0.f;
        if (top_p < 1.0f) tau = fmaxf(tau, __double2float_rn(__ddiv_rn(__dmul_rn(__dsub_rn(1.0, (double)top_p), t), (double)(2ull * n))));
        sc[0] = __float_as_uint(tau);
        sc[1] = __float_as_uint(__double2float_rn(t));
    }
}
// A block of 256 per 1024 logits; `filt`: only the tokens of weight at least tau.
extern "C" __global__ void samp_hist(const float* x, const float* w, u32 n, const u32* sc, u32 filt, u32* hist) {
    float tau = __uint_as_float(sc[0]);
    u32 lane = threadIdx.x % 32;
    for (u32 j = 0; j < 4; j++) {
        u32 i = blockIdx.x * 1024 + j * 256 + threadIdx.x;
        bool act = i < n && (!filt || w[i] >= tau);
        u32 bin = act ? ordk(x[i]) >> 16 : 0u;
        u32 am = __ballot_sync(0xffffffffu, act);
        if (act) {
            u32 peers = __match_any_sync(am, bin);
            if (lane == (u32)(__ffs(peers) - 1)) atomicAdd(&hist[bin], (u32)__popc(peers));
        }
    }
}
// A block of 1024 (64 bins a thread).
extern "C" __global__ void __launch_bounds__(1024) samp_thr(u32* hist, u32 sel, u32* sc) {
    __shared__ u32 ws[32];
    __shared__ u32 s_tot;
    u32 tid = threadIdx.x, lane = tid % 32, wid = tid / 32;
    // Thread t holds bins from the top: 65535 - 64 t down (read as 16 vectors: bins 64 t' ..
    // 64 t' + 63, t' = 1023 - t, the last the top).
    u32 top = 65535 - 64 * tid, mine = 0;
    uint4 hv[16];
    const uint4* hp = (const uint4*)(hist + (top - 63));
#pragma unroll
    for (u32 q = 0; q < 16; q++) {
        hv[q] = hp[q];
        mine += hv[q].x + hv[q].y + hv[q].z + hv[q].w;
    }
    // Inclusive scan from the top.
    u32 inc = mine;
    for (int o = 1; o < 32; o <<= 1) {
        u32 v = __shfl_up_sync(0xffffffffu, inc, o);
        if ((int)lane >= o) inc += v;
    }
    if (lane == 31) ws[wid] = inc;
    __syncthreads();
    if (wid == 0) {
        u32 v = ws[lane], iv = v;
        for (int o = 1; o < 32; o <<= 1) {
            u32 u = __shfl_up_sync(0xffffffffu, iv, o);
            if ((int)lane >= o) iv += u;
        }
        ws[lane] = iv - v;
        if (lane == 31) s_tot = iv;
    }
    __syncthreads();
    u32 before = ws[wid] + inc - mine, tot = s_tot;
    if (tot <= sel) {
        if (tid == 0) sc[2] = 0;
    } else if (before < sel && before + mine >= sel) {
        u32 c = before;
        bool found = false;
#pragma unroll
        for (int q = 15; q >= 0; q--) {
            const u32 h4[4] = {hv[q].x, hv[q].y, hv[q].z, hv[q].w};
#pragma unroll
            for (int e = 3; e >= 0; e--) {
                c += h4[e];
                if (!found && c >= sel) {
                    sc[2] = top - 63 + 4 * q + e;
                    found = true;
                }
            }
        }
    }
    if (tid == 0) {
        sc[3] = tot;
        sc[4] = 0;
        sc[5] = 0;
    }
    __syncthreads();
    for (u32 i = tid; i < 16384; i += blockDim.x) ((uint4*)hist)[i] = make_uint4(0, 0, 0, 0);
}
// A block of 256 per 1024 logits.
extern "C" __global__ void samp_compact(const float* x, const float* w, u32 n, u32* sc, u32 filt, u64* cand) {
    float tau = __uint_as_float(sc[0]);
    u32 T = sc[2];
    for (u32 j = 0; j < 4; j++) {
        u32 i = blockIdx.x * 1024 + j * 256 + threadIdx.x;
        if (i < n && (!filt || w[i] >= tau)) {
            float v = x[i];
            u32 b = ordk(v) >> 16;
            if (b >= T) {
                u32 k = atomicAdd(&sc[b > T ? 4 : 5], 1u);
                if (k < CCAP) cand[(b > T ? 0 : CCAP) + k] = rkey(v, i);
            }
        }
    }
}
// `more` (no top-k, `samp_more` launched after): past `cap` candidates with no cut among the
// first, instead of the flag, their ids and prefix sums into `gid` / `gpw` and sc[8..11] (1, their
// count, the last sum's bits, the last id) for `samp_more` to go on from.
extern "C" __global__ void __launch_bounds__(1024) samp_cut(const float* x, u32 n, const u32* amax, float inv_t, u32 kk, float top_p,
                                                            float min_p, u32* sc, const u64* cand, const float* uslot,
                                                            u32* tok, u32* flag, float* stash, u64* seen, float pen, u32 cap,
                                                            u32* gid, float* gpw, u32 more) {
    // Dynamic shared memory, 12 CCAP bytes: the keys, then the prefix sums. Once ranked, the
    // first `cnt` keys give way to their token ids (the first 4 CCAP bytes) and weights (the
    // next 4 CCAP).
    extern __shared__ __align__(16) unsigned char samp_sm[];
    u64* keys = (u64*)samp_sm;
    u32* ids = (u32*)samp_sm;
    float* ww = (float*)(samp_sm + 4 * CCAP);
    float* pw = (float*)(samp_sm + 8 * CCAP);
    __shared__ u32 s_over, s_more;
    u32 tid = threadIdx.x;
    if (cap > CCAP) cap = CCAP;
    if (tid == 0) {
        s_more = 0;
        sc[8] = 0;
    }
    float mx = x[*amax];
    u32 taken = sc[3], hi = sc[4], eq = sc[5];
    bool topk = kk < n;
    bool partial = !topk && taken > cap;
    u32 sel = topk ? kk : (partial ? cap : taken);
    // Those above the threshold alone when all would not fit (they are fewer than `sel`).
    bool all = hi + eq <= CCAP;
    if (!all) sel = hi;
    u32 c = all ? hi + eq : hi;
    if (tid == 0) s_over = (topk && kk > cap) || (!all && (!partial || hi == 0));
    __syncthreads();
    u32 cnt = 0;
    if (!s_over) {
        if (taken == 0) {
            // (No token at or above tau: the most likely.)
            if (tid == 0) {
                u32 a = *amax;
                keys[0] = rkey(x[a], a);
            }
            c = sel = 1;
        } else {
            for (u32 j = tid; j < c; j += blockDim.x) keys[j] = j < hi ? cand[j] : cand[CCAP + j - hi];
        }
        cnt = sel < c ? sel : c;
        u32 P = 1;
        while (P < c) P <<= 1;
        for (u32 j = c + tid; j < P; j += blockDim.x) keys[j] = 0;
        __syncthreads();
        bitonic_desc(keys, P);
        // (Each thread's ids read before any is written over: CCAP / 1024 of them at most.)
        u32 mine[CCAP / 1024];
#pragma unroll
        for (u32 r = 0; r < CCAP / 1024; r++) {
            u32 j = tid + r * blockDim.x;
            mine[r] = j < cnt ? 0xffffffffu - (u32)keys[j] : 0u;
        }
        __syncthreads();
#pragma unroll
        for (u32 r = 0; r < CCAP / 1024; r++) {
            u32 j = tid + r * blockDim.x;
            if (j < cnt) {
                u32 i = mine[r];
                float l = x[i];
                ids[j] = i;
                ww[j] = (l > NEG_INF && mx > NEG_INF) ? fexp(__fmul_rn(__fsub_rn(l, mx), inv_t)) : 0.f;
            }
        }
        __syncthreads();
        if (tid == 0) {
            float acc = 0.f;
            u32 m = cnt;
            bool cut = false;
            if (topk) {
                // (Top-p's share is of the top-k set's sum: every sum first.)
                prefix_cut(ww, pw, cnt, acc, false, top_p, 0.f, min_p, m);
                if (top_p < 1.0f) {
                    float target = __fmul_rn(top_p, pw[kk - 1]);
                    for (u32 r = 0; r < cnt; r++) {
                        if (pw[r] >= target) {
                            if (r + 1 < m) m = r + 1;
                            cut = true;
                            break;
                        }
                    }
                }
                if (min_p > 0.f) {
                    for (u32 r = 0; r < cnt; r++) {
                        if (ww[r] < min_p) {
                            if (r < m) m = r;
                            cut = true;
                            break;
                        }
                    }
                }
            } else {
                cut = prefix_cut(ww, pw, cnt, acc, true, top_p, __fmul_rn(top_p, __uint_as_float(sc[1])), min_p, m);
            }
            if (partial && !cut && more) {
                s_more = 1;
                sc[8] = 1;
                sc[9] = cnt;
                sc[10] = __float_as_uint(pw[cnt - 1]);
                sc[11] = ids[cnt - 1];
            } else if (partial && !cut) {
                s_over = 1;
            } else {
                if (m < 1) m = 1;
                float rr = __fmul_rn(*uslot, pw[m - 1]);
                u32 pos = m - 1;
                for (u32 j = 0; j < m; j++) {
                    if (pw[j] >= rr) {
                        pos = j;
                        break;
                    }
                }
                u32 t = ids[pos];
                *tok = t;
                *flag = 0;
                if (pen != 1.0f) atomicOr(&seen[t / 64], 1ull << (t % 64));
            }
        }
        __syncthreads();
        if (s_more)
            for (u32 j = tid; j < cnt; j += blockDim.x) {
                gid[j] = ids[j];
                gpw[j] = pw[j];
            }
    }
    if (s_over) {
        for (u32 i = tid; i < n; i += blockDim.x) stash[i] = x[i];
        if (tid == 0) {
            *tok = *amax;
            *flag = 1;
        }
    }
}

// A cut draw without top-k past `samp_cut`'s first `cap` candidates with no cut among them
// (sc[8] set; else nothing): the next `cap` by rank, round after round, ranked and summed on
// from where the last round left (the same prefix sums in rank order as the host's, one
// sequential sum), until a cut falls among them or none is left: then the draw over the prefix
// sums of every round (`gid` / `gpw`: their first index at or above u times the last, the
// host's `draw_prefix`, by bisection: they do not decrease). Each round finds the rank key of its
// `cap`-th candidate among those after the last one taken by a radix select over the logits'
// order (4 passes of 8 bits over the vocabulary, a block's histogram in shared memory), then
// gathers those at or above it (those above alone when the ties at it would not fit, the host's
// choice past `rounds` rounds or when none is above).
extern "C" __global__ void __launch_bounds__(1024) samp_more(const float* x, u32 n, const u32* amax, float inv_t, float top_p,
                                                             float min_p, u32* sc, const float* w, const float* uslot, u32* tok,
                                                             u32* flag, float* stash, u64* seen, float pen, u32 cap, u32* gid,
                                                             float* gpw, u32 rounds) {
    if (sc[8] == 0) return;
    extern __shared__ __align__(16) unsigned char samp_sm[];
    u64* keys = (u64*)samp_sm;
    u32* ids = (u32*)samp_sm;
    float* ww = (float*)(samp_sm + 4 * CCAP);
    float* pw = (float*)(samp_sm + 8 * CCAP);
    __shared__ u32 hist[256];
    __shared__ u32 s_b, s_c, s_eq, s_n, s_m, s_done;
    __shared__ float s_acc;
    u32 tid = threadIdx.x;
    if (cap > CCAP) cap = CCAP;
    float tau = __uint_as_float(sc[0]), mx = x[*amax];
    float target = __fmul_rn(top_p, __uint_as_float(sc[1]));
    u32 taken = sc[3], base = sc[9], last = sc[11];
    if (tid == 0) {
        s_acc = __uint_as_float(sc[10]);
        s_done = 0;
    }
    __syncthreads();
    // done: 1 drawn up to s_m, 2 the host's.
    for (u32 round = 0; round < rounds && !s_done; round++) {
        u64 klast = rkey(x[last], last);
        // (Four logits a thread at a time, their loads in flight together.)
        auto load4 = [&](u32 i0, float* xv, float* wv) {
#pragma unroll
            for (u32 k = 0; k < 4; k++) {
                u32 i = i0 + k * blockDim.x + tid;
                xv[k] = i < n ? x[i] : NEG_INF;
                wv[k] = i < n ? w[i] : -1.f;
            }
        };
        auto elig = [&](u32 i, float xi, float wi) { return i < n && wi >= tau && rkey(xi, i) < klast; };
        if (base >= taken) {
            // (No cut among all of them: every one is drawn from.)
            if (tid == 0) {
                s_m = base;
                s_done = 1;
            }
            __syncthreads();
            break;
        }
        u32 sel = min(cap, taken - base), want = sel, above = 0, v = 0, vmask = 0;
        // (All that are left fit: no selection, v 0 takes them all.)
        bool fit = taken - base <= CCAP;
        if (tid == 0) s_eq = taken - base;
        __syncthreads();
        for (int sh = 24; sh >= 0 && !fit; sh -= 8) {
            for (u32 j = tid; j < 256; j += blockDim.x) hist[j] = 0;
            __syncthreads();
            // (A warp's lanes of one bin add once: with flat logits most share a few bins.)
            for (u32 i0 = 0; i0 < n; i0 += 4 * blockDim.x) {
                float xv[4], wv[4];
                load4(i0, xv, wv);
#pragma unroll
                for (u32 k = 0; k < 4; k++) {
                    u32 i = i0 + k * blockDim.x + tid, o = ordk(xv[k]);
                    bool act = (o & vmask) == v && elig(i, xv[k], wv[k]);
                    u32 bin = (o >> sh) & 255u, am = __ballot_sync(0xffffffffu, act);
                    if (act) {
                        u32 peers = __match_any_sync(am, bin);
                        if ((tid & 31) == (u32)(__ffs(peers) - 1)) atomicAdd(&hist[bin], (u32)__popc(peers));
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                u32 c = 0, b = 255;
                for (; b > 0; b--) {
                    if (c + hist[b] >= want) break;
                    c += hist[b];
                }
                s_b = b;
                s_c = c;
                s_eq = hist[b];
            }
            __syncthreads();
            above += s_c;
            want -= s_c;
            v |= s_b << sh;
            vmask |= 255u << sh;
            __syncthreads();
        }
        u32 eq = s_eq;
        bool all = above + eq <= CCAP;
        if (!all && above == 0) {
            if (tid == 0) s_done = 2;
            __syncthreads();
            break;
        }
        if (tid == 0) s_n = 0;
        __syncthreads();
        for (u32 i0 = 0; i0 < n; i0 += 4 * blockDim.x) {
            float xv[4], wv[4];
            load4(i0, xv, wv);
#pragma unroll
            for (u32 k = 0; k < 4; k++) {
                u32 i = i0 + k * blockDim.x + tid, o = ordk(xv[k]);
                bool act = (all ? o >= v : o > v) && elig(i, xv[k], wv[k]);
                u32 am = __ballot_sync(0xffffffffu, act), lane = tid & 31, at = 0;
                if (lane == 0 && am) at = atomicAdd(&s_n, (u32)__popc(am));
                at = __shfl_sync(0xffffffffu, at, 0);
                if (act) keys[at + __popc(am & ((1u << lane) - 1u))] = rkey(xv[k], i);
            }
        }
        __syncthreads();
        u32 c = s_n, cnt = all ? sel : c;
        u32 P = 1;
        while (P < c) P <<= 1;
        for (u32 j = c + tid; j < P; j += blockDim.x) keys[j] = 0;
        __syncthreads();
        bitonic_desc(keys, P);
        u32 mine[CCAP / 1024];
#pragma unroll
        for (u32 r = 0; r < CCAP / 1024; r++) {
            u32 j = tid + r * blockDim.x;
            mine[r] = j < cnt ? 0xffffffffu - (u32)keys[j] : 0u;
        }
        __syncthreads();
#pragma unroll
        for (u32 r = 0; r < CCAP / 1024; r++) {
            u32 j = tid + r * blockDim.x;
            if (j < cnt) {
                u32 i = mine[r];
                float l = x[i];
                ids[j] = i;
                ww[j] = (l > NEG_INF && mx > NEG_INF) ? fexp(__fmul_rn(__fsub_rn(l, mx), inv_t)) : 0.f;
            }
        }
        __syncthreads();
        if (tid == 0) {
            float acc = s_acc;
            u32 m = 0;
            if (prefix_cut(ww, pw, cnt, acc, true, top_p, target, min_p, m)) {
                s_m = base + m;
                s_done = 1;
                cnt = m < 1 ? 1 : m;
            }
            s_acc = acc;
            s_n = cnt;
        }
        __syncthreads();
        // (Past a cut only the sums up to it were made: those are written.)
        cnt = s_n;
        __syncthreads();
        for (u32 j = tid; j < cnt; j += blockDim.x) {
            gid[base + j] = ids[j];
            gpw[base + j] = pw[j];
        }
        last = ids[cnt - 1];
        base += cnt;
        __syncthreads();
    }
    if (s_done == 1) {
        if (tid == 0) {
            u32 m = s_m < 1 ? 1 : s_m;
            float rr = __fmul_rn(*uslot, gpw[m - 1]);
            // The first of gpw[0 .. m) at or above rr (m - 1 if none).
            u32 lo = 0, hi = m - 1;
            while (lo < hi) {
                u32 mid = (lo + hi) / 2;
                if (gpw[mid] >= rr) hi = mid;
                else lo = mid + 1;
            }
            u32 t = gid[lo];
            *tok = t;
            *flag = 0;
            if (pen != 1.0f) atomicOr(&seen[t / 64], 1ull << (t % 64));
            sc[8] = 0;
        }
    } else {
        for (u32 i = tid; i < n; i += blockDim.x) stash[i] = x[i];
        if (tid == 0) {
            *tok = *amax;
            *flag = 1;
            sc[8] = 0;
        }
    }
}
