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
