// Inkling-2 on CUDA (`inkling_cuda.rs`): whole passes of the decoder on the device. Compiled by
// NVRTC at run time after the i-quant tables (generated from `ggml_tables.rs`) and a `#define` per
// weight kind the model uses (`HAS_<id>`), so only those kinds' kernels are built.
//
// Weights are read as stored: every GGUF block format with a CPU dequantizer (except the ternary
// and 1-bit ones; the 2-bit Q2_0 is read), NVFP4 in ggml's layout, FP8 E4M3 with block scales
// (the release's MXFP8 experts), oxinfer's own Q8 / Q4, bf16, f16 and f32. `dq<K>(row, b, j)` gives elements
// `32 b + 4 j .. + 3` of a row (block `b`, part `j` of 8), unscaled by the matrix's block scales.
// Activations are f32 everywhere except in the GEMMs (f16 operands, f32 accumulation).

#define INFINITY __int_as_float(0x7f800000)
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

// A weight matrix (or a stack of experts, `es` bytes apart): rows of `rb` bytes. `s`: block scales
// (`(row / sr) * ncb + col / sc`, `ncb = ceil(n_in / sc)`, `ss` floats apart per expert) or null;
// `f`: a factor on every output; `ef`: per-expert factors or null.
struct W {
    const u8* q;
    const float* s;
    const float* ef;
    u64 rb;
    u64 es;
    u64 ss;
    float f;
    u32 sr;
    u32 sc;
    u32 ncb;
};

// A matrix whose `W` the kernel may read from memory (`GemmP::wtab`): its pointers are to global
// memory, which the compiler sees for a kernel parameter's but not for a struct it loads, and
// without this it reads the weights through generic loads (`LD.E` for `LDG.E`: Inkling's
// `gemmi_8` went from 229 to 296 us a call once its `W` could come from a table). Not taken by
// the expert kernels that always read `tab[e]` (`gemmhx_K`'s grouped experts measured 9% slower
// with global loads, `mvx_K` / `mvxs_K` the same).
__device__ __forceinline__ W wglob(W w) {
    __builtin_assume(__isGlobal(w.q));
    if (w.s) __builtin_assume(__isGlobal(w.s));
    if (w.ef) __builtin_assume(__isGlobal(w.ef));
#ifdef PACKED_MXFP4
    // A release's routed experts use a scale per 32 values and row.
    // Keep these constants visible in the kernels reading the job table.
    w.sr = 1;
    w.sc = 32;
    w.f = 1.f;
#endif
    return w;
}

#define K_F32 0
#define K_F16 1
#define K_Q4_0 2
#define K_Q4_1 3
#define K_Q5_0 6
#define K_Q5_1 7
#define K_Q8_0 8
#define K_Q2_K 10
#define K_Q3_K 11
#define K_Q4_K 12
#define K_Q5_K 13
#define K_Q6_K 14
#define K_IQ2_XXS 16
#define K_IQ2_XS 17
#define K_IQ3_XXS 18
#define K_IQ1_S 19
#define K_IQ4_NL 20
#define K_IQ3_S 21
#define K_IQ2_S 22
#define K_IQ4_XS 23
#define K_IQ1_M 29
#define K_BF16 30
#define K_MXFP4 39
#define K_NVFP4 40
#define K_Q2_0 42
#define K_OQ8 200
#define K_OQ4 201
#define K_F8 202
// See `BSC`.
#ifdef PACKED_MXFP4
#undef PACKED_MXFP4
#define PACKED_MXFP4 1
#else
#define PACKED_MXFP4 0
#endif

__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ u32 rd16(const u8* p) { return *(const u16*)p; }
// 2-byte aligned 32-bit read.
__device__ __forceinline__ u32 rd32h(const u8* p) { return (u32)((const u16*)p)[0] | ((u32)((const u16*)p)[1] << 16); }
__device__ __forceinline__ u32 rd32(const u8* p) { return *(const u32*)p; }
__device__ __forceinline__ u32 rd32b(const u8* p) { return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24); }
__device__ __forceinline__ u32 byte(u32 w, u32 i) { return (w >> (8 * i)) & 255u; }
__device__ __forceinline__ float sbyte(u32 w, u32 i) { return (float)(signed char)(u8)(w >> (8 * i)); }
// The four low-first codes select signed bytes from the two halves of
// the MXFP4 table. Packed jobs only require byte alignment.
__device__ __forceinline__ float4 packed_mxfp4(const u8* q) {
    u32 u = (u32)q[0] | ((u32)q[1] << 8);
    u32 a = __byte_perm(kvalues_mxfp4_w[0], kvalues_mxfp4_w[1], u);
    u32 b = __byte_perm(kvalues_mxfp4_w[2], kvalues_mxfp4_w[3], u);
    u32 v = __byte_perm(a, b, 0x3210u | ((u & 0x8888u) >> 1));
    return make_float4(sbyte(v, 0), sbyte(v, 1), sbyte(v, 2), sbyte(v, 3));
}
__device__ __forceinline__ u32 ksign(u32 i) { return i | ((__popc(i) & 1) << 7); }
// Q3_K's two six-bit scales for a block of 32 values, one per byte before subtracting
// 32. The low nibbles come from the first eight scale bytes, the high pairs of bits from
// the last four. Each access starts on a two-byte boundary.
__device__ __forceinline__ u32 q3_scales(const u8* B, u32 sub) {
    u32 k = 2 * sub;
    u32 lo = rd16(B + 96 + (k & 7)) >> (4 * (sub >> 2));
    u32 hi = rd16(B + 104 + (k & 3)) >> (2 * (k >> 2));
    return (lo & 0x0f0fu) | ((hi & 0x0303u) << 4);
}
// Half the value of an E8M0 byte (MXFP4's values are stored doubled).
__device__ __forceinline__ float e8m0_half(u32 e) { return e < 2 ? __uint_as_float(0x00200000u << e) : __uint_as_float((e - 1) << 23); }
// Half the value of an unsigned E4M3 byte (NVFP4's; 0 and 0x7f are 0).
__device__ __forceinline__ float ue4m3_half(u32 x) {
    if (x == 0 || x == 0x7f) return 0.f;
    u32 e = (x >> 3) & 15, m = x & 7;
    float raw = e == 0 ? (float)m * 0.001953125f : (1.f + (float)m * 0.125f) * __uint_as_float((e + 120) << 23);
    return raw * 0.5f;
}
// E4M3 (sign, 4 exponent bits, 3 mantissa bits): shifted into a half's places it is the value
// times 2^-8, subnormals included.
__device__ __forceinline__ float e4m3(u32 v) { return h2f((u16)(((v & 0x80) << 8) | ((v & 0x7f) << 7))) * 256.f; }

// Scale and min `j` of a Q4_K / Q5_K block (12 bytes at `s`).
__device__ __forceinline__ void scale_min_k4(u32 j, const u8* s, float& sc, float& mn) {
    if (j < 4) {
        sc = (float)(s[j] & 63);
        mn = (float)(s[j + 4] & 63);
    } else {
        sc = (float)((s[j + 4] & 15) | ((s[j - 4] >> 6) << 4));
        mn = (float)((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
    }
}

template <int K>
__device__ __forceinline__ float4 dq(const u8* row, u32 b, u32 j) {
    float4 o;
    if constexpr (K == K_F32) {
        o = ((const float4*)row)[8 * b + j];
    } else if constexpr (K == K_F16 || K == K_BF16) {
        uint2 u = ((const uint2*)row)[8 * b + j];
        if constexpr (K == K_F16) {
            o = make_float4(h2f(u.x & 0xffff), h2f(u.x >> 16), h2f(u.y & 0xffff), h2f(u.y >> 16));
        } else {
            o = make_float4(bf2f(u.x & 0xffff), bf2f(u.x >> 16), bf2f(u.y & 0xffff), bf2f(u.y >> 16));
        }
    } else if constexpr (K == K_Q8_0) {
        const u8* B = row + 34 * b;
        float d = h2f(rd16(B));
        u32 u = rd32h(B + 2 + 4 * j);
        o = make_float4(sbyte(u, 0) * d, sbyte(u, 1) * d, sbyte(u, 2) * d, sbyte(u, 3) * d);
    } else if constexpr (K == K_OQ8 || K == K_F8) {
        u32 u = rd32(row + 32 * b + 4 * j);
        if constexpr (K == K_OQ8) {
            o = make_float4(sbyte(u, 0), sbyte(u, 1), sbyte(u, 2), sbyte(u, 3));
        } else {
            o = make_float4(e4m3(byte(u, 0)), e4m3(byte(u, 1)), e4m3(byte(u, 2)), e4m3(byte(u, 3)));
        }
    } else if constexpr (K == K_OQ4 && PACKED_MXFP4) {
        o = packed_mxfp4(row + 16 * b + 2 * j);
    } else if constexpr (K == K_Q4_0 || K == K_IQ4_NL || K == K_OQ4) {
        const u8* B = K == K_OQ4 ? row + 16 * b : row + 18 * b + 2;
        float d = K == K_OQ4 ? 1.f : h2f(rd16(B - 2));
        u32 u = (K == K_OQ4 ? rd32(B + 4 * (j & 3)) : rd32h(B + 4 * (j & 3))) >> (4 * (j >> 2));
        if constexpr (K == K_IQ4_NL) {
            o = make_float4(kvalues_iq4nl[u & 15] * d, kvalues_iq4nl[(u >> 8) & 15] * d, kvalues_iq4nl[(u >> 16) & 15] * d,
                            kvalues_iq4nl[(u >> 24) & 15] * d);
        } else {
            o = make_float4(((float)(u & 15) - 8.f) * d, ((float)((u >> 8) & 15) - 8.f) * d, ((float)((u >> 16) & 15) - 8.f) * d,
                            ((float)((u >> 24) & 15) - 8.f) * d);
        }
    } else if constexpr (K == K_Q4_1) {
        const u8* B = row + 20 * b;
        float d = h2f(rd16(B)), m = h2f(rd16(B + 2));
        u32 u = rd32(B + 4 + 4 * (j & 3)) >> (4 * (j >> 2));
        o = make_float4((float)(u & 15) * d + m, (float)((u >> 8) & 15) * d + m, (float)((u >> 16) & 15) * d + m,
                        (float)((u >> 24) & 15) * d + m);
    } else if constexpr (K == K_Q5_0 || K == K_Q5_1) {
        const u8* B = row + (K == K_Q5_0 ? 22 : 24) * b;
        float d = h2f(rd16(B)), m = K == K_Q5_1 ? h2f(rd16(B + 2)) : 0.f;
        u32 qh = K == K_Q5_0 ? rd32h(B + 2) : rd32(B + 4);
        const u8* q = B + (K == K_Q5_0 ? 6 : 8);
        u32 u = (K == K_Q5_0 ? rd32h(q + 4 * (j & 3)) : rd32(q + 4 * (j & 3))) >> (4 * (j >> 2));
        u32 e = 4 * j;
        float off = K == K_Q5_0 ? 16.f : 0.f;
        float v0 = (float)((u & 15) | (((qh >> e) & 1) << 4)) - off;
        float v1 = (float)(((u >> 8) & 15) | (((qh >> (e + 1)) & 1) << 4)) - off;
        float v2 = (float)(((u >> 16) & 15) | (((qh >> (e + 2)) & 1) << 4)) - off;
        float v3 = (float)(((u >> 24) & 15) | (((qh >> (e + 3)) & 1) << 4)) - off;
        o = make_float4(v0 * d + m, v1 * d + m, v2 * d + m, v3 * d + m);
    } else if constexpr (K == K_MXFP4) {
        const u8* B = row + 17 * b;
        float d = e8m0_half(B[0]);
        const u8* q = B + 1 + 4 * (j & 3);
        u32 sh = 4 * (j >> 2);
        o = make_float4(kvalues_mxfp4[(q[0] >> sh) & 15] * d, kvalues_mxfp4[(q[1] >> sh) & 15] * d, kvalues_mxfp4[(q[2] >> sh) & 15] * d,
                        kvalues_mxfp4[(q[3] >> sh) & 15] * d);
    } else if constexpr (K == K_NVFP4) {
        const u8* B = row + 36 * (b >> 1);
        u32 e0 = 32 * (b & 1) + 4 * j, s = e0 >> 4, w = e0 & 15;
        float d = ue4m3_half(B[s]);
        u32 u = rd32(B + 4 + 8 * s + (w & 7)) >> (w >= 8 ? 4 : 0);
        o = make_float4(kvalues_mxfp4[u & 15] * d, kvalues_mxfp4[(u >> 8) & 15] * d, kvalues_mxfp4[(u >> 16) & 15] * d,
                        kvalues_mxfp4[(u >> 24) & 15] * d);
    } else if constexpr (K == K_Q2_0) {
        // Blocks of 64: an f16 scale, then 16 bytes of 2-bit codes `c - 1` (four values a byte).
        const u8* B = row + 18 * (b >> 1);
        float d = h2f(rd16(B));
        u32 u = B[2 + 8 * (b & 1) + j];
        o = make_float4(((float)(u & 3) - 1.f) * d, ((float)((u >> 2) & 3) - 1.f) * d, ((float)((u >> 4) & 3) - 1.f) * d,
                        ((float)((u >> 6) & 3) - 1.f) * d);
    } else if constexpr (K == K_Q4_K || K == K_Q5_K) {
        const u8* B = row + (K == K_Q4_K ? 144 : 176) * (b >> 3);
        u32 sub = b & 7;
        float sc, mn;
        scale_min_k4(sub, B + 4, sc, mn);
        float d1 = h2f(rd16(B)) * sc, m1 = h2f(rd16(B + 2)) * mn;
        u32 u = rd32(B + (K == K_Q4_K ? 16 : 48) + 32 * (sub >> 1) + 4 * j) >> (4 * (sub & 1));
        u32 hb = 0;
        if constexpr (K == K_Q5_K) hb = rd32(B + 16 + 4 * j) >> sub;
        o = make_float4((float)((u & 15) | ((hb & 1) << 4)) * d1 - m1, (float)(((u >> 8) & 15) | (((hb >> 8) & 1) << 4)) * d1 - m1,
                        (float)(((u >> 16) & 15) | (((hb >> 16) & 1) << 4)) * d1 - m1,
                        (float)(((u >> 24) & 15) | (((hb >> 24) & 1) << 4)) * d1 - m1);
    } else if constexpr (K == K_Q6_K) {
        const u8* B = row + 210 * (b >> 3);
        u32 sub = b & 7, n = sub >> 2, qq = sub & 3;
        float d = h2f(rd16(B + 208)) * (float)(signed char)B[192 + 8 * n + (j >> 2) + 2 * qq];
        u32 ul = rd32h(B + 64 * n + 32 * (qq & 1) + 4 * j) >> (4 * (qq >> 1));
        u32 uh = rd32h(B + 128 + 32 * n + 4 * j) >> (2 * qq);
        o = make_float4((float)(int)((ul & 15) | ((uh & 3) << 4)) - 32.f, (float)(int)(((ul >> 8) & 15) | (((uh >> 8) & 3) << 4)) - 32.f,
                        (float)(int)(((ul >> 16) & 15) | (((uh >> 16) & 3) << 4)) - 32.f,
                        (float)(int)(((ul >> 24) & 15) | (((uh >> 24) & 3) << 4)) - 32.f);
        o.x *= d;
        o.y *= d;
        o.z *= d;
        o.w *= d;
    } else if constexpr (K == K_Q3_K) {
        const u8* B = row + 110 * (b >> 3);
        u32 sub = b & 7, n = sub >> 2, jj = sub & 3;
        float dl = h2f(rd16(B + 108)) * (float)((int)byte(q3_scales(B, sub), j >> 2) - 32);
        u32 u = rd32h(B + 32 + 32 * n + 4 * j) >> (2 * jj);
        u32 h = rd32h(B + 4 * j) >> (4 * n + jj);
        o = make_float4(((float)(u & 3) - ((h & 1) ? 0.f : 4.f)) * dl, ((float)((u >> 8) & 3) - (((h >> 8) & 1) ? 0.f : 4.f)) * dl,
                        ((float)((u >> 16) & 3) - (((h >> 16) & 1) ? 0.f : 4.f)) * dl,
                        ((float)((u >> 24) & 3) - (((h >> 24) & 1) ? 0.f : 4.f)) * dl);
    } else if constexpr (K == K_Q2_K) {
        const u8* B = row + 84 * (b >> 3);
        u32 sub = b & 7, n = sub >> 2, jj = sub & 3;
        u32 s = B[8 * n + 2 * jj + (j >> 2)];
        float dl = h2f(rd16(B + 80)) * (float)(s & 15), ml = h2f(rd16(B + 82)) * (float)(s >> 4);
        u32 u = rd32(B + 16 + 32 * n + 4 * j) >> (2 * jj);
        o = make_float4((float)(u & 3) * dl - ml, (float)((u >> 8) & 3) * dl - ml, (float)((u >> 16) & 3) * dl - ml,
                        (float)((u >> 24) & 3) * dl - ml);
    } else if constexpr (K == K_IQ4_XS) {
        const u8* B = row + 136 * (b >> 3);
        u32 ib = b & 7;
        int ls = (int)(((B[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((rd16(B + 2) >> (2 * ib)) & 3) << 4)) - 32;
        float d = h2f(rd16(B)) * (float)ls;
        u32 u = rd32(B + 8 + 16 * ib + 4 * (j & 3)) >> (4 * (j >> 2));
        o = make_float4(kvalues_iq4nl[u & 15] * d, kvalues_iq4nl[(u >> 8) & 15] * d, kvalues_iq4nl[(u >> 16) & 15] * d,
                        kvalues_iq4nl[(u >> 24) & 15] * d);
    } else if constexpr (K == K_IQ2_XXS || K == K_IQ2_XS || K == K_IQ2_S) {
        u32 ib = b & 7, l = j >> 1, j0 = 4 * (j & 1);
        u64 g;
        u32 signs;
        float db;
        if constexpr (K == K_IQ2_XXS) {
            const u8* B = row + 66 * (b >> 3);
            u32 a0 = rd32h(B + 2 + 8 * ib), a1 = rd32h(B + 6 + 8 * ib);
            db = h2f(rd16(B)) * (0.5f + (float)(a1 >> 28)) * 0.25f;
            g = iq2xxs_grid[(a0 >> (8 * l)) & 255];
            signs = ksign((a1 >> (7 * l)) & 127);
        } else if constexpr (K == K_IQ2_XS) {
            const u8* B = row + 74 * (b >> 3);
            u32 s = B[66 + ib];
            db = h2f(rd16(B)) * (0.5f + (float)(l < 2 ? (s & 15) : (s >> 4))) * 0.25f;
            u32 q = rd16(B + 2 + 2 * (4 * ib + l));
            g = iq2xs_grid[q & 511];
            signs = ksign(q >> 9);
        } else {
            const u8* B = row + 82 * (b >> 3);
            u32 s = B[74 + ib];
            db = h2f(rd16(B)) * (0.5f + (float)(l < 2 ? (s & 15) : (s >> 4))) * 0.25f;
            u32 idx = (u32)B[2 + 4 * ib + l] | (((u32)B[66 + ib] << (8 - 2 * l)) & 0x300);
            g = iq2s_grid[idx];
            signs = B[34 + 4 * ib + l];
        }
        u32 gw = (u32)(g >> (8 * j0));
        o = make_float4(db * (float)byte(gw, 0) * ((signs >> j0) & 1 ? -1.f : 1.f), db * (float)byte(gw, 1) * ((signs >> (j0 + 1)) & 1 ? -1.f : 1.f),
                        db * (float)byte(gw, 2) * ((signs >> (j0 + 2)) & 1 ? -1.f : 1.f),
                        db * (float)byte(gw, 3) * ((signs >> (j0 + 3)) & 1 ? -1.f : 1.f));
    } else if constexpr (K == K_IQ3_XXS || K == K_IQ3_S) {
        u32 ib = b & 7, l = j >> 1, hf = j & 1;
        u32 gw, signs;
        float db;
        if constexpr (K == K_IQ3_XXS) {
            const u8* B = row + 98 * (b >> 3);
            u32 aux = rd32h(B + 66 + 4 * ib);
            db = h2f(rd16(B)) * (0.5f + (float)(aux >> 28)) * 0.5f;
            signs = ksign((aux >> (7 * l)) & 127);
            gw = iq3xxs_grid[B[2 + 8 * ib + 2 * l + hf]];
        } else {
            const u8* B = row + 110 * (b >> 3);
            u32 s = B[106 + ib / 2] >> (4 * (ib % 2));
            db = h2f(rd16(B)) * (float)(1 + 2 * (s & 15));
            u32 h = B[66 + ib];
            u32 idx = (u32)B[2 + 8 * ib + 2 * l + hf] | ((h << (8 - 2 * l - hf)) & 256);
            gw = iq3s_grid[idx];
            signs = B[74 + 4 * ib + l];
        }
        u32 s0 = 4 * hf;
        o = make_float4(db * (float)byte(gw, 0) * ((signs >> s0) & 1 ? -1.f : 1.f), db * (float)byte(gw, 1) * ((signs >> (s0 + 1)) & 1 ? -1.f : 1.f),
                        db * (float)byte(gw, 2) * ((signs >> (s0 + 2)) & 1 ? -1.f : 1.f),
                        db * (float)byte(gw, 3) * ((signs >> (s0 + 3)) & 1 ? -1.f : 1.f));
    } else if constexpr (K == K_IQ1_S || K == K_IQ1_M) {
        u32 ib = b & 7, l = j >> 1, j0 = 4 * (j & 1);
        float dl, delta;
        u64 g;
        if constexpr (K == K_IQ1_S) {
            const u8* B = row + 50 * (b >> 3);
            u32 qh = rd16(B + 34 + 2 * ib);
            dl = h2f(rd16(B)) * (float)(2 * ((qh >> 12) & 7) + 1);
            delta = (qh & 0x8000) ? -0.125f : 0.125f;
            g = iq1s_grid[(u32)B[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)];
        } else {
            const u8* B = row + 56 * (b >> 3);
            u32 s0 = rd16(B + 48), s1 = rd16(B + 50), s2 = rd16(B + 52), s3 = rd16(B + 54);
            float d = h2f((u16)((s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000)));
            u32 sv = rd16(B + 48 + 2 * (ib / 2)) >> (6 * (ib % 2));
            dl = d * (float)(2 * ((sv >> (l < 2 ? 0 : 3)) & 7) + 1);
            u32 qh = B[32 + 2 * ib + l / 2];
            u32 idx = (u32)B[4 * ib + l] | ((qh << (l % 2 ? 4 : 8)) & 0x700);
            delta = (qh & (l % 2 ? 0x80 : 0x08)) ? -0.125f : 0.125f;
            g = iq1s_grid[idx];
        }
        u32 gw = (u32)(g >> (8 * j0));
        o = make_float4(dl * (sbyte(gw, 0) + delta), dl * (sbyte(gw, 1) + delta), dl * (sbyte(gw, 2) + delta), dl * (sbyte(gw, 3) + delta));
    }
    return o;
}

// Kinds whose values are multiplied by per-block scales from `W::s`.
#define BLOCK_SCALED(K) ((K) == K_F8 || (K) == K_OQ8 || (K) == K_OQ4)
// Block scale `i` of `s`: floats, or halves with `SCALES_F16` (the language models' Q4 weights,
// whose device copy keeps the checkpoint's f16 scales: `cuda_decode.rs`'s prefill plans).
// With `PACKED_MXFP4` the kind `K_OQ4` is MXFP4 as Mistral 5's releases store it, read where
// the host has it: two E2M1 codes a byte in the order of the values (the low half first; twice
// the values, as `kvalues_mxfp4`), and an E8M0 exponent byte per 32 values in `W::s`.
#if PACKED_MXFP4
#define BSC(s, i) e8m0_half(((const u8*)(s))[i])
#elif defined(SCALES_F16)
#define BSC(s, i) h2f(((const u16*)(s))[i])
#else
#define BSC(s, i) ((s)[i])
#endif

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// Programmatic dependent launch (`PDL_FUNCS` in `cuda.rs`): PDL_GO lets the grids after this one
// launch, PDL_WAIT waits until the grids before it have ended and their writes are seen.
#ifndef PDL_WAIT
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_GO() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define PDL_WAIT()
#define PDL_GO()
#endif
#endif
#ifndef ROWS_ONLY
// A warp's 32 values (v, lane `lane`) rounded to int8 as the CPU's decode kernels round a block
// (q = round(v 127 / amax)): 32 bytes at q, (d, d sum q) at *d (`dq8_x`, and the epilogues that
// round their outputs for the matvec after them: the same operations).
__device__ __forceinline__ void q8_round32(float v, u32 lane, u8* q, float2* d) {
    float amax = warp_max(fabsf(v));
    // Divisions rounded as the CPU's (the module is compiled with fast math).
    float inv = amax > 0.f ? __fdiv_rn(127.f, amax) : 0.f;
    int qi = (int)roundf(__fmul_rn(v, inv));
    int s = __reduce_add_sync(0xffffffffu, qi);
    u32 by = (u32)(qi & 255) << (8 * (lane & 3));
    by |= __shfl_xor_sync(0xffffffffu, by, 1);
    by |= __shfl_xor_sync(0xffffffffu, by, 2);
    if ((lane & 3) == 0) ((u32*)q)[lane >> 2] = by;
    if (lane == 0) {
        float dd = __fdiv_rn(amax, 127.f);
        *d = make_float2(dd, __fmul_rn(dd, (float)s));
    }
}
#endif // ROWS_ONLY
// A warp's rows (`bytes` from p) asked into L2 while its kernel waits for the grids before it
// (weights: nothing before them writes them).
__device__ __forceinline__ void pdl_prefetch(const u8* p, u64 bytes, u32 lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    for (u64 o = (u64)lane * 128; o < bytes; o += 32 * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(p + o));
#endif
}

// What a matvec stores for a row's sum `sm`: sm f, added to what is there in mode 1, the product
// and the sum each rounded (written out so that every kernel of a format stores the same bits: a
// one-token launch and a sweep of several tokens are different code, and the compiler fused the
// two in one and not in the other).
#define MVF_OUT(sm, f, o, mode) ((mode) ? __fadd_rn((o), __fmul_rn((sm), (f))) : __fmul_rn((sm), (f)))

// One row's dot product with `x` by a warp (8 lanes per block of 32, 4 values per lane), summed
// over the warp (every lane gets it). `s`: this matrix's (or expert's) block scales.
template <int K>
__device__ __forceinline__ float rowdot(const W& w, const u8* row, const float* s, u32 r, const float* x, u32 nb, u32 lane) {
    float acc = 0.f;
    u32 j = lane & 7, b = lane >> 3;
    // Four blocks in flight per lane (their loads issued together), then the rest.
    for (; b + 12 < nb; b += 16) {
        float4 v[4], xv[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            v[i] = dq<K>(row, b + 4 * i, j);
            xv[i] = *(const float4*)(x + 32 * (b + 4 * i) + 4 * j);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float p = v[i].x * xv[i].x + v[i].y * xv[i].y + v[i].z * xv[i].z + v[i].w * xv[i].w;
            if constexpr (BLOCK_SCALED(K)) p *= BSC(s, (r / w.sr) * w.ncb + (32 * (b + 4 * i)) / w.sc);
            acc += p;
        }
    }
    for (; b < nb; b += 4) {
        float4 v = dq<K>(row, b, j);
        float4 xv = *(const float4*)(x + 32 * b + 4 * j);
        float p = v.x * xv.x + v.y * xv.y + v.z * xv.z + v.w * xv.w;
        if constexpr (BLOCK_SCALED(K)) p *= BSC(s, (r / w.sr) * w.ncb + (32 * b) / w.sc);
        acc += p;
    }
    return warp_sum(acc);
}

// Two rows against the same x, interleaved (twice the loads in flight): row r1 of `w` (block
// scales at `s`) and row r2 of `w2` (at `s2`; the same matrix, or a routed expert's up matrix
// beside its gate: each row is scaled by its own matrix's blocks).
template <int K>
__device__ __forceinline__ float2 rowdot2(const W& w, const W& w2, const u8* ra, const u8* rb2, const float* s, const float* s2, u32 r1, u32 r2,
                                          const float* x, u32 nb, u32 lane) {
    float a1 = 0.f, a2 = 0.f;
    u32 j = lane & 7, b = lane >> 3;
    for (; b + 4 < nb; b += 8) {
        float4 v[4], xv[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            v[2 * i] = dq<K>(ra, b + 4 * i, j);
            v[2 * i + 1] = dq<K>(rb2, b + 4 * i, j);
            xv[i] = *(const float4*)(x + 32 * (b + 4 * i) + 4 * j);
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            float p1 = v[2 * i].x * xv[i].x + v[2 * i].y * xv[i].y + v[2 * i].z * xv[i].z + v[2 * i].w * xv[i].w;
            float p2 = v[2 * i + 1].x * xv[i].x + v[2 * i + 1].y * xv[i].y + v[2 * i + 1].z * xv[i].z + v[2 * i + 1].w * xv[i].w;
            if constexpr (BLOCK_SCALED(K)) {
                p1 *= BSC(s, (r1 / w.sr) * w.ncb + (32 * (b + 4 * i)) / w.sc);
                p2 *= BSC(s2, (r2 / w2.sr) * w2.ncb + (32 * (b + 4 * i)) / w2.sc);
            }
            a1 += p1;
            a2 += p2;
        }
    }
    for (; b < nb; b += 4) {
        float4 v1 = dq<K>(ra, b, j), v2 = dq<K>(rb2, b, j);
        float4 xv = *(const float4*)(x + 32 * b + 4 * j);
        float p1 = v1.x * xv.x + v1.y * xv.y + v1.z * xv.z + v1.w * xv.w;
        float p2 = v2.x * xv.x + v2.y * xv.y + v2.z * xv.z + v2.w * xv.w;
        if constexpr (BLOCK_SCALED(K)) {
            p1 *= BSC(s, (r1 / w.sr) * w.ncb + (32 * b) / w.sc);
            p2 *= BSC(s2, (r2 / w2.sr) * w2.ncb + (32 * b) / w2.sc);
        }
        a1 += p1;
        a2 += p2;
    }
    return make_float2(warp_sum(a1), warp_sum(a2));
}

// ---- The matvecs over a pass of several tokens (`mvt_K`, `mvmt_K`: grid y a window of MVT
// tokens, `nt` of them in all): a row of the weights is loaded and unpacked once for the
// window's tokens, where a grid row per token read the matrix once per token. Each token's sums
// are made as the one-token kernels make them (the same loops per token, the same values bit for
// bit: `rowdot`'s here, `blockdots`' in `blockdots_t`). The tokens of a window: those with bit g
// of `on` set, token g's input at `xp[g]`.
#define MVT 8
template <int K>
__device__ __forceinline__ void rowdot_t(const W& w, const u8* row, const float* s, u32 r, const float* const* xp, u32 on, u32 nb, u32 lane,
                                         float* acc) {
#pragma unroll
    for (int g = 0; g < MVT; g++) acc[g] = 0.f;
    u32 j = lane & 7, b = lane >> 3;
    for (; b + 12 < nb; b += 16) {
        float4 v[4];
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] = dq<K>(row, b + 4 * i, j);
#pragma unroll
        for (int g = 0; g < MVT; g++) {
            if ((on >> g) & 1u) {
                const float* xt = xp[g];
                float4 xv[4];
#pragma unroll
                for (int i = 0; i < 4; i++) xv[i] = *(const float4*)(xt + 32 * (b + 4 * i) + 4 * j);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    float p = v[i].x * xv[i].x + v[i].y * xv[i].y + v[i].z * xv[i].z + v[i].w * xv[i].w;
                    if constexpr (BLOCK_SCALED(K)) p *= BSC(s, (r / w.sr) * w.ncb + (32 * (b + 4 * i)) / w.sc);
                    acc[g] += p;
                }
            }
        }
    }
    for (; b < nb; b += 4) {
        float4 v = dq<K>(row, b, j);
#pragma unroll
        for (int g = 0; g < MVT; g++) {
            if ((on >> g) & 1u) {
                float4 xv = *(const float4*)(xp[g] + 32 * b + 4 * j);
                float p = v.x * xv.x + v.y * xv.y + v.z * xv.z + v.w * xv.w;
                if constexpr (BLOCK_SCALED(K)) p *= BSC(s, (r / w.sr) * w.ncb + (32 * b) / w.sc);
                acc[g] += p;
            }
        }
    }
#pragma unroll
    for (int g = 0; g < MVT; g++)
        if ((on >> g) & 1u) acc[g] = warp_sum(acc[g]);
}

// `rowdot2` over the window's tokens: a1[g], a2[g] for token g.
template <int K>
__device__ __forceinline__ void rowdot2_t(const W& w, const u8* ra, const u8* rb2, const float* s, u32 r1, u32 r2, const float* const* xp, u32 on,
                                          u32 nb, u32 lane, float* a1, float* a2) {
#pragma unroll
    for (int g = 0; g < MVT; g++) a1[g] = a2[g] = 0.f;
    u32 j = lane & 7, b = lane >> 3;
    for (; b + 4 < nb; b += 8) {
        float4 v[4];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            v[2 * i] = dq<K>(ra, b + 4 * i, j);
            v[2 * i + 1] = dq<K>(rb2, b + 4 * i, j);
        }
#pragma unroll
        for (int g = 0; g < MVT; g++) {
            if ((on >> g) & 1u) {
                const float* xt = xp[g];
                float4 xv[2];
#pragma unroll
                for (int i = 0; i < 2; i++) xv[i] = *(const float4*)(xt + 32 * (b + 4 * i) + 4 * j);
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    float p1 = v[2 * i].x * xv[i].x + v[2 * i].y * xv[i].y + v[2 * i].z * xv[i].z + v[2 * i].w * xv[i].w;
                    float p2 = v[2 * i + 1].x * xv[i].x + v[2 * i + 1].y * xv[i].y + v[2 * i + 1].z * xv[i].z + v[2 * i + 1].w * xv[i].w;
                    if constexpr (BLOCK_SCALED(K)) {
                        p1 *= BSC(s, (r1 / w.sr) * w.ncb + (32 * (b + 4 * i)) / w.sc);
                        p2 *= BSC(s, (r2 / w.sr) * w.ncb + (32 * (b + 4 * i)) / w.sc);
                    }
                    a1[g] += p1;
                    a2[g] += p2;
                }
            }
        }
    }
    for (; b < nb; b += 4) {
        float4 v1 = dq<K>(ra, b, j), v2 = dq<K>(rb2, b, j);
#pragma unroll
        for (int g = 0; g < MVT; g++) {
            if ((on >> g) & 1u) {
                float4 xv = *(const float4*)(xp[g] + 32 * b + 4 * j);
                float p1 = v1.x * xv.x + v1.y * xv.y + v1.z * xv.z + v1.w * xv.w;
                float p2 = v2.x * xv.x + v2.y * xv.y + v2.z * xv.z + v2.w * xv.w;
                if constexpr (BLOCK_SCALED(K)) {
                    p1 *= BSC(s, (r1 / w.sr) * w.ncb + (32 * b) / w.sc);
                    p2 *= BSC(s, (r2 / w.sr) * w.ncb + (32 * b) / w.sc);
                }
                a1[g] += p1;
                a2[g] += p2;
            }
        }
    }
#pragma unroll
    for (int g = 0; g < MVT; g++)
        if ((on >> g) & 1u) {
            a1[g] = warp_sum(a1[g]);
            a2[g] = warp_sum(a2[g]);
        }
}

#ifdef LANE_BLOCKS
// ---- `LANE_BLOCKS` (N, the rows that share a block of the input): the matvecs and the routed
// experts with a lane taking whole blocks of 32 values, for devices whose matvecs are bound by
// their loads and their arithmetic and not by the memory (the GB10 of a DGX Spark, measured in
// docs/inkling.md). What a block's values share (its scale, a superblock's header) is then decoded
// once per block, its bytes are loaded as whole words, and a block of the input is loaded once for
// N rows. Rows are rarely a multiple of 32 blocks (2304 values are 72, 1152 are 36), so a warp
// takes several row groups, each group starting its lanes `nb mod 32` blocks further round: over
// `lb_groups(nb)` groups every lane walks the same number of blocks. The sums are taken in
// another order than with a lane per 4 values.
__device__ __forceinline__ u32 lb_groups(u32 nb) {
    u32 e = nb & 31u;
    return e ? 32u / (e & (0u - e)) : 1u;
}

// The kinds these kernels take: those that store values times a scale (and a minimum) per 16 or
// 32 values (`dqi`, `dqs` below). The float kinds keep a lane per 4 values (measured: bf16 reads
// at 227 GB/s that way and 112 with a lane per block).
template <int K>
__device__ __forceinline__ float4 dqi(const u8* row, u32 b, u32 j);
template <int K>
__device__ __forceinline__ float2 dqs(const u8* row, u32 b, u32 half);
template <int K>
__device__ __forceinline__ constexpr bool has_min();
template <int K>
__device__ __forceinline__ constexpr bool lb_ok() {
    return K != K_F32 && K != K_BF16 && K != K_F16;
}

// acc[i] += rows[i] . x over this lane's blocks (lane `rot` takes block 0), for N rows of one
// matrix (or expert, `s` its block scales) of `nb` blocks; `ri`: the rows' indices. The values
// are summed against x unscaled, and each 16's sum scaled (plus its minimum times the sum of x).
template <int K, int N>
__device__ __forceinline__ void blockdots(const W& w, const u8* const* rows, const float* s, const u32* ri, const float* x, u32 nb, u32 lane, u32 rot,
                                          float* acc) {
    for (u32 b = (lane + 32u - rot) & 31u; b < nb; b += 32) {
        float4 xv[8];
#pragma unroll
        for (int j = 0; j < 8; j++) xv[j] = *(const float4*)(x + 32 * b + 4 * j);
        float sx[2] = {0.f, 0.f};
        if constexpr (has_min<K>()) {
#pragma unroll
            for (int j = 0; j < 8; j++) sx[j >> 2] += (xv[j].x + xv[j].y) + (xv[j].z + xv[j].w);
        }
#pragma unroll
        for (int i = 0; i < N; i++) {
            float p = 0.f;
#pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                float q = 0.f;
#pragma unroll
                for (int j = 4 * hf; j < 4 * hf + 4; j++) {
                    float4 v = dqi<K>(rows[i], b, j);
                    q += v.x * xv[j].x + v.y * xv[j].y + v.z * xv[j].z + v.w * xv[j].w;
                }
                float2 sm = dqs<K>(rows[i], b, hf);
                p += sm.x * q;
                if constexpr (has_min<K>()) p += sm.y * sx[hf];
            }
            if constexpr (BLOCK_SCALED(K)) p *= BSC(s, (ri[i] / w.sr) * w.ncb + (32 * b) / w.sc);
            acc[i] += p;
        }
    }
}

// The matvec of rows r0.. of `w` over x into y for one warp: `lb_groups` groups of LANE_BLOCKS rows.
template <int K>
__device__ __forceinline__ void mv_lanes(const W& w, const float* x, float* y, u32 n_in, u32 n_out, u32 mode, u32 r0, u32 lane) {
    u32 nb = n_in / 32, G = lb_groups(nb), extra = nb & 31u;
    for (u32 g = 0; g < G; g++) {
        u32 rg = r0 + g * LANE_BLOCKS;
        if (rg >= n_out) return;
        const u8* rows[LANE_BLOCKS];
        u32 ri[LANE_BLOCKS];
        float acc[LANE_BLOCKS];
#pragma unroll
        for (int i = 0; i < LANE_BLOCKS; i++) {
            ri[i] = min(rg + i, n_out - 1);
            rows[i] = w.q + (u64)ri[i] * w.rb;
            acc[i] = 0.f;
        }
        blockdots<K, LANE_BLOCKS>(w, rows, w.s, ri, x, nb, lane, (g * extra) & 31u, acc);
#pragma unroll
        for (int i = 0; i < LANE_BLOCKS; i++) {
            float v = warp_sum(acc[i]) * w.f;
            if (lane == 0 && rg + i < n_out) {
                float* o = y + rg + i;
                *o = mode ? *o + v : v;
            }
        }
    }
}
// `blockdots` over a window's tokens: each block of the N rows is unpacked once, then summed
// against each token's block as `blockdots` sums it.
template <int K, int N>
__device__ __forceinline__ void blockdots_t(const W& w, const u8* const* rows, const float* s, const u32* ri, const float* const* xp, u32 on, u32 nb,
                                            u32 lane, u32 rot, float (*acc)[N]) {
    for (u32 b = (lane + 32u - rot) & 31u; b < nb; b += 32) {
        float4 v[N][8];
        float2 sm[N][2];
#pragma unroll
        for (int i = 0; i < N; i++) {
#pragma unroll
            for (int j = 0; j < 8; j++) v[i][j] = dqi<K>(rows[i], b, j);
            sm[i][0] = dqs<K>(rows[i], b, 0);
            sm[i][1] = dqs<K>(rows[i], b, 1);
        }
#pragma unroll
        for (int g = 0; g < MVT; g++) {
            if ((on >> g) & 1u) {
                const float* xt = xp[g];
                float4 xv[8];
#pragma unroll
                for (int j = 0; j < 8; j++) xv[j] = *(const float4*)(xt + 32 * b + 4 * j);
                float sx[2] = {0.f, 0.f};
                if constexpr (has_min<K>()) {
#pragma unroll
                    for (int j = 0; j < 8; j++) sx[j >> 2] += (xv[j].x + xv[j].y) + (xv[j].z + xv[j].w);
                }
#pragma unroll
                for (int i = 0; i < N; i++) {
                    float p = 0.f;
#pragma unroll
                    for (int hf = 0; hf < 2; hf++) {
                        float q = 0.f;
#pragma unroll
                        for (int j = 4 * hf; j < 4 * hf + 4; j++)
                            q += v[i][j].x * xv[j].x + v[i][j].y * xv[j].y + v[i][j].z * xv[j].z + v[i][j].w * xv[j].w;
                        p += sm[i][hf].x * q;
                        if constexpr (has_min<K>()) p += sm[i][hf].y * sx[hf];
                    }
                    if constexpr (BLOCK_SCALED(K)) p *= BSC(s, (ri[i] / w.sr) * w.ncb + (32 * b) / w.sc);
                    acc[g][i] += p;
                }
            }
        }
    }
}

// `mv_lanes` over a window of `nt` tokens (x and y rows `xs` and `ys` apart).
template <int K>
__device__ __forceinline__ void mv_lanes_t(const W& w, const float* x, float* y, u32 n_in, u32 n_out, u32 xs, u32 ys, u32 nt, u32 mode, u32 r0,
                                           u32 lane) {
    u32 nb = n_in / 32, G = lb_groups(nb), extra = nb & 31u, on = (1u << nt) - 1u;
    const float* xp[MVT];
#pragma unroll
    for (int tk = 0; tk < MVT; tk++) xp[tk] = x + (u64)tk * xs;
    for (u32 g = 0; g < G; g++) {
        u32 rg = r0 + g * LANE_BLOCKS;
        if (rg >= n_out) return;
        const u8* rows[LANE_BLOCKS];
        u32 ri[LANE_BLOCKS];
        float acc[MVT][LANE_BLOCKS];
#pragma unroll
        for (int i = 0; i < LANE_BLOCKS; i++) {
            ri[i] = min(rg + i, n_out - 1);
            rows[i] = w.q + (u64)ri[i] * w.rb;
#pragma unroll
            for (int tk = 0; tk < MVT; tk++) acc[tk][i] = 0.f;
        }
        blockdots_t<K, LANE_BLOCKS>(w, rows, w.s, ri, xp, on, nb, lane, (g * extra) & 31u, acc);
#pragma unroll
        for (int tk = 0; tk < MVT; tk++) {
            if ((u32)tk < nt) {
#pragma unroll
                for (int i = 0; i < LANE_BLOCKS; i++) {
                    float v = warp_sum(acc[tk][i]) * w.f;
                    if (lane == 0 && rg + i < n_out) {
                        float* o = y + (u64)tk * ys + rg + i;
                        *o = mode ? *o + v : v;
                    }
                }
            }
        }
    }
}
#endif

// y[tok][r] (= or +=) W[r] . x[tok]: 8 rows per 256-thread block, grid.y tokens.
// `MV_ROWS` (N; the launch then takes N rows per warp of its block): a warp takes N consecutive rows and a
// lane whole blocks of 32 values, so each block of `x` is loaded once for the N rows and what a
// block's values share (its scale, the superblock's header) is decoded once per 32 values, not
// once per 4. For devices whose matvecs are bound by the loads and the arithmetic and not by the
// memory (the GB10 of a DGX Spark, `cuda.rs`); the sums are taken in another order.
// A block of 32 of a row against x's 32 values (`xv`, sum `sx`) for the matvecs: Q4_K and Q6_K
// take the stored integers into floats by a byte permute into 2^23's mantissa and a subtraction
// (no conversion instructions), and Q4_K its scale and min once per block (d sc sum q x - m sum
// x); the other formats through `dq`.
__device__ __forceinline__ float mag23(u32 v, u32 sel) { return __int_as_float(__byte_perm(v, 0x4B000000u, sel)); }
template <int K>
__device__ __forceinline__ float blockdot(const u8* rp, u32 b, const float4* xv, float sx) {
    if constexpr (K == K_Q4_K) {
        const u8* B = rp + 144 * (b >> 3);
        u32 sub = b & 7;
        // d, dmin and the 12 scale bytes in one 16-byte load (scale_min_k4's values).
        uint4 hd = *(const uint4*)B;
        u32 sh8 = 8 * (sub & 3), sc, mn;
        if (sub < 4) {
            sc = (hd.y >> sh8) & 63;
            mn = (hd.z >> sh8) & 63;
        } else {
            u32 c = hd.w >> sh8;
            sc = (c & 15) | (((hd.y >> sh8) >> 6 & 3) << 4);
            mn = ((c >> 4) & 15) | (((hd.z >> sh8) >> 6 & 3) << 4);
        }
        const uint4* qp = (const uint4*)(B + 16 + 32 * (sub >> 1));
        uint4 u0 = qp[0], u1 = qp[1];
        const u32 ws[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        u32 sh = 4 * (sub & 1);
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            u32 v = (ws[j] >> sh) & 0x0f0f0f0fu;
            s0 = fmaf(mag23(v, 0x7540) - 8388608.f, xv[j].x, s0);
            s1 = fmaf(mag23(v, 0x7541) - 8388608.f, xv[j].y, s1);
            s0 = fmaf(mag23(v, 0x7542) - 8388608.f, xv[j].z, s0);
            s1 = fmaf(mag23(v, 0x7543) - 8388608.f, xv[j].w, s1);
        }
        return h2f(hd.x & 0xffff) * (float)sc * (s0 + s1) - h2f(hd.x >> 16) * (float)mn * sx;
    } else if constexpr (K == K_Q6_K) {
        const u8* B = rp + 210 * (b >> 3);
        u32 sub = b & 7, n = sub >> 2, qq = sub & 3;
        const u8* ql = B + 64 * n + 32 * (qq & 1);
        const u8* qh = B + 128 + 32 * n;
        u32 s1 = 4 * (qq >> 1), s2 = 2 * qq;
        // The blocks are 2-byte aligned: 9 aligned words around each 32 bytes, funnel-shifted.
        u32 fs = 8 * ((u32)(u64)ql & 2);
        const u32* la = (const u32*)((u64)ql & ~(u64)3);
        const u32* ha = (const u32*)((u64)qh & ~(u64)3);
        u32 lw[9], hw[9];
#pragma unroll
        for (int j = 0; j < 9; j++) {
            lw[j] = la[j];
            hw[j] = ha[j];
        }
        float h[2] = {0.f, 0.f};
#pragma unroll
        for (int j = 0; j < 8; j++) {
            u32 l = __funnelshift_r(lw[j], lw[j + 1], fs), hb = __funnelshift_r(hw[j], hw[j + 1], fs);
            u32 v = ((l >> s1) & 0x0f0f0f0fu) | (((hb >> s2) & 0x03030303u) << 4);
            float a = h[j >> 2];
            a = fmaf(mag23(v, 0x7540) - 8388640.f, xv[j].x, a); // 2^23 + 32: the values less 32
            a = fmaf(mag23(v, 0x7541) - 8388640.f, xv[j].y, a);
            a = fmaf(mag23(v, 0x7542) - 8388640.f, xv[j].z, a);
            a = fmaf(mag23(v, 0x7543) - 8388640.f, xv[j].w, a);
            h[j >> 2] = a;
        }
        const signed char* sc = (const signed char*)(B + 192 + 8 * n + 2 * qq);
        return h2f(rd16(B + 208)) * ((float)sc[0] * h[0] + (float)sc[1] * h[1]);
    } else {
        float p = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float4 v = dq<K>(rp, b, j);
            p += v.x * xv[j].x + v.y * xv[j].y + v.z * xv[j].z + v.w * xv[j].w;
        }
        return p;
    }
}
template <int K>
__device__ __forceinline__ float blocksum(const float4* xv) {
    if constexpr (K != K_Q4_K) return 0.f;
    float4 t = xv[0];
#pragma unroll
    for (int j = 1; j < 8; j++) t = make_float4(t.x + xv[j].x, t.y + xv[j].y, t.z + xv[j].z, t.w + xv[j].w);
    return (t.x + t.y) + (t.z + t.w);
}
#ifndef MV_STAGE
#define MV_STAGE 0
#endif
// Bytes of 256 values (8 blocks of 32) of the formats `MV_STAGE` takes (0: not those).
template <int K>
__device__ __forceinline__ constexpr u32 mv_sb() {
    switch (K) {
        case K_Q4_K: return 144;
        case K_Q5_K: return 176;
        case K_Q6_K: return 210;
        case K_IQ4_XS: return 136;
        case K_Q8_0: return 272;
        case K_Q4_0: case K_IQ4_NL: return 144;
        case K_Q5_0: return 176;
        case K_Q2_K: return 84;
        case K_Q3_K: case K_IQ3_S: return 110;
        case K_IQ3_XXS: return 98;
        case K_IQ2_XXS: return 66;
        case K_IQ2_XS: return 74;
        case K_IQ2_S: return 82;
        default: return 0;
    }
}
// `MV_STAGE` (unified-memory devices, `cuda.rs`): a warp's rows (NM of them: `rps`, `nb` blocks
// of 32 each) come through shared memory 4 superblocks at a time, each lane
// then taking its one block of 32 of a group (`f(rows in shared memory, block)`). The warp's
// lanes load a group as consecutive 8-byte words, the next group's loads in flight while the
// lanes take the last one's: where each lane loads its own block's pieces, the K-quants' rows
// were read from a DGX Spark's memory at 170-195 GB/s, and at 215-231 so (docs/performance.md).
// False (nothing done) for rows not 8-byte aligned (Q6_K rows of other than a multiple of 1024
// values), blocks of more than 256 threads, and more than 32 KB of staged rows a block (Q8_0's gate
// / up pairs of 2 rows a warp, the IQ2 formats' of 8): the caller takes the plain loop.
#if MV_STAGE
template <int K, int NM, typename F>
__device__ __forceinline__ bool mv_staged(const u8* const* rps, u32 nb, u32 lane, u32 warp, F&& f) {
    constexpr u32 SB = mv_sb<K>(), G = 4 * (SB ? SB : 8), NW = (G / 8 + 31) / 32;
    if constexpr (SB == 0 || 8 * NM * G > 32768) {
        return false;
    } else {
        __shared__ __align__(16) u8 stg[8][NM][G];
        bool ok = blockDim.x <= 256;
#pragma unroll
        for (int m = 0; m < NM; m++) ok &= ((u64)rps[m] & 7) == 0;
        if (!ok) return false;
        uint2 r[NM][NW];
        u32 rh[NM];
        u32 ng = (nb + 31) / 32;
        // Group c: its bytes (the last group may hold fewer blocks), as 8-byte words and the
        // 2-byte pieces past the last whole word (Q6_K's 210-byte superblocks). By blocks of 32,
        // not by superblocks of 8 of them: a Q8_0 row may end inside one (2688 values are 84
        // blocks, ten superblocks and a half), and counted in whole superblocks its last blocks
        // were not staged: their lanes read the group before's bytes (until December 2026; the
        // formats with superblocks of their own always end on one, for them the count is the same).
        auto bytes = [&](u32 c) { return min(32u, nb - 32 * c) * SB / 8; };
        auto load = [&](u32 c) {
            u32 n = bytes(c), nw = n / 8, nh = (n % 8) / 2;
#pragma unroll
            for (int m = 0; m < NM; m++) {
                const u8* g = rps[m] + (u64)c * G;
#pragma unroll
                for (int i = 0; i < NW; i++)
                    if (lane + 32 * i < nw) r[m][i] = ((const uint2*)g)[lane + 32 * i];
                if (lane < nh) rh[m] = ((const u16*)(g + 8 * nw))[lane];
            }
        };
        load(0);
        for (u32 c = 0; c < ng; c++) {
            u32 n = bytes(c), nw = n / 8, nh = (n % 8) / 2;
            const u8* sm[NM];
#pragma unroll
            for (int m = 0; m < NM; m++) {
                sm[m] = stg[warp][m];
#pragma unroll
                for (int i = 0; i < NW; i++)
                    if (lane + 32 * i < nw) ((uint2*)stg[warp][m])[lane + 32 * i] = r[m][i];
                if (lane < nh) ((u16*)(stg[warp][m] + 8 * nw))[lane] = (u16)rh[m];
            }
            __syncwarp();
            if (c + 1 < ng) load(c + 1);
            if (32 * c + lane < nb) f(sm, 32 * c + lane);
            __syncwarp();
        }
        return true;
    }
}
#endif
template <int K>
__device__ __forceinline__ void mv_body(const W& w, const float* x, float* y, u32 n_in, u32 n_out, u32 xs, u32 ys, u32 mode) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#ifdef MV_ROWS
    u32 r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * MV_ROWS;
    if (r0 >= n_out) return;
    const float* xt = x + (u64)blockIdx.y * xs;
    float a[MV_ROWS];
#pragma unroll
    for (int i = 0; i < MV_ROWS; i++) a[i] = 0.f;
    u32 b = lane;
#if MV_STAGE
    if constexpr (!BLOCK_SCALED(K)) {
        // (Each lane's blocks in the plain loop's order: the same sums.)
        const u8* rps[MV_ROWS];
#pragma unroll
        for (int i = 0; i < MV_ROWS; i++) rps[i] = w.q + (u64)min(r0 + i, n_out - 1) * w.rb;
        if (mv_staged<K, MV_ROWS>(rps, n_in / 32, lane, warp, [&](const u8* const* sm, u32 bb) {
                float4 xv[8];
#pragma unroll
                for (int j = 0; j < 8; j++) xv[j] = *(const float4*)(xt + 32 * bb + 4 * j);
                float sx = blocksum<K>(xv);
#pragma unroll
                for (int i = 0; i < MV_ROWS; i++) a[i] += blockdot<K>(sm[i], lane, xv, sx);
            }))
            b = n_in / 32;
    }
#endif
    for (; b < n_in / 32; b += 32) {
        float4 xv[8];
#pragma unroll
        for (int j = 0; j < 8; j++) xv[j] = *(const float4*)(xt + 32 * b + 4 * j);
        float sx = blocksum<K>(xv);
#pragma unroll
        for (int i = 0; i < MV_ROWS; i++) {
            u32 row = min(r0 + i, n_out - 1);
            const u8* rp = w.q + (u64)row * w.rb;
            float p = blockdot<K>(rp, b, xv, sx);
            if constexpr (BLOCK_SCALED(K)) p *= BSC(w.s, (row / w.sr) * w.ncb + (32 * b) / w.sc);
            a[i] += p;
        }
    }
#pragma unroll
    for (int i = 0; i < MV_ROWS; i++) {
        float sm = warp_sum(a[i]);
        if (lane == 0 && r0 + i < n_out) {
            float* o = y + (u64)blockIdx.y * ys + r0 + i;
            *o = MVF_OUT(sm, w.f, *o, mode);
        }
    }
    return;
#endif
#ifdef LANE_BLOCKS
    if constexpr (lb_ok<K>()) {
        mv_lanes<K>(w, x + (u64)blockIdx.y * xs, y + (u64)blockIdx.y * ys, n_in, n_out, mode,
                    (blockIdx.x * (blockDim.x >> 5) + warp) * lb_groups(n_in / 32) * LANE_BLOCKS, lane);
        return;
    }
#endif
    u32 r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= n_out) return;
    const float* xr = x + (u64)blockIdx.y * xs;
    float acc = rowdot<K>(w, w.q + (u64)r * w.rb, w.s, r, xr, n_in / 32, lane);
    if (lane == 0) {
        float* o = y + (u64)blockIdx.y * ys + r;
        *o = MVF_OUT(acc, w.f, *o, mode);
    }
}

// `mv_body` over the tokens of grid row y's window (`nt` tokens in all).
template <int K>
__device__ __forceinline__ void mvt_body(const W& w, const float* x, float* y, u32 n_in, u32 n_out, u32 xs, u32 ys, u32 mode, u32 nt) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 t0 = blockIdx.y * MVT, n = min((u32)MVT, nt - t0);
    x += (u64)t0 * xs;
    y += (u64)t0 * ys;
#ifdef LANE_BLOCKS
    if constexpr (lb_ok<K>()) {
        mv_lanes_t<K>(w, x, y, n_in, n_out, xs, ys, n, mode, (blockIdx.x * (blockDim.x >> 5) + warp) * lb_groups(n_in / 32) * LANE_BLOCKS, lane);
        return;
    }
#endif
    u32 r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= n_out) return;
    float acc[MVT];
    const float* xp[MVT];
#pragma unroll
    for (int g = 0; g < MVT; g++) xp[g] = x + (u64)g * xs;
    rowdot_t<K>(w, w.q + (u64)r * w.rb, w.s, r, xp, (1u << n) - 1u, n_in / 32, lane, acc);
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < MVT; g++) {
            if ((u32)g < n) {
                float v = acc[g] * w.f;
                float* o = y + (u64)g * ys + r;
                *o = mode ? *o + v : v;
            }
        }
    }
}

// ---- `mv_K` / `mvp_K` over up to MVT tokens in one sweep of the weights (`mvft_K`, `mvpft_K`:
// the steps of several tokens and the batched rows of the language models' plans, for the formats
// on the f32 matvecs; grid row 0 only, the tokens' rows of x / y one after the other, `xs` / `ys`
// floats apart). A lane's block of a weight row is loaded and unpacked once and multiplied with
// each token's block of x; every token's sums are taken as `mv_body` / `mvp_body` take them
// (the same products of a block in the same order, the blocks of a lane in the same order, the
// same sum over the warp), so each token gets its one-token launch's bits.
//
// One block of 32 values of a row, unpacked once (`load`), against any number of tokens' blocks
// of x (`dot`: `blockdot`'s sum).
template <int K>
struct BlockF {
    float4 v[8];
    const u8* rp;
    u32 b;
    __device__ __forceinline__ void load(const u8* rp_, u32 b_) {
        rp = rp_;
        b = b_;
        if constexpr (K != K_Q4_K && K != K_Q6_K) {
#pragma unroll
            for (int j = 0; j < 8; j++) v[j] = dq<K>(rp, b, j);
        }
    }
    __device__ __forceinline__ float dot(const float4* xv) const {
        if constexpr (K == K_Q4_K || K == K_Q6_K) {
            // (Their own sums over the stored integers: taken again per token.)
            return blockdot<K>(rp, b, xv, blocksum<K>(xv));
        } else {
            float p = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) p += v[j].x * xv[j].x + v[j].y * xv[j].y + v[j].z * xv[j].z + v[j].w * xv[j].w;
            return p;
        }
    }
};
#if PACKED_MXFP4
// One warp computes two output rows, or four with a shared input tile.
// Each lane takes four inputs every 128, in rowdot's order. Only the
// four-row path needs complete thread blocks.
template <int NT, int ROWS = 2>
__device__ __forceinline__ void packed_rows(const W& w, const float* x, float* y, u32 n_in, u32 n_out, u32 nt) {
    constexpr int GROUPS = NT == 16 ? 2 : 1;
    __shared__ float4 tile[2][8 * GROUPS][32];
    u32 lane = threadIdx.x & 31;
    u32 r = ROWS * (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    if (r >= n_out) return;
    const u8* codes = w.q + (u64)r * (n_in / 2) + 2 * lane;
    const u8* scales = (const u8*)w.s + (u64)r * (n_in / 32) + (lane >> 3);
    float acc[NT][ROWS] = {};
    // The four-row kernel (GB10) has eight warps. Each stages
    // one token per group, 128 columns at a time.
    auto stage = [&](u32 i) {
#if __CUDA_ARCH__ == 1210
#pragma unroll
        for (int g = 0; g < GROUPS; g++) {
            u32 t = (threadIdx.x >> 5) + 8 * g;
            if (t < nt) {
                const float* src = x + (u64)t * n_in + (i * 128 + 4 * lane);
                u32 sm = (u32)__cvta_generic_to_shared(&tile[i & 1][t][lane]);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    };
    if constexpr (ROWS == 4) stage(0);
    // A single token leaves room for several independent loads.
    // Keep the inner loop small for the multi-token accumulators.
    constexpr int UNROLL = NT == 1 ? 4 : 1;
#pragma unroll UNROLL
    for (u32 i = 0; i < n_in / 128; i++) {
        float4 v[ROWS];
        float f[ROWS];
#pragma unroll
        for (int j = 0; j < ROWS; j++) {
            v[j] = packed_mxfp4(codes + i * 64 + j * (n_in / 2));
            f[j] = e8m0_half(scales[i * 4 + j * (n_in / 32)]);
        }
        if constexpr (ROWS == 4) {
#if __CUDA_ARCH__ == 1210
            asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
            // Finish reading the other tile before overwriting it.
            __syncthreads();
            if (i + 1 < n_in / 128) stage(i + 1);
        }
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if ((u32)t >= nt) continue;
            float4 u;
            if constexpr (ROWS == 4) u = tile[i & 1][t][lane];
            else u = *(const float4*)(x + (u64)t * n_in + (i * 128 + 4 * lane));
#pragma unroll
            for (int j = 0; j < ROWS; j++) {
                float p = v[j].x * u.x + v[j].y * u.y + v[j].z * u.z + v[j].w * u.w;
                acc[t][j] += p * f[j];
            }
        }
    }
    if constexpr (ROWS == 4) {
        // One (token, row) per lane and group. In warp_sum's
        // XOR order, exchange the halves the partners
        // need, then keep just the half selected by this lane's bit.
        constexpr int N = NT * ROWS / GROUPS;
        static_assert(N == 16 || N == 32);
#pragma unroll
        for (int g = 0; g < GROUPS; g++) {
            float z[N];
#pragma unroll
            for (int i = 0; i < N; i++) z[i] = acc[g * 8 + i / ROWS][i % ROWS];
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
#pragma unroll
                for (int i = 0; i < d; i++) {
                    float a = z[i], b = N > d ? z[i + d] : a;
                    float send = (lane & d) ? a : b;
                    float keep = (lane & d) ? b : a;
                    z[i] = keep + __shfl_xor_sync(0xffffffffu, send, d);
                }
            }
            u32 t = g * 8 + lane / ROWS;
            if (t < nt) y[t * n_out + r + lane % ROWS] = z[0];
        }
        return;
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
        if ((u32)t >= nt) break;
#pragma unroll
        for (int j = 0; j < ROWS; j++) {
            float z = warp_sum(acc[t][j]);
            if (lane == 0) y[t * n_out + r + j] = z;
        }
    }
}
#endif

// Tokens a launch of the sweeps takes at most: fewer where a warp takes many rows (their sums
// are a register each).
#ifndef MVFT
#define MVFT 8
#endif
// Block `wb` of the NM rows `rp` against block `xb` of the nt tokens' rows of x: a[m][t] += the
// dot. `ws` / `ri`: the matrices and rows of the block scales (`BLOCK_SCALED`).
template <int K, int NM>
__device__ __forceinline__ void blockdots_ft(const u8* const* rp, u32 wb, const float* x, u32 xs, u32 xb, u32 nt, float (&a)[NM][MVFT],
                                             const W* const* ws, const u32* ri) {
#pragma unroll
    for (int m = 0; m < NM; m++) {
        BlockF<K> q;
        q.load(rp[m], wb);
#pragma unroll
        for (int t = 0; t < MVFT; t++) {
            if ((u32)t < nt) {
                const float* xt = x + (u64)t * xs + 32 * xb;
                float4 xv[8];
#pragma unroll
                for (int j = 0; j < 8; j++) xv[j] = *(const float4*)(xt + 4 * j);
                float p = q.dot(xv);
                if constexpr (BLOCK_SCALED(K)) p *= BSC(ws[m]->s, (ri[m] / ws[m]->sr) * ws[m]->ncb + (32 * xb) / ws[m]->sc);
                a[m][t] += p;
            }
        }
    }
}
template <int K>
__device__ __forceinline__ void mvft_body(const W& w, const float* x, float* y, u32 n_in, u32 n_out, u32 xs, u32 ys, u32 mode, u32 nt) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#ifdef MV_ROWS
    u32 r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * MV_ROWS;
    if (r0 >= n_out) return;
    float a[MV_ROWS][MVFT];
    const u8* rps[MV_ROWS];
    const W* ws[MV_ROWS];
    u32 ri[MV_ROWS];
#pragma unroll
    for (int i = 0; i < MV_ROWS; i++) {
#pragma unroll
        for (int t = 0; t < MVFT; t++) a[i][t] = 0.f;
        ri[i] = min(r0 + i, n_out - 1);
        rps[i] = w.q + (u64)ri[i] * w.rb;
        ws[i] = &w;
    }
    u32 b = lane;
#if MV_STAGE
    if constexpr (!BLOCK_SCALED(K)) {
        if (mv_staged<K, MV_ROWS>(rps, n_in / 32, lane, warp,
                                  [&](const u8* const* sm, u32 bb) { blockdots_ft<K, MV_ROWS>(sm, lane, x, xs, bb, nt, a, ws, ri); }))
            b = n_in / 32;
    }
#endif
    for (; b < n_in / 32; b += 32) blockdots_ft<K, MV_ROWS>(rps, b, x, xs, b, nt, a, ws, ri);
#pragma unroll
    for (int t = 0; t < MVFT; t++) {
        if ((u32)t >= nt) break;
#pragma unroll
        for (int i = 0; i < MV_ROWS; i++) {
            float sm = warp_sum(a[i][t]);
            if (lane == 0 && r0 + i < n_out) {
                float* o = y + (u64)t * ys + r0 + i;
                *o = MVF_OUT(sm, w.f, *o, mode);
            }
        }
    }
#elif PACKED_MXFP4
    if (!mode && xs == n_in && ys == n_out && n_in % 128 == 0 && n_out % 2 == 0) {
#if __CUDA_ARCH__ == 1210
        // Nano's one-token steps. Fix the row strides and iteration
        // counts so each lane can fetch four groups of codes at once.
        if (nt == 1 && n_in == 4096) {
            packed_rows<1>(w, x, y, 4096, n_out, 1);
            return;
        }
        if (nt == 1 && n_in == 768) {
            packed_rows<1>(w, x, y, 768, n_out, 1);
            return;
        }
#endif
        if (nt <= 4)
            packed_rows<4>(w, x, y, n_in, n_out, nt);
        else
            packed_rows<MVT>(w, x, y, n_in, n_out, nt);
        return;
    }
    // An unpaired row or a partial 128-element group.
    u32 r = 2 * (blockIdx.x * (blockDim.x >> 5) + warp);
    if (r >= n_out) return;
    const u32 r2 = min(n_out - 1, r + 1);
    float a[MVT], b[MVT];
    const float* xp[MVT];
#pragma unroll
    for (int g = 0; g < MVT; g++) xp[g] = x + (u64)g * xs;
    // A busy expert sees many full windows. With a constant mask the
    // compiler can remove all per-token branches from the inner loops.
    const u8* ra = w.q + (u64)r * w.rb;
    const u8* rb = w.q + (u64)r2 * w.rb;
    if (nt == MVT)
        rowdot2_t<K>(w, ra, rb, w.s, r, r2, xp, (1u << MVT) - 1u, n_in / 32, lane, a, b);
    else
        rowdot2_t<K>(w, ra, rb, w.s, r, r2, xp, (1u << nt) - 1u, n_in / 32, lane, a, b);
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < MVT; g++) {
            if ((u32)g < nt) {
                float* p = y + (u64)g * ys + r;
                p[0] = MVF_OUT(a[g], w.f, p[0], mode);
                if (r2 != r) p[1] = MVF_OUT(b[g], w.f, p[1], mode);
            }
        }
    }
#else
    // (A warp per row, four values a lane: `rowdot`'s sums, as `mvt_body` takes them.)
    u32 r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= n_out) return;
    float acc[MVT];
    const float* xp[MVT];
#pragma unroll
    for (int g = 0; g < MVT; g++) xp[g] = x + (u64)g * xs;
    rowdot_t<K>(w, w.q + (u64)r * w.rb, w.s, r, xp, (1u << nt) - 1u, n_in / 32, lane, acc);
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < MVT; g++) {
            if ((u32)g < nt) {
                float* o = y + (u64)g * ys + r;
                *o = MVF_OUT(acc[g], w.f, *o, mode);
            }
        }
    }
#endif
}

// A gate / up pair (the language models' plans): y[tok][r] = act(W[r] . x) * (W2[r] . x), act SiLU
// (gelu 0) or tanh GELU (1), the two matrices in the same format. As `mv_body` with `MV_ROWS`
// (a lane per block of 32), the warp taking MVP_ROWS rows of both: each block of x is loaded once
// for the 2 MVP_ROWS rows.
#ifndef MVP_ROWS
#ifdef MV_ROWS
#define MVP_ROWS MV_ROWS
#else
#define MVP_ROWS 1
#endif
#endif
template <int K>
__device__ __forceinline__ void mvp_body(const W& w, const W& w2, const float* x, float* y, u32 n_in, u32 n_out, u32 xs, u32 ys, u32 gelu) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * MVP_ROWS;
    if (r0 >= n_out) return;
    const float* xt = x + (u64)blockIdx.y * xs;
    float a[2][MVP_ROWS];
#pragma unroll
    for (int i = 0; i < MVP_ROWS; i++) a[0][i] = a[1][i] = 0.f;
    u32 b = lane;
#if MV_STAGE
    if constexpr (!BLOCK_SCALED(K)) {
        // (As `mv_body`'s: the rows of both matrices staged, the same sums.)
        const u8* rps[2 * MVP_ROWS];
#pragma unroll
        for (int i = 0; i < MVP_ROWS; i++) {
            u32 row = min(r0 + i, n_out - 1);
            rps[i] = w.q + (u64)row * w.rb;
            rps[MVP_ROWS + i] = w2.q + (u64)row * w2.rb;
        }
        if (mv_staged<K, 2 * MVP_ROWS>(rps, n_in / 32, lane, warp, [&](const u8* const* sm, u32 bb) {
                float4 xv[8];
#pragma unroll
                for (int j = 0; j < 8; j++) xv[j] = *(const float4*)(xt + 32 * bb + 4 * j);
                float sx = blocksum<K>(xv);
#pragma unroll
                for (int m = 0; m < 2; m++)
#pragma unroll
                    for (int i = 0; i < MVP_ROWS; i++) a[m][i] += blockdot<K>(sm[m * MVP_ROWS + i], lane, xv, sx);
            }))
            b = n_in / 32;
    }
#endif
    for (; b < n_in / 32; b += 32) {
        float4 xv[8];
#pragma unroll
        for (int j = 0; j < 8; j++) xv[j] = *(const float4*)(xt + 32 * b + 4 * j);
        float sx = blocksum<K>(xv);
#pragma unroll
        for (int m = 0; m < 2; m++) {
            const W& ww = m ? w2 : w;
#pragma unroll
            for (int i = 0; i < MVP_ROWS; i++) {
                u32 row = min(r0 + i, n_out - 1);
                const u8* rp = ww.q + (u64)row * ww.rb;
                float p = blockdot<K>(rp, b, xv, sx);
                if constexpr (BLOCK_SCALED(K)) p *= BSC(ww.s, (row / ww.sr) * ww.ncb + (32 * b) / ww.sc);
                a[m][i] += p;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < MVP_ROWS; i++) {
        float g = warp_sum(a[0][i]) * w.f, u = warp_sum(a[1][i]) * w2.f;
        if (lane == 0 && r0 + i < n_out) {
            float act;
            if (gelu) {
                // (g sigmoid(2 t), not 0.5 g (1 + tanhf t): `dgelu` in `cuda_decode.cu`.)
                float t = 0.7978845608f * (g + 0.044715f * g * g * g);
                act = g / (1.0f + expf(-2.0f * t));
            } else {
                act = g / (1.0f + expf(-g));
            }
            y[(u64)blockIdx.y * ys + r0 + i] = act * u;
        }
    }
}

#ifndef ROWS_ONLY
// `mvp_body` over up to MVFT tokens in one sweep of both matrices (`mvpft_K`), each token its
// one-token launch's bits (as `mvft_body`).
template <int K>
__device__ __forceinline__ void mvpft_body(const W& w, const W& w2, const float* x, float* y, u32 n_in, u32 n_out, u32 xs, u32 ys, u32 gelu,
                                           u32 nt) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * MVP_ROWS;
    if (r0 >= n_out) return;
    float a[2 * MVP_ROWS][MVFT];
    const u8* rps[2 * MVP_ROWS];
    const W* ws[2 * MVP_ROWS];
    u32 ri[2 * MVP_ROWS];
#pragma unroll
    for (int i = 0; i < MVP_ROWS; i++) {
#pragma unroll
        for (int t = 0; t < MVFT; t++) a[i][t] = a[MVP_ROWS + i][t] = 0.f;
        u32 row = min(r0 + i, n_out - 1);
        ri[i] = ri[MVP_ROWS + i] = row;
        rps[i] = w.q + (u64)row * w.rb;
        rps[MVP_ROWS + i] = w2.q + (u64)row * w2.rb;
        ws[i] = &w;
        ws[MVP_ROWS + i] = &w2;
    }
    u32 b = lane;
#if MV_STAGE
    if constexpr (!BLOCK_SCALED(K)) {
        if (mv_staged<K, 2 * MVP_ROWS>(rps, n_in / 32, lane, warp, [&](const u8* const* sm, u32 bb) {
                blockdots_ft<K, 2 * MVP_ROWS>(sm, lane, x, xs, bb, nt, a, ws, ri);
            }))
            b = n_in / 32;
    }
#endif
    for (; b < n_in / 32; b += 32) blockdots_ft<K, 2 * MVP_ROWS>(rps, b, x, xs, b, nt, a, ws, ri);
#pragma unroll
    for (int t = 0; t < MVFT; t++) {
        if ((u32)t >= nt) break;
#pragma unroll
        for (int i = 0; i < MVP_ROWS; i++) {
            float g = warp_sum(a[i][t]) * w.f, u = warp_sum(a[MVP_ROWS + i][t]) * w2.f;
            if (lane == 0 && r0 + i < n_out) {
                float act;
                if (gelu) {
                    float tt = 0.7978845608f * (g + 0.044715f * g * g * g);
                    act = g / (1.0f + expf(-2.0f * tt));
                } else {
                    act = g / (1.0f + expf(-g));
                }
                y[(u64)t * ys + r0 + i] = act * u;
            }
        }
    }
}

__device__ __forceinline__ float block_sum2(float v, float* red) {
    v = warp_sum(v);
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float s = 0.f;
    for (u32 i = 0; i < nw; i++) s += red[i];
    return s;
}

// A message gate's low-rank input, d[tok][row] = down[row] . [rms(x); rms(m)]: a block per
// (row, token), the norms recomputed by each.
template <int K>
__device__ __forceinline__ void gate_down_body(const W& w, const float* x, const float* m, float* d, u32 h, u32 r, float eps) {
    __shared__ float red[32];
    u32 row = blockIdx.x, tok = blockIdx.y;
    const float* xr = x + (u64)tok * h;
    const float* mr = m + (u64)tok * h;
    float sx = 0.f, sm = 0.f;
    for (u32 i = threadIdx.x; i < h; i += blockDim.x) {
        sx += xr[i] * xr[i];
        sm += mr[i] * mr[i];
    }
    float rx = rsqrtf(block_sum2(sx, red) / (float)h + eps);
    float rm = rsqrtf(block_sum2(sm, red) / (float)h + eps);
    const u8* wr = w.q + (u64)row * w.rb;
    float a = 0.f, bm = 0.f;
    for (u32 idx = threadIdx.x; idx < h / 2; idx += blockDim.x) {
        u32 b = idx >> 3, j = idx & 7, c = 32 * b + 4 * j;
        float4 v = dq<K>(wr, b, j);
        float4 xv = c < h ? *(const float4*)(xr + c) : *(const float4*)(mr + c - h);
        float p = v.x * xv.x + v.y * xv.y + v.z * xv.z + v.w * xv.w;
        if constexpr (BLOCK_SCALED(K)) p *= BSC(w.s, (row / w.sr) * w.ncb + c / w.sc);
        if (c < h)
            a += p;
        else
            bm += p;
    }
    float tot = block_sum2(a, red) * rx;
    tot += block_sum2(bm, red) * rm;
    if (threadIdx.x == 0) d[(u64)tok * r + row] = tot * w.f;
}

// The same for prefill: a block (8 warps) per token, the norms computed once, each warp taking
// every 8th row.
template <int K>
__device__ __forceinline__ void gate_down_t_body(const W& w, const float* x, const float* m, float* d, u32 h, u32 r, float eps) {
    __shared__ float red[32];
    __shared__ float cat[4608];
    u32 tok = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* xr = x + (u64)tok * h;
    const float* mr = m + (u64)tok * h;
    float sx = 0.f, sm = 0.f;
    for (u32 i = threadIdx.x; i < h; i += blockDim.x) {
        sx += xr[i] * xr[i];
        sm += mr[i] * mr[i];
    }
    float rx = rsqrtf(block_sum2(sx, red) / (float)h + eps);
    float rm = rsqrtf(block_sum2(sm, red) / (float)h + eps);
    for (u32 i = threadIdx.x; i < h; i += blockDim.x) {
        cat[i] = xr[i] * rx;
        cat[h + i] = mr[i] * rm;
    }
    __syncthreads();
    for (u32 row = warp; row < r; row += 8) {
        float v = rowdot<K>(w, w.q + (u64)row * w.rb, w.s, row, cat, 2 * h / 32, lane);
        if (lane == 0) d[(u64)tok * r + row] = v * w.f;
    }
}

// The gate itself: out = (1 - tanh(forget d)) x + tanh(gain d) m, a warp per output.
__device__ __forceinline__ float tanh_acc(float x);
template <int K>
__device__ __forceinline__ void gate_out_body(const W& wf, const W& wg, const float* d, const float* x, const float* m, float* out, u32 h, u32 r) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 j = blockIdx.x * 8 + warp, tok = blockIdx.y;
    if (j >= h) return;
    const float* dr = d + (u64)tok * r;
    float f = rowdot<K>(wf, wf.q + (u64)j * wf.rb, wf.s, j, dr, r / 32, lane) * wf.f;
    float g = rowdot<K>(wg, wg.q + (u64)j * wg.rb, wg.s, j, dr, r / 32, lane) * wg.f;
    u64 at = (u64)tok * h + j;
    if (lane == 0) out[at] = (1.f - tanh_acc(f)) * x[at] + tanh_acc(g) * m[at];
}

// Up to 8 matvecs over one input in one launch (decode: the projections of a layer's input).
// Job i covers blocks b0[i].. of grid.x.
struct MvJob {
    W w;
    float* y;
    u32 n_out, ys, b0, _p;
};
struct MvJobs {
    MvJob j[8];
    const float* x;
    u32 n, n_in, xs, _p;
};
template <int K>
__device__ __forceinline__ void mvm_body(const MvJobs& p) {
    u32 jb = 0;
    for (u32 i = 1; i < p.n; i++)
        if (blockIdx.x >= p.j[i].b0) jb = i;
    const MvJob& J = p.j[jb];
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#ifdef LANE_BLOCKS
    if constexpr (lb_ok<K>()) {
        mv_lanes<K>(J.w, p.x + (u64)blockIdx.y * p.xs, J.y + (u64)blockIdx.y * J.ys, p.n_in, J.n_out, 0,
                    ((blockIdx.x - J.b0) * 8 + warp) * lb_groups(p.n_in / 32) * LANE_BLOCKS, lane);
        return;
    }
#endif
    u32 r = (blockIdx.x - J.b0) * 8 + warp;
    if (r >= J.n_out) return;
    const float* xr = p.x + (u64)blockIdx.y * p.xs;
    float acc = rowdot<K>(J.w, J.w.q + (u64)r * J.w.rb, J.w.s, r, xr, p.n_in / 32, lane) * J.w.f;
    if (lane == 0) J.y[(u64)blockIdx.y * J.ys + r] = acc;
}

// `mvm_body` over the tokens of grid row y's window (`nt` tokens in all).
template <int K>
__device__ __forceinline__ void mvmt_body(const MvJobs& p, u32 nt) {
    u32 jb = 0;
    for (u32 i = 1; i < p.n; i++)
        if (blockIdx.x >= p.j[i].b0) jb = i;
    const MvJob& J = p.j[jb];
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 t0 = blockIdx.y * MVT, n = min((u32)MVT, nt - t0);
    const float* x = p.x + (u64)t0 * p.xs;
    float* y = J.y + (u64)t0 * J.ys;
#ifdef LANE_BLOCKS
    if constexpr (lb_ok<K>()) {
        mv_lanes_t<K>(J.w, x, y, p.n_in, J.n_out, p.xs, J.ys, n, 0, ((blockIdx.x - J.b0) * 8 + warp) * lb_groups(p.n_in / 32) * LANE_BLOCKS, lane);
        return;
    }
#endif
    u32 r = (blockIdx.x - J.b0) * 8 + warp;
    if (r >= J.n_out) return;
    float acc[MVT];
    const float* xp[MVT];
#pragma unroll
    for (int g = 0; g < MVT; g++) xp[g] = x + (u64)g * p.xs;
    rowdot_t<K>(J.w, J.w.q + (u64)r * J.w.rb, J.w.s, r, xp, (1u << n) - 1u, p.n_in / 32, lane, acc);
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < MVT; g++)
            if ((u32)g < n) y[(u64)g * J.ys + r] = acc[g] * J.w.f;
    }
}

// tanh to a few 1e-7 (with --use_fast_math, tanhf is the hardware approximation, ~5e-4).
__device__ __forceinline__ float tanh_acc(float x) {
    float a = fabsf(x);
    if (a < 0.02f) return x * (1.f - x * x * (1.f / 3.f));
    float e = __expf(-2.f * a);
    float t = (1.f - e) / (1.f + e);
    return copysignf(t, x);
}

__device__ __forceinline__ float situ(float g, float u, float beta, float lbeta) {
    float uu = lbeta > 0.f ? lbeta * tanh_acc(u / lbeta) : u;
    return beta * tanh_acc(g / beta) / (1.f + __expf(-g)) * uu;
}

// MoE gate/up for the chosen experts: grid (mi / 8, tokens * k); mid[slot][j] = act(gate, up).
template <int K>
__device__ __forceinline__ void moe_gu_body(const W& w, const int* ids, const float* x, float* mid, u32 n_in, u32 mi, u32 k, u32 xs,
                                            u32 inter, float beta, float lbeta) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 slot = blockIdx.y, tok = slot / k;
    u32 e = ids[slot];
    const u8* base = w.q + (u64)e * w.es;
    const float* s = w.s ? w.s + (u64)e * w.ss : w.s;
    float f = w.f * (w.ef ? w.ef[e] : 1.f);
#ifdef LANE_BLOCKS
    if constexpr (lb_ok<K>()) {
        // A warp: `lb_groups` groups of LANE_BLOCKS / 2 gate / up pairs.
        const int P = LANE_BLOCKS / 2 > 0 ? LANE_BLOCKS / 2 : 1;
        u32 nb = n_in / 32, G = lb_groups(nb), extra = nb & 31u;
        u32 j0 = (blockIdx.x * 8 + warp) * G * P;
        const float* xr = x + (u64)tok * xs;
        for (u32 g = 0; g < G; g++) {
            u32 jg = j0 + g * P;
            if (jg >= mi) return;
            const u8* rows[2 * P];
            u32 ri[2 * P];
            float acc[2 * P];
#pragma unroll
            for (int i = 0; i < P; i++) {
                u32 jr = min(jg + i, mi - 1);
                ri[2 * i] = inter ? 2 * jr : jr;
                ri[2 * i + 1] = inter ? 2 * jr + 1 : mi + jr;
                rows[2 * i] = base + (u64)ri[2 * i] * w.rb;
                rows[2 * i + 1] = base + (u64)ri[2 * i + 1] * w.rb;
                acc[2 * i] = acc[2 * i + 1] = 0.f;
            }
            blockdots<K, 2 * P>(w, rows, s, ri, xr, nb, lane, (g * extra) & 31u, acc);
#pragma unroll
            for (int i = 0; i < P; i++) {
                float gs = warp_sum(acc[2 * i]) * f, us = warp_sum(acc[2 * i + 1]) * f;
                if (lane == 0 && jg + i < mi) mid[(u64)slot * mi + jg + i] = situ(gs, us, beta, lbeta);
            }
        }
        return;
    }
#endif
    u32 jr = blockIdx.x * 8 + warp;
    if (jr >= mi) return;
    u32 rg = inter ? 2 * jr : jr, ru = inter ? 2 * jr + 1 : mi + jr;
    const float* xr = x + (u64)tok * xs;
    float2 gu = rowdot2<K>(w, w, base + (u64)rg * w.rb, base + (u64)ru * w.rb, s, s, rg, ru, xr, n_in / 32, lane);
    if (lane == 0) mid[(u64)slot * mi + jr] = situ(gu.x * f, gu.y * f, beta, lbeta);
}

// The weight of a chosen expert's down rows in its token's sum: the routing weight times the
// matrix's factors.
__device__ __forceinline__ float dn_wf(const W& w, const float* wts, u32 slot, u32 e) {
    return __fmul_rn(__fmul_rn(wts[slot], w.f), w.ef ? w.ef[e] : 1.f);
}
// Most experts a token (`moe_dn_K`'s shared sums).
#define MOE_K_MAX 32
// MoE down for the chosen experts, summed with their weights: grid (h / 2, tokens); a block's
// 8 warps take 2 rows, 4 warps per row each with every 4th expert. A row's sum: each expert's
// dot product (a warp's sum), then weight times dot added in slot order, one multiply-add each
// (`__fmaf_rn`: the order and the rounding `moe_dsum` reproduces for a pass's rows grouped by
// expert, whatever the compiler does with the rest).
template <int K>
__device__ __forceinline__ void moe_dn_body(const W& w, const int* ids, const float* wts, const float* mid, float* y, u32 h, u32 mi, u32 k, u32 ys) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 tok = blockIdx.y;
#ifdef LANE_BLOCKS
    if constexpr (lb_ok<K>()) {
        // A warp: LANE_BLOCKS rows over the token's k experts, each expert's lanes starting
        // `nb mod 32` blocks further round (36 blocks and 8 experts: 9 blocks a lane and row).
        u32 nb = mi / 32, extra = nb & 31u;
        u32 r0 = (blockIdx.x * 8 + warp) * LANE_BLOCKS;
        if (r0 >= h) return;
        const u8* rows[LANE_BLOCKS];
        u32 ri[LANE_BLOCKS];
        float tot[LANE_BLOCKS];
#pragma unroll
        for (int i = 0; i < LANE_BLOCKS; i++) {
            ri[i] = min(r0 + i, h - 1);
            tot[i] = 0.f;
        }
        for (u32 sl = 0; sl < k; sl++) {
            u32 slot = tok * k + sl, e = ids[slot];
            const float* s = w.s ? w.s + (u64)e * w.ss : w.s;
            float f = dn_wf(w, wts, slot, e);
            float acc[LANE_BLOCKS];
#pragma unroll
            for (int i = 0; i < LANE_BLOCKS; i++) {
                rows[i] = w.q + (u64)e * w.es + (u64)ri[i] * w.rb;
                acc[i] = 0.f;
            }
            blockdots<K, LANE_BLOCKS>(w, rows, s, ri, mid + (u64)slot * mi, nb, lane, (sl * extra) & 31u, acc);
#pragma unroll
            for (int i = 0; i < LANE_BLOCKS; i++) tot[i] = __fmaf_rn(f, warp_sum(acc[i]), tot[i]);
        }
#pragma unroll
        for (int i = 0; i < LANE_BLOCKS; i++) {
            if (lane == 0 && r0 + i < h) y[(u64)tok * ys + r0 + i] = tot[i];
        }
        return;
    }
#endif
    __shared__ float part[2][MOE_K_MAX];
    u32 r = blockIdx.x * 2 + (warp >> 2), q = warp & 3;
    if (r < h) {
        for (u32 sl = q; sl < k; sl += 4) {
            u32 slot = tok * k + sl, e = ids[slot];
            const float* s = w.s ? w.s + (u64)e * w.ss : w.s;
            float d = rowdot<K>(w, w.q + (u64)e * w.es + (u64)r * w.rb, s, r, mid + (u64)slot * mi, mi / 32, lane);
            if (lane == 0) part[warp >> 2][sl] = d;
        }
    }
    __syncthreads();
    if (threadIdx.x < 2) {
        u32 rr = blockIdx.x * 2 + threadIdx.x;
        if (rr < h) {
            float tot = 0.f;
            for (u32 sl = 0; sl < k; sl++) tot = __fmaf_rn(dn_wf(w, wts, tok * k + sl, ids[tok * k + sl]), part[threadIdx.x][sl], tot);
            y[(u64)tok * ys + rr] = tot;
        }
    }
}

// ---- The routed experts of a pass of several tokens grouped by expert (`moe_gut_K`, `moe_dnt_K`
// and `moe_dsum`; grids as `moe_gu_K`'s and (rows, tokens * k)): the tokens in windows of MVT; in a
// window the first token that chose an expert reads each of its rows once for every token of the
// window that chose it, and the others' blocks return. Each token's values are made as
// `moe_gu_K` and `moe_dn_K` make them, bit for bit.
// Most experts a token here (the ballots below take MVT of them).
#define MOE_GK 16
// The window's choices of expert e, found by the warp at once: false when a token of the window
// before `tok` chose it (that token's block takes this one's rows), else `on`, the window's
// tokens that chose it, and for each its slot of e.
__device__ __forceinline__ bool moe_group(const int* ids, u32 k, u32 e, u32 w0, u32 tok, u32 w1, u32 lane, u32* slot, u32* on) {
    u32 n = (w1 - w0) * k, bits[4];
#pragma unroll
    for (int q = 0; q < 4; q++) {
        u32 idx = 32 * q + lane;
        bool m = idx < n && (u32)ids[(u64)w0 * k + idx] == e;
        bits[q] = __ballot_sync(0xffffffffu, m);
    }
    // The bits of window entries [a, a + k).
    auto at = [&](u32 a) -> u32 {
        u32 q = a >> 5, o = a & 31;
        u64 v = (u64)bits[q & 3] | (q + 1 < 4 ? (u64)bits[(q + 1) & 3] << 32 : 0ull);
        return (u32)(v >> o) & ((1u << k) - 1u);
    };
    for (u32 g = 0; g < tok - w0; g++)
        if (at(g * k)) return false;
    u32 mask = 0;
#pragma unroll
    for (int g = 0; g < MVT; g++) {
        u32 m = (w0 + g >= tok && w0 + g < w1) ? at(g * k) : 0u;
        slot[g] = m ? __ffs(m) - 1 : 0u;
        if (m) mask |= 1u << g;
    }
    *on = mask;
    return true;
}
template <int K>
__device__ __forceinline__ void moe_gut_body(const W& w, const int* ids, const float* x, float* mid, u32 n_in, u32 mi, u32 k, u32 xs, u32 inter,
                                             float beta, float lbeta, u32 nt) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 slot = blockIdx.y, tok = slot / k;
    u32 w0 = tok - tok % MVT, w1 = min(w0 + (u32)MVT, nt);
    u32 e = ids[slot];
    u32 sl[MVT], on;
    if (!moe_group(ids, k, e, w0, tok, w1, lane, sl, &on)) return;
    const u8* base = w.q + (u64)e * w.es;
    const float* s = w.s ? w.s + (u64)e * w.ss : w.s;
    float f = w.f * (w.ef ? w.ef[e] : 1.f);
    const float* xp[MVT];
#pragma unroll
    for (int g = 0; g < MVT; g++) xp[g] = x + (u64)(w0 + g) * xs;
#ifdef LANE_BLOCKS
    if constexpr (lb_ok<K>()) {
        const int P = LANE_BLOCKS / 2 > 0 ? LANE_BLOCKS / 2 : 1;
        u32 nb = n_in / 32, G = lb_groups(nb), extra = nb & 31u;
        u32 j0 = (blockIdx.x * 8 + warp) * G * P;
        for (u32 g = 0; g < G; g++) {
            u32 jg = j0 + g * P;
            if (jg >= mi) return;
            const u8* rows[2 * P];
            u32 ri[2 * P];
            float acc[MVT][2 * P];
#pragma unroll
            for (int i = 0; i < P; i++) {
                u32 jr = min(jg + i, mi - 1);
                ri[2 * i] = inter ? 2 * jr : jr;
                ri[2 * i + 1] = inter ? 2 * jr + 1 : mi + jr;
                rows[2 * i] = base + (u64)ri[2 * i] * w.rb;
                rows[2 * i + 1] = base + (u64)ri[2 * i + 1] * w.rb;
#pragma unroll
                for (int tk = 0; tk < MVT; tk++) acc[tk][2 * i] = acc[tk][2 * i + 1] = 0.f;
            }
            blockdots_t<K, 2 * P>(w, rows, s, ri, xp, on, nb, lane, (g * extra) & 31u, acc);
#pragma unroll
            for (int tk = 0; tk < MVT; tk++) {
                if ((on >> tk) & 1u) {
#pragma unroll
                    for (int i = 0; i < P; i++) {
                        float gs = warp_sum(acc[tk][2 * i]) * f, us = warp_sum(acc[tk][2 * i + 1]) * f;
                        if (lane == 0 && jg + i < mi) mid[(u64)((w0 + tk) * k + sl[tk]) * mi + jg + i] = situ(gs, us, beta, lbeta);
                    }
                }
            }
        }
        return;
    }
#endif
    u32 jr = blockIdx.x * 8 + warp;
    if (jr >= mi) return;
    u32 rg = inter ? 2 * jr : jr, ru = inter ? 2 * jr + 1 : mi + jr;
    float a1[MVT], a2[MVT];
    rowdot2_t<K>(w, base + (u64)rg * w.rb, base + (u64)ru * w.rb, s, rg, ru, xp, on, n_in / 32, lane, a1, a2);
    if (lane == 0) {
#pragma unroll
        for (int tk = 0; tk < MVT; tk++)
            if ((on >> tk) & 1u) mid[(u64)((w0 + tk) * k + sl[tk]) * mi + jr] = situ(a1[tk] * f, a2[tk] * f, beta, lbeta);
    }
}
// The down rows' dot products: d[slot][r] = down_e[r] . mid[slot], what `moe_dn_K` sums for
// the slot's token (`moe_dsum` sums them). Grid (h / (8 x the rows a warp takes), tokens * k).
template <int K>
__device__ __forceinline__ void moe_dnt_body(const W& w, const int* ids, const float* mid, float* d, u32 h, u32 mi, u32 k, u32 nt) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 slot = blockIdx.y, tok = slot / k;
    u32 w0 = tok - tok % MVT, w1 = min(w0 + (u32)MVT, nt);
    u32 e = ids[slot];
    u32 sl[MVT], on;
    if (!moe_group(ids, k, e, w0, tok, w1, lane, sl, &on)) return;
    const float* s = w.s ? w.s + (u64)e * w.ss : w.s;
    const float* xp[MVT];
#pragma unroll
    for (int g = 0; g < MVT; g++) xp[g] = mid + (u64)((w0 + g) * k + sl[g]) * mi;
#ifdef LANE_BLOCKS
    if constexpr (lb_ok<K>()) {
        // `moe_dn_K` starts the lanes of a token's slot `sl` (sl nb) mod 32 blocks round: the
        // lanes here walk the blocks of this block's slot, and another token's sums, made
        // (its start - this start) lanes away, are turned to its own lanes before they are added.
        u32 nb = mi / 32, extra = nb & 31u;
        u32 r0 = (blockIdx.x * 8 + warp) * LANE_BLOCKS;
        if (r0 >= h) return;
        const u8* rows[LANE_BLOCKS];
        u32 ri[LANE_BLOCKS];
        float acc[MVT][LANE_BLOCKS];
        u32 rot = ((slot % k) * extra) & 31u;
#pragma unroll
        for (int i = 0; i < LANE_BLOCKS; i++) {
            ri[i] = min(r0 + i, h - 1);
            rows[i] = w.q + (u64)e * w.es + (u64)ri[i] * w.rb;
#pragma unroll
            for (int tk = 0; tk < MVT; tk++) acc[tk][i] = 0.f;
        }
        blockdots_t<K, LANE_BLOCKS>(w, rows, s, ri, xp, on, nb, lane, rot, acc);
#pragma unroll
        for (int tk = 0; tk < MVT; tk++) {
            if ((on >> tk) & 1u) {
                u32 delta = ((sl[tk] * extra) - rot) & 31u;
#pragma unroll
                for (int i = 0; i < LANE_BLOCKS; i++) {
                    float v = warp_sum(__shfl_sync(0xffffffffu, acc[tk][i], (lane - delta) & 31u));
                    if (lane == 0 && r0 + i < h) d[(u64)((w0 + tk) * k + sl[tk]) * h + r0 + i] = v;
                }
            }
        }
        return;
    }
#endif
    u32 r = blockIdx.x * 8 + warp;
    if (r >= h) return;
    float acc[MVT];
    rowdot_t<K>(w, w.q + (u64)e * w.es + (u64)r * w.rb, s, r, xp, on, mi / 32, lane, acc);
    if (lane == 0) {
#pragma unroll
        for (int tk = 0; tk < MVT; tk++)
            if ((on >> tk) & 1u) d[(u64)((w0 + tk) * k + sl[tk]) * h + r] = acc[tk];
    }
}

#if __CUDA_ARCH__ == 1210 && !defined(GGML_ONLY) && LANE_BLOCKS == 2
// Keep two blocks resident. The compiler can otherwise spill
// partial sums for the eight tokens of a group to local memory.
#define GROUP_DOWN(K) \
extern "C" __global__ void __launch_bounds__(256, 2) moe_dnt_pair_##K( \
    W w, const int* ids, const float* mid, float* d, u32 h, u32 mi, u32 k, u32 nt) { \
    moe_dnt_body<K>(w, ids, mid, d, h, mi, k, nt); \
}
#ifdef HAS_6
GROUP_DOWN(6)
#endif
#ifdef HAS_8
GROUP_DOWN(8)
#endif
#ifdef HAS_12
// The Q4_K gate otherwise uses over half the register file per block.
extern "C" __global__ void __launch_bounds__(256, 2) moe_gut_pair_12(
    W w, const int* ids, const float* x, float* mid, u32 n_in, u32 mi, u32 k, u32 xs, u32 inter, float beta, float lbeta, u32 nt) {
    moe_gut_body<12>(w, ids, x, mid, n_in, mi, k, xs, inter, beta, lbeta, nt);
}
#endif
#endif

// ---- GEMM on the tensor cores (prefill): Y[m][n] = sum_k X[m][k] W[n][k], f16 operands, f32
// accumulation. A 128-thread block computes 64 rows (tokens) x 64 outputs; per 32-wide K step the
// weights are dequantized into shared memory as half. Rows come from a tile table (MoE segments:
// expert, first row, rows) or, without one, 64 consecutive rows per blockIdx.y. `gidx` maps a
// row to the row of X it reads (MoE: the slot's token), or null.
// Epilogues: 0 store, 1 add, 2 act pairs (the 64 columns are gate rows j0..j0+31 and their up rows;
// writes mid[row][j0 + c]), 3 store times wrow[row].

struct Tile {
    u32 e, r0, n;
};

__device__ __forceinline__ u32 pack_h2(float a, float b) {
    u32 r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

// (hi, lo) f16 pairs of two floats: hi = f16(v), lo = f16((v - hi) 2^11), so hi + lo 2^-11
// carries ~22 bits; the scale keeps lo out of f16's subnormals (the products of lo terms are
// summed apart and scaled back).
__device__ __forceinline__ void split_h2(float a, float b, u32& hi, u32& lo) {
    hi = pack_h2(a, b);
    float ha, hb;
    asm("{.reg .f16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h;}" : "=f"(ha), "=f"(hb) : "r"(hi));
    lo = pack_h2((a - ha) * 2048.f, (b - hb) * 2048.f);
}

__device__ __forceinline__ void mma16816(float* c, const u32* a, const u32* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

#define GBM 64
#define GBN 64
#define GLD 20 // u32 (half2) per shared row: 16 + 4 padding

struct GemmP {
    const float* x;
    float* y;
    const int* gidx;
    const Tile* tiles;
    const u32* ntiles;
    const float* wrow;
    // X3: x already split (`split_rows`): hi and lo half2 rows of n_in / 2, or null.
    const u32* xh;
    const u32* xl;
    u32 n_in, n_out, rows, xs, ys, mode, mi, inter;
    float beta, lbeta;
    // With a tile table: a matrix per expert (`W` entries, as the decode plans' expert tables)
    // instead of `w` with experts `w.es` bytes apart; null otherwise.
    const W* wtab;
};

// X3: each operand as a (hi, lo) pair of halves and three products (hi hi, lo hi, hi lo): the
// products to ~1e-6 relative instead of ~5e-4 (`gpu::exact`).
template <int K, bool X3>
__device__ __forceinline__ void gemm_body(const W& w_arg, const GemmP& p) {
    // The operand tiles (hi, and lo for X3), and the 64 x 65 outputs of the act epilogue.
    __shared__ u32 smem[X3 ? 4 * GBM * GLD : GBM * 65];
    u32* As = smem;
    u32* Bs = smem + GBM * GLD;
    u32* Al = smem + 2 * GBM * GLD;
    u32* Bl = smem + 3 * GBM * GLD;
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    u32 e = 0, r0, nr;
    if (p.tiles) {
        if (blockIdx.y >= *p.ntiles) return;
        Tile tl = p.tiles[blockIdx.y];
        e = tl.e;
        r0 = tl.r0;
        nr = tl.n;
    } else {
        r0 = blockIdx.y * GBM;
        if (r0 >= p.rows) return;
        nr = min(GBM, p.rows - r0);
    }
    const W w = wglob(p.wtab ? p.wtab[e] : w_arg);
    const u8* base = w.q + (u64)e * w.es;
    const float* sbase = w.s ? w.s + (u64)e * w.ss : w.s;
    float f = w.f * (w.ef ? w.ef[e] : 1.f);
    u32 n0 = blockIdx.x * (p.mode == 2 ? 32 : GBN);
    // This thread's loads: X rows (tid / 2, 16 values from (tid % 2) * 16) and weight rows
    // (tid / 2, parts (tid % 2) * 4 .. + 3).
    u32 lr = tid >> 1, lh = tid & 1;
    const float* xrow = nullptr;
    const u32 *xhr = nullptr, *xlr = nullptr;
    if (lr < nr) {
        u32 gr = r0 + lr;
        u32 src = p.gidx ? (u32)p.gidx[gr] : gr;
        xrow = p.x + (u64)src * p.xs;
        if (X3 && p.xh) {
            xhr = p.xh + (u64)src * (p.n_in / 2);
            xlr = p.xl + (u64)src * (p.n_in / 2);
        }
    }
    u32 wr;
    bool wok;
    if (p.mode == 2) {
        u32 jj = n0 + (lr & 31);
        wok = jj < p.mi;
        wr = lr < 32 ? (p.inter ? 2 * jj : jj) : (p.inter ? 2 * jj + 1 : p.mi + jj);
    } else {
        wr = n0 + lr;
        wok = wr < p.n_out;
    }
    const u8* wrow = base + (u64)wr * w.rb;
    float acc[2][4][4], accl[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 4; b++)
#pragma unroll
            for (int c = 0; c < 4; c++) {
                acc[a][b][c] = 0.f;
                accl[a][b][c] = 0.f;
            }
    u32 wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    u32 g = lane >> 2, c4 = lane & 3;
    u32 nb = p.n_in / 32;
    for (u32 b = 0; b < nb; b++) {
        // X: 16 floats -> 8 half2.
        if (X3 && xhr) {
            const uint4* ph = (const uint4*)(xhr + 16 * b + 8 * lh);
            const uint4* pl = (const uint4*)(xlr + 16 * b + 8 * lh);
            uint4 h0 = ph[0], h1 = ph[1], l0 = pl[0], l1 = pl[1];
            u32* ah = As + lr * GLD + 8 * lh;
            u32* al2 = Al + lr * GLD + 8 * lh;
            ah[0] = h0.x, ah[1] = h0.y, ah[2] = h0.z, ah[3] = h0.w, ah[4] = h1.x, ah[5] = h1.y, ah[6] = h1.z, ah[7] = h1.w;
            al2[0] = l0.x, al2[1] = l0.y, al2[2] = l0.z, al2[3] = l0.w, al2[4] = l1.x, al2[5] = l1.y, al2[6] = l1.z, al2[7] = l1.w;
        } else if (xrow) {
            const float4* xp = (const float4*)(xrow + 32 * b + 16 * lh);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float4 v = xp[i];
                u32 at = lr * GLD + 8 * lh + 2 * i;
                if constexpr (X3) {
                    split_h2(v.x, v.y, As[at], Al[at]);
                    split_h2(v.z, v.w, As[at + 1], Al[at + 1]);
                } else {
                    As[at] = pack_h2(v.x, v.y);
                    As[at + 1] = pack_h2(v.z, v.w);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                As[lr * GLD + 8 * lh + i] = 0u;
                if constexpr (X3) Al[lr * GLD + 8 * lh + i] = 0u;
            }
        }
        if (wok) {
            float sc = 1.f;
            if constexpr (BLOCK_SCALED(K)) sc = BSC(sbase, (wr / w.sr) * w.ncb + (32 * b) / w.sc);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float4 v = dq<K>(wrow, b, 4 * lh + i);
                u32 at = lr * GLD + 8 * lh + 2 * i;
                if constexpr (X3) {
                    split_h2(v.x * sc, v.y * sc, Bs[at], Bl[at]);
                    split_h2(v.z * sc, v.w * sc, Bs[at + 1], Bl[at + 1]);
                } else {
                    Bs[at] = pack_h2(v.x * sc, v.y * sc);
                    Bs[at + 1] = pack_h2(v.z * sc, v.w * sc);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                Bs[lr * GLD + 8 * lh + i] = 0u;
                if constexpr (X3) Bl[lr * GLD + 8 * lh + i] = 0u;
            }
        }
        __syncthreads();
        // X3: this K step's products in fresh accumulators, added to the running sums with f32
        // adds (the tensor cores' accumulation truncates).
        float st[X3 ? 2 : 1][4][4], stl[X3 ? 2 : 1][4][4];
        if constexpr (X3) {
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int bb = 0; bb < 4; bb++)
#pragma unroll
                    for (int c = 0; c < 4; c++) st[a][bb][c] = stl[a][bb][c] = 0.f;
        }
#pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            u32 kb = 8 * kk; // in half2 units
            u32 af[2][4], bf[4][2];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                u32 rb = (wm + 16 * mt + g) * GLD + kb + c4;
                af[mt][0] = As[rb];
                af[mt][1] = As[rb + 8 * GLD];
                af[mt][2] = As[rb + 4];
                af[mt][3] = As[rb + 8 * GLD + 4];
            }
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                u32 cb = (wn + 8 * nt + g) * GLD + kb + c4;
                bf[nt][0] = Bs[cb];
                bf[nt][1] = Bs[cb + 4];
            }
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    if constexpr (X3)
                        mma16816(st[mt][nt], af[mt], bf[nt]);
                    else
                        mma16816(acc[mt][nt], af[mt], bf[nt]);
                }
            if constexpr (X3) {
                u32 al[2][4], bl[4][2];
#pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    u32 rb = (wm + 16 * mt + g) * GLD + kb + c4;
                    al[mt][0] = Al[rb];
                    al[mt][1] = Al[rb + 8 * GLD];
                    al[mt][2] = Al[rb + 4];
                    al[mt][3] = Al[rb + 8 * GLD + 4];
                }
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    u32 cb = (wn + 8 * nt + g) * GLD + kb + c4;
                    bl[nt][0] = Bl[cb];
                    bl[nt][1] = Bl[cb + 4];
                }
#pragma unroll
                for (int mt = 0; mt < 2; mt++)
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) {
                        mma16816(stl[mt][nt], al[mt], bf[nt]);
                        mma16816(stl[mt][nt], af[mt], bl[nt]);
                    }
            }
        }
        if constexpr (X3) {
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int bb = 0; bb < 4; bb++)
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        acc[a][bb][c] += st[a][bb][c];
                        accl[a][bb][c] += stl[a][bb][c];
                    }
        }
        __syncthreads();
    }
    if constexpr (X3) {
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int b = 0; b < 4; b++)
#pragma unroll
                for (int c = 0; c < 4; c++) acc[a][b][c] += accl[a][b][c] * (1.f / 2048.f);
    }
    if (p.mode == 2) {
        // Gate columns in warps 0 / 2 (wn = 0), up columns in warps 1 / 3: through shared memory.
        float* Cs = (float*)smem;
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    u32 rr = wm + 16 * mt + g + 8 * (q >> 1), cc = wn + 8 * nt + 2 * c4 + (q & 1);
                    Cs[rr * 65 + cc] = acc[mt][nt][q] * f;
                }
        __syncthreads();
        for (u32 i = tid; i < GBM * 32; i += 128) {
            u32 rr = i >> 5, cc = i & 31;
            if (rr < nr && n0 + cc < p.mi) p.y[(u64)(r0 + rr) * p.ys + n0 + cc] = situ(Cs[rr * 65 + cc], Cs[rr * 65 + 32 + cc], p.beta, p.lbeta);
        }
        return;
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                u32 rr = wm + 16 * mt + g + 8 * (q >> 1), cc = n0 + wn + 8 * nt + 2 * c4 + (q & 1);
                if (rr < nr && cc < p.n_out) {
                    float v = acc[mt][nt][q] * f;
                    float* o = p.y + (u64)(r0 + rr) * p.ys + cc;
                    if (p.mode == 1) v += *o;
                    if (p.mode == 3) v *= p.wrow[r0 + rr];
                    *o = v;
                }
            }
}

// ---- The split GEMM with exact weight values (`gemmi_*`): every format but f32 / bf16 stores
// small integers or grid values (exact in f16) times a scale (and minus a minimum) per 16 or 32
// values. The values go to the tensor cores as they are, the activations as split halves (two
// products instead of three, no split of the weights), and each 16-wide step's sums are scaled
// (plus minimum times the step's activation sum) with f32 arithmetic.
template <int K>
__device__ __forceinline__ constexpr bool int_ok() {
    return K != K_F32 && K != K_BF16;
}
template <int K>
__device__ __forceinline__ constexpr bool has_min() {
    return K == K_Q4_1 || K == K_Q5_1 || K == K_Q4_K || K == K_Q5_K || K == K_Q2_K;
}
__device__ __forceinline__ float sgn(u32 signs, u32 bit) { return (signs >> bit) & 1 ? -1.f : 1.f; }

// Elements 32 b + 4 j .. + 3 of a row as the values (dq = scale * value + min).
template <int K>
__device__ __forceinline__ float4 dqi(const u8* row, u32 b, u32 j) {
    float4 o;
    if constexpr (K == K_F16) {
        uint2 u = ((const uint2*)row)[8 * b + j];
        o = make_float4(h2f(u.x & 0xffff), h2f(u.x >> 16), h2f(u.y & 0xffff), h2f(u.y >> 16));
    } else if constexpr (K == K_Q8_0) {
        u32 u = rd32h(row + 34 * b + 2 + 4 * j);
        o = make_float4(sbyte(u, 0), sbyte(u, 1), sbyte(u, 2), sbyte(u, 3));
    } else if constexpr (K == K_OQ8 || K == K_F8) {
        u32 u = rd32(row + 32 * b + 4 * j);
        if constexpr (K == K_OQ8)
            o = make_float4(sbyte(u, 0), sbyte(u, 1), sbyte(u, 2), sbyte(u, 3));
        else
            o = make_float4(e4m3(byte(u, 0)), e4m3(byte(u, 1)), e4m3(byte(u, 2)), e4m3(byte(u, 3)));
    } else if constexpr (K == K_OQ4 && PACKED_MXFP4) {
        o = packed_mxfp4(row + 16 * b + 2 * j);
    } else if constexpr (K == K_Q4_0 || K == K_IQ4_NL || K == K_OQ4) {
        const u8* B = K == K_OQ4 ? row + 16 * b : row + 18 * b + 2;
        u32 u = (K == K_OQ4 ? rd32(B + 4 * (j & 3)) : rd32h(B + 4 * (j & 3))) >> (4 * (j >> 2));
        if constexpr (K == K_IQ4_NL)
            o = make_float4(kvalues_iq4nl[u & 15], kvalues_iq4nl[(u >> 8) & 15], kvalues_iq4nl[(u >> 16) & 15], kvalues_iq4nl[(u >> 24) & 15]);
        else
            o = make_float4((float)(u & 15) - 8.f, (float)((u >> 8) & 15) - 8.f, (float)((u >> 16) & 15) - 8.f, (float)((u >> 24) & 15) - 8.f);
    } else if constexpr (K == K_Q4_1) {
        u32 u = rd32(row + 20 * b + 4 + 4 * (j & 3)) >> (4 * (j >> 2));
        o = make_float4((float)(u & 15), (float)((u >> 8) & 15), (float)((u >> 16) & 15), (float)((u >> 24) & 15));
    } else if constexpr (K == K_Q5_0 || K == K_Q5_1) {
        const u8* B = row + (K == K_Q5_0 ? 22 : 24) * b;
        u32 qh = K == K_Q5_0 ? rd32h(B + 2) : rd32(B + 4);
        const u8* q = B + (K == K_Q5_0 ? 6 : 8);
        u32 u = (K == K_Q5_0 ? rd32h(q + 4 * (j & 3)) : rd32(q + 4 * (j & 3))) >> (4 * (j >> 2));
        u32 e = 4 * j;
        float off = K == K_Q5_0 ? 16.f : 0.f;
        o = make_float4((float)((u & 15) | (((qh >> e) & 1) << 4)) - off, (float)(((u >> 8) & 15) | (((qh >> (e + 1)) & 1) << 4)) - off,
                        (float)(((u >> 16) & 15) | (((qh >> (e + 2)) & 1) << 4)) - off,
                        (float)(((u >> 24) & 15) | (((qh >> (e + 3)) & 1) << 4)) - off);
    } else if constexpr (K == K_MXFP4) {
        const u8* q = row + 17 * b + 1 + 4 * (j & 3);
        u32 sh = 4 * (j >> 2);
        o = make_float4(kvalues_mxfp4[(q[0] >> sh) & 15], kvalues_mxfp4[(q[1] >> sh) & 15], kvalues_mxfp4[(q[2] >> sh) & 15], kvalues_mxfp4[(q[3] >> sh) & 15]);
    } else if constexpr (K == K_NVFP4) {
        const u8* B = row + 36 * (b >> 1);
        u32 e0 = 32 * (b & 1) + 4 * j, sb = e0 >> 4, w = e0 & 15;
        u32 u = rd32(B + 4 + 8 * sb + (w & 7)) >> (w >= 8 ? 4 : 0);
        o = make_float4(kvalues_mxfp4[u & 15], kvalues_mxfp4[(u >> 8) & 15], kvalues_mxfp4[(u >> 16) & 15], kvalues_mxfp4[(u >> 24) & 15]);
    } else if constexpr (K == K_Q2_0) {
        u32 u = row[18 * (b >> 1) + 2 + 8 * (b & 1) + j];
        o = make_float4((float)(u & 3) - 1.f, (float)((u >> 2) & 3) - 1.f, (float)((u >> 4) & 3) - 1.f, (float)((u >> 6) & 3) - 1.f);
    } else if constexpr (K == K_Q4_K || K == K_Q5_K) {
        const u8* B = row + (K == K_Q4_K ? 144 : 176) * (b >> 3);
        u32 sub = b & 7;
        u32 u = rd32(B + (K == K_Q4_K ? 16 : 48) + 32 * (sub >> 1) + 4 * j) >> (4 * (sub & 1));
        u32 hb = 0;
        if constexpr (K == K_Q5_K) hb = rd32(B + 16 + 4 * j) >> sub;
        o = make_float4((float)((u & 15) | ((hb & 1) << 4)), (float)(((u >> 8) & 15) | (((hb >> 8) & 1) << 4)),
                        (float)(((u >> 16) & 15) | (((hb >> 16) & 1) << 4)), (float)(((u >> 24) & 15) | (((hb >> 24) & 1) << 4)));
    } else if constexpr (K == K_Q6_K) {
        const u8* B = row + 210 * (b >> 3);
        u32 sub = b & 7, n = sub >> 2, qq = sub & 3;
        u32 ul = rd32h(B + 64 * n + 32 * (qq & 1) + 4 * j) >> (4 * (qq >> 1));
        u32 uh = rd32h(B + 128 + 32 * n + 4 * j) >> (2 * qq);
        o = make_float4((float)(int)((ul & 15) | ((uh & 3) << 4)) - 32.f, (float)(int)(((ul >> 8) & 15) | (((uh >> 8) & 3) << 4)) - 32.f,
                        (float)(int)(((ul >> 16) & 15) | (((uh >> 16) & 3) << 4)) - 32.f,
                        (float)(int)(((ul >> 24) & 15) | (((uh >> 24) & 3) << 4)) - 32.f);
    } else if constexpr (K == K_Q3_K) {
        const u8* B = row + 110 * (b >> 3);
        u32 sub = b & 7, n = sub >> 2, jj = sub & 3;
        u32 u = rd32h(B + 32 + 32 * n + 4 * j) >> (2 * jj);
        u32 h = rd32h(B + 4 * j) >> (4 * n + jj);
        o = make_float4((float)(u & 3) - ((h & 1) ? 0.f : 4.f), (float)((u >> 8) & 3) - (((h >> 8) & 1) ? 0.f : 4.f),
                        (float)((u >> 16) & 3) - (((h >> 16) & 1) ? 0.f : 4.f), (float)((u >> 24) & 3) - (((h >> 24) & 1) ? 0.f : 4.f));
    } else if constexpr (K == K_Q2_K) {
        const u8* B = row + 84 * (b >> 3);
        u32 sub = b & 7, n = sub >> 2, jj = sub & 3;
        u32 u = rd32(B + 16 + 32 * n + 4 * j) >> (2 * jj);
        o = make_float4((float)(u & 3), (float)((u >> 8) & 3), (float)((u >> 16) & 3), (float)((u >> 24) & 3));
    } else if constexpr (K == K_IQ4_XS) {
        const u8* B = row + 136 * (b >> 3);
        u32 u = rd32(B + 8 + 16 * (b & 7) + 4 * (j & 3)) >> (4 * (j >> 2));
        o = make_float4(kvalues_iq4nl[u & 15], kvalues_iq4nl[(u >> 8) & 15], kvalues_iq4nl[(u >> 16) & 15], kvalues_iq4nl[(u >> 24) & 15]);
    } else if constexpr (K == K_IQ2_XXS || K == K_IQ2_XS || K == K_IQ2_S) {
        u32 ib = b & 7, l = j >> 1, j0 = 4 * (j & 1);
        u64 g;
        u32 signs;
        if constexpr (K == K_IQ2_XXS) {
            const u8* B = row + 66 * (b >> 3);
            u32 a0 = rd32h(B + 2 + 8 * ib), a1 = rd32h(B + 6 + 8 * ib);
            g = iq2xxs_grid[(a0 >> (8 * l)) & 255];
            signs = ksign((a1 >> (7 * l)) & 127);
        } else if constexpr (K == K_IQ2_XS) {
            const u8* B = row + 74 * (b >> 3);
            u32 q = rd16(B + 2 + 2 * (4 * ib + l));
            g = iq2xs_grid[q & 511];
            signs = ksign(q >> 9);
        } else {
            const u8* B = row + 82 * (b >> 3);
            u32 idx = (u32)B[2 + 4 * ib + l] | (((u32)B[66 + ib] << (8 - 2 * l)) & 0x300);
            g = iq2s_grid[idx];
            signs = B[34 + 4 * ib + l];
        }
        u32 gw = (u32)(g >> (8 * j0));
        o = make_float4((float)byte(gw, 0) * sgn(signs, j0), (float)byte(gw, 1) * sgn(signs, j0 + 1), (float)byte(gw, 2) * sgn(signs, j0 + 2),
                        (float)byte(gw, 3) * sgn(signs, j0 + 3));
    } else if constexpr (K == K_IQ3_XXS || K == K_IQ3_S) {
        u32 ib = b & 7, l = j >> 1, hf = j & 1;
        u32 gw, signs;
        if constexpr (K == K_IQ3_XXS) {
            const u8* B = row + 98 * (b >> 3);
            u32 aux = rd32h(B + 66 + 4 * ib);
            signs = ksign((aux >> (7 * l)) & 127);
            gw = iq3xxs_grid[B[2 + 8 * ib + 2 * l + hf]];
        } else {
            const u8* B = row + 110 * (b >> 3);
            u32 h = B[66 + ib];
            u32 idx = (u32)B[2 + 8 * ib + 2 * l + hf] | ((h << (8 - 2 * l - hf)) & 256);
            gw = iq3s_grid[idx];
            signs = B[74 + 4 * ib + l];
        }
        u32 s0 = 4 * hf;
        o = make_float4((float)byte(gw, 0) * sgn(signs, s0), (float)byte(gw, 1) * sgn(signs, s0 + 1), (float)byte(gw, 2) * sgn(signs, s0 + 2),
                        (float)byte(gw, 3) * sgn(signs, s0 + 3));
    } else if constexpr (K == K_IQ1_S || K == K_IQ1_M) {
        u32 ib = b & 7, l = j >> 1, j0 = 4 * (j & 1);
        float delta;
        u64 g;
        if constexpr (K == K_IQ1_S) {
            const u8* B = row + 50 * (b >> 3);
            u32 qh = rd16(B + 34 + 2 * ib);
            delta = (qh & 0x8000) ? -0.125f : 0.125f;
            g = iq1s_grid[(u32)B[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)];
        } else {
            const u8* B = row + 56 * (b >> 3);
            u32 qh = B[32 + 2 * ib + l / 2];
            u32 idx = (u32)B[4 * ib + l] | ((qh << (l % 2 ? 4 : 8)) & 0x700);
            delta = (qh & (l % 2 ? 0x80 : 0x08)) ? -0.125f : 0.125f;
            g = iq1s_grid[idx];
        }
        u32 gw = (u32)(g >> (8 * j0));
        o = make_float4(sbyte(gw, 0) + delta, sbyte(gw, 1) + delta, sbyte(gw, 2) + delta, sbyte(gw, 3) + delta);
    } else {
        o = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    return o;
}

// The (scale, minimum) of elements 32 b + 16 half .. + 15 of a row (before a matrix's block
// scales and factors).
template <int K>
__device__ __forceinline__ float2 dqs(const u8* row, u32 b, u32 half) {
    if constexpr (K == K_Q8_0) return make_float2(h2f(rd16(row + 34 * b)), 0.f);
    else if constexpr (K == K_Q4_0 || K == K_IQ4_NL) return make_float2(h2f(rd16(row + 18 * b)), 0.f);
    else if constexpr (K == K_Q4_1) return make_float2(h2f(rd16(row + 20 * b)), h2f(rd16(row + 20 * b + 2)));
    else if constexpr (K == K_Q5_0) return make_float2(h2f(rd16(row + 22 * b)), 0.f);
    else if constexpr (K == K_Q5_1) return make_float2(h2f(rd16(row + 24 * b)), h2f(rd16(row + 24 * b + 2)));
    else if constexpr (K == K_MXFP4) return make_float2(e8m0_half(row[17 * b]), 0.f);
    else if constexpr (K == K_NVFP4) return make_float2(ue4m3_half(row[36 * (b >> 1) + 2 * (b & 1) + half]), 0.f);
    else if constexpr (K == K_Q2_0) return make_float2(h2f(rd16(row + 18 * (b >> 1))), 0.f);
    else if constexpr (K == K_Q4_K || K == K_Q5_K) {
        const u8* B = row + (K == K_Q4_K ? 144 : 176) * (b >> 3);
        float sc, mn;
        scale_min_k4(b & 7, B + 4, sc, mn);
        return make_float2(h2f(rd16(B)) * sc, -h2f(rd16(B + 2)) * mn);
    } else if constexpr (K == K_Q6_K) {
        const u8* B = row + 210 * (b >> 3);
        u32 sub = b & 7, n = sub >> 2, qq = sub & 3;
        return make_float2(h2f(rd16(B + 208)) * (float)(signed char)B[192 + 8 * n + half + 2 * qq], 0.f);
    } else if constexpr (K == K_Q3_K) {
        const u8* B = row + 110 * (b >> 3);
        return make_float2(h2f(rd16(B + 108)) * (float)((int)byte(q3_scales(B, b & 7), half) - 32), 0.f);
    } else if constexpr (K == K_Q2_K) {
        const u8* B = row + 84 * (b >> 3);
        u32 sub = b & 7, n = sub >> 2, jj = sub & 3;
        u32 sv = B[8 * n + 2 * jj + half];
        return make_float2(h2f(rd16(B + 80)) * (float)(sv & 15), -h2f(rd16(B + 82)) * (float)(sv >> 4));
    } else if constexpr (K == K_IQ4_XS) {
        const u8* B = row + 136 * (b >> 3);
        u32 ib = b & 7;
        int ls = (int)(((B[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((rd16(B + 2) >> (2 * ib)) & 3) << 4)) - 32;
        return make_float2(h2f(rd16(B)) * (float)ls, 0.f);
    } else if constexpr (K == K_IQ2_XXS) {
        const u8* B = row + 66 * (b >> 3);
        u32 a1 = rd32h(B + 6 + 8 * (b & 7));
        return make_float2(h2f(rd16(B)) * (0.5f + (float)(a1 >> 28)) * 0.25f, 0.f);
    } else if constexpr (K == K_IQ2_XS || K == K_IQ2_S) {
        const u8* B = row + (K == K_IQ2_XS ? 74 : 82) * (b >> 3);
        u32 sv = B[(K == K_IQ2_XS ? 66 : 74) + (b & 7)];
        return make_float2(h2f(rd16(B)) * (0.5f + (float)(half ? (sv >> 4) : (sv & 15))) * 0.25f, 0.f);
    } else if constexpr (K == K_IQ3_XXS) {
        const u8* B = row + 98 * (b >> 3);
        u32 aux = rd32h(B + 66 + 4 * (b & 7));
        return make_float2(h2f(rd16(B)) * (0.5f + (float)(aux >> 28)) * 0.5f, 0.f);
    } else if constexpr (K == K_IQ3_S) {
        const u8* B = row + 110 * (b >> 3);
        u32 ib = b & 7;
        u32 sv = B[106 + ib / 2] >> (4 * (ib % 2));
        return make_float2(h2f(rd16(B)) * (float)(1 + 2 * (sv & 15)), 0.f);
    } else if constexpr (K == K_IQ1_S) {
        const u8* B = row + 50 * (b >> 3);
        u32 qh = rd16(B + 34 + 2 * (b & 7));
        return make_float2(h2f(rd16(B)) * (float)(2 * ((qh >> 12) & 7) + 1), 0.f);
    } else if constexpr (K == K_IQ1_M) {
        const u8* B = row + 56 * (b >> 3);
        u32 ib = b & 7;
        u32 s0 = rd16(B + 48), s1 = rd16(B + 50), s2 = rd16(B + 52), s3 = rd16(B + 54);
        float d = h2f((u16)((s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000)));
        u32 sv = rd16(B + 48 + 2 * (ib / 2)) >> (6 * (ib % 2));
        return make_float2(d * (float)(2 * ((sv >> (half ? 3 : 0)) & 7) + 1), 0.f);
    } else {
        return make_float2(1.f, 0.f);
    }
}

//
// LX (`gemmix_K`: the routed experts of a prefill step grouped by expert, as `gemmhx_K` takes
// them, for the plans of a graph with planes): block (n tile, tile) multiplies expert e's matrix
// (`xtab[e]`) by the rows of its entries (`xlist[i] / adiv`: the token's row for the gate / up,
// the entry's for the down) into the entries' output rows; `xtiles` holds the tiles' count then
// (expert, first entry, entries) per tile of at most GBM entries.
// GROUP: Inkling's selected GB10 experts. Their activations have
// already been split into pairs of halves in split_rows.
template <int K> struct MQ;
__device__ __forceinline__ void bytes_h2(u32 w, u32 off, u32& lo, u32& hi);
__device__ __forceinline__ void ldsm_x4(u32* r, const void* p);
template <int K, bool LX = false, bool GROUP = false>
__device__ __forceinline__ void gemmi_body(const W& w_arg, const GemmP& p, const W* xtab = nullptr, const u32* xlist = nullptr,
                                           const u32* xtiles = nullptr, u32 adiv = 1) {
    // These grid and E2M1 codes fit in signed bytes. Reuse the int8
    // matvec unpacker but keep the exact f32 scales below.
    constexpr bool PACK = GROUP && (K == K_IQ2_XS || K == K_IQ2_S || K == K_NVFP4);
    // The activations' halves, the weights' values, per 16-wide step the scales and minima of the
    // weight rows and the activations' sums; the 64 x 65 outputs of the act epilogue after.
    __shared__ __align__(16) u32 smem[GBM * 65 > 3 * GBM * GLD + 6 * 64 ? GBM * 65 : 3 * GBM * GLD + 6 * 64];
    u32* As = smem;
    u32* Al = smem + GBM * GLD;
    u32* Bs = smem + 2 * GBM * GLD;
    float* Ssc = (float*)(smem + 3 * GBM * GLD); // [2][64]
    float* Smn = Ssc + 128;                      // [2][64]
    float* Xsm = Smn + 128;                      // [2][64]
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    u32 e = 0, r0, nr;
    const u32* lst = nullptr;
    const W* wsel = &w_arg;
    if constexpr (LX) {
        if (blockIdx.y >= xtiles[0]) return;
        const u32* d = xtiles + 1 + 3 * blockIdx.y;
        wsel = xtab + d[0];
        lst = xlist + d[1];
        r0 = 0;
        nr = d[2];
    } else if (p.tiles) {
        if (blockIdx.y >= *p.ntiles) return;
        Tile tl = p.tiles[blockIdx.y];
        e = tl.e;
        r0 = tl.r0;
        nr = tl.n;
    } else {
        r0 = blockIdx.y * GBM;
        if (r0 >= p.rows) return;
        nr = min(GBM, p.rows - r0);
    }
    const W w = wglob(p.wtab ? p.wtab[e] : *wsel);
    const u8* base = w.q + (u64)e * w.es;
    const float* sbase = w.s ? w.s + (u64)e * w.ss : w.s;
    float f = w.f * (w.ef ? w.ef[e] : 1.f);
    u32 n0 = blockIdx.x * (p.mode == 2 ? 32 : GBN);
    u32 lr = tid >> 1, lh = tid & 1;
    const float* xrow = nullptr;
    const u32 *xhr = nullptr, *xlr = nullptr;
    if (lr < nr) {
        u32 gr = r0 + lr;
        u32 src = p.gidx ? (u32)p.gidx[gr] : gr;
        if constexpr (LX) src = lst[lr] / adiv;
        xrow = p.x + (u64)src * p.xs;
        if (p.xh) {
            xhr = p.xh + (u64)src * (p.n_in / 2);
            xlr = p.xl + (u64)src * (p.n_in / 2);
        }
    }
    u32 wr;
    bool wok;
    if (p.mode == 2) {
        u32 jj = n0 + (lr & 31);
        wok = jj < p.mi;
        wr = lr < 32 ? (p.inter ? 2 * jj : jj) : (p.inter ? 2 * jj + 1 : p.mi + jj);
    } else {
        wr = n0 + lr;
        wok = wr < p.n_out;
    }
    const u8* wrow = base + (u64)wr * w.rb;
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 4; b++)
#pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;
    u32 wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    u32 g = lane >> 2, c4 = lane & 3;
    u32 nb = p.n_in / 32;
    for (u32 b = 0; b < nb; b++) {
        // X: this thread's 16 values (half lh of the step) as split halves, and their sum.
        float xs = 0.f;
        if (GROUP ? lr < nr : xhr != nullptr) {
            const uint4* ph = (const uint4*)(xhr + 16 * b + 8 * lh);
            const uint4* pl = (const uint4*)(xlr + 16 * b + 8 * lh);
            uint4 h0 = ph[0], h1 = ph[1], l0 = pl[0], l1 = pl[1];
            u32* ah = As + lr * GLD + 8 * lh;
            u32* al2 = Al + lr * GLD + 8 * lh;
            ah[0] = h0.x, ah[1] = h0.y, ah[2] = h0.z, ah[3] = h0.w, ah[4] = h1.x, ah[5] = h1.y, ah[6] = h1.z, ah[7] = h1.w;
            al2[0] = l0.x, al2[1] = l0.y, al2[2] = l0.z, al2[3] = l0.w, al2[4] = l1.x, al2[5] = l1.y, al2[6] = l1.z, al2[7] = l1.w;
            if constexpr (has_min<K>()) {
                const float4* xp = (const float4*)(xrow + 32 * b + 16 * lh);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    float4 v = xp[i];
                    xs += (v.x + v.y) + (v.z + v.w);
                }
            }
        } else if (!GROUP && xrow) {
            const float4* xp = (const float4*)(xrow + 32 * b + 16 * lh);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float4 v = xp[i];
                u32 at = lr * GLD + 8 * lh + 2 * i;
                split_h2(v.x, v.y, As[at], Al[at]);
                split_h2(v.z, v.w, As[at + 1], Al[at + 1]);
                xs += (v.x + v.y) + (v.z + v.w);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; i++) As[lr * GLD + 8 * lh + i] = Al[lr * GLD + 8 * lh + i] = 0u;
        }
        Xsm[lh * 64 + lr] = xs;
        // W: the 16 values of half lh (exact in f16), its scale and minimum.
        if (wok) {
            if constexpr (PACK) {
                MQ<K> q;
                q.load(wrow, b);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    u32 at = lr * GLD + 8 * lh + 2 * i;
                    // Bias each signed byte by 128 before converting to half.
                    bytes_h2((u32)q.w[4 * lh + i] ^ 0x80808080u, 0x64806480u, Bs[at], Bs[at + 1]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    float4 v = dqi<K>(wrow, b, 4 * lh + i);
                    u32 at = lr * GLD + 8 * lh + 2 * i;
                    Bs[at] = pack_h2(v.x, v.y);
                    Bs[at + 1] = pack_h2(v.z, v.w);
                }
            }
            float2 sm = dqs<K>(wrow, b, lh);
            if constexpr (BLOCK_SCALED(K)) {
                float bs = BSC(sbase, (wr / w.sr) * w.ncb + (32 * b) / w.sc);
                sm.x *= bs;
                sm.y *= bs;
            }
            Ssc[lh * 64 + lr] = sm.x;
            Smn[lh * 64 + lr] = sm.y;
        } else {
#pragma unroll
            for (int i = 0; i < 8; i++) Bs[lr * GLD + 8 * lh + i] = 0u;
            Ssc[lh * 64 + lr] = 0.f;
            Smn[lh * 64 + lr] = 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            // All warps stage the weights. Only the warps with live
            // activation rows need to multiply them.
            if constexpr (GROUP) {
                if (wm >= nr) continue;
            }
            u32 kb = 8 * kk;
            u32 af[2][4], al[2][4], bf[4][2];
            if constexpr (GROUP) {
#pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    u32 rb = (wm + 16 * mt + (lane & 15)) * GLD + kb + 4 * (lane >> 4);
                    ldsm_x4(af[mt], &As[rb]);
                    ldsm_x4(al[mt], &Al[rb]);
                }
#pragma unroll
                for (int np = 0; np < 2; np++) {
                    u32 r = wn + 16 * np + (lane & 7) + 8 * (lane >> 4), c = kb + 4 * ((lane >> 3) & 1);
                    u32 t4[4];
                    ldsm_x4(t4, &Bs[r * GLD + c]);
                    bf[2 * np][0] = t4[0];
                    bf[2 * np][1] = t4[1];
                    bf[2 * np + 1][0] = t4[2];
                    bf[2 * np + 1][1] = t4[3];
                }
            } else {
#pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    u32 rb = (wm + 16 * mt + g) * GLD + kb + c4;
                    af[mt][0] = As[rb];
                    af[mt][1] = As[rb + 8 * GLD];
                    af[mt][2] = As[rb + 4];
                    af[mt][3] = As[rb + 8 * GLD + 4];
                    al[mt][0] = Al[rb];
                    al[mt][1] = Al[rb + 8 * GLD];
                    al[mt][2] = Al[rb + 4];
                    al[mt][3] = Al[rb + 8 * GLD + 4];
                }
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    u32 cb = (wn + 8 * nt + g) * GLD + kb + c4;
                    bf[nt][0] = Bs[cb];
                    bf[nt][1] = Bs[cb + 4];
                }
            }
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                if (PACK && wm + 16 * mt >= nr) continue;
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    float st[4] = {0.f, 0.f, 0.f, 0.f}, stl[4] = {0.f, 0.f, 0.f, 0.f};
                    mma16816(st, af[mt], bf[nt]);
                    mma16816(stl, al[mt], bf[nt]);
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        u32 rr = wm + 16 * mt + g + 8 * (q >> 1), cc = wn + 8 * nt + 2 * c4 + (q & 1);
                        float v = st[q] + stl[q] * (1.f / 2048.f);
                        acc[mt][nt][q] += Ssc[kk * 64 + cc] * v;
                        if constexpr (has_min<K>()) acc[mt][nt][q] += Smn[kk * 64 + cc] * Xsm[kk * 64 + rr];
                    }
                }
            }
        }
        __syncthreads();
    }
    if (p.mode == 2) {
        float* Cs = (float*)smem;
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    u32 rr = wm + 16 * mt + g + 8 * (q >> 1), cc = wn + 8 * nt + 2 * c4 + (q & 1);
                    Cs[rr * 65 + cc] = acc[mt][nt][q] * f;
                }
        __syncthreads();
        for (u32 i = tid; i < GBM * 32; i += 128) {
            u32 rr = i >> 5, cc = i & 31;
            if (rr < nr && n0 + cc < p.mi) p.y[(u64)(r0 + rr) * p.ys + n0 + cc] = situ(Cs[rr * 65 + cc], Cs[rr * 65 + 32 + cc], p.beta, p.lbeta);
        }
        return;
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                u32 rr = wm + 16 * mt + g + 8 * (q >> 1), cc = n0 + wn + 8 * nt + 2 * c4 + (q & 1);
                if (rr < nr && cc < p.n_out) {
                    float v = acc[mt][nt][q] * f;
                    u32 orow = r0 + rr;
                    if constexpr (LX) orow = lst[rr];
                    float* o = p.y + (u64)orow * p.ys + cc;
                    if (p.mode == 1) v += *o;
                    if (p.mode == 3) v *= p.wrow[r0 + rr];
                    *o = v;
                }
            }
}

#if __CUDA_ARCH__ == 1210 && !defined(GGML_ONLY)
// Five blocks per SM for most formats. Leave the compiler its
// choice of register count for the larger IQ gate kernels.
#define GROUPED_SPLIT(K, ...) \
extern "C" __global__ void __launch_bounds__(__VA_ARGS__) gemmi_group_##K(W w, GemmP p) { \
    gemmi_body<K, false, true>(w, p); \
}
#ifdef HAS_6
GROUPED_SPLIT(6, 128, 5)
#endif
#ifdef HAS_8
GROUPED_SPLIT(8, 128, 5)
#endif
#ifdef HAS_12
GROUPED_SPLIT(12, 128, 5)
#endif
#ifdef HAS_16
GROUPED_SPLIT(16, 128)
#endif
#ifdef HAS_17
GROUPED_SPLIT(17, 128, 5)
#endif
#ifdef HAS_18
GROUPED_SPLIT(18, 128)
#endif
#ifdef HAS_20
GROUPED_SPLIT(20, 128)
#endif
#ifdef HAS_22
GROUPED_SPLIT(22, 128)
#endif
#ifdef HAS_40
GROUPED_SPLIT(40, 128, 5)
#endif
#endif

// ---- The fast prefill GEMM of the language models' plans (`gemmh_K`, `GGML_ONLY`): Y[m][n] (+)=
// sum_k X[m][k] W[n][k] with X as f16 rows (`dhalf_t` converts them once per GEMM, rows `xs`
// halves apart) and the weights dequantized to f16 values (block scales applied) per 32-wide K
// step; f16 products with f32 accumulation in the tensor cores over the whole K, no per-step
// scaling. A 256-thread block takes up to 128 rows x 128 outputs; the next K
// step's activations come in by cp.async and its weight bytes are prefetched into L1 while the
// current step's MMAs run, then dequantized into the other of two shared-memory stages.
#define HLD 40 // halves per shared row: 32 + 8 padding (ldmatrix rows on distinct banks)
struct GemmH {
    const u16* xh;
    float* y;
    u32 n_in, n_out, rows, xs, ys, mode;
};
__device__ __forceinline__ void ldsm_x4(u32* r, const void* p) {
    u32 a = (u32)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    u32 a = (u32)__cvta_generic_to_shared(dst);
    int n = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(src), "r"(n));
}
// The bytes a format stores per group of blocks of 32 (`qgroup` blocks: 8 for the 256-value
// superblocks), so that a block's bytes are within `[(b / qgroup) * qgbytes, + qgbytes)`.
template <int K>
__device__ __forceinline__ constexpr u32 qgroup() {
    return K == K_Q4_0 || K == K_Q4_1 || K == K_Q5_0 || K == K_Q5_1 || K == K_Q8_0 || K == K_IQ4_NL || K == K_MXFP4 || K == K_F32 ||
                   K == K_F16 || K == K_BF16 || K == K_OQ8 || K == K_OQ4 || K == K_F8
               ? 1
               : (K == K_NVFP4 ? 2 : 8);
}
template <int K>
__device__ __forceinline__ constexpr u32 qgbytes() {
    return K == K_F32 ? 128 : K == K_F16 || K == K_BF16 ? 64 : K == K_OQ8 || K == K_F8 ? 32 : K == K_OQ4 ? 16 : K == K_Q4_0 ? 18
         : K == K_Q4_1 ? 20 : K == K_Q5_0 ? 22 : K == K_Q5_1 ? 24 : K == K_Q8_0 ? 34 : K == K_IQ4_NL ? 18 : K == K_MXFP4 ? 17
         : K == K_NVFP4 ? 36 : K == K_Q2_K ? 84 : K == K_Q3_K ? 110 : K == K_Q4_K ? 144 : K == K_Q5_K ? 176 : K == K_Q6_K ? 210
         : K == K_IQ2_XXS ? 66 : K == K_IQ2_XS ? 74 : K == K_IQ3_XXS ? 98 : K == K_IQ1_S ? 50 : K == K_IQ3_S ? 110 : K == K_IQ2_S ? 82
         : K == K_IQ4_XS ? 136 : K == K_IQ1_M ? 56 : 256;
}
__device__ __forceinline__ void prefetch_l1(const void* p) { asm volatile("prefetch.global.L1 [%0];" ::"l"(p)); }

// Half2 arithmetic on packed u32s.
__device__ __forceinline__ u32 h2sub(u32 a, u32 b) {
    u32 r;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ u32 h2fma(u32 a, u32 b, u32 c) {
    u32 r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ u32 h2mul(u32 a, u32 b) {
    u32 r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
// Four bytes of small unsigned values (below 1024) as two half2 (bytes 0, 1 and 2, 3), each value
// v + bias exactly: the bytes go into the mantissa of 1024 (0x6400), and `off` (half2 of
// 1024 - bias) is taken away.
__device__ __forceinline__ void bytes_h2(u32 w, u32 off, u32& lo, u32& hi) {
    u32 p = __byte_perm(w, 0, 0x3120); // bytes 0, 2, 1, 3
    lo = h2sub((p & 0x00ff00ffu) | 0x64006400u, off);
    hi = h2sub(((p >> 8) & 0x00ff00ffu) | 0x64006400u, off);
}

// The fast GEMM's weight values: elements 16 h .. 16 h + 15 of block b of a row as 8 half2 (`q`,
// in order), the value as stored times its scales (and minus the minimum), rounded to f16. Q4_K
// and Q6_K unpack in half arithmetic (a few operations per pair of values); the other formats
// through `dq`.
template <int K>
__device__ __forceinline__ void dq16h(const u8* row, u32 b, u32 h, u32* q) {
#if __CUDA_ARCH__ == 1210
    if constexpr (K == K_NVFP4) {
        // Each E2M1 code times 256 has a zero low byte as a half.
        // Look up four high bytes at once (code 8 is positive zero,
        // as in kvalues_mxfp4). Shifting the E4M3 scale into a half's
        // fields divides it by 256, including the subnormals. Their
        // product is exact and in range, as in dq then pack_h2.
        const u8* a = row + 36 * (b >> 1);
        u32 s = 2 * (b & 1) + h;
        u32 scale = a[s], codes[2] = {rd32(a + 4 + 8 * s), rd32(a + 8 + 8 * s)};
        u32 df = scale == 0x7fu ? 0u : (scale & 0x7fu) << 7;
        u32 dd = df | (df << 16);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            u32 u = codes[i / 2] >> (16 * (i & 1));
            u32 pos = __byte_perm(0x5e5c5800u, 0x66646260u, u);
            u32 neg = __byte_perm(0xdedcd800u, 0xe6e4e2e0u, u);
            u32 v = __byte_perm(pos, neg, 0x3210u | ((u & 0x8888u) >> 1));
            // The low nibbles are the first eight values.
            q[i] = h2mul(__byte_perm(v, 0, 0x2404), dd);
            q[i + 4] = h2mul(__byte_perm(v, 0, 0x3414), dd);
        }
        return;
    }
#endif
    if constexpr (K == K_Q4_K) {
        const u8* B = row + 144 * (b >> 3);
        u32 sub = b & 7;
        // d, dmin and the 12 scale bytes in one 16-byte load (scale_min_k4's values).
        uint4 hd = *(const uint4*)B;
        u32 sh8 = 8 * (sub & 3), sc, mn;
        if (sub < 4) {
            sc = (hd.y >> sh8) & 63;
            mn = (hd.z >> sh8) & 63;
        } else {
            u32 c = hd.w >> sh8;
            sc = (c & 15) | (((hd.y >> sh8) >> 6 & 3) << 4);
            mn = ((c >> 4) & 15) | (((hd.z >> sh8) >> 6 & 3) << 4);
        }
        float d1 = h2f(hd.x & 0xffff) * (float)sc, m1 = h2f(hd.x >> 16) * (float)mn;
        u32 dd = pack_h2(d1, d1), mm = pack_h2(-m1, -m1);
        uint4 u = *(const uint4*)(B + 16 + 32 * (sub >> 1) + 16 * h);
        u32 ws[4] = {u.x, u.y, u.z, u.w};
        u32 sh = 4 * (sub & 1);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            u32 lo, hi;
            bytes_h2((ws[i] >> sh) & 0x0f0f0f0fu, 0x64006400u, lo, hi);
            q[2 * i] = h2fma(lo, dd, mm);
            q[2 * i + 1] = h2fma(hi, dd, mm);
        }
    } else if constexpr (K == K_Q6_K) {
        const u8* B = row + 210 * (b >> 3);
        u32 sub = b & 7, n = sub >> 2, qq = sub & 3;
        // Elements 16 h .. of the block take scale byte 8 n + 2 qq + h (the per-16 scales).
        float d = h2f(rd16(B + 208)) * (float)(signed char)B[192 + 8 * n + 2 * qq + h];
        u32 dd = pack_h2(d, d);
        // 2-byte aligned blocks: 5 aligned words around each 16 bytes, funnel-shifted.
        const u8* pl = B + 64 * n + 32 * (qq & 1) + 16 * h;
        const u8* ph = B + 128 + 32 * n + 16 * h;
        u32 fs = 8 * ((u32)(u64)pl & 2);
        const u32* la = (const u32*)((u64)pl & ~(u64)3);
        const u32* ha = (const u32*)((u64)ph & ~(u64)3);
        u32 lw[5], hw[5];
#pragma unroll
        for (int i = 0; i < 5; i++) {
            lw[i] = la[i];
            hw[i] = ha[i];
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            u32 ul = __funnelshift_r(lw[i], lw[i + 1], fs) >> (4 * (qq >> 1));
            u32 uh = __funnelshift_r(hw[i], hw[i + 1], fs) >> (2 * qq);
            u32 v = (ul & 0x0f0f0f0fu) | ((uh & 0x03030303u) << 4);
            u32 lo, hi;
            bytes_h2(v, 0x64206420u, lo, hi); // 1024 + 32: values - 32
            q[2 * i] = h2mul(lo, dd);
            q[2 * i + 1] = h2mul(hi, dd);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float4 v = dq<K>(row, b, 4 * h + i);
            q[2 * i] = pack_h2(v.x, v.y);
            q[2 * i + 1] = pack_h2(v.z, v.w);
        }
    }
}

// `dq16h` for a quarter of the block: elements 8 qd .. 8 qd + 7 as 4 half2.
template <int K>
__device__ __forceinline__ void dq8h(const u8* row, u32 b, u32 qd, u32* q) {
    if constexpr (K == K_Q4_K) {
        const u8* B = row + 144 * (b >> 3);
        u32 sub = b & 7;
        uint4 hd = *(const uint4*)B;
        u32 sh8 = 8 * (sub & 3), sc, mn;
        if (sub < 4) {
            sc = (hd.y >> sh8) & 63;
            mn = (hd.z >> sh8) & 63;
        } else {
            u32 c = hd.w >> sh8;
            sc = (c & 15) | (((hd.y >> sh8) >> 6 & 3) << 4);
            mn = ((c >> 4) & 15) | (((hd.z >> sh8) >> 6 & 3) << 4);
        }
        float d1 = h2f(hd.x & 0xffff) * (float)sc, m1 = h2f(hd.x >> 16) * (float)mn;
        u32 dd = pack_h2(d1, d1), mm = pack_h2(-m1, -m1);
        uint2 u = *(const uint2*)(B + 16 + 32 * (sub >> 1) + 8 * qd);
        u32 ws[2] = {u.x, u.y};
        u32 sh = 4 * (sub & 1);
#pragma unroll
        for (int i = 0; i < 2; i++) {
            u32 lo, hi;
            bytes_h2((ws[i] >> sh) & 0x0f0f0f0fu, 0x64006400u, lo, hi);
            q[2 * i] = h2fma(lo, dd, mm);
            q[2 * i + 1] = h2fma(hi, dd, mm);
        }
    } else if constexpr (K == K_Q6_K) {
        const u8* B = row + 210 * (b >> 3);
        u32 sub = b & 7, n = sub >> 2, qq = sub & 3;
        float d = h2f(rd16(B + 208)) * (float)(signed char)B[192 + 8 * n + 2 * qq + (qd >> 1)];
        u32 dd = pack_h2(d, d);
        const u8* pl = B + 64 * n + 32 * (qq & 1) + 8 * qd;
        const u8* ph = B + 128 + 32 * n + 8 * qd;
        u32 fs = 8 * ((u32)(u64)pl & 2);
        const u32* la = (const u32*)((u64)pl & ~(u64)3);
        const u32* ha = (const u32*)((u64)ph & ~(u64)3);
        u32 lw[3] = {la[0], la[1], la[2]}, hw[3] = {ha[0], ha[1], ha[2]};
#pragma unroll
        for (int i = 0; i < 2; i++) {
            u32 ul = __funnelshift_r(lw[i], lw[i + 1], fs) >> (4 * (qq >> 1));
            u32 uh = __funnelshift_r(hw[i], hw[i + 1], fs) >> (2 * qq);
            u32 v = (ul & 0x0f0f0f0fu) | ((uh & 0x03030303u) << 4);
            u32 lo, hi;
            bytes_h2(v, 0x64206420u, lo, hi);
            q[2 * i] = h2mul(lo, dd);
            q[2 * i + 1] = h2mul(hi, dd);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            float4 v = dq<K>(row, b, 2 * qd + i);
            q[2 * i] = pack_h2(v.x, v.y);
            q[2 * i + 1] = pack_h2(v.z, v.w);
        }
    }
}

// `dq8h` in two parts for Q4_K and Q6_K: the bytes (`Dq8Raw`, loaded a step ahead, before the
// current step's MMAs, so that their latency is behind them) and their unpacking (after).
struct Dq8Raw {
    uint4 h; // Q4_K: d, dmin and the scales; Q6_K: x = the quarter's scale byte, y = d
    u32 lw[5], hw[5];
};
// `dq16h` (half a block) in the same two parts.
template <int K>
__device__ __forceinline__ void dq16h_load(const u8* row, u32 b, u32 h, Dq8Raw& r) {
    if constexpr (K == K_Q4_K) {
        const u8* B = row + 144 * (b >> 3);
        u32 sub = b & 7;
        r.h = *(const uint4*)B;
        uint4 u = *(const uint4*)(B + 16 + 32 * (sub >> 1) + 16 * h);
        r.lw[0] = u.x;
        r.lw[1] = u.y;
        r.lw[2] = u.z;
        r.lw[3] = u.w;
    } else if constexpr (K == K_Q6_K) {
        const u8* B = row + 210 * (b >> 3);
        u32 sub = b & 7, n = sub >> 2, qq = sub & 3;
        r.h.x = B[192 + 8 * n + 2 * qq + h];
        r.h.y = rd16(B + 208);
        const u8* pl = B + 64 * n + 32 * (qq & 1) + 16 * h;
        const u8* ph = B + 128 + 32 * n + 16 * h;
        r.h.z = 8 * ((u32)(u64)pl & 2);
        const u32* la = (const u32*)((u64)pl & ~(u64)3);
        const u32* ha = (const u32*)((u64)ph & ~(u64)3);
#pragma unroll
        for (int i = 0; i < 5; i++) {
            r.lw[i] = la[i];
            r.hw[i] = ha[i];
        }
    }
}
template <int K>
__device__ __forceinline__ constexpr bool dq8_split() {
    return K == K_Q4_K || K == K_Q6_K;
}
template <int K>
__device__ __forceinline__ void dq8h_load(const u8* row, u32 b, u32 qd, Dq8Raw& r) {
    if constexpr (K == K_Q4_K) {
        const u8* B = row + 144 * (b >> 3);
        u32 sub = b & 7;
        r.h = *(const uint4*)B;
        uint2 u = *(const uint2*)(B + 16 + 32 * (sub >> 1) + 8 * qd);
        r.lw[0] = u.x;
        r.lw[1] = u.y;
    } else if constexpr (K == K_Q6_K) {
        const u8* B = row + 210 * (b >> 3);
        u32 sub = b & 7, n = sub >> 2, qq = sub & 3;
        r.h.x = B[192 + 8 * n + 2 * qq + (qd >> 1)];
        r.h.y = rd16(B + 208);
        const u8* pl = B + 64 * n + 32 * (qq & 1) + 8 * qd;
        const u8* ph = B + 128 + 32 * n + 8 * qd;
        r.h.z = 8 * ((u32)(u64)pl & 2);
        const u32* la = (const u32*)((u64)pl & ~(u64)3);
        const u32* ha = (const u32*)((u64)ph & ~(u64)3);
#pragma unroll
        for (int i = 0; i < 3; i++) {
            r.lw[i] = la[i];
            r.hw[i] = ha[i];
        }
    }
}
template <int K, int NW = 2>
__device__ __forceinline__ void dq8h_unpack(u32 b, const Dq8Raw& r, u32* q) {
    if constexpr (K == K_Q4_K) {
        u32 sub = b & 7;
        const uint4 hd = r.h;
        u32 sh8 = 8 * (sub & 3), sc, mn;
        if (sub < 4) {
            sc = (hd.y >> sh8) & 63;
            mn = (hd.z >> sh8) & 63;
        } else {
            u32 c = hd.w >> sh8;
            sc = (c & 15) | (((hd.y >> sh8) >> 6 & 3) << 4);
            mn = ((c >> 4) & 15) | (((hd.z >> sh8) >> 6 & 3) << 4);
        }
        float d1 = h2f(hd.x & 0xffff) * (float)sc, m1 = h2f(hd.x >> 16) * (float)mn;
        u32 dd = pack_h2(d1, d1), mm = pack_h2(-m1, -m1);
        u32 sh = 4 * (sub & 1);
#pragma unroll
        for (int i = 0; i < NW; i++) {
            u32 lo, hi;
            bytes_h2((r.lw[i] >> sh) & 0x0f0f0f0fu, 0x64006400u, lo, hi);
            q[2 * i] = h2fma(lo, dd, mm);
            q[2 * i + 1] = h2fma(hi, dd, mm);
        }
    } else if constexpr (K == K_Q6_K) {
        u32 qq = (b & 7) & 3;
        float d = h2f(r.h.y) * (float)(signed char)r.h.x;
        u32 dd = pack_h2(d, d), fs = r.h.z;
#pragma unroll
        for (int i = 0; i < NW; i++) {
            u32 ul = __funnelshift_r(r.lw[i], r.lw[i + 1], fs) >> (4 * (qq >> 1));
            u32 uh = __funnelshift_r(r.hw[i], r.hw[i + 1], fs) >> (2 * qq);
            u32 v = (ul & 0x0f0f0f0fu) | ((uh & 0x03030303u) << 4);
            u32 lo, hi;
            bytes_h2(v, 0x64206420u, lo, hi);
            q[2 * i] = h2mul(lo, dd);
            q[2 * i + 1] = h2mul(hi, dd);
        }
    }
}

// BM rows x BN outputs per block (128 x 128, 64 x 128 or 64 x 64: the launch picks the largest
// that still fills the GPU, `gemmh_tile` in `cuda.rs`); 8 warps, 2 along the rows and 4 along the
// outputs. Two 128 x 128 blocks per SM (`__launch_bounds__(256, 2)`: Qwen3-8B Q4_K_M prompts
// 7526 -> 7860 tok/s at 512 tokens on an RTX PRO 6000; three spilled, 5842).
template <int BM, int BN>
struct GhSmem {
    u16 A[2][BM * HLD];
    u16 B[2][BN * HLD];
};
// The tiles' shared memory: static up to 128 x 128, dynamic past (over the 48 KB of static
// shared memory; the launch gives `sizeof(GhSmem)` and the kernel's attribute allows it).
template <int BM, int BN>
__device__ __forceinline__ GhSmem<BM, BN>& gh_smem() {
    if constexpr (sizeof(GhSmem<BM, BN>) > 48 * 1024) {
        extern __shared__ __align__(16) u8 gh_dyn[];
        return *(GhSmem<BM, BN>*)gh_dyn;
    } else {
        __shared__ __align__(16) GhSmem<BM, BN> sm;
        return sm;
    }
}
// The int8 matvecs below already unpack a whole 32-value block of
// grid codes and signs. For these formats the integer magnitude times
// the local scale is at most 62 * 31 = 1922, exact in f16. Apply the
// power-of-two divisor there, too. Multiplying by the stored f16 scale
// last gives exactly the single rounding of dq followed by pack_h2.
template <int K>
__device__ __forceinline__ void iq32h(const u8* row, u32 b, u32* out) {
    MQ<K> x;
    x.load(row, b);
    constexpr float den = K == K_IQ3_S ? 1.f : K == K_IQ3_XXS ? 4.f : 8.f;
    constexpr bool two = K == K_IQ2_XS || K == K_IQ2_S || K == K_IQ1_M;
    u32 d = pack_h2(x.d * den, x.d * den);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        float sc = (float)(two && i >= 4 ? x.s1 : x.s0) / den;
        u32 ls = pack_h2(sc, sc), lo, hi;
        // Turn signed bytes into unsigned values biased by 128.
        bytes_h2((u32)x.w[i] ^ 0x80808080u, 0x64806480u, lo, hi);
        out[2 * i] = h2mul(h2mul(lo, ls), d);
        out[2 * i + 1] = h2mul(h2mul(hi, ls), d);
    }
}

// MAP (`gemmhx_K`): tile row i reads activation row map[i] / adiv and writes output row map[i].
// EPI 1 (`gemmhxa_K`, with MAP): a gate / up pair fused with its clamped SwiGLU (`swiglu7`):
// the matrix holds de gate rows then de up rows (p.n_out = 2 de), the tile's 16-column groups
// take 8 gate rows and the 8 up rows of the same outputs, and output j of row map[i] is the f16
// swiglu7(g a, u a) 2^8 (a = ers[map[i] / ek]; |swiglu7| <= 56) at ((u16*)p.y)[map[i] p.ys + j].
template <int K, int BM, int BN, int NTH = 256, bool MAP = false, int EPI = 0>
__device__ __forceinline__ void gemmh_seg(const W& w, const GemmH& p, u32 m0, u32 n0, u32 kb0, u32 kb1, float* fix,
                                          const u32* map = nullptr, u32 adiv = 1, const float* ers = nullptr, u32 ek = 1, u32 de = 0) {
    // NTH / 32 warps, 4 along the outputs; each warp RPW rows x BN / 4 outputs.
    // NTH / 32 warps, WNW along the outputs (2 for the 256-row tile on 8 warps: 64 x 64 warp
    // tiles, fewer fragment loads per MMA; 1 for the 512 x 64 tile, the same warp tiles), else 4.
    constexpr int WNW = BM == 512 ? 1 : NTH == 256 && BM == 256 ? 2 : 4, WMW = NTH / 32 / WNW, RPW = BM / WMW, RP = NTH / 4;
    constexpr int MT = RPW / 16, NT = BN / (8 * WNW); // 16-row and 8-column MMA tiles per warp
    auto& sm = gh_smem<BM, BN>();
    auto& As = sm.A;
    auto& Bs = sm.B;
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // Loads: A, BM rows x 64 bytes per step, 16 bytes per thread and pass of 64 rows; B, row
    // tid / 2 (the first 2 BN threads), parts (tid % 2) * 4 .. + 3 of the step's block of 32.
    u32 ar = tid >> 2, ac = (tid & 3) * 8;
    const u16* xa[BM / RP];
    bool aok[BM / RP];
#pragma unroll
    for (int i = 0; i < BM / RP; i++) {
        u32 r = min(m0 + ar + RP * i, p.rows - 1);
        if constexpr (MAP) r = map[r] / adiv;
        xa[i] = p.xh + (u64)r * p.xs + ac;
        aok[i] = m0 + ar + RP * i < p.rows;
    }
    // Weights: TPR threads per row, VPT values of the step's block of 32 each.
#if __CUDA_ARCH__ == 1210
    constexpr bool IQ_PAIR = MAP && BM == 64 && BN == 128 && NTH == 256 &&
                             (K == K_IQ1_S || K == K_IQ1_M || K == K_IQ2_XXS || K == K_IQ2_XS || K == K_IQ2_S ||
                              K == K_IQ3_XXS || K == K_IQ3_S);
#else
    constexpr bool IQ_PAIR = false;
#endif
    constexpr u32 TPR = NTH / BN >= 4 ? 4 : 2, VPT = IQ_PAIR ? 32 : 32 / TPR;
    u32 br = tid / TPR, bh = tid % TPR;
    bool bthr = br < BN;
    u32 wr = n0 + br;
    bool bok = bthr && wr < p.n_out;
    if constexpr (EPI == 1) wr = (wr & 8u) ? de + (wr >> 4) * 8 + (wr & 7u) : (wr >> 4) * 8 + (wr & 7u);
    const u8* wrow = w.q + (u64)min(wr, p.n_out - 1) * w.rb;
    auto load_a = [&](u32 b, u32 st) {
#pragma unroll
        for (int i = 0; i < BM / RP; i++) cp16(&As[st][(ar + RP * i) * HLD + ac], xa[i] + 32 * b, aok[i]);
        asm volatile("cp.async.commit_group;");
    };
    // Q4_K / Q6_K with four threads a row: the next step's weight bytes into registers before
    // the current step's MMAs, unpacked after them (`raw_b`, then `load_b`).
    // (Q6_K with two threads a row measured no faster: 4096 x 12288 at 512 rows 199 -> 196 us in
    // the 256-row tile, 305 -> 328 in the 128-row one; Q4_K 194 -> 170 and 222 -> 203.)
    constexpr bool SPLIT = dq8_split<K>() && !BLOCK_SCALED(K) && (K == K_Q4_K || TPR == 4);
#if __CUDA_ARCH__ == 1210 && defined(SCALES_F16) && !PACKED_MXFP4
    // Native Q4 keeps one half scale for each 32 adjacent weights
    // (CudaBackend::quant_layout). Fetch codes and scales together.
    constexpr bool OQ4 = K == K_OQ4;
#else
    constexpr bool OQ4 = false;
#endif
#if __CUDA_ARCH__ == 1210 && !defined(SCALES_F16) && !PACKED_MXFP4
    // Q8 needs the full float scale. Only the 512-row tile gained
    // from keeping its bytes in registers across the multiply.
    constexpr bool OQ8 = K == K_OQ8 && BM == 512;
#else
    constexpr bool OQ8 = false;
#endif
    Dq8Raw raw;
    auto raw_b = [&](u32 b) {
        if constexpr (OQ4 || OQ8) {
            if (bok) {
                u64 si = (u64)wr * w.ncb + b;
                raw.h.x = OQ4 ? ((const u16*)w.s)[si] : __float_as_uint(w.s[si]);
                const u8* codes = wrow + (OQ4 ? 16 * b + ((bh * VPT) & 15) : 32 * b + bh * VPT);
#pragma unroll
                for (int i = 0; i < VPT / 4; i++) raw.lw[i] = rd32(codes + 4 * i);
            }
        } else if constexpr (SPLIT && TPR == 4) {
            if (bok) dq8h_load<K>(wrow, b, bh, raw);
        } else if constexpr (SPLIT) {
            if (bok) dq16h_load<K>(wrow, b, bh, raw);
        }
    };
    u32 bq[VPT / 2];
    auto load_b = [&](u32 b) {
        if (!bok) {
#pragma unroll
            for (int i = 0; i < VPT / 2; i++) bq[i] = 0u;
            return;
        }
        if constexpr (OQ4) {
            // Each signed nibble is exact in f16. The product rounds
            // once, just like the float product followed by pack_h2.
            u32 d = raw.h.x * 0x00010001u, shift = VPT * bh >= 16 ? 4 : 0;
#pragma unroll
            for (int i = 0; i < VPT / 4; i++) {
                u32 lo, hi;
                bytes_h2((raw.lw[i] >> shift) & 0x0f0f0f0fu, 0x64086408u, lo, hi);
                bq[2 * i] = h2mul(lo, d);
                bq[2 * i + 1] = h2mul(hi, d);
            }
        } else if constexpr (OQ8) {
            float d = __uint_as_float(raw.h.x);
#pragma unroll
            for (int i = 0; i < VPT / 4; i++) {
                u32 u = raw.lw[i];
                bq[2 * i] = pack_h2(sbyte(u, 0) * d, sbyte(u, 1) * d);
                bq[2 * i + 1] = pack_h2(sbyte(u, 2) * d, sbyte(u, 3) * d);
            }
        } else if constexpr (BLOCK_SCALED(K)) {
            float sc = BSC(w.s, (wr / w.sr) * w.ncb + (32 * b) / w.sc);
#pragma unroll
            for (int i = 0; i < VPT / 4; i++) {
                float4 v = dq<K>(wrow, b, (VPT / 4) * bh + i);
                bq[2 * i] = pack_h2(v.x * sc, v.y * sc);
                bq[2 * i + 1] = pack_h2(v.z * sc, v.w * sc);
            }
        } else if constexpr (SPLIT) {
            dq8h_unpack<K, TPR == 4 ? 2 : 4>(b, raw, bq);
        } else if constexpr (IQ_PAIR) {
            iq32h<K>(wrow, b, bq);
        } else if constexpr (TPR == 2) {
            dq16h<K>(wrow, b, bh, bq);
        } else {
            dq8h<K>(wrow, b, bh, bq);
        }
    };
    // Otherwise the next step's weight bytes into L1 before the current step's MMAs, so that
    // its dequantization (after them) does not wait for memory.
    auto prefetch_b = [&](u32 b) {
        if constexpr (SPLIT || OQ4 || OQ8) {
            raw_b(b);
            return;
        }
        if (!bok) return;
        constexpr u32 G = qgroup<K>(), GB = qgbytes<K>();
        if (b % G != 0 && b != 0) return;
        const u8* g0 = wrow + (u64)(b / G) * GB;
        for (u32 o = 128 * bh; o < GB; o += 128 * TPR) prefetch_l1(g0 + o);
        if (bh == TPR - 1) prefetch_l1(g0 + GB - 1);
    };
    auto store_b = [&](u32 st) {
        if (!bthr) return;
        uint4* d = (uint4*)&Bs[st][br * HLD + (IQ_PAIR ? 0 : VPT * bh)];
#pragma unroll
        for (int i = 0; i < VPT / 8; i++) d[i] = make_uint4(bq[4 * i], bq[4 * i + 1], bq[4 * i + 2], bq[4 * i + 3]);
    };
    float acc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
        for (int b = 0; b < NT; b++)
#pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;
    u32 wm = (warp / WNW) * RPW, wn = (warp % WNW) * (BN / WNW);
    auto multiply = [&](u32 st) {
        // An IQ expert often gets at most 32 tokens. All eight
        // warps stage its weights, but only the first four have
        // rows to multiply in such a tile.
        if constexpr (IQ_PAIR && EPI == 0) {
            if (wm >= p.rows) return;
        }
#pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            u32 af[MT][4], bf[NT][2];
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                u32 r = wm + 16 * mt + (lane & 15), c = 16 * kk + 8 * (lane >> 4);
                ldsm_x4(af[mt], &As[st][r * HLD + c]);
            }
#pragma unroll
            for (int np = 0; np < NT / 2; np++) {
                u32 r = wn + 16 * np + (lane & 7) + 8 * (lane >> 4), c = 16 * kk + 8 * ((lane >> 3) & 1);
                u32 t4[4];
                ldsm_x4(t4, &Bs[st][r * HLD + c]);
                bf[2 * np][0] = t4[0];
                bf[2 * np][1] = t4[1];
                bf[2 * np + 1][0] = t4[2];
                bf[2 * np + 1][1] = t4[3];
            }
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++) mma16816(acc[mt][nt], af[mt], bf[nt]);
        }
    };
    if constexpr (IQ_PAIR) {
        // Grouped IQ matrices span whole 256-value superblocks. Each
        // pair of threads stages two successive 32-value blocks of its
        // row into the two shared tiles before either is consumed.
        prefetch_b(kb0);
        for (u32 b = kb0; b < kb1; b += 2) {
            if (b + 2 < kb1) prefetch_b(b + 2);
            load_a(b, 0);
            load_a(b + 1, 1);
            load_b(b + bh);
            store_b(bh);
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            multiply(0);
            multiply(1);
            __syncthreads();
        }
    } else {
        load_a(kb0, kb0 & 1);
        raw_b(kb0);
        load_b(kb0);
        store_b(kb0 & 1);
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        for (u32 b = kb0; b < kb1; b++) {
            u32 st = b & 1;
            bool more = b + 1 < kb1;
            if (more) {
                prefetch_b(b + 1);
                load_a(b + 1, st ^ 1);
            }
            multiply(st);
            if (more) {
                load_b(b + 1);
                store_b(st ^ 1);
            }
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
        }
    }
    u32 g = lane >> 2, c4 = lane & 3;
    if constexpr (EPI == 1) {
        static_assert(MAP && NT % 2 == 0 && (BN / WNW) % 16 == 0, "gemmh_seg: EPI 1 tiles");
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                u32 rr = m0 + wm + 16 * mt + g + 8 * h;
                if (rr >= p.rows) continue;
                u32 e = map[rr];
                float a = ers[e / ek] * w.f;
                u32* o = (u32*)((u16*)p.y + (u64)e * p.ys);
#pragma unroll
                for (int nt = 0; nt < NT; nt += 2) {
                    u32 j = (n0 + wn + 8 * nt) / 2 + 2 * c4;
                    if (j >= de) continue;
                    float r2[2];
#pragma unroll
                    for (int c = 0; c < 2; c++) {
                        float gv = fminf(acc[mt][nt][2 * h + c] * a, 7.f);
                        float uv = fminf(fmaxf(acc[mt][nt + 1][2 * h + c] * a, -7.f), 7.f);
                        r2[c] = gv / (1.f + expf(-1.702f * gv)) * (uv + 1.f) * 256.f;
                    }
                    o[j / 2] = pack_h2(r2[0], r2[1]);
                }
            }
        return;
    }
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                u32 lr = wm + 16 * mt + g + 8 * (q >> 1), lc = wn + 8 * nt + 2 * c4 + (q & 1);
                u32 rr = m0 + lr, cc = n0 + lc;
                float v = acc[mt][nt][q] * w.f;
                if (fix)
                    fix[lr * BN + lc] = v;
                else if (rr < p.rows && cc < p.n_out) {
                    if constexpr (MAP) rr = map[rr];
                    float* o = p.y + (u64)rr * p.ys + cc;
                    *o = p.mode ? *o + v : v;
                }
            }
}
template <int K, int BM, int BN>
__device__ __forceinline__ void gemmh_body(const W& w, const GemmH& p) {
    u32 m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    if (m0 >= p.rows) return;
    gemmh_seg<K, BM, BN>(w, p, m0, n0, 0, p.n_in / 32, nullptr);
}
// The routed experts of a prefill step grouped by expert (`gemmhx_K`, `cuda_decode.rs`'s
// `COp::GExperts` in prefill plans): `tiles` holds their count then (expert, first entry, entries)
// per tile of at most BM entries of one expert, `list` the step's entries (token t's slot s is
// t k + s) by expert, as `dmoe_group` wrote them; block (n tile, tile) multiplies expert e's
// matrix (`tab[e]`) by the activation rows of its entries (`map[i] / adiv`: the token's row for
// the gate / up, the entry's for the down) into the entries' output rows. Each output row's sums
// do not depend on the others in its tile.
template <int K, int BM, int BN>
__device__ __forceinline__ void gemmhx_body(const W* tab, GemmH p, const u32* list, const u32* tiles, u32 adiv) {
    u32 tile = blockIdx.y;
    if (tile >= tiles[0]) return;
    const u32* d = tiles + 1 + 3 * tile;
    u32 n0 = blockIdx.x * BN;
    if (n0 >= p.n_out) return;
    p.rows = d[2];
    gemmh_seg<K, BM, BN, 256, true>(tab[d[0]], p, 0, n0, 0, p.n_in / 32, nullptr, list + d[1], adiv);
}
// `gemmhx_body` over gate / up pairs fused with their activation (`gemmh_seg`'s EPI 1; p.n_out
// = 2 de, p.ys = de, outputs f16).
template <int K, int BM, int BN>
__device__ __forceinline__ void gemmhxa_body(const W* tab, GemmH p, const u32* list, const u32* tiles, u32 adiv, const float* ers, u32 ek) {
    u32 tile = blockIdx.y;
    if (tile >= tiles[0]) return;
    const u32* d = tiles + 1 + 3 * tile;
    u32 n0 = blockIdx.x * BN;
    if (n0 >= p.n_out) return;
    p.rows = d[2];
    gemmh_seg<K, BM, BN, 256, true, 1>(tab[d[0]], p, 0, n0, 0, p.n_in / 32, nullptr, list + d[1], adiv, ers, ek, p.n_out / 2);
}
// Stream-K (`gemmhk_K`): the grid's blocks (a persistent grid of what the GPU holds at once)
// take equal shares of all 128 x 128 tiles' 32-wide steps, tiles in order (rows fastest). A
// block writes the outputs of a tile whose first step it took (with the steps it took of it);
// a part of a tile that a block took from a later step on (only its first: the others start at
// step 0) goes to `fix` (BM x BN floats per block), which `gemmhk_fix` adds in after, in the
// blocks' order: the results do not depend on timing.
__device__ __forceinline__ void hk_range(const GemmH& p, u32 g, u32 G, u32 bm, u32 bn, u64& k0, u64& k1) {
    u64 tiles = (u64)((p.n_out + bn - 1) / bn) * ((p.rows + bm - 1) / bm), W = tiles * (p.n_in / 32);
    k0 = W * g / G;
    k1 = W * (g + 1) / G;
}
// BM x BN tiles: 128 x 128, 256 x 128, and 512 x 64 (`gemmhk5_K`: a step of up to 512 rows
// unpacks each weight once, where the 256-row tiles unpack it twice; the activations' tile is
// then read for every 64 outputs).
template <int K, int BM, int NTH, int BN = 128>
__device__ __forceinline__ void gemmhk_body(const W& w, const GemmH& p, float* fix) {
    u32 nb = p.n_in / 32, ntm = (p.rows + BM - 1) / BM;
    u64 k0, k1;
    hk_range(p, blockIdx.x, gridDim.x, BM, BN, k0, k1);
#if __CUDA_ARCH__ == 1210
    // Glimmer's down projection reads up to 40 MiB of activations
    // for 1024 tokens. Start the SMs on the same input columns so
    // more of their loads can hit L2. Save a leading partial tile
    // for last. The steps in each tile and its fix slot stay put.
    u64 first = k0, split = k0;
    if constexpr (K == K_NVFP4 && BM == 256) {
        if (p.rows >= 512 && p.n_in >= 16384 && p.n_in > p.n_out) {
            u64 next = (k0 + nb - 1) / nb * nb;
            if (next < k1) split = k0 = next;
        }
    }
#endif
    while (k0 < k1) {
        u32 tile = (u32)(k0 / nb), kb0 = (u32)(k0 % nb);
        u32 kb1 = (u32)min((u64)nb, kb0 + (k1 - k0));
        u32 m0 = (tile % ntm) * BM, n0 = (tile / ntm) * BN;
        gemmh_seg<K, BM, BN, NTH>(w, p, m0, n0, kb0, kb1, kb0 ? fix + (u64)blockIdx.x * BM * BN : nullptr);
        k0 += kb1 - kb0;
#if __CUDA_ARCH__ == 1210
        if (k0 == k1 && first < split) {
            k0 = first;
            k1 = split;
            first = split;
        }
#endif
    }
}


// ---- The int8 matvecs of the decode plans (`mvq_K`, `mvqp_K`: Q4_K, Q6_K, Q8_0): x rounded to
// int8 per block of 32 as the CPU's decode kernels round it (`dq8_x`: q = round(x 127 / amax),
// rows of n_in bytes, and per block d = amax / 127 and d sum q), then as `mv_body` with
// `MV_ROWS`: a warp per MV_ROWS rows, a lane per block of 32, the weights' stored integers
// against x's with dp4a and each block's sums scaled in f32. PAIR: a gate / up pair, y = act(W
// x) (W2 x) (mode 0 SiLU, 1 tanh GELU); else mode 1 adds to y.
template <int K>
__device__ __forceinline__ constexpr bool has_mq();
template <int K>
__device__ __forceinline__ constexpr bool has_mvq() {
    return has_mq<K>();
}
// The formats `MQ` reads as int8 (also the routed experts' int8 matvecs, `mvxq_K`): those of the
// int8 matvecs and the i-quants whose values are small integers on a grid, with signs, times a
// scale per 16 or 32 (IQ1_S / IQ1_M's offset of +-1/8 taken as 8 times the value, plus or minus
// one, and the scale over 8).
template <int K>
__device__ __forceinline__ constexpr bool has_mq() {
    return K == K_Q4_K || K == K_Q6_K || K == K_Q8_0 || K == K_Q5_K || K == K_IQ4_XS || K == K_IQ4_NL || K == K_Q4_0 || K == K_Q3_K ||
           K == K_Q2_K ||
           K == K_IQ2_XXS || K == K_IQ2_XS || K == K_IQ2_S || K == K_IQ3_XXS || K == K_IQ3_S || K == K_IQ1_S ||
           K == K_IQ1_M || K == K_NVFP4;
}
// Whether `MQ<K>` has a scale per 16 values (`s0` for the first 16 of a block, `s1` for the rest).
template <int K>
__device__ __forceinline__ constexpr bool mq16() {
    return K == K_Q6_K || K == K_Q3_K || K == K_IQ2_XS || K == K_IQ2_S || K == K_IQ1_M;
}
// The four bytes of `g` as int8, negated where bits 0..3 of `s` are set.
__device__ __forceinline__ int sgn4(u32 g, u32 s) {
    u32 m = (((s & 15u) * 0x00204081u) & 0x01010101u) * 0xffu;
    return (int)__vsub4(g ^ m, m);
}
// IQ1's four grid values (bytes of -1, 0, 1) times 8, plus the offset (+-1 a byte).
__device__ __forceinline__ int iq1x8(u32 g, u32 delta) { return (int)__vadd4((g << 3) & 0xf8f8f8f8u, delta); }
// The eight 4-bit indices of `q` (a byte's low half, then its high half) as IQ4's values: `lo`
// those of the four bytes' low halves, `hi` of their high halves, an int8 a byte (the table's
// words `t`: the low three bits of an index select among 8 bytes, the fourth the half).
__device__ __forceinline__ void iq4_vals(u32 q, const u32* t, int& lo, int& hi) {
    u32 half = 0x32103210u | ((q & 0x88888888u) >> 1);
    u32 a = __byte_perm(__byte_perm(t[0], t[1], q), __byte_perm(t[2], t[3], q), half);
    u32 b = __byte_perm(__byte_perm(t[0], t[1], q >> 16), __byte_perm(t[2], t[3], q >> 16), half >> 16);
    lo = (int)__byte_perm(a, b, 0x6420);
    hi = (int)__byte_perm(a, b, 0x7531);
}
// 8 aligned words and 2 bytes around 32 bytes at a 2-byte aligned p, funnel-shifted into
// w[0..7]. Nothing past p + 32 is read: a Q8_0 block ends there, and the last one of a matrix
// may end its allocation at a page's end (a 1024 x 5120 Q8_0 matrix is 1360 pages of 4 KiB; the
// two or four bytes a ninth word took past it were an illegal address on a DGX Spark). The last
// two bytes are p + 30 .. 31, the ninth word's low half when p is not 4-byte aligned; when it
// is, alignment needs no shift and the last half-word is unused.
// With a bit field per byte, combine its right shift with the alignment shift. The caller
// masks off the high shifted-in bits of each byte, including the last one.
__device__ __forceinline__ void ld32x8_h(const u8* p, u32* w, u32 shift = 0) {
    u32 odd = (u32)(u64)p & 2, fs = 8 * odd + shift;
    const u32* a = (const u32*)((u64)p & ~(u64)3);
    u32 r[9];
#pragma unroll
    for (int j = 0; j < 8; j++) r[j] = a[j];
    r[8] = *(const u16*)((const u8*)(a + 8) - (2 - odd));
#pragma unroll
    for (int j = 0; j < 8; j++) w[j] = __funnelshift_r(r[j], r[j + 1], fs);
}
// One block of 32 weights of a row as the int8 matvecs take it: loaded and unpacked once
// (`load`: the stored integers as int8, four to a word, and the block's scales), then dotted
// with any number of tokens' blocks of x (`dot`, which the single- and multi-token kernels both
// take, so their sums are the same bits).
template <int K>
struct MQ {
    int w[8];
    float d, m;
    int s0, s1;
    // (Q2_K: the minima of the block's two 16s.)
    int m0, m1;
    __device__ __forceinline__ void load(const u8* rp, u32 b) {
        if constexpr (K == K_Q4_K || K == K_Q5_K) {
            // Q5_K as Q4_K, the fifth bit of value j bit `sub` of byte j of the 32 high-bit bytes.
            const u8* B = rp + (K == K_Q4_K ? 144 : 176) * (b >> 3);
            u32 sub = b & 7;
            uint4 hd = *(const uint4*)B;
            u32 sh8 = 8 * (sub & 3), sc, mn;
            if (sub < 4) {
                sc = (hd.y >> sh8) & 63;
                mn = (hd.z >> sh8) & 63;
            } else {
                u32 c = hd.w >> sh8;
                sc = (c & 15) | (((hd.y >> sh8) >> 6 & 3) << 4);
                mn = ((c >> 4) & 15) | (((hd.z >> sh8) >> 6 & 3) << 4);
            }
            const uint4* qp = (const uint4*)(B + (K == K_Q4_K ? 16 : 48) + 32 * (sub >> 1));
            uint4 u0 = qp[0], u1 = qp[1];
            const u32 ws[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
            u32 sh = 4 * (sub & 1);
            if constexpr (K == K_Q4_K) {
#pragma unroll
                for (int j = 0; j < 8; j++) w[j] = (int)((ws[j] >> sh) & 0x0f0f0f0fu);
            } else {
                const uint4* hp = (const uint4*)(B + 16);
                uint4 h0 = hp[0], h1 = hp[1];
                const u32 hs[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
                for (int j = 0; j < 8; j++) w[j] = (int)(((ws[j] >> sh) & 0x0f0f0f0fu) | (((hs[j] >> sub) & 0x01010101u) << 4));
            }
            d = h2f(hd.x & 0xffff);
            m = h2f(hd.x >> 16);
            s0 = (int)sc;
            s1 = (int)mn;
        } else if constexpr (K == K_Q6_K) {
            const u8* B = rp + 210 * (b >> 3);
            u32 sub = b & 7, n = sub >> 2, qq = sub & 3;
            u32 lw[8], hw[8];
            ld32x8_h(B + 64 * n + 32 * (qq & 1), lw);
            ld32x8_h(B + 128 + 32 * n, hw);
            u32 s1_ = 4 * (qq >> 1), s2 = 2 * qq;
#pragma unroll
            for (int j = 0; j < 8; j++) w[j] = (int)__vsub4(((lw[j] >> s1_) & 0x0f0f0f0fu) | (((hw[j] >> s2) & 0x03030303u) << 4), 0x20202020u);
            const signed char* scs = (const signed char*)(B + 192 + 8 * n + 2 * qq);
            s0 = scs[0];
            s1 = scs[1];
            d = h2f(rd16(B + 208));
        } else if constexpr (K == K_IQ4_XS) {
            // Superblocks of 136 bytes (8-byte aligned): d, the scales' high bits, their low
            // halves, then 16 bytes of indices per block of 32 (word j's low halves are values
            // 4j .. 4j + 3, its high halves values 16 + 4j ..).
            const u8* B = rp + 136 * (b >> 3);
            u32 ib = b & 7;
            uint2 h = *(const uint2*)B;
            s0 = (int)((((h.y >> (8 * (ib >> 1))) >> (4 * (ib & 1))) & 15) | ((((h.x >> 16) >> (2 * ib)) & 3) << 4)) - 32;
            const uint2* qp = (const uint2*)(B + 8 + 16 * ib);
            uint2 q0 = qp[0], q1 = qp[1];
            const u32 qs[4] = {q0.x, q0.y, q1.x, q1.y};
            const u32 t[4] = {kvalues_iq4nl_w[0], kvalues_iq4nl_w[1], kvalues_iq4nl_w[2], kvalues_iq4nl_w[3]};
#pragma unroll
            for (int j = 0; j < 4; j++) iq4_vals(qs[j], t, w[j], w[j + 4]);
            d = h2f(h.x & 0xffff);
        } else if constexpr (K == K_IQ4_NL || K == K_Q4_0) {
            // Blocks of 18 bytes (2-byte aligned): d, then 16 bytes, byte i's low half value i
            // and its high half value 16 + i: IQ4's table values, or Q4_0's nibble less 8.
            const u8* B = rp + 18 * b;
            u32 odd = (u32)(u64)(B + 2) & 2, fs = 8 * odd;
            const u32* a = (const u32*)((u64)(B + 2) & ~(u64)3);
            u32 r[5];
#pragma unroll
            for (int j = 0; j < 4; j++) r[j] = a[j];
            // (Nothing past the block's last byte is read, as `ld32x8_h`.)
            r[4] = *(const u16*)((const u8*)(a + 4) - (2 - odd));
            const u32 t[4] = {kvalues_iq4nl_w[0], kvalues_iq4nl_w[1], kvalues_iq4nl_w[2], kvalues_iq4nl_w[3]};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                u32 q = __funnelshift_r(r[j], r[j + 1], fs);
                if constexpr (K == K_IQ4_NL) {
                    iq4_vals(q, t, w[j], w[j + 4]);
                } else {
                    w[j] = (int)__vsub4(q & 0x0f0f0f0fu, 0x08080808u);
                    w[j + 4] = (int)__vsub4((q >> 4) & 0x0f0f0f0fu, 0x08080808u);
                }
            }
            d = h2f(rd16(B));
        } else if constexpr (K == K_Q3_K) {
            // Superblocks of 110 bytes: a bit a value (32 bytes), two bits a value (64), the
            // sixteen 6-bit scales (12), d. A value is its two bits and its bit less 4, the
            // scale of its 16 the 6 bits less 32.
            const u8* B = rp + 110 * (b >> 3);
            u32 sub = b & 7, n = sub >> 2, jj = sub & 3;
            u32 qw[8], hw[8];
            ld32x8_h(B + 32 + 32 * n, qw, 2 * jj);
            ld32x8_h(B, hw, 4 * n + jj);
            // A clear high bit subtracts four. Set that byte's upper six bits to 1
            // and keep the two low bits, with no carry between bytes.
#pragma unroll
            for (int j = 0; j < 8; j++) w[j] = (int)((qw[j] & 0x03030303u) | ((~hw[j] & 0x01010101u) * 0xfcu));
            u32 aux = q3_scales(B, sub);
            s0 = (int)(aux & 255u) - 32;
            s1 = (int)(aux >> 8) - 32;
            d = h2f(rd16(B + 108));
        } else if constexpr (K == K_Q2_K) {
            // Superblocks of 84 bytes: sixteen bytes of a 4-bit scale (low) and a 4-bit minimum
            // (high) per 16 values, two bits a value (64 bytes, laid out as Q3_K's), d, dmin. A
            // value is d s q - dmin m, q its two bits.
            const u8* B = rp + 84 * (b >> 3);
            u32 sub = b & 7, n = sub >> 2, jj = sub & 3;
            u32 qw[8];
            ld32x8_h(B + 16 + 32 * n, qw, 2 * jj);
#pragma unroll
            for (int j = 0; j < 8; j++) w[j] = (int)(qw[j] & 0x03030303u);
            u32 k = 8 * n + 2 * jj;
            u32 sw = rd16(B + k);
            s0 = (int)(sw & 15u);
            m0 = (int)((sw >> 4) & 15u);
            s1 = (int)((sw >> 8) & 15u);
            m1 = (int)((sw >> 12) & 15u);
            d = h2f(rd16(B + 80));
            m = h2f(rd16(B + 82));
        } else if constexpr (K == K_IQ2_XXS) {
            // Per block of 32: four grid indices (8 values each), then four 7-bit sign indices
            // and the 4-bit scale; values d (0.5 + ls) / 4 grid = d / 8 (2 ls + 1) grid.
            const u8* B = rp + 66 * (b >> 3);
            u32 ib = b & 7;
            u32 a0 = rd32h(B + 2 + 8 * ib), a1 = rd32h(B + 6 + 8 * ib);
#pragma unroll
            for (int l = 0; l < 4; l++) {
                u64 g = iq2xxs_grid[(a0 >> (8 * l)) & 255];
                u32 sg = ksign((a1 >> (7 * l)) & 127);
                w[2 * l] = sgn4((u32)g, sg);
                w[2 * l + 1] = sgn4((u32)(g >> 32), sg >> 4);
            }
            s0 = 2 * (int)(a1 >> 28) + 1;
            d = h2f(rd16(B)) * 0.125f;
        } else if constexpr (K == K_IQ2_XS || K == K_IQ2_S) {
            // IQ2_XS: four 16-bit entries (a 9-bit grid index, a 7-bit sign index); IQ2_S: four
            // index bytes with two high bits each in qh, four sign bytes. A 4-bit scale per 16.
            const u8* B = rp + (K == K_IQ2_XS ? 74 : 82) * (b >> 3);
            u32 ib = b & 7;
            u32 q0 = rd32h(B + 2 + (K == K_IQ2_XS ? 8 : 4) * ib);
            u32 q1 = K == K_IQ2_XS ? rd32h(B + 6 + 8 * ib) : rd32h(B + 34 + 4 * ib);
            u32 qh = K == K_IQ2_S ? (u32)B[66 + ib] : 0u;
#pragma unroll
            for (int l = 0; l < 4; l++) {
                u64 g;
                u32 sg;
                if constexpr (K == K_IQ2_XS) {
                    u32 q = ((l < 2 ? q0 : q1) >> (16 * (l & 1))) & 0xffffu;
                    g = iq2xs_grid[q & 511];
                    sg = ksign(q >> 9);
                } else {
                    g = iq2s_grid[((q0 >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
                    sg = (q1 >> (8 * l)) & 255;
                }
                w[2 * l] = sgn4((u32)g, sg);
                w[2 * l + 1] = sgn4((u32)(g >> 32), sg >> 4);
            }
            u32 sv = B[(K == K_IQ2_XS ? 66 : 74) + ib];
            s0 = 2 * (int)(sv & 15) + 1;
            s1 = 2 * (int)(sv >> 4) + 1;
            d = h2f(rd16(B)) * 0.125f;
        } else if constexpr (K == K_IQ3_XXS) {
            // Eight grid indices (4 values each), then the signs and scale as IQ2_XXS's;
            // values d (0.5 + ls) / 2 grid = d / 4 (2 ls + 1) grid.
            const u8* B = rp + 98 * (b >> 3);
            u32 ib = b & 7;
            u32 q0 = rd32h(B + 2 + 8 * ib), q1 = rd32h(B + 6 + 8 * ib), aux = rd32h(B + 66 + 4 * ib);
#pragma unroll
            for (int l = 0; l < 4; l++) {
                u32 sg = ksign((aux >> (7 * l)) & 127), q = l < 2 ? q0 : q1;
                w[2 * l] = sgn4(iq3xxs_grid[(q >> (16 * (l & 1))) & 255], sg);
                w[2 * l + 1] = sgn4(iq3xxs_grid[(q >> (16 * (l & 1) + 8)) & 255], sg >> 4);
            }
            s0 = 2 * (int)(aux >> 28) + 1;
            d = h2f(rd16(B)) * 0.25f;
        } else if constexpr (K == K_IQ3_S) {
            // Eight index bytes with a ninth bit each in qh, four sign bytes, a 4-bit scale per
            // 32; values d (1 + 2 s) grid.
            const u8* B = rp + 110 * (b >> 3);
            u32 ib = b & 7;
            u32 q0 = rd32h(B + 2 + 8 * ib), q1 = rd32h(B + 6 + 8 * ib), h = B[66 + ib], sw = rd32h(B + 74 + 4 * ib);
#pragma unroll
            for (int l = 0; l < 4; l++) {
                u32 q = l < 2 ? q0 : q1, sg = (sw >> (8 * l)) & 255;
#pragma unroll
                for (int hf = 0; hf < 2; hf++) {
                    u32 idx = ((q >> (16 * (l & 1) + 8 * hf)) & 255) | ((h << (8 - 2 * l - hf)) & 256);
                    w[2 * l + hf] = sgn4(iq3s_grid[idx], sg >> (4 * hf));
                }
            }
            s0 = 1 + 2 * (int)((B[106 + ib / 2] >> (4 * (ib % 2))) & 15);
            d = h2f(rd16(B));
        } else if constexpr (K == K_IQ1_S) {
            // Four index bytes with 3 high bits each in qh, the block's offset sign and 3-bit
            // scale; values d (2 s + 1) (grid +- 1/8) = d / 8 (2 s + 1) (8 grid +- 1).
            const u8* B = rp + 50 * (b >> 3);
            u32 ib = b & 7;
            u32 qh = rd16(B + 34 + 2 * ib), qs = rd32h(B + 2 + 4 * ib);
            u32 delta = (qh & 0x8000) ? 0xffffffffu : 0x01010101u;
#pragma unroll
            for (int l = 0; l < 4; l++) {
                u64 g = iq1s_grid[((qs >> (8 * l)) & 255) | (((qh >> (3 * l)) & 7) << 8)];
                w[2 * l] = iq1x8((u32)g, delta);
                w[2 * l + 1] = iq1x8((u32)(g >> 32), delta);
            }
            s0 = 2 * (int)((qh >> 12) & 7) + 1;
            d = h2f(rd16(B)) * 0.125f;
        } else if constexpr (K == K_IQ1_M) {
            // Four index bytes, a byte of high bits and offset signs per two groups of 8, 3-bit
            // scales per 16, the superblock's f16 scale spread over the scales' top bits.
            const u8* B = rp + 56 * (b >> 3);
            u32 ib = b & 7;
            u32 qs = rd32(B + 4 * ib), qh = rd16(B + 32 + 2 * ib);
#pragma unroll
            for (int l = 0; l < 4; l++) {
                u32 hb = (qh >> (8 * (l / 2))) & 255;
                u32 idx = ((qs >> (8 * l)) & 255) | ((hb << (l % 2 ? 4 : 8)) & 0x700);
                u32 delta = (hb & (l % 2 ? 0x80 : 0x08)) ? 0xffffffffu : 0x01010101u;
                u64 g = iq1s_grid[idx];
                w[2 * l] = iq1x8((u32)g, delta);
                w[2 * l + 1] = iq1x8((u32)(g >> 32), delta);
            }
            u32 s0w = rd16(B + 48), s1w = rd16(B + 50), s2w = rd16(B + 52), s3w = rd16(B + 54);
            u32 sv = rd16(B + 48 + 2 * (ib / 2)) >> (6 * (ib % 2));
            s0 = 2 * (int)(sv & 7) + 1;
            s1 = 2 * (int)((sv >> 3) & 7) + 1;
            d = h2f((u16)((s0w >> 12) | ((s1w >> 8) & 0x00f0) | ((s2w >> 4) & 0x0f00) | (s3w & 0xf000))) * 0.125f;
        } else if constexpr (K == K_NVFP4) {
            // Half a block of 64 (36 bytes, 4-byte aligned): two 16s, each 8 bytes whose low
            // halves are its values 0 .. 7 and high halves 8 .. 15, E2M1 codes read as twice
            // their value (an int8), with an unsigned E4M3 scale each (`d`, `m`: half of it).
            const u8* B = rp + 36 * (b >> 1);
            u32 sb = 2 * (b & 1);
            const u32 t[4] = {kvalues_mxfp4_w[0], kvalues_mxfp4_w[1], kvalues_mxfp4_w[2], kvalues_mxfp4_w[3]};
            const u32* qp = (const u32*)(B + 4 + 8 * sb);
#pragma unroll
            for (int h = 0; h < 2; h++) {
                iq4_vals(qp[2 * h], t, w[4 * h], w[4 * h + 2]);
                iq4_vals(qp[2 * h + 1], t, w[4 * h + 1], w[4 * h + 3]);
            }
            d = ue4m3_half(B[sb]);
            m = ue4m3_half(B[sb + 1]);
        } else {
            const u8* B = rp + 34 * b;
            ld32x8_h(B + 2, (u32*)w);
            d = h2f(rd16(B));
        }
    }
    // (Integer sums: their order does not change them.)
    __device__ __forceinline__ float dot(const int* xq, float2 xd) const {
        if constexpr (K == K_Q2_K) {
            // (The sums of x's integers over each 16 for the minima: `xd.y` is over the 32.)
            int a0 = 0, a1 = 0, x0 = 0, x1 = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                a0 = __dp4a(w[j], xq[j], a0);
                a1 = __dp4a(w[j + 4], xq[j + 4], a1);
                x0 = __dp4a(0x01010101, xq[j], x0);
                x1 = __dp4a(0x01010101, xq[j + 4], x1);
            }
            return xd.x * d * (float)(s0 * a0 + s1 * a1) - xd.x * m * (float)(m0 * x0 + m1 * x1);
        } else if constexpr (K == K_NVFP4) {
            // (A float scale per 16; each product and the sum rounded once, on every path.)
            int a0 = 0, a1 = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                a0 = __dp4a(w[j], xq[j], a0);
                a1 = __dp4a(w[j + 4], xq[j + 4], a1);
            }
            return __fmul_rn(xd.x, __fadd_rn(__fmul_rn(d, (float)a0), __fmul_rn(m, (float)a1)));
        } else if constexpr (mq16<K>()) {
            int a0 = 0, a1 = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                a0 = __dp4a(w[j], xq[j], a0);
                a1 = __dp4a(w[j + 4], xq[j + 4], a1);
            }
            return xd.x * d * (float)(s0 * a0 + s1 * a1);
        } else {
            int acc = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) acc = __dp4a(w[j], xq[j], acc);
            if constexpr (K == K_Q4_K || K == K_Q5_K) return xd.x * d * (float)s0 * (float)acc - m * (float)s1 * xd.y;
            else if constexpr (K == K_Q8_0 || K == K_IQ4_NL || K == K_Q4_0) return xd.x * d * (float)acc;
            else return xd.x * d * (float)(s0 * acc);
        }
    }
};
template <int K>
__device__ __forceinline__ float mvq_dot(const u8* rp, u32 b, const int* xq, float2 xd) {
    MQ<K> q;
    q.load(rp, b);
    return q.dot(xq, xd);
}
#ifndef MVQ_ROWS
#define MVQ_ROWS 1
#endif
// R: rows a warp (MVQ_ROWS but for the pairs with their output rounded). Q8 (a pair whose output
// the next matvec rounds, `mvqpq_K`): the block's 32 rows (blockDim / 32 warps of R rows, n_out a
// multiple of 32) also rounded to int8 as `dq8_x` rounds them, into oq / od (rows of n_out bytes
// and n_out / 32 scale pairs per grid row); each row's sum as above (the same blocks in the same
// order), so the same bits.
template <int K, bool PAIR, int R = MVQ_ROWS, bool Q8 = false>
__device__ __forceinline__ void mvq_body(const W& w, const W& w2, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 mode,
                                         u32 bx, u8* oq = nullptr, float2* od = nullptr) {
    if constexpr (has_mvq<K>()) {
        PDL_GO();
        __shared__ float q8s[Q8 ? 32 : 1];
        u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        u32 r0 = (bx * (blockDim.x >> 5) + warp) * R;
        if (r0 >= n_out) return;
        {
            u64 nr = min((u32)R, n_out - r0);
            pdl_prefetch(w.q + (u64)r0 * w.rb, nr * w.rb, lane);
            if constexpr (PAIR) pdl_prefetch(w2.q + (u64)r0 * w2.rb, nr * w2.rb, lane);
        }
        PDL_WAIT();
        u32 nb = n_in / 32;
        const int4* xr = (const int4*)(xq + (u64)blockIdx.y * n_in);
        const float2* dr = xd + (u64)blockIdx.y * nb;
        float a[2][R];
#pragma unroll
        for (int i = 0; i < R; i++) a[0][i] = a[1][i] = 0.f;
#if MV_STAGE
        // (The staged rows take each lane's blocks in the plain loop's order: the same sums.)
        const u8* rps[2] = {w.q + (u64)r0 * w.rb, w2.q + (u64)r0 * w2.rb};
        u32 b = lane;
        if (R == 1 &&
            mv_staged<K, PAIR ? 2 : 1>(rps, nb, lane, warp, [&](const u8* const* sm, u32 bb) {
                int4 x0 = xr[2 * bb], x1 = xr[2 * bb + 1];
                const int xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                float2 d = dr[bb];
                a[0][0] += mvq_dot<K>(sm[0], lane, xv, d);
                if constexpr (PAIR) a[1][0] += mvq_dot<K>(sm[1], lane, xv, d);
            }))
            b = nb;
#else
        u32 b = lane;
#endif
        for (; b < nb; b += 32) {
            int4 x0 = xr[2 * b], x1 = xr[2 * b + 1];
            const int xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            float2 d = dr[b];
#pragma unroll
            for (int i = 0; i < R; i++) {
                u32 row = min(r0 + i, n_out - 1);
                a[0][i] += mvq_dot<K>(w.q + (u64)row * w.rb, b, xv, d);
                if constexpr (PAIR) a[1][i] += mvq_dot<K>(w2.q + (u64)row * w2.rb, b, xv, d);
            }
        }
#pragma unroll
        for (int i = 0; i < R; i++) {
            float g = warp_sum(a[0][i]) * w.f;
            float u = PAIR ? warp_sum(a[1][i]) * w2.f : 0.f;
            if (lane == 0 && r0 + i < n_out) {
                float* o = y + (u64)blockIdx.y * ys + r0 + i;
                if constexpr (PAIR) {
                    float act;
                    if (mode) {
                        float t = 0.7978845608f * (g + 0.044715f * g * g * g);
                        act = g / (1.0f + expf(-2.0f * t));
                    } else {
                        act = g / (1.0f + expf(-g));
                    }
                    float v = act * u;
                    *o = v;
                    if constexpr (Q8) q8s[warp * R + i] = v;
                } else {
                    // Not fused with the factor's product (the module is compiled with fast
                    // math): `mvqt_body` must give the same bits.
                    *o = mode ? __fadd_rn(*o, g) : g;
                }
            }
        }
        if constexpr (Q8) {
            __syncthreads();
            if (warp == 0) {
                u64 nb32 = n_out / 32;
                q8_round32(q8s[lane], lane, oq + (u64)blockIdx.y * n_out + 32 * (u64)bx, od + (u64)blockIdx.y * nb32 + bx);
            }
        }
    }
}
// `mvq_K` over up to MVQT tokens in one sweep of the weights (`mvqt_K`, `mvqpt_K`, `mvq3t_K`:
// multi-token plans' steps and batched rows; grid row 0 only, the tokens' rows of xq / xd / y
// one after the other): a lane's block of a weight row is loaded once and multiplied with each
// token's block of x, every token's sums taken as `mvq_body` takes them (the same `mvq_dot`
// per block, the blocks in the same order), so each token gets its one-token launch's bits.
//
// SUM (`mvqs_K`, `mvqps_K`, `mvq3s_K`: the plans whose rows are rounded in several planes,
// `dq8_p`): each token's row is np planes, plane p's bytes `qs` after plane p - 1's and its
// scales `ds` pairs after (a plane holds the tokens' rows one after the other), and a block's
// products over the planes add up, in their order, before they join the token's sum. The grid
// row is the first token (its rows of xq / xd / y as `mvq_K`'s) and nt the tokens from it, so
// one kernel is the one-token step, a grid row per token and a sweep of the weights for up to
// MVQT tokens: each token's bits are the same in the three. NT: the tokens a block takes at
// most (1 in `mvqs_K`, whose steps are one token's; MVQT in `mvqst_K`, the sweeps), the sums of
// a token the same operations in both.
#define MVQT 8
// Rows a warp of the sweeps (NT `MVQT`; `mvqt_rows` in `cuda.rs`, which defines it): each token's
// row of x loaded once for that many rows, whose sums are each the one-row kernel's (the same
// blocks in the same order), so the same bits whatever it is. The kernels of a grid row per token
// (NT 1) keep `MVQ_ROWS`.
#ifndef MVQT_ROWS
#define MVQT_ROWS 1
#endif
// Most planes of a row (`dq8_p`; `MAX_PLANES` in `cuda_decode.rs`).
#define MQ_PLANES 3
// NVFP4's sweeps over rows in planes (`mvqst_40`, `mvq3st_40`: the attention's projections in
// Muse Glimmer's plans, whose input has no quantizer) with the integer sums on the tensor cores.
// A block's value for a row and a token is `mvq_dot`'s, the planes' parts added in their order:
// sum_p xd_p (d A_p + m B_p), with A_p and B_p the integer sums over its two 16s of the weights'
// int8 values (twice the E2M1 codes) and plane p's integers. Integer sums are the same whatever
// adds them, so here they come from `mma` (m16n8k16, s8): the planes 0 and 1 of 8 tokens as the
// 16 rows of A, plane 2 in a second product, a 16 of 8 rows of the weights as B. Each thread
// then holds a token's sums for two rows and makes each block's value from them with the one-row
// kernel's float operations. That kernel's order (its lane l sums the blocks l, l + 32, ... in
// order, then `warp_sum`'s butterfly) is kept: each thread sums its rows' blocks of 16 of those
// lanes apart, and the 32 lanes' sums of a row and token are added at the end as the butterfly
// adds them. So the same bits as a grid row per token (`mvqs_40`).
//
// A block (256 threads) takes 32 rows: warp w the rows 8 (w % 4) .. + 7 and the lanes 16 (w / 4)
// .. + 15. The tokens' planes of x (32 blocks of each at a time, rows padded to spread the banks)
// and the rows' weight bytes come through shared memory by cp.async, the planes' scales by
// plain loads; the fragments of A by ldmatrix.
// MVQS_MMA: the fewest tokens a sweep takes this kernel for (0: never; `mvqs_mma_min` in
// `cuda.rs`): below, its products cost more than the dp4a sweep's.
#ifndef MVQS_MMA
#define MVQS_MMA 0
#endif
// Rows a block of `mvqs_mma` (`mvqst_block` in `cuda.rs`) and its threads (`mvqst_threads`).
#ifndef MVQS_MMA_ROWS
#define MVQS_MMA_ROWS 32
#endif
#define MVQS_MMA_THREADS 256
// The block's warps: MMA_RG groups of 8 rows, each row group's lanes of the one-row kernel in
// 8 / MMA_RG parts of MMA_LW lanes.
#define MMA_RG (MVQS_MMA_ROWS / 8)
#define MMA_LW (4 * MMA_RG)
#if MVQS_MMA
// (C = 1.5 2^23 as a float's bits: each sum s comes back as the float 1.5 2^23 + s, exactly.)
#define MMA_MAGIC 0x4B400000
__device__ __forceinline__ void mma_s8_16816(int* c, u32 a0, u32 a1, u32 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b), "r"(MMA_MAGIC));
}
// The two scales of a block (bytes of sc) as `ue4m3_half` gives them, over 128: an E4M3 byte
// shifted into a half's places is its value times 2^-8, subnormals included; 0x7f is 0.
__device__ __forceinline__ void ue4m3_half2_128(u32 sc, float& d, float& m) {
    u32 v = (__byte_perm(sc, 0, 0x4140) & 0x007f007fu) << 7;
    d = (sc & 255u) == 0x7fu ? 0.f : h2f((u16)(v & 0xffffu));
    m = ((sc >> 8) & 255u) == 0x7fu ? 0.f : h2f((u16)(v >> 16));
}
// 16 bytes from src (n of them: the rest of the destination zero) into shared memory.
__device__ __forceinline__ void cp16n(void* dst, const void* src, u32 n) {
    u32 a = (u32)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(src), "r"(n));
}
// (Shared memory: x's planes [plane][token][32 blocks + 16 bytes], their scales [plane][token][32],
// the rows' bytes [row][32 blocks' 576 + 16]; after the loop the lanes' sums [lane][row][token].)
#define MMA_XR (1024 + 16)
#define MMA_WR (576 + 16)
#define MMA_SMEM (MQ_PLANES * MVQT * MMA_XR + MQ_PLANES * MVQT * 32 * 4 + MVQS_MMA_ROWS * MMA_WR)
// A chunk of cb blocks (up to 32) in shared memory (`mvqs_mma`): this warp's of them, np planes.
__device__ __forceinline__ void mvqs_mma_chunk(float (&a)[2][MMA_LW], const u8* sx, const float* sd, const u8* wr, const u8* const* wsr, u32 lane,
                                               u32 lh, u32 g, u32 tq, u32 cb, const u32* t4, u32 np) {
    // ldmatrix rows: lane L gives matrix L / 8's row L % 8 (a token).
    u32 lt = lane & 7, lm = lane >> 3;
    // x0 = {p0 h0, p1 h0, p2 h0, p0 h1}, x1 = {p1 h1, p2 h1, p1 h1, p2 h1}.
    const u8* ra = sx + ((lm < 3 ? lm : 0) * MVQT + lt) * MMA_XR + (lm < 3 ? 0 : 16);
    const u8* rb = sx + ((1 + (lm & 1)) * MVQT + lt) * MMA_XR + 16;
#pragma unroll
    for (int l = 0; l < MMA_LW; l++) {
        u32 bl = MMA_LW * lh + l;
        if (bl < cb) {
            u32 hb = 36 * (bl >> 1), sb = 2 * (bl & 1);
            u32 x0[4], x1[4];
            ldsm_x4(x0, ra + 32 * bl);
            ldsm_x4(x1, rb + 32 * bl);
            int s[2][MQ_PLANES][2];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                u32 q = *(const u32*)(wr + hb + 8 * (sb + h)), lo, hi;
                iq4_vals(q, t4, (int&)lo, (int&)hi);
                u32 bw = tq >> 1 ? hi : lo;
                int c0[4], c1[4];
                mma_s8_16816(c0, h ? x0[3] : x0[0], h ? x1[0] : x0[1], bw);
                s[h][0][0] = c0[0], s[h][0][1] = c0[1], s[h][1][0] = c0[2], s[h][1][1] = c0[3];
                if (np > 2) {
                    mma_s8_16816(c1, h ? x1[1] : x0[2], 0u, bw);
                    s[h][2][0] = c1[0], s[h][2][1] = c1[1];
                }
            }
            // (One block's value as `MQ<K_NVFP4>::dot` and the planes' sums make it, written with
            // the scales over 128 and x's scales times 128, which gives every product and sum the
            // same value: d A, m B and their sum are exact or rounded alike, being in range. d A is
            // f_d (1.5 2^23 + A) - f_d 1.5 2^23, one fused rounding of an exact value.)
            float xs[MQ_PLANES];
#pragma unroll
            for (int p = 0; p < MQ_PLANES; p++) xs[p] = sd[(p * MVQT + g) * 32 + bl] * 128.f;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                float d, m;
                ue4m3_half2_128(*(const unsigned short*)(wsr[i] + hb + sb), d, m);
                float nd = -(d * 12582912.f), nm = -(m * 12582912.f);
                float e = 0.f;
#pragma unroll
                for (int p = 0; p < MQ_PLANES; p++) {
                    if ((u32)p < np) {
                        float da = __fmaf_rn(d, __int_as_float(s[0][p][i]), nd), mb = __fmaf_rn(m, __int_as_float(s[1][p][i]), nm);
                        float f = __fmul_rn(xs[p], __fadd_rn(da, mb));
                        e = p ? __fadd_rn(e, f) : f;
                    }
                }
                a[i][l] = __fadd_rn(a[i][l], e);
            }
        }
    }
}
__device__ __forceinline__ void mvqs_mma(const W& w, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 mode,
                                         u32 r0, u32 nt, u32 np, u64 qs, u64 ds) {
    __shared__ __align__(16) u8 sm[MMA_SMEM];
    u8* sx = sm;
    float* sd = (float*)(sm + MQ_PLANES * MVQT * MMA_XR);
    u8* sw = sm + MQ_PLANES * MVQT * MMA_XR + MQ_PLANES * MVQT * 32 * 4;
    u32 tid = threadIdx.x, lane = tid & 31, wv = tid >> 5, g = lane >> 2, tq = lane & 3, nb = n_in / 32;
    u32 rg = wv % MMA_RG, lh = wv / MMA_RG;
    const u64 td = n_in / 32;
    const u32 t4[4] = {kvalues_mxfp4_w[0], kvalues_mxfp4_w[1], kvalues_mxfp4_w[2], kvalues_mxfp4_w[3]};
    float a[2][MMA_LW];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int l = 0; l < MMA_LW; l++) a[i][l] = 0.f;
    // (Rows past n_out read the last one's bytes; their sums are not stored.)
    u32 nr = min((u32)MVQS_MMA_ROWS, n_out - r0);
    for (u32 c = 0; c < nb; c += 32) {
        u32 cb = min(32u, nb - c);
        // x's planes: 64 pieces of 16 bytes a plane and token (cb * 2 of them).
#if __CUDA_ARCH__ == 1210
        // GB10: each warp pair stages two tokens of every plane. The
        // lane and warp identify the piece without dividing by nt.
        static_assert(MVQS_MMA_THREADS == 256 && MVQT == 8);
        u32 pcq = tid & 63;
#pragma unroll
        for (u32 pl = 0; pl < MQ_PLANES; pl++) {
#pragma unroll
            for (u32 tk = tid >> 6; tk < MVQT; tk += 4) {
                if (pl < np && tk < nt && pcq < 2 * cb)
                    cp16n(sx + (pl * MVQT + tk) * MMA_XR + 16 * pcq, xq + pl * qs + (u64)tk * n_in + 32 * c + 16 * pcq, 16);
            }
        }
#else
        for (u32 k = tid; k < np * nt * 64; k += blockDim.x) {
            u32 pt = k >> 6, pc = k & 63, pl = pt / nt, tk = pt % nt;
            if (pc < 2 * cb) cp16n(sx + (pl * MVQT + tk) * MMA_XR + 16 * pc, xq + pl * qs + (u64)tk * n_in + 32 * c + 16 * pc, 16);
        }
#endif
        // The rows' bytes: cb / 2 half-blocks of 36 bytes, in 16-byte pieces (the last one partly).
        u32 rbytes = 18 * cb, rp = (rbytes + 15) / 16;
        for (u32 k = tid; k < MVQS_MMA_ROWS * rp; k += blockDim.x) {
#if __CUDA_ARCH__ == 1210
            // Glimmer's 4096 and 6656 input columns use only full and
            // half chunks, with 36 and 18 pieces of 16 bytes per row.
            u32 r = cb == 32 ? k / 36 : cb == 16 ? k / 18 : k / rp, pc = k - r * rp;
#else
            u32 r = k / rp, pc = k % rp;
#endif
            const u8* src = w.q + (u64)(r0 + min(r, nr - 1)) * w.rb + 18 * (u64)c + 16 * pc;
            cp16n(sw + r * MMA_WR + 16 * pc, src, min(16u, rbytes - 16 * pc));
        }
        asm volatile("cp.async.commit_group;");
#if __CUDA_ARCH__ == 1210
        // The scales take one warp per token.
#pragma unroll
        for (u32 pl = 0; pl < MQ_PLANES; pl++) {
            if (pl < np && wv < nt && lane < cb)
                sd[(pl * MVQT + wv) * 32 + lane] = xd[pl * ds + (u64)wv * td + c + lane].x;
        }
#else
        for (u32 k = tid; k < np * nt * 32; k += blockDim.x) {
            u32 pt = k >> 5, bl = k & 31, pl = pt / nt, tk = pt % nt;
            if (bl < cb) sd[(pl * MVQT + tk) * 32 + bl] = xd[pl * ds + (u64)tk * td + c + bl].x;
        }
#endif
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        const u8* wr = sw + (8 * rg + g) * MMA_WR + 4 + 4 * (tq & 1);
        const u8* wsr[2] = {sw + (8 * rg + 2 * tq) * MMA_WR, sw + (8 * rg + 2 * tq + 1) * MMA_WR};
        // (One instance of the chunk: one with whole chunks of three planes besides it was slower.)
        mvqs_mma_chunk(a, sx, sd, wr, wsr, lane, lh, g, tq, cb, t4, np);
        __syncthreads();
    }
    // The lanes' sums of each row and token, then `warp_sum` as lane 0 takes it (lane l's sum and
    // lane l + o's, o = 16, 8, 4, 2, 1), a thread a row and token.
    float* part = (float*)sm;
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int l = 0; l < MMA_LW; l++) part[((MMA_LW * lh + l) * MVQS_MMA_ROWS + 8 * rg + 2 * tq + i) * MVQT + g] = a[i][l];
    __syncthreads();
    u32 row = tid / MVQT, tok = tid % MVQT;
    if (row >= nr || tok >= nt) return;
    static_assert(MVQS_MMA_ROWS * MVQT <= MVQS_MMA_THREADS, "a thread a row and token");
    float e[32];
#pragma unroll
    for (int l = 0; l < 32; l++) e[l] = part[(l * MVQS_MMA_ROWS + row) * MVQT + tok];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int l = 0; l < o; l++) e[l] = e[l] + e[l + o];
    float gs = e[0], gv = gs * w.f;
    float* o = y + (u64)tok * ys + r0 + row;
    *o = mode ? __fadd_rn(*o, __fmul_rn(gs, w.f)) : gv;
}
// Rows, x's planes and their tokens 16-byte aligned, for cp.async.
__device__ __forceinline__ bool mma_aligned(const W& w, const u8* xq, u64 qs, u32 n_in) {
    return (((u64)w.q | w.rb | (u64)xq | qs | n_in) & 15) == 0;
}
#endif
// (MG: a block of `mvqs_mma`'s launch, MVQS_MMA_ROWS rows, where its operands are not aligned.)
template <int K, bool PAIR, bool SUM = false, int NT = MVQT, int RW = (NT == 1 ? MVQ_ROWS : MVQT_ROWS), bool MG = false>
__device__ __forceinline__ void mvqt_body(const W& w, const W& w2, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys,
                                          u32 mode, u32 bx, u32 nt, u32 np = 1, u64 qs = 0, u64 ds = 0) {
    if constexpr (has_mvq<K>()) {
        if constexpr (SUM) {
            xq += (u64)blockIdx.y * n_in;
            xd += (u64)blockIdx.y * (n_in / 32);
            y += (u64)blockIdx.y * ys;
        }
        // (A token's row: `n_in` bytes and `n_in / 32` scale pairs after the one before.)
        const u64 tq = n_in, td = n_in / 32;
        u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        u32 wpb = MG ? MVQS_MMA_ROWS / RW : blockDim.x >> 5;
        u32 r0 = (bx * wpb + warp) * RW;
        if (warp >= wpb || r0 >= n_out) return;
        u32 nb = n_in / 32;
        float a[2][RW][NT];
#pragma unroll
        for (int i = 0; i < RW; i++)
#pragma unroll
            for (int t = 0; t < NT; t++) a[0][i][t] = a[1][i][t] = 0.f;
#if MV_STAGE
        const u8* rps[2] = {w.q + (u64)r0 * w.rb, w2.q + (u64)r0 * w2.rb};
        u32 b = lane;
        if (RW == 1 && mv_staged<K, PAIR ? 2 : 1>(rps, nb, lane, warp, [&](const u8* const* sm, u32 bb) {
                MQ<K> q0, q1;
                q0.load(sm[0], lane);
                if constexpr (PAIR) q1.load(sm[1], lane);
#pragma unroll
                for (int t = 0; t < NT; t++) {
                    if ((u32)t < nt) {
                        const int4* xr = (const int4*)(xq + (u64)t * tq);
                        int4 x0 = xr[2 * bb], x1 = xr[2 * bb + 1];
                        const int xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                        float2 d = xd[(u64)t * td + bb];
                        if constexpr (SUM) {
                            float s0 = q0.dot(xv, d), s1 = 0.f;
                            if constexpr (PAIR) s1 = q1.dot(xv, d);
#pragma unroll
                            for (int pl = 1; pl < MQ_PLANES; pl++) {
                                if ((u32)pl < np) {
                                    const int4* xp = (const int4*)(xq + (u64)pl * qs + (u64)t * tq);
                                    int4 p0 = xp[2 * bb], p1 = xp[2 * bb + 1];
                                    const int pv[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
                                    float2 pd = xd[(u64)pl * ds + (u64)t * td + bb];
                                    s0 = __fadd_rn(s0, q0.dot(pv, pd));
                                    if constexpr (PAIR) s1 = __fadd_rn(s1, q1.dot(pv, pd));
                                }
                            }
                            a[0][0][t] = __fadd_rn(a[0][0][t], s0);
                            if constexpr (PAIR) a[1][0][t] = __fadd_rn(a[1][0][t], s1);
                        } else {
                            a[0][0][t] += q0.dot(xv, d);
                            if constexpr (PAIR) a[1][0][t] += q1.dot(xv, d);
                        }
                    }
                }
            }))
            b = nb;
#else
        u32 b = lane;
#endif
        for (; b < nb; b += 32) {
            // Each row's block loaded and unpacked once for all the tokens.
            MQ<K> q[2][RW];
#pragma unroll
            for (int i = 0; i < RW; i++) {
                u32 row = min(r0 + i, n_out - 1);
                q[0][i].load(w.q + (u64)row * w.rb, b);
                if constexpr (PAIR) q[1][i].load(w2.q + (u64)row * w2.rb, b);
            }
#pragma unroll
            for (int t = 0; t < NT; t++) {
                if ((u32)t < nt) {
                    const int4* xr = (const int4*)(xq + (u64)t * tq);
                    int4 x0 = xr[2 * b], x1 = xr[2 * b + 1];
                    const int xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                    float2 d = xd[(u64)t * td + b];
                    if constexpr (SUM) {
                        float s[2][RW];
#pragma unroll
                        for (int i = 0; i < RW; i++) {
                            s[0][i] = q[0][i].dot(xv, d);
                            s[1][i] = 0.f;
                            if constexpr (PAIR) s[1][i] = q[1][i].dot(xv, d);
                        }
#pragma unroll
                        for (int pl = 1; pl < MQ_PLANES; pl++) {
                            if ((u32)pl < np) {
                                const int4* xp = (const int4*)(xq + (u64)pl * qs + (u64)t * tq);
                                int4 p0 = xp[2 * b], p1 = xp[2 * b + 1];
                                const int pv[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
                                float2 pd = xd[(u64)pl * ds + (u64)t * td + b];
#pragma unroll
                                for (int i = 0; i < RW; i++) {
                                    s[0][i] = __fadd_rn(s[0][i], q[0][i].dot(pv, pd));
                                    if constexpr (PAIR) s[1][i] = __fadd_rn(s[1][i], q[1][i].dot(pv, pd));
                                }
                            }
                        }
#pragma unroll
                        for (int i = 0; i < RW; i++) {
                            a[0][i][t] = __fadd_rn(a[0][i][t], s[0][i]);
                            if constexpr (PAIR) a[1][i][t] = __fadd_rn(a[1][i][t], s[1][i]);
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < RW; i++) {
                            a[0][i][t] += q[0][i].dot(xv, d);
                            if constexpr (PAIR) a[1][i][t] += q[1][i].dot(xv, d);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if ((u32)t >= nt) break;
#pragma unroll
            for (int i = 0; i < RW; i++) {
                float gs = warp_sum(a[0][i][t]);
                float g = gs * w.f;
                float u = PAIR ? warp_sum(a[1][i][t]) * w2.f : 0.f;
                if (lane == 0 && r0 + i < n_out) {
                    float* o = y + (u64)t * ys + r0 + i;
                    if constexpr (PAIR) {
                        float act;
                        if (mode) {
                            float tt = 0.7978845608f * (g + 0.044715f * g * g * g);
                            act = g / (1.0f + expf(-2.0f * tt));
                        } else {
                            act = g / (1.0f + expf(-g));
                        }
                        *o = act * u;
                    } else {
                        // (As `mvq_body`: the factor's product is not fused into the sum.)
                        *o = mode ? __fadd_rn(*o, __fmul_rn(gs, w.f)) : g;
                    }
                }
            }
        }
    }
}
#if __CUDA_ARCH__ == 1210 && defined(HAS_8) && defined(GGML_ONLY)
// A short Q8_0 row in planes. Each lane takes the same 32-value
// block it would in mvqt_body, but only SUB lanes are needed for the
// row. The omitted stages of warp_sum only add zeros.
template <int SUB>
__device__ __forceinline__ void mvqs_short(W w, const u8* xq, const float2* xd, float* y, u32 n_out, u32 ys, u32 mode, u32 np, u64 qs,
                                          u64 ds, u32 nt) {
    u32 id = blockIdx.x * blockDim.x + threadIdx.x, row = id / SUB, b = id % SUB;
    u64 base = blockIdx.y;
    // The last partial warp still takes the shuffles with a full mask.
    MQ<K_Q8_0> q;
    q.load(w.q + (u64)min(row, n_out - 1) * w.rb, b);
#pragma unroll
    for (int t = 0; t < MVQT; t++) {
        if ((u32)t >= nt) break;
        float s = 0.f;
        u64 block = (base + t) * SUB + b;
#pragma unroll
        for (int pl = 0; pl < MQ_PLANES; pl++) {
            if ((u32)pl >= np) break;
            const int4* xp = (const int4*)(xq + (u64)pl * qs + block * 32);
            int4 p = xp[0], z = xp[1];
            const int v[8] = {p.x, p.y, p.z, p.w, z.x, z.y, z.z, z.w};
            s = __fadd_rn(s, q.dot(v, xd[(u64)pl * ds + block]));
        }
#pragma unroll
        for (int o = SUB / 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (!b && row < n_out) {
            float* out = y + (base + t) * ys + row;
            *out = mode ? __fadd_rn(*out, __fmul_rn(s, w.f)) : s * w.f;
        }
    }
}
extern "C" __global__ void __launch_bounds__(128) mvqs_short_8(W w, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys,
                                                               u32 mode, u32 np, u64 qs, u64 ds, u32 nt) {
    if (n_in == 256)
        mvqs_short<8>(w, xq, xd, y, n_out, ys, mode, np, qs, ds, nt);
    else
        mvqs_short<16>(w, xq, xd, y, n_out, ys, mode, np, qs, ds, nt);
}
#endif
// (MMA: `mvqs_mma`'s blocks of MVQS_MMA_ROWS rows, or the plain sweep where the operands are not
// aligned.)
template <int K, bool SUM = false, int NT = MVQT, bool MMA = false>
__device__ __forceinline__ void mvq3t_body(const W& w0, const W& w1, const W& w2, const u8* xq, const float2* xd, float* y0, float* y1,
                                           float* y2, u32 n_in, u32 n0, u32 n1, u32 n2, u32 ys0, u32 ys1, u32 ys2, u32 nt, u32 np = 1,
                                           u64 qs = 0, u64 ds = 0) {
    u32 rpb = MMA ? MVQS_MMA_ROWS : (blockDim.x >> 5) * (NT == 1 ? MVQ_ROWS : MVQT_ROWS), b0 = (n0 + rpb - 1) / rpb, b1 = (n1 + rpb - 1) / rpb, b = blockIdx.x;
    auto one = [&](const W& w, float* y, u32 n, u32 ys, u32 bm) {
#if MVQS_MMA
        if constexpr (MMA) {
            if (mma_aligned(w, xq, qs, n_in)) {
                mvqs_mma(w, xq, xd, y, n_in, n, ys, 0, bm * MVQS_MMA_ROWS, nt, np, qs, ds);
                return;
            }
        }
#endif
        mvqt_body<K, false, SUM, NT, NT == 1 ? MVQ_ROWS : MVQT_ROWS, MMA>(w, w, xq, xd, y, n_in, n, ys, 0, bm, nt, np, qs, ds);
    };
    if (b < b0)
        one(w0, y0, n0, ys0, b);
    else if (b < b0 + b1)
        one(w1, y1, n1, ys1, b - b0);
    else
        one(w2, y2, n2, ys2, b - b0 - b1);
}
#if __CUDA_ARCH__ == 1210 && defined(GGML_ONLY) && !defined(ROWS_ONLY)
// The 16-row tensor-core kernels split each of the one-token
// kernel's sums across eight warps and four blocks of 32 per warp.
template <bool PAIR = false, int GROUPS>
__device__ __forceinline__ void mma_rows_finish(const W& w, float* y, u32 n_out, u32 ys, u32 mode, u32 row, u32 nt,
                                                 const float (&a)[GROUPS][4][4], float* part) {
    u32 tid = threadIdx.x, warp = tid >> 5, g = (tid >> 2) & 7, q = tid & 3;
    // The butterfly's first two stages (16, 8) within each thread,
    // then 4, 2, 1 on the eight warps' partials for one row and token.
#pragma unroll
    for (int group = 0; group < GROUPS; group++) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float s = (a[group][0][k] + a[group][2][k]) + (a[group][1][k] + a[group][3][k]);
            part[group * 1024 + (warp * 16 + g + 8 * (k >> 1)) * 8 + 2 * q + (k & 1)] = s;
        }
    }
    __syncthreads();
    // A half block finishes 16 x 8 scores at a time.
#pragma unroll
    for (u32 i = tid; i < GROUPS * 128; i += 256) {
        u32 t = (i / 128) * 8 + i % 8, r = row + (i % 128) / 8;
        if (t >= nt || r >= n_out) return;
        float e[8];
#pragma unroll
        for (int j = 0; j < 8; j++) e[j] = part[(i / 128) * 1024 + j * 128 + i % 128];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1)
#pragma unroll
            for (int j = 0; j < o; j++) e[j] += e[j + o];
        float* out = y + (u64)t * ys + r;
        float v = __fmul_rn(e[0], w.f);
        if constexpr (PAIR) {
            // The first launch of a gate/up pair stored its gate here.
            // The up projection reads it, applies SiLU or GELU and
            // replaces it with the activated product.
            if (mode >= 2) {
                float gate = *out;
                float z = mode == 2 ? gate : 2.0f * (0.7978845608f * (gate + 0.044715f * gate * gate * gate));
                *out = (gate / (1.0f + expf(-z))) * v;
                continue;
            }
        }
        *out = mode ? __fadd_rn(*out, v) : v;
    }
}
#endif

#if __CUDA_ARCH__ == 1210 && defined(GGML_ONLY) && !defined(ROWS_ONLY) && (defined(HAS_8) || defined(HAS_12) || defined(HAS_13) || defined(HAS_23))
// A lane supplies eight integer weights to an m16n8k32 instruction,
// four from each half of the 32-value block. The block's scales and
// the integer dots combine exactly as in MQ<K>::dot.
template <int K>
struct MmaQuant {
    u32 lo, hi;
    float d, m, sc, mn;
    int scale;

    __device__ __forceinline__ void load(const u8* p, u32 sub, u32 q) {
        if constexpr (K == K_Q8_0) {
            p += 34 * sub;
            d = h2f(*(const u16*)p);
            lo = rd32h(p + 2 + 4 * q);
            hi = rd32h(p + 18 + 4 * q);
        } else if constexpr (K == K_IQ4_XS) {
            uint2 h = *(const uint2*)p;
            scale = (int)(((h.y >> (4 * sub)) & 15) | (((h.x >> (16 + 2 * sub)) & 3) << 4)) - 32;
            d = h2f((u16)h.x);
            u32 code = *(const u32*)(p + 8 + 16 * sub + 4 * q);
            const u32 t[4] = {kvalues_iq4nl_w[0], kvalues_iq4nl_w[1], kvalues_iq4nl_w[2], kvalues_iq4nl_w[3]};
            iq4_vals(code, t, (int&)lo, (int&)hi);
        } else {
            uint4 h = *(const uint4*)p;
            u32 shift = 8 * (sub & 3);
            u32 a = h.y >> shift, b = h.z >> shift, c = h.w >> shift;
            sc = (float)(sub < 4 ? a & 63 : (c & 15) | ((a >> 2) & 48));
            mn = (float)(sub < 4 ? b & 63 : ((c >> 4) & 15) | ((b >> 2) & 48));
            d = h2f((u16)h.x);
            m = h2f((u16)(h.x >> 16));
            const u32* qp = (const u32*)(p + (K == K_Q4_K ? 16 : 48) + 32 * (sub >> 1)) + q;
            lo = (qp[0] >> (4 * (sub & 1))) & 0x0f0f0f0fu;
            hi = (qp[4] >> (4 * (sub & 1))) & 0x0f0f0f0fu;
            if constexpr (K == K_Q5_K) {
                const u32* hp = (const u32*)(p + 16) + q;
                lo |= ((hp[0] >> sub) & 0x01010101u) << 4;
                hi |= ((hp[4] >> sub) & 0x01010101u) << 4;
            }
        }
    }

    __device__ __forceinline__ float dot(float2 xd, int z) const {
        if constexpr (K == K_Q8_0) return xd.x * d * (float)z;
        else if constexpr (K == K_IQ4_XS) return xd.x * d * (float)(scale * z);
        else return xd.x * d * sc * (float)z - m * mn * xd.y;
    }
};

// Two tiles of 16 output rows and 1,024 input columns. One tile is
// copied while the warps use the other. Each warp handles one block
// from each of four superblocks. Its four partial sums stay separate
// across the width of the matrix, preserving the original reduction.
template <int K, int GROUPS, bool PLANES = false, bool TAIL = false>
__device__ __forceinline__ void mvqm(const W& w, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys,
                                       u32 mode, u32 bx, u32 nt, u64 qs = 0, u64 ds = 0) {
    constexpr u32 SB = mv_sb<K>(), RB = 4 * SB;
    __shared__ __align__(16) u8 sm[2][16][RB];
    u32 tid = threadIdx.x, warp = tid >> 5, g = (tid >> 2) & 7, q = tid & 3;
    u32 row = 16 * bx, nb = n_in / 32;
    // Glimmer's 6,656 and 19,968 columns end in a half tile. Skip the
    // other two superblocks in both the copy and the multiply. Those
    // lanes keep their earlier sums, matching the shorter lane loops.
    u32 tiles = TAIL ? (nb + 31) / 32 : nb / 32;
    float a[GROUPS][4][4] = {};
    static_assert(GROUPS * 1024 * sizeof(float) <= sizeof(sm));
    auto stage = [&](u32 c) {
#pragma unroll
        for (u32 i = tid; i < RB; i += 256) {
            u32 r = i / (RB / 16), offset = 16 * (i % (RB / 16));
            if constexpr (TAIL) {
                if ((c + 1) * 32 > nb && offset >= RB / 2) continue;
            }
            const u8* src = w.q + (u64)min(row + r, n_out - 1) * w.rb + c * RB + offset;
            u32 dst = (u32)__cvta_generic_to_shared(sm[c & 1][r] + offset);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    stage(0);
    for (u32 c = 0; c < tiles; c++) {
        if (c + 1 < tiles) stage(c + 1);
        else asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; j++) {
            u32 b = c * 32 + warp + j * 8;
            if constexpr (TAIL) {
                if (j >= 2 && b >= nb) break;
            }
            MmaQuant<K> h0, h1;
            h0.load(sm[c & 1][g] + j * SB, warp, q);
            h1.load(sm[c & 1][g + 8] + j * SB, warp, q);
#pragma unroll
            for (u32 group = 0; group < GROUPS; group++) {
                // mvqt_body adds the planes of each 32-value block before
                // adding that result to the lane's running sum.
                float sum[4] = {};
#pragma unroll
                for (int pl = 0; pl < (PLANES ? MQ_PLANES : 1); pl++) {
                    const u32* v = (const u32*)(xq + (u64)pl * qs + (u64)min(group * 8 + g, nt - 1) * n_in + b * 32) + q;
                    int z[4];
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                                 : "=r"(z[0]), "=r"(z[1]), "=r"(z[2]), "=r"(z[3])
                                 : "r"(h0.lo), "r"(h1.lo), "r"(h0.hi), "r"(h1.hi), "r"(v[0]), "r"(v[4]), "r"(0));
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        u32 t = min(group * 8 + 2 * q + (k & 1), nt - 1);
                        float dot = (k < 2 ? h0 : h1).dot(xd[(u64)pl * ds + (u64)t * nb + b], z[k]);
                        if constexpr (PLANES) sum[k] = pl == 0 ? dot : __fadd_rn(sum[k], dot);
                        else a[group][j][k] += dot;
                    }
                }
                if constexpr (PLANES) {
#pragma unroll
                    for (int k = 0; k < 4; k++) a[group][j][k] = __fadd_rn(a[group][j][k], sum[k]);
                }
            }
        }
        __syncthreads();
    }
    mma_rows_finish<!PLANES>(w, y, n_out, ys, mode, row, nt, a, (float*)sm);
}

template <int K, int GROUPS, bool PLANES = false, bool TAIL = false>
__device__ __forceinline__ void mvqm3(const W& w0, const W& w1, const W& w2, const u8* xq, const float2* xd, float* y0, float* y1,
                                       float* y2, u32 n_in, u32 n0, u32 n1, u32 n2, u32 ys0, u32 ys1, u32 ys2, u32 nt,
                                       u64 qs = 0, u64 ds = 0) {
    u32 b0 = (n0 + 15) / 16, b1 = (n1 + 15) / 16, b = blockIdx.x;
    if (b < b0)
        mvqm<K, GROUPS, PLANES, TAIL>(w0, xq, xd, y0, n_in, n0, ys0, 0, b, nt, qs, ds);
    else if (b < b0 + b1)
        mvqm<K, GROUPS, PLANES, TAIL>(w1, xq, xd, y1, n_in, n1, ys1, 0, b - b0, nt, qs, ds);
    else
        mvqm<K, GROUPS, PLANES, TAIL>(w2, xq, xd, y2, n_in, n2, ys2, 0, b - b0 - b1, nt, qs, ds);
}

#define WIDE_MMA_ROWS(K, T, G, TAIL, BLOCKS) \
extern "C" __global__ void __launch_bounds__(256, BLOCKS) \
    mvqm##T##_##K(W w, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 mode, u32 nt) { \
    mvqm<K, G, false, TAIL>(w, xq, xd, y, n_in, n_out, ys, mode, blockIdx.x, nt); \
} \
extern "C" __global__ void __launch_bounds__(256, BLOCKS) \
    mvq3m##T##_##K(W w0, W w1, W w2, const u8* xq, const float2* xd, float* y0, float* y1, float* y2, \
               u32 n_in, u32 n0, u32 n1, u32 n2, u32 ys0, u32 ys1, u32 ys2, u32 nt) { \
    mvqm3<K, G, false, TAIL>(w0, w1, w2, xq, xd, y0, y1, y2, n_in, n0, n1, n2, ys0, ys1, ys2, nt); \
}
#define WIDE_MMA_PLANES(K, T, G) \
extern "C" __global__ void __launch_bounds__(256) \
    mvqsm##T##_##K(W w, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 mode, \
                   u32 np, u64 qs, u64 ds, u32 nt) { \
    mvqm<K, G, true>(w, xq, xd, y, n_in, n_out, ys, mode, blockIdx.x, nt, qs, ds); \
} \
extern "C" __global__ void __launch_bounds__(256) \
    mvq3sm##T##_##K(W w0, W w1, W w2, const u8* xq, const float2* xd, float* y0, float* y1, float* y2, \
               u32 n_in, u32 n0, u32 n1, u32 n2, u32 ys0, u32 ys1, u32 ys2, u32 np, u64 qs, u64 ds, u32 nt) { \
    mvqm3<K, G, true>(w0, w1, w2, xq, xd, y0, y1, y2, n_in, n0, n1, n2, ys0, ys1, ys2, nt, qs, ds); \
}
// From 17 through 24 rows, three groups avoid computing a whole
// unused group and free registers for a second block on Q4_K and
// IQ4_XS. Keep the aligned 32-row loop free of tail checks.
#define WIDE_MMA_LARGE(K, BLOCKS) \
    WIDE_MMA_ROWS(K, 24, 3, true, BLOCKS) \
    WIDE_MMA_ROWS(K, 32, 4, false, 1) \
    WIDE_MMA_ROWS(K, 32h, 4, true, 1)
#define WIDE_MMA(K, BLOCKS) WIDE_MMA_ROWS(K, 16, 2, false, 1) WIDE_MMA_LARGE(K, BLOCKS) \
    WIDE_MMA_PLANES(K, , 1) WIDE_MMA_PLANES(K, 16, 2) WIDE_MMA_PLANES(K, 32, 4)
#ifdef HAS_8
WIDE_MMA_LARGE(8, 1)
#endif
#else
#define WIDE_MMA(K, BLOCKS)
#endif

#if __CUDA_ARCH__ == 1210 && defined(HAS_8) && defined(GGML_ONLY)
// Too few output rows for one sweep of all the tokens to fill the SMs
// (e.g. Qwen4's joined projections with 256 and 4 rows). Give each
// pair of tokens its own grid row.
extern "C" __global__ void __launch_bounds__(256)
    mvq3s2_8(W w0, W w1, W w2, const u8* xq, const float2* xd, float* y0, float* y1, float* y2, u32 n_in, u32 n0, u32 n1, u32 n2,
             u32 ys0, u32 ys1, u32 ys2, u32 np, u64 qs, u64 ds, u32 nt) {
    u64 j = blockIdx.y;
    // mvqt_body already offsets by one token per grid row. Add one more.
    mvq3t_body<K_Q8_0, true, 2>(w0, w1, w2, xq + j * n_in, xd + j * (n_in / 32), y0 + j * ys0, y1 + j * ys1,
                                n2 ? y2 + j * ys2 : y2, n_in, n0, n1, n2, ys0, ys1, ys2, min(2u, nt - 2 * blockIdx.y), np, qs, ds);
}
// The 8192 columns of Qwen4's stream mixer project to just 256 and
// four rows. Give each block two rows and up to four tokens, keeping
// enough blocks to cover the SMs even for a single token.
extern "C" __global__ void __launch_bounds__(64)
    mvq3s4_8(W w0, W w1, W w2, const u8* xq, const float2* xd, float* y0, float* y1, float* y2, u32 n_in, u32 n0, u32 n1, u32 n2,
             u32 ys0, u32 ys1, u32 ys2, u32 np, u64 qs, u64 ds, u32 nt) {
    // mvqt_body advances by one token per grid row. Add the other three.
    u64 j = 3 * blockIdx.y;
    mvq3t_body<K_Q8_0, true, 4>(w0, w1, w2, xq + j * n_in, xd + j * (n_in / 32), y0 + j * ys0, y1 + j * ys1,
                                n2 ? y2 + j * ys2 : y2, 8192, n0, n1, n2, ys0, ys1, ys2, min(4u, nt - 4 * blockIdx.y), 3, qs, ds);
}
// Q8_0 over three int8 planes, 16 output rows and up to four groups of eight tokens.
// Each MMA gives the exact integer dots of one block of 32 inputs. Do
// the scaling, plane sums and reductions in mvqt_body's order, so every
// token gets the bits of its own one-token launch.
template <int GROUPS>
__device__ __forceinline__ void q8_mma(const W& w, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys,
                                        u32 mode, u32 bx, u64 qs, u64 ds, u32 nt) {
    // Offset successive 32-block rows by an extra four banks.
    constexpr u32 RB = 32 * 34, RS = RB + 16;
    __shared__ __align__(16) u8 sm[16 * RS];
    static_assert(GROUPS * 1024 * sizeof(float) <= sizeof(sm));
    u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
    u32 row = bx * 16, nb = n_in / 32;
    // This warp takes the one-row kernel's lanes warp + 8 j. Each
    // thread gets four cells (rows g and g + 8, tokens 2 q and 2 q + 1).
    float a[GROUPS][4][4] = {};
    for (u32 c = 0; c < nb; c += 32) {
#pragma unroll
        for (u32 i = tid; i < 16 * RB / 16; i += 256) {
            u32 r = min(row + i / (RB / 16), n_out - 1);
            const u8* src = w.q + (u64)r * w.rb + c * 34 + 16 * (i % (RB / 16));
            u32 dst = (u32)__cvta_generic_to_shared(sm + 16 * (i + i / (RB / 16)));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; j++) {
            u32 b = warp + j * 8;
            const u8* r0 = sm + g * RS + b * 34;
            const u8* r1 = r0 + 8 * RS;
            float d0 = h2f(*(const u16*)r0), d1 = h2f(*(const u16*)r1);
            u32 u0 = rd32h(r0 + 2 + q * 4), u1 = rd32h(r1 + 2 + q * 4);
            u32 u2 = rd32h(r0 + 18 + q * 4), u3 = rd32h(r1 + 18 + q * 4);
            // All groups use the same unpacked scales and integers.
#pragma unroll
            for (u32 group = 0; group < GROUPS; group++) {
                float s[4] = {};
#pragma unroll
                for (int pl = 0; pl < MQ_PLANES; pl++) {
                    // The last token fills any unused columns of the MMA.
                    const u8* v = xq + (u64)pl * qs + (u64)min(group * 8 + g, nt - 1) * n_in + (c + b) * 32;
                    u32 z0 = *(const u32*)(v + q * 4), z1 = *(const u32*)(v + 16 + q * 4);
                    int z[4];
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                                 : "=r"(z[0]), "=r"(z[1]), "=r"(z[2]), "=r"(z[3])
                                 : "r"(u0), "r"(u1), "r"(u2), "r"(u3), "r"(z0), "r"(z1), "r"(0));
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        u32 t = min(group * 8 + 2 * q + (k & 1), nt - 1);
                        float f = xd[(u64)pl * ds + (u64)t * nb + c + b].x;
                        s[k] = __fadd_rn(s[k], __fmul_rn(__fmul_rn(f, k < 2 ? d0 : d1), (float)z[k]));
                    }
                }
#pragma unroll
                for (int k = 0; k < 4; k++) a[group][j][k] = __fadd_rn(a[group][j][k], s[k]);
            }
        }
        __syncthreads();
    }
    mma_rows_finish(w, y, n_out, ys, mode, row, nt, a, (float*)sm);
}
template <int GROUPS>
__device__ __forceinline__ void q8_mma3(const W& w0, const W& w1, const W& w2, const u8* xq, const float2* xd, float* y0, float* y1,
                                        float* y2, u32 n_in, u32 n0, u32 n1, u32 n2, u32 ys0, u32 ys1, u32 ys2, u64 qs, u64 ds, u32 nt) {
    u32 b0 = (n0 + 15) / 16, b1 = (n1 + 15) / 16, b = blockIdx.x;
    if (b < b0)
        q8_mma<GROUPS>(w0, xq, xd, y0, n_in, n0, ys0, 0, b, qs, ds, nt);
    else if (b < b0 + b1)
        q8_mma<GROUPS>(w1, xq, xd, y1, n_in, n1, ys1, 0, b - b0, qs, ds, nt);
    else
        q8_mma<GROUPS>(w2, xq, xd, y2, n_in, n2, ys2, 0, b - b0 - b1, qs, ds, nt);
}
extern "C" __global__ void __launch_bounds__(256)
    mvqsm_8(W w, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 mode, u32 np, u64 qs, u64 ds, u32 nt) {
    q8_mma<1>(w, xq, xd, y, n_in, n_out, ys, mode, blockIdx.x, qs, ds, nt);
}
extern "C" __global__ void __launch_bounds__(256)
    mvq3sm_8(W w0, W w1, W w2, const u8* xq, const float2* xd, float* y0, float* y1, float* y2, u32 n_in, u32 n0, u32 n1, u32 n2,
             u32 ys0, u32 ys1, u32 ys2, u32 np, u64 qs, u64 ds, u32 nt) {
    q8_mma3<1>(w0, w1, w2, xq, xd, y0, y1, y2, n_in, n0, n1, n2, ys0, ys1, ys2, qs, ds, nt);
}
extern "C" __global__ void __launch_bounds__(256)
    mvqsm16_8(W w, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 mode, u32 np, u64 qs, u64 ds, u32 nt) {
    q8_mma<2>(w, xq, xd, y, n_in, n_out, ys, mode, blockIdx.x, qs, ds, nt);
}
extern "C" __global__ void __launch_bounds__(256)
    mvq3sm16_8(W w0, W w1, W w2, const u8* xq, const float2* xd, float* y0, float* y1, float* y2, u32 n_in, u32 n0, u32 n1, u32 n2,
             u32 ys0, u32 ys1, u32 ys2, u32 np, u64 qs, u64 ds, u32 nt) {
    q8_mma3<2>(w0, w1, w2, xq, xd, y0, y1, y2, n_in, n0, n1, n2, ys0, ys1, ys2, qs, ds, nt);
}
extern "C" __global__ void __launch_bounds__(256, 1)
    mvqsm32_8(W w, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 mode, u32 np, u64 qs, u64 ds, u32 nt) {
    q8_mma<4>(w, xq, xd, y, n_in, n_out, ys, mode, blockIdx.x, qs, ds, nt);
}
extern "C" __global__ void __launch_bounds__(256, 1)
    mvq3sm32_8(W w0, W w1, W w2, const u8* xq, const float2* xd, float* y0, float* y1, float* y2, u32 n_in, u32 n0, u32 n1, u32 n2,
             u32 ys0, u32 ys1, u32 ys2, u32 np, u64 qs, u64 ds, u32 nt) {
    q8_mma3<4>(w0, w1, w2, xq, xd, y0, y1, y2, n_in, n0, n1, n2, ys0, ys1, ys2, qs, ds, nt);
}
#endif
// Up to three matvecs over one x in one launch (`mvq3_K`: the q / k / v of a layer, one format):
// the grid's blocks are the three's `mvq_K` blocks in turn (n2 0: two), each block's sums its own
// launch's.
template <int K>
__device__ __forceinline__ void mvq3_body(const W& w0, const W& w1, const W& w2, const u8* xq, const float2* xd, float* y0, float* y1, float* y2,
                                          u32 n_in, u32 n0, u32 n1, u32 n2, u32 ys0, u32 ys1, u32 ys2) {
    u32 rpb = (blockDim.x >> 5) * MVQ_ROWS, b0 = (n0 + rpb - 1) / rpb, b1 = (n1 + rpb - 1) / rpb, b = blockIdx.x;
    if (b < b0)
        mvq_body<K, false>(w0, w0, xq, xd, y0, n_in, n0, ys0, 0, b);
    else if (b < b0 + b1)
        mvq_body<K, false>(w1, w1, xq, xd, y1, n_in, n1, ys1, 0, b - b0);
    else
        mvq_body<K, false>(w2, w2, xq, xd, y2, n_in, n2, ys2, 0, b - b0 - b1);
}
// The routed experts of the language models' plans (`cuda_decode.rs`, `Op::Experts` over GGUF
// weights): `tab` / `tab2` hold each expert's matrix, a token's `sel` its k expert ids (u32 bits)
// then their k weights; grid z is the token (rows `xs`, `as`, `ys`, `ss` floats apart), a warp per
// row. Pair (grid (rows / warps, k, tokens)): act[s][row] = act(gate_e x) * (up_e x), the up rows at
// `r2off` of the same matrix when tab2 is tab (SiLU, or tanh GELU with `gelu`). Sum (grid (rows,
// 1, tokens), a block per row, a warp per slot, at most MVXS_SLOTS): y[row] (+)= sum_s weight_s
// (down_e act[s]), the slots in order.
template <int K>
__device__ __forceinline__ void mvx_body(const W* tab, const W* tab2, const float* x, float* act, u32 inter, u32 h, u32 r2off, u32 gelu,
                                         const float* sel, u32 xs, u32 as, u32 ss) {
    u32 lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), s = blockIdx.y, t = blockIdx.z;
    if (row >= inter) return;
    const float* st = sel + (u64)t * ss;
    const float* xt = x + (u64)t * xs;
    u32 e = __float_as_uint(st[s]);
    const W w = tab[e], w2 = tab2[e];
    u32 r2 = row + r2off;
    float2 gu = rowdot2<K>(w, w2, w.q + (u64)row * w.rb, w2.q + (u64)r2 * w2.rb, w.s, w2.s, row, r2, xt, h / 32, lane);
    float g = gu.x * w.f, u = gu.y * w2.f;
    if (lane == 0) {
        // gelu 2: the raw gate then up outputs (2 inter per slot), for LoRA updates (`dxlora_act`).
        if (gelu == 2) {
            act[(u64)t * as + (u64)s * 2 * inter + row] = g;
            act[(u64)t * as + (u64)s * 2 * inter + inter + row] = u;
            return;
        }
        float a;
        if (gelu == 3) {
            // relu(gate)^2 (Nemotron-H's experts: the up product, of the same row, is not used).
            a = fmaxf(g, 0.f);
            u = a;
        } else if (gelu) {
            float c = 0.7978845608f * (g + 0.044715f * g * g * g);
            a = g / (1.0f + expf(-2.0f * c));
        } else {
            a = g / (1.0f + expf(-g));
        }
        act[(u64)t * as + (u64)s * inter + row] = a * u;
    }
}
// Most slots (routed experts a token) `mvxs_K` takes.
#define MVXS_SLOTS 32
template <int K>
__device__ __forceinline__ void mvxs_body(const W* tab, const float* act, float* y, u32 h, u32 inter, u32 k, u32 add, const float* sel, u32 as,
                                          u32 ys, u32 ss) {
    // A block per row, its warps taking the slots (warp w slots w, w + warps, ...: their row
    // products at once instead of one after the other), then one thread adding them in slot order
    // as a single warp did: the same sums bit for bit.
    __shared__ float part[MVXS_SLOTS];
    u32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5, row = blockIdx.x, t = blockIdx.z;
    if (row >= h) return;
    const float* st = sel + (u64)t * ss;
    const float* at = act + (u64)t * as;
    for (u32 s = warp; s < k; s += warps) {
        u32 e = __float_as_uint(st[s]);
        const W w = tab[e];
        float r = rowdot<K>(w, w.q + (u64)row * w.rb, w.s, row, at + (u64)s * inter, inter / 32, lane) * w.f;
        if (lane == 0) part[s] = r;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float acc = 0.f;
        for (u32 s = 0; s < k; s++) acc += st[k + s] * part[s];
        float* o = y + (u64)t * ys + row;
        *o = add ? *o + acc : acc;
    }
}
// The routed experts' int8 matvecs (`mvxq_K`, `mvxsq_K`: `mvx_K` / `mvxs_K` over x and the
// activations rounded to int8 per block of 32 by `dq8_x`, the formats' stored integers against
// them with dp4a, `MQ`), a lane per block of 32 and `sub` lanes a row (32, or the row's blocks
// rounded up to a power of two when fewer: `sub` rows of 512 values share a warp 2 to a warp).
// Each row's sums: the lanes' blocks in order, then a butterfly over the `sub` lanes, as every
// token's (multi-token steps take the same kernels, a grid row per token: the same bits).
// Pair (grid (rows / (4 warps x 32 / sub), k, tokens), 128 threads): x's rows `h` bytes apart in
// `xq`, their blocks' (d, d sum) in `xd`; act[s][row] as `mvx_K` writes it.
template <int K>
__device__ __forceinline__ float mq_rows(const u8* rp, u32 nb, u32 b0, u32 sub, const u8* xq, const float2* xd) {
    float a = 0.f;
    if constexpr (has_mq<K>()) {
#pragma unroll 2
        for (u32 b = b0; b < nb; b += sub) {
            int4 x0 = ((const int4*)xq)[2 * b], x1 = ((const int4*)xq)[2 * b + 1];
            const int xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            a += mvq_dot<K>(rp, b, xv, xd[b]);
        }
    }
    return a;
}
// `mq_rows` over a row rounded in `np` planes (`dq8_p`: plane p's bytes `qs` after plane p - 1's,
// its scales `ds` pairs after): a block of the weights loaded once and multiplied with each
// plane's block, a sum per plane, then the planes' sums added in their order.
template <int K>
__device__ __forceinline__ float mq_rows_p(const u8* rp, u32 nb, u32 b0, u32 sub, const u8* xq, const float2* xd, u32 np, u64 qs, u64 ds) {
    float a[MQ_PLANES];
#pragma unroll
    for (int p = 0; p < MQ_PLANES; p++) a[p] = 0.f;
    if constexpr (has_mq<K>()) {
#pragma unroll 2
        for (u32 b = b0; b < nb; b += sub) {
            MQ<K> q;
            q.load(rp, b);
#pragma unroll
            for (int p = 0; p < MQ_PLANES; p++) {
                if ((u32)p < np) {
                    const int4* xr = (const int4*)(xq + p * qs);
                    int4 x0 = xr[2 * b], x1 = xr[2 * b + 1];
                    const int xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                    a[p] += q.dot(xv, xd[p * ds + b]);
                }
            }
        }
    }
#pragma unroll
    for (int p = 1; p < MQ_PLANES; p++)
        if ((u32)p < np) a[0] += a[p];
    return a[0];
}
__device__ __forceinline__ float sub_sum(float v, u32 sub) {
    for (u32 o = sub >> 1; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// (np > 0: the rows in np planes, `mq_rows_p`.)
template <int K, bool TILED = false>
__device__ __forceinline__ void mvxq_body(const W* tab, const W* tab2, const u8* xq, const float2* xd, float* act, u32 inter, u32 h, u32 r2off,
                                          u32 gelu, const float* sel, u32 as, u32 ss, u32 sub, u32 np = 0, u64 qs = 0, u64 ds = 0) {
    u32 lane = threadIdx.x & 31, rpw = 32 / sub, s = blockIdx.y, t = blockIdx.z;
    // A tiled grid covers the same four blocks of output rows across
    // the tokens before going on to the next strip of rows. Sessions
    // choosing the same expert can then reuse those weights in L2.
    u32 bx = blockIdx.x;
    if constexpr (TILED) {
        t = blockIdx.x / 4;
        bx = blockIdx.z * 4 + blockIdx.x % 4;
    }
    u32 row = (bx * (blockDim.x >> 5) + (threadIdx.x >> 5)) * rpw + lane / sub, sl = lane % sub;
    u32 nb = h / 32;
    const float* st = sel + (u64)t * ss;
    u32 e = __float_as_uint(st[s]);
    const W w = tab[e], w2 = tab2[e];
    const u8* xr = xq + (u64)t * h;
    const float2* dr = xd + (u64)t * nb;
    float g = 0.f, u = 0.f;
    if (row < inter) {
        u32 r2 = row + r2off;
        if (np) {
            g = mq_rows_p<K>(w.q + (u64)row * w.rb, nb, sl, sub, xr, dr, np, qs, ds);
            u = mq_rows_p<K>(w2.q + (u64)r2 * w2.rb, nb, sl, sub, xr, dr, np, qs, ds);
        } else {
            g = mq_rows<K>(w.q + (u64)row * w.rb, nb, sl, sub, xr, dr);
            u = mq_rows<K>(w2.q + (u64)r2 * w2.rb, nb, sl, sub, xr, dr);
        }
    }
    g = sub_sum(g, sub) * w.f;
    u = sub_sum(u, sub) * w2.f;
    if (sl == 0 && row < inter) {
        if (gelu == 2) {
            act[(u64)t * as + (u64)s * 2 * inter + row] = g;
            act[(u64)t * as + (u64)s * 2 * inter + inter + row] = u;
            return;
        }
        float a;
        if (gelu == 3) {
            // relu(gate)^2 (Nemotron-H's experts: the up product, of the same row, is not used).
            a = fmaxf(g, 0.f);
            u = a;
        } else if (gelu) {
            float c = 0.7978845608f * (g + 0.044715f * g * g * g);
            a = g / (1.0f + expf(-2.0f * c));
        } else {
            a = g / (1.0f + expf(-g));
        }
        act[(u64)t * as + (u64)s * inter + row] = a * u;
    }
}
// Sum (grid (rows / (32 / sub), 1, tokens), a warp per slot): the k slots' activations, one row
// of k inter bytes a token at `aq` (blocks' scales at `ad`); y[row] (+)= sum_s weight_s (down_e
// act[s]), the slots added in order by one thread a row.
template <int K, bool STRIPS = false>
__device__ __forceinline__ void mvxsq_body(const W* tab, const u8* aq, const float2* ad, float* y, u32 h, u32 inter, u32 k, u32 add, const float* sel,
                                           u32 ys, u32 ss, u32 sub, u32 np = 0, u64 qs = 0, u64 ds = 0) {
    __shared__ float part[MVXS_SLOTS * 8];
    u32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5, rpw = 32 / sub, t = blockIdx.z;
    u32 r0 = blockIdx.x * rpw, ri = lane / sub, row = r0 + ri, sl = lane % sub, nb = inter / 32;
    if constexpr (STRIPS) {
        t = blockIdx.y;
        r0 = (blockIdx.z * gridDim.x + blockIdx.x) * rpw;
        row = r0 + ri;
    }
    const float* st = sel + (u64)t * ss;
    const u8* ar = aq + (u64)t * k * inter;
    const float2* dr = ad + (u64)t * k * nb;
    for (u32 s = warp; s < k; s += warps) {
        u32 e = __float_as_uint(st[s]);
        const W w = tab[e];
        float r = row >= h ? 0.f
                  : np ? mq_rows_p<K>(w.q + (u64)row * w.rb, nb, sl, sub, ar + (u64)s * inter, dr + (u64)s * nb, np, qs, ds)
                       : mq_rows<K>(w.q + (u64)row * w.rb, nb, sl, sub, ar + (u64)s * inter, dr + (u64)s * nb);
        r = sub_sum(r, sub) * w.f;
        if (sl == 0) part[s * rpw + ri] = r;
    }
    __syncthreads();
    if (threadIdx.x < rpw && r0 + threadIdx.x < h) {
        float acc = 0.f;
        for (u32 s = 0; s < k; s++) acc += st[k + s] * part[s * rpw + threadIdx.x];
        float* o = y + (u64)t * ys + r0 + threadIdx.x;
        *o = add ? *o + acc : acc;
    }
}
#if __CUDA_ARCH__ == 1210 && defined(HAS_13)
// Single-plane Q5_K down projections of eight routed experts. A
// block covers all eight slots, two 512-column rows per warp.
extern "C" __global__ void __launch_bounds__(256, 4)
    mvxsqt8(const W* tab, const u8* aq, const float2* ad, float* y, u32 h, u32 inter, u32 k, u32 add, const float* sel,
            u32 ys, u32 ss, u32 sub) {
    mvxsq_body<K_Q5_K, true>(tab, aq, ad, y, 2048, 512, 8, add, sel, ys, ss, 16);
}
#endif
#if __CUDA_ARCH__ == 1210 && (defined(HAS_12) || defined(HAS_14))
// MiniCPM5's single-plane experts. The gate and up matrices share
// the same four-block strip layout as the three-plane pairs. Each
// down warp takes two of the 16 slots, in the ordinary kernel's order.
#ifdef HAS_12
extern "C" __global__ void __launch_bounds__(128, 4)
    mvxqt(const W* tab, const W* tab2, const u8* xq, const float2* xd, float* act, u32 inter, u32 h, u32 r2off, u32 gelu, const float* sel,
           u32 as, u32 ss, u32 sub) {
    mvxq_body<K_Q4_K, true>(tab, tab2, xq, xd, act, inter, h, r2off, gelu, sel, as, ss, 32);
}
#endif
extern "C" __global__ void __launch_bounds__(256, 2)
    mvxsqt(const W* tab, const u8* aq, const float2* ad, float* y, u32 h, u32 inter, u32 k, u32 add, const float* sel,
            u32 ys, u32 ss, u32 sub) {
#ifdef HAS_12
    constexpr int K = K_Q4_K;
#else
    constexpr int K = K_Q6_K;
#endif
    mvxsq_body<K, true>(tab, aq, ad, y, 2048, 512, 16, add, sel, ys, ss, 16);
}
#endif
// Tests (`cuda::tests::ggml_int8_blocks_match_dequantization`): block b's 32 integers as `MQ<K>`
// loads them at q[32 b ..] and its two scales per 16 (what multiplies each integer: d s0 or d s1;
// 0 for the formats `MQ` does not take) at sc[2 b ..].
template <int K>
__device__ __forceinline__ void mq_dump_body(const u8* rp, u32 nb, int* q, float* sc) {
    for (u32 b = threadIdx.x; b < nb; b += 32) {
        if constexpr (has_mq<K>() && K != K_Q4_K && K != K_Q5_K && K != K_Q2_K) {
            MQ<K> m;
            m.load(rp, b);
#pragma unroll
            for (int j = 0; j < 8; j++)
#pragma unroll
                for (int i = 0; i < 4; i++) q[32 * b + 4 * j + i] = (int)(signed char)(u8)((u32)m.w[j] >> (8 * i));
            float s0 = K == K_Q8_0 || K == K_IQ4_NL || K == K_Q4_0 || K == K_NVFP4 ? m.d : m.d * (float)m.s0;
            sc[2 * b] = s0;
            sc[2 * b + 1] = K == K_NVFP4 ? m.m : mq16<K>() ? m.d * (float)m.s1 : s0;
        } else {
            sc[2 * b] = sc[2 * b + 1] = 0.f;
        }
    }
}
// The gate / up pairs of a multi-token step's routed experts grouped by expert (`mvxg_K`, grid as
// `mvx_K`'s): the step's tokens in windows of MVXG; in a window, the first token that chose an
// expert unpacks each of its rows once for every token of the window that chose it, the others'
// blocks return. Each token's sums are made as `mvx_K` makes them (the same loops per token, the
// same values bit for bit).
#define MVXG 8
// The window's choices of expert e, found by the warp at once (k at most 16): false when a token
// of the window before `t` chose it (that token's block takes this one's rows), else each window
// position's slot of e (k: none; only tokens from t on).
__device__ __forceinline__ bool mvxg_group(const float* sel, u32 ss, u32 k, u32 e, u32 w0, u32 t, u32 w1, u32 lane, u32* slot) {
    u32 n = (w1 - w0) * k, bits[4];
#pragma unroll
    for (int q = 0; q < 4; q++) {
        u32 idx = 32 * q + lane;
        bool m = idx < n && __float_as_uint(sel[(u64)(w0 + idx / k) * ss + idx % k]) == e;
        bits[q] = __ballot_sync(0xffffffffu, m);
    }
    // The bits of window entries [a, a + k).
    auto at = [&](u32 a) -> u32 {
        u32 q = a >> 5, o = a & 31;
        u64 v = (u64)bits[q & 3] | (q + 1 < 4 ? (u64)bits[(q + 1) & 3] << 32 : 0ull);
        return (u32)(v >> o) & ((1u << k) - 1u);
    };
    for (u32 g = 0; g < t - w0; g++)
        if (at(g * k)) return false;
#pragma unroll
    for (int g = 0; g < MVXG; g++) {
        u32 m = (w0 + g >= t && w0 + g < w1) ? at(g * k) : 0u;
        slot[g] = m ? __ffs(m) - 1 : k;
    }
    return true;
}
template <int K>
__device__ __forceinline__ void mvxg_body(const W* tab, const W* tab2, const float* x, float* act, u32 inter, u32 h, u32 r2off, u32 gelu,
                                          const float* sel, u32 xs, u32 as, u32 ss, u32 k, u32 nt) {
    u32 lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), s = blockIdx.y, t = blockIdx.z;
    if (row >= inter) return;
    u32 w0 = t - t % MVXG, w1 = min(w0 + MVXG, nt);
    u32 e = __float_as_uint(sel[(u64)t * ss + s]);
    u32 slot[MVXG];
    if (!mvxg_group(sel, ss, k, e, w0, t, w1, lane, slot)) return;
    const W w = tab[e], w2 = tab2[e];
    u32 r2 = row + r2off, nb = h / 32;
    const u8 *ra = w.q + (u64)row * w.rb, *rb2 = w2.q + (u64)r2 * w2.rb;
    // (Each row scaled by its own matrix's blocks: the up rows are `w2`'s.)
    const float *sc = w.s, *sc2 = w2.s;
    float a1[MVXG], a2[MVXG];
#pragma unroll
    for (int g = 0; g < MVXG; g++) a1[g] = a2[g] = 0.f;
    // `rowdot2`'s loops, each token's x against the rows' values unpacked once.
    u32 j = lane & 7, b = lane >> 3;
    for (; b + 4 < nb; b += 8) {
        float4 v[4];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            v[2 * i] = dq<K>(ra, b + 4 * i, j);
            v[2 * i + 1] = dq<K>(rb2, b + 4 * i, j);
        }
#pragma unroll
        for (int g = 0; g < MVXG; g++) {
            if (slot[g] >= k) continue;
            const float* xt = x + (u64)(w0 + g) * xs;
            float4 xv[2];
#pragma unroll
            for (int i = 0; i < 2; i++) xv[i] = *(const float4*)(xt + 32 * (b + 4 * i) + 4 * j);
#pragma unroll
            for (int i = 0; i < 2; i++) {
                float p1 = v[2 * i].x * xv[i].x + v[2 * i].y * xv[i].y + v[2 * i].z * xv[i].z + v[2 * i].w * xv[i].w;
                float p2 = v[2 * i + 1].x * xv[i].x + v[2 * i + 1].y * xv[i].y + v[2 * i + 1].z * xv[i].z + v[2 * i + 1].w * xv[i].w;
                if constexpr (BLOCK_SCALED(K)) {
                    p1 *= BSC(sc, (row / w.sr) * w.ncb + (32 * (b + 4 * i)) / w.sc);
                    p2 *= BSC(sc2, (r2 / w2.sr) * w2.ncb + (32 * (b + 4 * i)) / w2.sc);
                }
                a1[g] += p1;
                a2[g] += p2;
            }
        }
    }
    for (; b < nb; b += 4) {
        float4 v1 = dq<K>(ra, b, j), v2 = dq<K>(rb2, b, j);
#pragma unroll
        for (int g = 0; g < MVXG; g++) {
            if (slot[g] >= k) continue;
            float4 xv = *(const float4*)(x + (u64)(w0 + g) * xs + 32 * b + 4 * j);
            float p1 = v1.x * xv.x + v1.y * xv.y + v1.z * xv.z + v1.w * xv.w;
            float p2 = v2.x * xv.x + v2.y * xv.y + v2.z * xv.z + v2.w * xv.w;
            if constexpr (BLOCK_SCALED(K)) {
                p1 *= BSC(sc, (row / w.sr) * w.ncb + (32 * b) / w.sc);
                p2 *= BSC(sc2, (r2 / w2.sr) * w2.ncb + (32 * b) / w2.sc);
            }
            a1[g] += p1;
            a2[g] += p2;
        }
    }
#pragma unroll
    for (int g = 0; g < MVXG; g++) {
        if (slot[g] >= k) continue;
        float gg = warp_sum(a1[g]) * w.f, u = warp_sum(a2[g]) * w2.f;
        if (lane == 0) {
            if (gelu == 2) {
                act[(u64)(w0 + g) * as + (u64)slot[g] * 2 * inter + row] = gg;
                act[(u64)(w0 + g) * as + (u64)slot[g] * 2 * inter + inter + row] = u;
                continue;
            }
            float a;
            if (gelu == 3) {
                a = fmaxf(gg, 0.f);
                u = a;
            } else if (gelu) {
                float c = 0.7978845608f * (gg + 0.044715f * gg * gg * gg);
                a = gg / (1.0f + expf(-2.0f * c));
            } else {
                a = gg / (1.0f + expf(-gg));
            }
            act[(u64)(w0 + g) * as + (u64)slot[g] * inter + row] = a * u;
        }
    }
}
// x's rows (n floats, xs apart; grid (blocks, rows), a warp per block of 32) rounded to int8 for
// `mvq_K`: rows of n bytes at xq, per block (d, d sum q) at xd (rows of n / 32).
extern "C" __global__ void __launch_bounds__(256) dq8_x(const float* x, u32 n, u32 xs, u8* xq, float2* xd) {
    PDL_GO();
    PDL_WAIT();
    const float* r = x + (u64)blockIdx.y * xs;
    u32 lane = threadIdx.x & 31, nb = n / 32;
    u32 b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= nb) return;
    q8_round32(r[32 * b + lane], lane, xq + (u64)blockIdx.y * n + 32 * b, xd + (u64)blockIdx.y * nb + b);
}

template <int K>
__device__ __forceinline__ void gemmi_any(const W& w, const GemmP& p) {
    if constexpr (int_ok<K>())
        gemmi_body<K>(w, p);
    else
        gemm_body<K, true>(w, p);
}
// (The formats with integers only: the plans take the others' experts token by token.)
template <int K>
__device__ __forceinline__ void gemmix_any(const W* tab, const GemmP& p, const u32* list, const u32* tiles, u32 adiv) {
    if constexpr (int_ok<K>()) gemmi_body<K, true>(tab[0], p, tab, list, tiles, adiv);
}

#endif // ROWS_ONLY

// `GGML_ONLY` (the language models' decode and prefill plans, `cuda_decode.rs`): only the matvec
// and the GEMMs of the kinds asked for.
#ifdef GGML_ONLY
// One product of a launch over matrices read where the host has them (`Backend::matvec_packed`,
// `Backend::matvec_inplace`): `nt` rows of x (`n_in` floats apart) against one matrix into rows
// of y (`n_out` apart) for the sweeps `mvj_*`, one row of each for `mvjr_K`.
struct PkJob {
    W w;
    const float* x;
    float* y;
    u64 nt;
};
// Target three 256-thread blocks per SM for the GB10's packed MXFP4
// expert sweep. With NVRTC 13 this reduced the measured time per job
// even at the same register count. Other formats keep their own limit.
#if PACKED_MXFP4 && __CUDA_ARCH__ == 1210
#define MVJ_BOUNDS __launch_bounds__(256, 3)
// Only for complete blocks of 32 outputs and groups of 128 inputs.
// The host keeps the two-row kernel for individual decode steps.
template <bool WIDE>
__device__ __forceinline__ void packed_jobs(const PkJob* jobs, u32 n_in, u32 n_out) {
    PkJob j = jobs[blockIdx.y];
    __builtin_assume(__isGlobal(j.x));
    __builtin_assume(__isGlobal(j.y));
    W w = wglob(j.w);
    if constexpr (WIDE) {
        if (j.nt == 16) {
            packed_rows<16, 4>(w, j.x, j.y, n_in, n_out, 16);
            return;
        }
        // Keep the first eight and the tail together. Only stage and
        // store the rows that exist in the second group.
        if (j.nt > 8 && j.nt < 16) {
            packed_rows<16, 4>(w, j.x, j.y, n_in, n_out, (u32)j.nt);
            return;
        }
    }
    if (j.nt == 8) packed_rows<8, 4>(w, j.x, j.y, n_in, n_out, 8);
    else if (j.nt <= 4) packed_rows<4, 4>(w, j.x, j.y, n_in, n_out, (u32)j.nt);
    else packed_rows<8, 4>(w, j.x, j.y, n_in, n_out, (u32)j.nt);
}
extern "C" __global__ void MVJ_BOUNDS mvj4_201(const PkJob* jobs, u32 n_in, u32 n_out) {
    packed_jobs<false>(jobs, n_in, n_out);
}
// For a batch with many groups of 9 to 16 tokens, allow two
// blocks per SM so a thread can keep 64 accumulators. Keep the last
// short group adjacent to each expert's full groups for reuse in L2.
extern "C" __global__ void __launch_bounds__(256, 2) mvj4t16_201(const PkJob* jobs, u32 n_in, u32 n_out) {
    packed_jobs<true>(jobs, n_in, n_out);
}
#else
#define MVJ_BOUNDS __launch_bounds__(256)
#endif
// `mvj_K`: grid row y is `jobs[y]` as `mvft_K` takes it (each row its one-row launch's bits);
// `mvjr_K`: grid row y is `jobs[y]`'s one row as `mv_K` takes it (the formats without the
// sweep: a job of several rows is an entry a row). Several small products (a mixture's routed
// experts for a step, each a few hundred microseconds of weights) in one launch, where a
// launch each costs as much as the product.
#define ROW_KERNELS(K)                                                                                                                     \
    extern "C" __global__ void MVJ_BOUNDS mvj_##K(const PkJob* jobs, u32 n_in, u32 n_out) {                                                \
        PkJob j = jobs[blockIdx.y];                                                                                                        \
        __builtin_assume(__isGlobal(j.x));                                                                                                 \
        __builtin_assume(__isGlobal(j.y));                                                                                                 \
        mvft_body<K>(wglob(j.w), j.x, j.y, n_in, n_out, n_in, n_out, 0, (u32)j.nt);                                                        \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) mvjr_##K(const PkJob* jobs, u32 n_in, u32 n_out) {                                   \
        PkJob j = jobs[blockIdx.y];                                                                                                        \
        __builtin_assume(__isGlobal(j.x));                                                                                                 \
        __builtin_assume(__isGlobal(j.y));                                                                                                 \
        /* (`mv_K` finds its row of x and y by the grid row times the strides: none here.) */                                             \
        mv_body<K>(wglob(j.w), j.x, j.y, n_in, n_out, 0, 0, 0);                                                                            \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) mv_##K(W w, const float* x, float* y, u32 n_in, u32 n_out, u32 xs, u32 ys, u32 mode) { \
        mv_body<K>(w, x, y, n_in, n_out, xs, ys, mode);                                                                                    \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) mvp_##K(W w, W w2, const float* x, float* y, u32 n_in, u32 n_out, u32 xs, u32 ys, u32 gelu) { \
        mvp_body<K>(w, w2, x, y, n_in, n_out, xs, ys, gelu);                                                                               \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                                      \
        mvft_##K(W w, const float* x, float* y, u32 n_in, u32 n_out, u32 xs, u32 ys, u32 mode, u32 nt) {                                   \
        mvft_body<K>(w, x, y, n_in, n_out, xs, ys, mode, nt);                                                                              \
    }
#ifdef ROWS_ONLY
#define KERNELS(K) ROW_KERNELS(K)
#else
#define KERNELS(K)                                                                                                                         \
    ROW_KERNELS(K)                                                                                                                        \
    extern "C" __global__ void __launch_bounds__(256)                                                                                      \
        mvpft_##K(W w, W w2, const float* x, float* y, u32 n_in, u32 n_out, u32 xs, u32 ys, u32 gelu, u32 nt) {                            \
        mvpft_body<K>(w, w2, x, y, n_in, n_out, xs, ys, gelu, nt);                                                                         \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(128) gemm_##K(W w, GemmP p) { gemm_body<K, false>(w, p); }                  \
    extern "C" __global__ void __launch_bounds__(128) gemmi_##K(W w, GemmP p) { gemmi_any<K>(w, p); }                         \
    extern "C" __global__ void __launch_bounds__(128) gemmix_##K(const W* tab, GemmP p, const u32* list, const u32* tiles, u32 adiv) { \
        gemmix_any<K>(tab, p, list, tiles, adiv);                                                                              \
    }                                                                                                                          \
    extern "C" __global__ void __launch_bounds__(256, 2) gemmh_##K(W w, GemmH p) { gemmh_body<K, 128, 128>(w, p); }                 \
    extern "C" __global__ void __launch_bounds__(256, 3) gemmhm_##K(W w, GemmH p) { gemmh_body<K, 64, 128>(w, p); }                 \
    extern "C" __global__ void __launch_bounds__(256, 3) gemmhx_##K(const W* tab, GemmH p, const u32* list, const u32* tiles, u32 adiv) { \
        gemmhx_body<K, 64, 128>(tab, p, list, tiles, adiv);                                                                         \
    }                                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 3)                                                                               \
        gemmhxa_##K(const W* tab, GemmH p, const u32* list, const u32* tiles, u32 adiv, const float* ers, u32 ek) {                    \
        gemmhxa_body<K, 64, 128>(tab, p, list, tiles, adiv, ers, ek);                                                                  \
    }                                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 2) gemmhx2_##K(const W* tab, GemmH p, const u32* list, const u32* tiles, u32 adiv) { \
        gemmhx_body<K, 128, 128>(tab, p, list, tiles, adiv);                                                                        \
    }                                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                                               \
        gemmhxa2_##K(const W* tab, GemmH p, const u32* list, const u32* tiles, u32 adiv, const float* ers, u32 ek) {                   \
        gemmhxa_body<K, 128, 128>(tab, p, list, tiles, adiv, ers, ek);                                                                 \
    }                                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 3) gemmhs_##K(W w, GemmH p) { gemmh_body<K, 64, 64>(w, p); }                 \
    extern "C" __global__ void __launch_bounds__(256, 2) gemmhk_##K(W w, GemmH p, float* fix) { gemmhk_body<K, 128, 256>(w, p, fix); } \
    extern "C" __global__ void __launch_bounds__(256, 1) gemmhk2_##K(W w, GemmH p, float* fix) { gemmhk_body<K, 256, 256>(w, p, fix); } \
    extern "C" __global__ void __launch_bounds__(256, 1) gemmhk5_##K(W w, GemmH p, float* fix) { gemmhk_body<K, 512, 256, 64>(w, p, fix); } \
    extern "C" __global__ void __launch_bounds__(256)                                                                                      \
        mvq_##K(W w, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 mode) {                                  \
        mvq_body<K, false>(w, w, xq, xd, y, n_in, n_out, ys, mode, blockIdx.x);                                                            \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                                      \
        mvqp_##K(W w, W w2, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 gelu) {                           \
        mvq_body<K, true>(w, w2, xq, xd, y, n_in, n_out, ys, gelu, blockIdx.x);                                                            \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) mvqpq_##K(W w, W w2, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out,   \
                                                                u32 ys, u32 gelu, u8* oq, float2* od) {                                    \
        mvq_body<K, true, 4, true>(w, w2, xq, xd, y, n_in, n_out, ys, gelu, blockIdx.x, oq, od);                                           \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) mvq3_##K(W w0, W w1, W w2, const u8* xq, const float2* xd, float* y0, float* y1,      \
                                                               float* y2, u32 n_in, u32 n0, u32 n1, u32 n2, u32 ys0, u32 ys1, u32 ys2) {   \
        mvq3_body<K>(w0, w1, w2, xq, xd, y0, y1, y2, n_in, n0, n1, n2, ys0, ys1, ys2);                                                   \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                                      \
        mvqt_##K(W w, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 mode, u32 nt) {                         \
        mvqt_body<K, false>(w, w, xq, xd, y, n_in, n_out, ys, mode, blockIdx.x, nt);                                                       \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                                      \
        mvqpt_##K(W w, W w2, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 gelu, u32 nt) {                  \
        mvqt_body<K, true>(w, w2, xq, xd, y, n_in, n_out, ys, gelu, blockIdx.x, nt);                                                       \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) mvq3t_##K(W w0, W w1, W w2, const u8* xq, const float2* xd, float* y0, float* y1,     \
                                                                float* y2, u32 n_in, u32 n0, u32 n1, u32 n2, u32 ys0, u32 ys1, u32 ys2,   \
                                                                u32 nt) {                                                                 \
        mvq3t_body<K>(w0, w1, w2, xq, xd, y0, y1, y2, n_in, n0, n1, n2, ys0, ys1, ys2, nt);                                              \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                                      \
        mvqs_##K(W w, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 mode, u32 np, u64 qs, u64 ds, u32 nt) {  \
        mvqt_body<K, false, true, 1>(w, w, xq, xd, y, n_in, n_out, ys, mode, blockIdx.x, nt, np, qs, ds);                                    \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                                      \
        mvqps_##K(W w, W w2, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 gelu, u32 np, u64 qs, u64 ds,     \
                  u32 nt) {                                                                                                                \
        mvqt_body<K, true, true, 1>(w, w2, xq, xd, y, n_in, n_out, ys, gelu, blockIdx.x, nt, np, qs, ds);                                    \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) mvq3s_##K(W w0, W w1, W w2, const u8* xq, const float2* xd, float* y0, float* y1,     \
                                                                float* y2, u32 n_in, u32 n0, u32 n1, u32 n2, u32 ys0, u32 ys1, u32 ys2,   \
                                                                u32 np, u64 qs, u64 ds, u32 nt) {                                         \
        mvq3t_body<K, true, 1>(w0, w1, w2, xq, xd, y0, y1, y2, n_in, n0, n1, n2, ys0, ys1, ys2, nt, np, qs, ds);                            \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                                      \
        mvqst_##K(W w, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 mode, u32 np, u64 qs, u64 ds, u32 nt) {  \
        mvqt_body<K, false, true>(w, w, xq, xd, y, n_in, n_out, ys, mode, blockIdx.x, nt, np, qs, ds);                                    \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                                      \
        mvqpst_##K(W w, W w2, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 gelu, u32 np, u64 qs, u64 ds,     \
                  u32 nt) {                                                                                                                \
        mvqt_body<K, true, true>(w, w2, xq, xd, y, n_in, n_out, ys, gelu, blockIdx.x, nt, np, qs, ds);                                    \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) mvq3st_##K(W w0, W w1, W w2, const u8* xq, const float2* xd, float* y0, float* y1,     \
                                                                float* y2, u32 n_in, u32 n0, u32 n1, u32 n2, u32 ys0, u32 ys1, u32 ys2,   \
                                                                u32 np, u64 qs, u64 ds, u32 nt) {                                         \
        mvq3t_body<K, true>(w0, w1, w2, xq, xd, y0, y1, y2, n_in, n0, n1, n2, ys0, ys1, ys2, nt, np, qs, ds);                            \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(128) mvxqp_##K(const W* tab, const W* tab2, const u8* xq, const float2* xd, float* act,  \
                                                                u32 inter, u32 h, u32 r2off, u32 gelu, const float* sel, u32 as, u32 ss,  \
                                                                u32 sub, u32 np, u64 qs, u64 ds) {                                        \
        mvxq_body<K>(tab, tab2, xq, xd, act, inter, h, r2off, gelu, sel, as, ss, sub, np, qs, ds);                                       \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) mvxsqp_##K(const W* tab, const u8* aq, const float2* ad, float* y, u32 h, u32 inter, \
                                                                 u32 k, u32 add, const float* sel, u32 ys, u32 ss, u32 sub, u32 np,       \
                                                                 u64 qs, u64 ds) {                                                        \
        mvxsq_body<K>(tab, aq, ad, y, h, inter, k, add, sel, ys, ss, sub, np, qs, ds);                                                   \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) mvx_##K(const W* tab, const W* tab2, const float* x, float* act, u32 inter, u32 h,     \
                                                              u32 r2off, u32 gelu, const float* sel, u32 xs, u32 as, u32 ss) {            \
        mvx_body<K>(tab, tab2, x, act, inter, h, r2off, gelu, sel, xs, as, ss);                                                          \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) mvxs_##K(const W* tab, const float* act, float* y, u32 h, u32 inter, u32 k, u32 add,  \
                                                               const float* sel, u32 as, u32 ys, u32 ss) {                                \
        mvxs_body<K>(tab, act, y, h, inter, k, add, sel, as, ys, ss);                                                                    \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(128) mvxg_##K(const W* tab, const W* tab2, const float* x, float* act, u32 inter, u32 h,    \
                                                               u32 r2off, u32 gelu, const float* sel, u32 xs, u32 as, u32 ss, u32 k,      \
                                                               u32 nt) {                                                                  \
        mvxg_body<K>(tab, tab2, x, act, inter, h, r2off, gelu, sel, xs, as, ss, k, nt);                                                  \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(128) mvxq_##K(const W* tab, const W* tab2, const u8* xq, const float2* xd, float* act,   \
                                                               u32 inter, u32 h, u32 r2off, u32 gelu, const float* sel, u32 as, u32 ss,   \
                                                               u32 sub) {                                                                 \
        mvxq_body<K>(tab, tab2, xq, xd, act, inter, h, r2off, gelu, sel, as, ss, sub);                                                   \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) mvxsq_##K(const W* tab, const u8* aq, const float2* ad, float* y, u32 h, u32 inter,  \
                                                                u32 k, u32 add, const float* sel, u32 ys, u32 ss, u32 sub) {              \
        mvxsq_body<K>(tab, aq, ad, y, h, inter, k, add, sel, ys, ss, sub);                                                               \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(32) mq_dump_##K(const u8* rp, u32 nb, int* q, float* sc) {                               \
        mq_dump_body<K>(rp, nb, q, sc);                                                                                                  \
    }
// The stream-K GEMM's second pass (grid (blocks of `gemmhk`, bm bn / 1024), `fix` as its, bm x bn
// its tile): a block whose share ends inside a tile it began adds, to 1024 outputs of the tile
// (blockIdx.y), the parts of it that the next blocks took, summed in their order.
extern "C" __global__ void __launch_bounds__(256) gemmhk_fix(GemmH p, const float* fix, u32 bm, u32 bn) {
    u32 g = blockIdx.x, G = gridDim.x, nb = p.n_in / 32;
    // All three tile shapes have power-of-two dimensions.
    u32 mb = __ffs(bm) - 1, lb = __ffs(bn) - 1, ntm = (p.rows + bm - 1) >> mb;
    u64 tiles = (u64)((p.n_out + bn - 1) >> lb) * ntm;
    // hk_range ends at step floor(tiles * (g + 1) * nb / G).
    // Relative to the start of tile split/G this is floor(rem * nb / G).
    // Keep g only if it took at least one step there and its own range
    // began at or before step zero of that tile.
    u64 split = tiles * (g + 1), rem = split % G;
    if (rem * nb < G || (rem > tiles && (rem - tiles) * nb >= G)) return;
    u32 tile = (u32)(split / G); // same tile index as gemmhk_body
    u32 m0 = (tile % ntm) * bm, n0 = (tile / ntm) * bn;
    u32 i = blockIdx.y * 1024 + 4 * threadIdx.x; // 4 outputs of a row
    u32 rr = m0 + (i >> lb), cc = n0 + (i & (bn - 1));
    if (rr >= p.rows || cc >= p.n_out) return;
    float* o = p.y + (u64)rr * p.ys + cc;
    bool full = ((u64)o & 15) == 0 && cc + 3 < p.n_out;
    float4 a;
    if (full) a = *(const float4*)o;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    // Block h starts in this tile while its offset is less than G.
    // Only a grid with more blocks than steps can have empty ranges.
    for (u32 h = g + 1; h < G && rem < G; h++, rem += tiles) {
        if (tiles * nb < G && (rem + tiles) * nb / G == rem * nb / G) continue;
        float4 f = *(const float4*)(fix + (u64)h * bm * bn + i);
        sum.x += f.x;
        sum.y += f.y;
        sum.z += f.z;
        sum.w += f.w;
    }
    if (full) {
        a.x += sum.x;
        a.y += sum.y;
        a.z += sum.z;
        a.w += sum.w;
        *(float4*)o = a;
        return;
    }
    const float v[4] = {sum.x, sum.y, sum.z, sum.w};
#pragma unroll
    for (int e = 0; e < 4; e++)
        if (cc + e < p.n_out) o[e] += v[e];
}
#endif // ROWS_ONLY
#else
#define KERNELS(K)                                                                                                                         \
    extern "C" __global__ void __launch_bounds__(128) mv_##K(W w, const float* x, float* y, u32 n_in, u32 n_out, u32 xs, u32 ys, u32 mode) { \
        mv_body<K>(w, x, y, n_in, n_out, xs, ys, mode);                                                                                    \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                                      \
        moe_gu_##K(W w, const int* ids, const float* x, float* mid, u32 n_in, u32 mi, u32 k, u32 xs, u32 inter, float beta, float lbeta) { \
        moe_gu_body<K>(w, ids, x, mid, n_in, mi, k, xs, inter, beta, lbeta);                                                               \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                                      \
        moe_dn_##K(W w, const int* ids, const float* wts, const float* mid, float* y, u32 h, u32 mi, u32 k, u32 ys) {                      \
        moe_dn_body<K>(w, ids, wts, mid, y, h, mi, k, ys);                                                                                 \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(128) gemm_##K(W w, GemmP p) { gemm_body<K, false>(w, p); }                  \
    extern "C" __global__ void __launch_bounds__(128) gemmi_##K(W w, GemmP p) { gemmi_any<K>(w, p); }                         \
    extern "C" __global__ void __launch_bounds__(256) mvm_##K(MvJobs p) { mvm_body<K>(p); }                                  \
    extern "C" __global__ void __launch_bounds__(128)                                                                                      \
        mvt_##K(W w, const float* x, float* y, u32 n_in, u32 n_out, u32 xs, u32 ys, u32 mode, u32 nt) {                                    \
        mvt_body<K>(w, x, y, n_in, n_out, xs, ys, mode, nt);                                                                               \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) mvmt_##K(MvJobs p, u32 nt) { mvmt_body<K>(p, nt); }                                 \
    extern "C" __global__ void __launch_bounds__(256) moe_gut_##K(W w, const int* ids, const float* x, float* mid, u32 n_in, u32 mi, u32 k, \
                                                                  u32 xs, u32 inter, float beta, float lbeta, u32 nt) {                    \
        moe_gut_body<K>(w, ids, x, mid, n_in, mi, k, xs, inter, beta, lbeta, nt);                                                          \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                                      \
        moe_dnt_##K(W w, const int* ids, const float* mid, float* d, u32 h, u32 mi, u32 k, u32 nt) {                                       \
        moe_dnt_body<K>(w, ids, mid, d, h, mi, k, nt);                                                                                     \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                                      \
        gate_down_##K(W w, const float* x, const float* m, float* d, u32 h, u32 r, float eps) {                                            \
        gate_down_body<K>(w, x, m, d, h, r, eps);                                                                                          \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                                      \
        gate_down_t_##K(W w, const float* x, const float* m, float* d, u32 h, u32 r, float eps) {                                          \
        gate_down_t_body<K>(w, x, m, d, h, r, eps);                                                                                        \
    }                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                                      \
        gate_out_##K(W wf, W wg, const float* d, const float* x, const float* m, float* out, u32 h, u32 r) {                               \
        gate_out_body<K>(wf, wg, d, x, m, out, h, r);                                                                                      \
    }

#endif

#if __CUDA_ARCH__ == 1210 && defined(GGML_ONLY) && !defined(ROWS_ONLY)
// Qwen4's three-plane gate/up pairs. Four blocks of four output rows
// per strip, one warp per row. Fixing the shape pays on most formats.
// For the smaller IQs cap registers for eight resident blocks.
#define GB10_PAIR(K, FIXED, BLOCKS) \
extern "C" __global__ void __launch_bounds__(128, BLOCKS) \
    mvxqpt_##K(const W* tab, const W* tab2, const u8* xq, const float2* xd, float* act, u32 inter, u32 h, u32 r2off, \
               u32 gelu, const float* sel, u32 as, u32 ss, u32 sub, u32 np, u64 qs, u64 ds) { \
    mvxq_body<K, true>(tab, tab2, xq, xd, act, FIXED ? 512 : inter, FIXED ? 2048 : h, r2off, gelu, sel, as, ss, 32, \
                       FIXED ? 3 : np, qs, ds); \
}
// Each half warp takes one 512-column down row of one expert. A block
// covers eight slots. Five resident blocks leave 48 registers per thread.
#define GB10_DOWN(K) \
extern "C" __global__ void __launch_bounds__(256, 5) \
    mvxsqpt_##K(const W* tab, const u8* aq, const float2* ad, float* y, u32 h, u32 inter, u32 k, u32 add, const float* sel, \
                u32 ys, u32 ss, u32 sub, u32 np, u64 qs, u64 ds) { \
    mvxsq_body<K, true>(tab, aq, ad, y, 2048, 512, 8, add, sel, ys, ss, 16, 3, qs, ds); \
}
// GB10, one plane. Keep the format's normal rows per warp and
// one-token reduction order while sharing each weight across 16 sessions.
#define WIDE_SINGLE_BOUNDS(K, ...) \
extern "C" __global__ void __launch_bounds__(__VA_ARGS__) \
    mvqt16_##K(W w, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 mode, u32 nt) { \
    mvqt_body<K, false, false, 16>(w, w, xq, xd, y, n_in, n_out, ys, mode, blockIdx.x, nt); \
} \
extern "C" __global__ void __launch_bounds__(256) \
    mvqpt16_##K(W w, W w2, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 gelu, u32 nt) { \
    mvqt_body<K, true, false, 16>(w, w2, xq, xd, y, n_in, n_out, ys, gelu, blockIdx.x, nt); \
} \
extern "C" __global__ void __launch_bounds__(256) \
    mvq3t16_##K(W w0, W w1, W w2, const u8* xq, const float2* xd, float* y0, float* y1, float* y2, \
               u32 n_in, u32 n0, u32 n1, u32 n2, u32 ys0, u32 ys1, u32 ys2, u32 nt) { \
    mvq3t_body<K, false, 16>(w0, w1, w2, xq, xd, y0, y1, y2, n_in, n0, n1, n2, ys0, ys1, ys2, nt); \
}
#else
#define GB10_PAIR(K, FIXED, BLOCKS)
#define GB10_DOWN(K)
#define WIDE_SINGLE_BOUNDS(K, ...)
#endif
#define WIDE_SINGLE_PLANE(K) WIDE_SINGLE_BOUNDS(K, 256)

#ifdef HAS_0
KERNELS(0)
#endif
#ifdef HAS_1
KERNELS(1)
#endif
#ifdef HAS_2
KERNELS(2)
WIDE_SINGLE_PLANE(2)
#endif
#ifdef HAS_3
KERNELS(3)
#endif
#ifdef HAS_6
KERNELS(6)
#endif
#ifdef HAS_7
KERNELS(7)
#endif
#ifdef HAS_8
KERNELS(8)
WIDE_SINGLE_PLANE(8)
#endif
#ifdef HAS_10
KERNELS(10)
#endif
#ifdef HAS_11
KERNELS(11)
WIDE_SINGLE_PLANE(11)
#endif
#ifdef HAS_12
KERNELS(12)
GB10_PAIR(12, false, 1)
WIDE_SINGLE_PLANE(12)
WIDE_MMA(12, 2)
#endif
#ifdef HAS_13
KERNELS(13)
GB10_PAIR(13, true, 1)
GB10_DOWN(13)
WIDE_SINGLE_PLANE(13)
WIDE_MMA(13, 1)
#endif
#ifdef HAS_14
KERNELS(14)
GB10_DOWN(14)
WIDE_SINGLE_PLANE(14)
#endif
#ifdef HAS_16
KERNELS(16)
GB10_PAIR(16, false, 8)
GB10_DOWN(16)
#endif
#ifdef HAS_17
KERNELS(17)
GB10_PAIR(17, true, 8)
GB10_DOWN(17)
WIDE_SINGLE_PLANE(17)
#endif
#ifdef HAS_18
KERNELS(18)
GB10_DOWN(18)
WIDE_SINGLE_PLANE(18)
#endif
#ifdef HAS_19
KERNELS(19)
GB10_PAIR(19, true, 8)
#endif
#ifdef HAS_20
KERNELS(20)
WIDE_SINGLE_PLANE(20)
#endif
#ifdef HAS_21
KERNELS(21)
GB10_PAIR(21, true, 1)
GB10_DOWN(21)
// For IQ3_S the single-matrix kernel needs three resident blocks.
// With two, reading the weights twice was still faster at 16 rows.
WIDE_SINGLE_BOUNDS(21, 256, 3)
#endif
#ifdef HAS_22
KERNELS(22)
GB10_PAIR(22, true, 8)
GB10_DOWN(22)
WIDE_SINGLE_PLANE(22)
#endif
#ifdef HAS_23
KERNELS(23)
GB10_PAIR(23, false, 1)
WIDE_SINGLE_PLANE(23)
WIDE_MMA(23, 2)
#endif
#ifdef HAS_29
KERNELS(29)
GB10_PAIR(29, true, 8)
#endif
#ifdef HAS_30
KERNELS(30)
#endif
#ifdef HAS_39
KERNELS(39)
#endif
#ifdef HAS_40
KERNELS(40)
WIDE_SINGLE_PLANE(40)

// ---- NVFP4 matvecs over an NVFP4 MLP's quantized input as exact integers (`F4`).
//
// What `Ew::Nvfp4Act` writes is, in each 16 values, bf16 numbers q B for E2M1 codes q of 0.5
// to 6 (each rounded to bf16): at most 4 binary orders apart, 8 significant bits each. So with
// e the largest exponent of the 16 and u = 2^(e - 11), every value is n u for an integer
// |n| < 4096, exactly (`df4_x`: a row's n as int16, its u per 16). A 16's product with a row of
// NVFP4 weights, w = c d (c twice an E2M1 code, an int8; d half the 16's E4M3 scale, 4
// significant bits), is then sum(c n) d u: the integer sum below 2^20, times d within 24 bits,
// times a power of two, so exact; a block's two 16s are added (one rounding) and the blocks
// summed as `mvq_K` sums its blocks. The three int8 planes per 32 these rows took before
// (`dq8_p`) read 120 bytes a block of a token's row and do 24 dp4a; these 72 and 16 dp2a.

// x's rows (`xs` floats apart, n a multiple of 32) as int16 integers (n per row) and the two
// powers of two of each block of 32 (n / 32 pairs per row); grid ((n / 32) / 8, rows), 256
// threads. Values of other rows are rounded to the nearest n u (and to 0 below 2^-115).
extern "C" __global__ void __launch_bounds__(256) df4_x(const float* x, u32 n, u32 xs, short* xq, float2* xd) {
    const float* r = x + (u64)blockIdx.y * xs;
    u32 lane = threadIdx.x & 31, nb = n / 32;
    u32 b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= nb) return;
    float v = r[32 * b + lane];
    u32 e = (__float_as_uint(v) >> 23) & 255u;
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) e = max(e, __shfl_xor_sync(0xffffffffu, e, o));
    // (u = 2^(e - 127 - 11) and 1 / u as floats' bits: 0 for a 16 below 2^-115.)
    bool ok = e >= 12u && e < 255u;
    float u = ok ? __uint_as_float((e - 11u) << 23) : 0.f;
    float inv = ok ? __uint_as_float((265u - e) << 23) : 0.f;
    float q = rintf(__fmul_rn(v, inv));
    q = fminf(fmaxf(q, -32767.f), 32767.f);
    xq[(u64)blockIdx.y * n + 32 * b + lane] = (short)(int)q;
    float u1 = __shfl_sync(0xffffffffu, u, 16);
    if (lane == 0) xd[(u64)blockIdx.y * nb + b] = make_float2(u, u1);
}
// Block b of an NVFP4 row (`MQ`) against a token's 32 integers (xv: 16 words of two int16 each)
// and their two powers of two.
__device__ __forceinline__ float f4_dot(const MQ<K_NVFP4>& q, const int* xv, float2 u) {
    int a0 = 0, a1 = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        a0 = __dp2a_lo(xv[2 * j], q.w[j], a0);
        a0 = __dp2a_hi(xv[2 * j + 1], q.w[j], a0);
        a1 = __dp2a_lo(xv[2 * j + 8], q.w[j + 4], a1);
        a1 = __dp2a_hi(xv[2 * j + 9], q.w[j + 4], a1);
    }
    return __fadd_rn(__fmul_rn((float)a0, __fmul_rn(q.d, u.x)), __fmul_rn((float)a1, __fmul_rn(q.m, u.y)));
}
// Rows a warp of the sweeps over several tokens (`mvf4t`; `mvf4pt` F4PT_ROWS: `f4t_rows` in
// `cuda.rs`).
#ifndef F4T_ROWS
#define F4T_ROWS 3
#endif
#ifndef F4PT_ROWS
#define F4PT_ROWS 2
#endif
// `mvqt_body` over `df4_x`'s rows (2 n_in bytes and n_in / 32 pairs of scales a token): NT 1 a
// grid row per token (`mvf4`, `mvf4p`), else up to NT tokens in one sweep of the weights (`mvf4t`,
// `mvf4pt`), RW rows a warp; each row's sums the same operations in the same order in all of
// them, so the same bits. Mode: for a pair 1 GELU, else 1 adds to y.
template <bool PAIR, int NT, int RW>
__device__ __forceinline__ void mvf4_body(const W& w, const W& w2, const short* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys,
                                          u32 mode, u32 nt) {
    if constexpr (NT == 1) {
        xq += (u64)blockIdx.y * n_in;
        xd += (u64)blockIdx.y * (n_in / 32);
        y += (u64)blockIdx.y * ys;
    }
    const u64 tq = n_in, td = n_in / 32;
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * RW;
    bool live = r0 < n_out;
    if (NT == 1 && !live) return;
    u32 nb = n_in / 32;
    float a[2][RW][NT];
#pragma unroll
    for (int i = 0; i < RW; i++)
#pragma unroll
        for (int t = 0; t < NT; t++) a[0][i][t] = a[1][i][t] = 0.f;
    // The sweeps: the tokens' rows of x come through shared memory 32 blocks at a time, read
    // once for the block's warps (each lane then reads its block's int4 words j at [t][j][lane]).
    __shared__ int4 sx[NT == 1 ? 1 : NT][4][32];
    __shared__ float2 su[NT == 1 ? 1 : NT][32];
    for (u32 c = 0; c < nb; c += 32) {
        u32 b = c + lane;
        if constexpr (NT > 1) {
            for (u32 i = threadIdx.x; i < NT * 128; i += blockDim.x) {
                u32 t = i >> 7, lb = (i >> 2) & 31, j = i & 3;
                if (t < nt && c + lb < nb) sx[t][j][lb] = ((const int4*)(xq + (u64)t * tq + 32 * (c + lb)))[j];
            }
            for (u32 i = threadIdx.x; i < NT * 32; i += blockDim.x) {
                u32 t = i >> 5, lb = i & 31;
                if (t < nt && c + lb < nb) su[t][lb] = xd[(u64)t * td + c + lb];
            }
            __syncthreads();
        }
        if (live && b < nb) {
        MQ<K_NVFP4> q[2][RW];
#pragma unroll
        for (int i = 0; i < RW; i++) {
            u32 row = min(r0 + i, n_out - 1);
            q[0][i].load(w.q + (u64)row * w.rb, b);
            if constexpr (PAIR) q[1][i].load(w2.q + (u64)row * w2.rb, b);
        }
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if ((u32)t < nt) {
                int4 x0, x1, x2, x3;
                float2 u;
                if constexpr (NT == 1) {
                    const int4* xr = (const int4*)(xq + (u64)t * tq + 32 * b);
                    x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3];
                    u = xd[(u64)t * td + b];
                } else {
                    x0 = sx[t][0][lane], x1 = sx[t][1][lane], x2 = sx[t][2][lane], x3 = sx[t][3][lane];
                    u = su[t][lane];
                }
                const int xv[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w, x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
#pragma unroll
                for (int i = 0; i < RW; i++) {
                    a[0][i][t] = __fadd_rn(a[0][i][t], f4_dot(q[0][i], xv, u));
                    if constexpr (PAIR) a[1][i][t] = __fadd_rn(a[1][i][t], f4_dot(q[1][i], xv, u));
                }
            }
        }
        }
        if constexpr (NT > 1) __syncthreads();
    }
    if (!live) return;
#pragma unroll
    for (int t = 0; t < NT; t++) {
        if ((u32)t >= nt) break;
#pragma unroll
        for (int i = 0; i < RW; i++) {
            float gs = warp_sum(a[0][i][t]);
            float g = __fmul_rn(gs, w.f);
            float u = PAIR ? __fmul_rn(warp_sum(a[1][i][t]), w2.f) : 0.f;
            if (lane == 0 && r0 + i < n_out) {
                float* o = y + (u64)t * ys + r0 + i;
                if constexpr (PAIR) {
                    float act;
                    if (mode) {
                        float tt = 0.7978845608f * (g + 0.044715f * g * g * g);
                        act = g / (1.0f + expf(-2.0f * tt));
                    } else {
                        act = g / (1.0f + expf(-g));
                    }
                    *o = act * u;
                } else {
                    *o = mode ? __fadd_rn(*o, g) : g;
                }
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(256)
    mvf4_40(W w, const short* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 mode, u32 nt) {
    mvf4_body<false, 1, 1>(w, w, xq, xd, y, n_in, n_out, ys, mode, nt);
}
extern "C" __global__ void __launch_bounds__(256)
    mvf4p_40(W w, W w2, const short* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 gelu, u32 nt) {
    mvf4_body<true, 1, 1>(w, w2, xq, xd, y, n_in, n_out, ys, gelu, nt);
}
extern "C" __global__ void __launch_bounds__(256)
    mvf4t_40(W w, const short* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 mode, u32 nt) {
    mvf4_body<false, MVQT, F4T_ROWS>(w, w, xq, xd, y, n_in, n_out, ys, mode, nt);
}
extern "C" __global__ void __launch_bounds__(256)
    mvf4pt_40(W w, W w2, const short* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 gelu, u32 nt) {
    mvf4_body<true, MVQT, F4PT_ROWS>(w, w2, xq, xd, y, n_in, n_out, ys, gelu, nt);
}
#if MVQS_MMA
// `mvqst_40` / `mvq3st_40` on the tensor cores (`mvqs_mma`): blocks of MVQS_MMA_THREADS threads and
// MVQS_MMA_ROWS rows, two a multiprocessor (128 registers a thread).
extern "C" __global__ void __launch_bounds__(MVQS_MMA_THREADS, 2)
    mvqsm_40(W w, const u8* xq, const float2* xd, float* y, u32 n_in, u32 n_out, u32 ys, u32 mode, u32 np, u64 qs, u64 ds, u32 nt) {
    if (mma_aligned(w, xq, qs, n_in))
        mvqs_mma(w, xq, xd, y, n_in, n_out, ys, mode, blockIdx.x * MVQS_MMA_ROWS, nt, np, qs, ds);
    else
        mvqt_body<K_NVFP4, false, true, MVQT, MVQT_ROWS, true>(w, w, xq, xd, y, n_in, n_out, ys, mode, blockIdx.x, nt, np, qs, ds);
}
extern "C" __global__ void __launch_bounds__(MVQS_MMA_THREADS, 2)
    mvq3sm_40(W w0, W w1, W w2, const u8* xq, const float2* xd, float* y0, float* y1, float* y2, u32 n_in, u32 n0, u32 n1, u32 n2, u32 ys0,
              u32 ys1, u32 ys2, u32 np, u64 qs, u64 ds, u32 nt) {
    mvq3t_body<K_NVFP4, true, MVQT, true>(w0, w1, w2, xq, xd, y0, y1, y2, n_in, n0, n1, n2, ys0, ys1, ys2, nt, np, qs, ds);
}
#endif
#endif
#ifdef HAS_42
KERNELS(42)
#endif
#ifdef HAS_200
KERNELS(200)
#endif
#ifdef HAS_201
KERNELS(201)
#endif
#ifdef HAS_202
KERNELS(202)
#endif

#ifndef GGML_ONLY

// ---- Small ops. `info[0]` is the position of the pass's first token (read on the device, so a
// captured decode step replays at any position).

__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float s = 0.f;
    for (u32 i = 0; i < nw; i++) s += red[i];
    return s;
}

// y[row] = x[row] * rsqrt(mean(x^2) + eps) (* w): a block per row.
extern "C" __global__ void rms_rows(const float* x, float* y, const float* w, u32 n, float eps, u32 xs, u32 ys) {
    __shared__ float red[32];
    const float* xr = x + (u64)blockIdx.x * xs;
    float* yr = y + (u64)blockIdx.x * ys;
    float ss = 0.f;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    float r = rsqrtf(block_sum(ss, red) / (float)n + eps);
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * (w ? w[i] : 1.f);
}

// The attention residual's mixes: for each token (a block) and query, the softmax (query . state
// * h^-0.5) mix of the block states (RMS-normed already) and of the RMS-normed x.
#define MAXS 11
struct MixP {
    const float* st[MAXS];
    float* out[4];
    // Optional RMS norm weights of the outputs (all or none), and their eps.
    const float* nw[4];
    const float* x;
    const float* q;
    u32 ns, nq, h;
    float eps;
    float neps;
    u32 _p;
};
template <int NQ>
__device__ __forceinline__ void mix_body(const MixP& p) {
    // One pass for every dot product (each thread keeps a partial per state and query, and of
    // x . x; the loops are unrolled to MAXS so they stay in registers), one reduction, then the
    // outputs (with norms: their sums of squares first).
    __shared__ float red[32][NQ * (MAXS + 1) + 1];
    __shared__ float wsh[NQ][MAXS + 1];
    __shared__ float rn_s, on[NQ];
    u32 tok = blockIdx.x, h = p.h, ns = p.ns;
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const float* xr = p.x + (u64)tok * h;
    constexpr u32 NP = NQ * (MAXS + 1) + 1;
    float part[NP];
#pragma unroll
    for (u32 i = 0; i < NP; i++) part[i] = 0.f;
    for (u32 i = threadIdx.x; i < h; i += blockDim.x) {
        float xv = xr[i];
        part[NP - 1] += xv * xv;
        float qv[NQ];
#pragma unroll
        for (u32 qi = 0; qi < NQ; qi++) qv[qi] = p.q[(u64)qi * h + i];
#pragma unroll
        for (u32 s = 0; s <= MAXS; s++) {
            if (s > ns) break;
            float v = s < ns ? p.st[s][(u64)tok * h + i] : xv;
#pragma unroll
            for (u32 qi = 0; qi < NQ; qi++) part[qi * (MAXS + 1) + s] += qv[qi] * v;
        }
    }
#pragma unroll
    for (u32 i = 0; i < NP; i++) {
        float v = warp_sum(part[i]);
        if (lane == 0) red[warp][i] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot[NP];
        for (u32 i = 0; i < NP; i++) {
            float v = 0.f;
            for (u32 w = 0; w < nw; w++) v += red[w][i];
            tot[i] = v;
        }
        float rn = 1.f / sqrtf(tot[NP - 1] / (float)h + p.eps);
        float scale = rsqrtf((float)h);
        rn_s = rn;
        for (u32 qi = 0; qi < NQ; qi++) {
            float m = -INFINITY, sc[MAXS + 1];
            for (u32 s = 0; s <= ns; s++) {
                sc[s] = tot[qi * (MAXS + 1) + s] * scale * (s < ns ? 1.f : rn);
                m = fmaxf(m, sc[s]);
            }
            float l = 0.f;
            for (u32 s = 0; s <= ns; s++) {
                sc[s] = __expf(sc[s] - m);
                l += sc[s];
            }
            for (u32 s = 0; s <= ns; s++) wsh[qi][s] = sc[s] / l;
        }
    }
    __syncthreads();
    float rn = rn_s;
    if (p.nw[0]) {
        float ss[NQ];
#pragma unroll
        for (u32 qi = 0; qi < NQ; qi++) ss[qi] = 0.f;
        for (u32 i = threadIdx.x; i < h; i += blockDim.x) {
            float xv = xr[i] * rn;
            float a[NQ];
#pragma unroll
            for (u32 qi = 0; qi < NQ; qi++) a[qi] = wsh[qi][ns] * xv;
            for (u32 s = 0; s < ns; s++) {
                float v = p.st[s][(u64)tok * h + i];
#pragma unroll
                for (u32 qi = 0; qi < NQ; qi++) a[qi] += wsh[qi][s] * v;
            }
#pragma unroll
            for (u32 qi = 0; qi < NQ; qi++) ss[qi] += a[qi] * a[qi];
        }
#pragma unroll
        for (u32 qi = 0; qi < NQ; qi++) {
            float v = warp_sum(ss[qi]);
            if (lane == 0) red[warp][qi] = v;
        }
        __syncthreads();
        if (threadIdx.x < NQ) {
            float t = 0.f;
            for (u32 w = 0; w < nw; w++) t += red[w][threadIdx.x];
            on[threadIdx.x] = rsqrtf(t / (float)h + p.neps);
        }
        __syncthreads();
    }
    for (u32 i = threadIdx.x; i < h; i += blockDim.x) {
        float xv = xr[i] * rn;
        float a[NQ];
#pragma unroll
        for (u32 qi = 0; qi < NQ; qi++) a[qi] = wsh[qi][ns] * xv;
        for (u32 s = 0; s < ns; s++) {
            float v = p.st[s][(u64)tok * h + i];
#pragma unroll
            for (u32 qi = 0; qi < NQ; qi++) a[qi] += wsh[qi][s] * v;
        }
#pragma unroll
        for (u32 qi = 0; qi < NQ; qi++) p.out[qi][(u64)tok * h + i] = p.nw[0] ? a[qi] * on[qi] * p.nw[qi][i] : a[qi];
    }
}
extern "C" __global__ void __launch_bounds__(1024) mix_1(MixP p) { mix_body<1>(p); }
extern "C" __global__ void __launch_bounds__(512) mix_3(MixP p) { mix_body<3>(p); }
extern "C" __global__ void __launch_bounds__(512) mix_4(MixP p) { mix_body<4>(p); }

// A message gate's input: cat[tok] = [rms(x); rms(m)].
extern "C" __global__ void gate_cat(const float* x, const float* m, float* cat, u32 h, float eps) {
    __shared__ float red[32];
    u32 tok = blockIdx.x;
    const float* xr = x + (u64)tok * h;
    const float* mr = m + (u64)tok * h;
    float a = 0.f, b = 0.f;
    for (u32 i = threadIdx.x; i < h; i += blockDim.x) {
        a += xr[i] * xr[i];
        b += mr[i] * mr[i];
    }
    float ra = rsqrtf(block_sum(a, red) / (float)h + eps);
    float rb = rsqrtf(block_sum(b, red) / (float)h + eps);
    float* o = cat + (u64)tok * 2 * h;
    for (u32 i = threadIdx.x; i < h; i += blockDim.x) {
        o[i] = xr[i] * ra;
        o[h + i] = mr[i] * rb;
    }
}

// The split halves of `rows` rows of k values (x rows `xs` apart) for the GEMMs: hi[r][i] and
// lo[r][i] the half2 of elements 2i, 2i + 1.
extern "C" __global__ void split_rows(const float* x, u32 xs, u32 rows, u32 k, u32* hi, u32* lo) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 per = k / 2;
    if (i >= (u64)rows * per) return;
    u64 r = i / per, c = i % per;
    float2 v = *(const float2*)(x + r * xs + 2 * c);
    split_h2(v.x, v.y, hi[i], lo[i]);
}

// out = (1 - tanh f) x + tanh(g) m (elementwise over n values).
extern "C" __global__ void gate_mix(const float* x, const float* m, const float* f, const float* g, float* out, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (1.f - tanh_acc(f[i])) * x[i] + tanh_acc(g[i]) * m[i];
}

extern "C" __global__ void add_k(float* x, const float* a, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += a[i];
}

// The causal depthwise convolution with a skip, in place over x ([t, ch]) for the positions
// pos .. pos + t - 1 (pos = info[0]). `hist` is a ring of `ring` rows by position (the host's
// ConvRing: position p in row (p + k - 1) % ring, `ring` = k - 1 + the positions a session can go
// back), so the inputs before a pass are found whatever position it starts at; every pass writes
// its inputs to it. `dyn` ([t][groups * k]): per-token taps added to channel c's (group
// c / (ch / groups)).
struct ConvJob {
    float* x;
    float* hist;
    const float* taps;
    const float* dyn;
};
struct ConvJobs {
    ConvJob j[2];
    const int* info;
    u32 ch, k, t, groups, ring;
    float norm;
};
__device__ __forceinline__ u64 ring_row(int p, u32 k, u32 ring) { return (u64)((p + (int)k - 1 + 1024 * (int)ring) % (int)ring); }

// Decode (a few tokens): a thread per channel walking the tokens, the last k - 1 inputs in
// registers.
__device__ __forceinline__ void sconv_one(const ConvJobs& P, float* x, float* hist, const float* taps, const float* dyn, u32 t, int pos, u32 c) {
    u32 ch = P.ch, k = P.k, groups = P.groups;
    float norm = P.norm;
    if (c >= ch) return;
    float win[8];
    for (u32 i = 0; i + 1 < k; i++) win[i] = hist[ring_row(pos - (int)(k - 1) + (int)i, k, P.ring) * ch + c];
    float tp[8];
    for (u32 l = 0; l < k; l++) tp[l] = taps[(u64)l * ch + c];
    u32 grp = dyn ? c / (ch / groups) : 0;
    for (u32 ti = 0; ti < t; ti++) {
        float cur = x[(u64)ti * ch + c];
        const float* dr = dyn ? dyn + ((u64)ti * groups + grp) * k : nullptr;
        float acc = cur + (tp[0] + (dr ? dr[0] : 0.f)) * cur;
        for (u32 l = 1; l < k; l++) acc += (tp[l] + (dr ? dr[l] : 0.f)) * win[k - 1 - l];
        x[(u64)ti * ch + c] = acc * norm;
        hist[ring_row(pos + (int)ti, k, P.ring) * ch + c] = cur;
        for (u32 i = 0; i + 2 < k; i++) win[i] = win[i + 1];
        if (k > 1) win[k - 2] = cur;
    }
}
extern "C" __global__ void sconv(ConvJobs P) {
    const ConvJob& J = P.j[blockIdx.y];
    sconv_one(P, J.x, J.hist, J.taps, J.dyn, P.t, P.info[0], blockIdx.x * blockDim.x + threadIdx.x);
}

// A session's state for one layer application, as the launches of a pass of rows (one token of
// each of several sessions) find it: entry [row] of a table, where the one-token launches take
// the session's buffers as arguments. `sconv_r`, `kv_store_r` and `attnr_*` take every row's
// state in one launch, each row computed as its one-token launch computes it; a row's position
// is `info[4 row]`.
struct RowSt {
    void* kc;
    void* vc;
    float* ks;
    float* vs;
    float* hist[4];
    u32 cap, _p;
};
// `sconv` of one token for each row (grid z): job j's `hist` holds the index of its ring in a
// row's state, its `x` and `dyn` the first row's (rows `xs` and `ds` floats apart).
extern "C" __global__ void sconv_r(ConvJobs P, const RowSt* tab, u32 xs0, u32 xs1, u32 ds0, u32 ds1) {
    u32 jb = blockIdx.y, row = blockIdx.z;
    const ConvJob& J = P.j[jb];
    u32 xs = jb ? xs1 : xs0, ds = jb ? ds1 : ds0;
    sconv_one(P, J.x + (u64)row * xs, tab[row].hist[(u64)J.hist], J.taps, J.dyn ? J.dyn + (u64)row * ds : nullptr, 1, P.info[4 * row],
              blockIdx.x * blockDim.x + threadIdx.x);
}

// Prefill convolutions, a thread per (channel, token), out of place into y; `sconv_hist` then
// writes the pass's inputs to the ring (before y is copied over x).
extern "C" __global__ void sconv_par(ConvJobs P, float* y0, float* y1) {
    const ConvJob& J = P.j[blockIdx.z];
    float* y = blockIdx.z ? y1 : y0;
    u32 c = blockIdx.x * blockDim.x + threadIdx.x, ti = blockIdx.y;
    u32 ch = P.ch, k = P.k;
    int pos = P.info[0];
    if (c >= ch) return;
    u32 grp = J.dyn ? c / (ch / P.groups) : 0;
    const float* dr = J.dyn ? J.dyn + ((u64)ti * P.groups + grp) * k : nullptr;
    float acc = J.x[(u64)ti * ch + c];
    for (u32 l = 0; l < k; l++) {
        // Input ti - l: x, or the ring before x.
        int src = (int)ti - (int)l;
        float v = src >= 0 ? J.x[(u64)src * ch + c] : J.hist[ring_row(pos + src, k, P.ring) * ch + c];
        acc += (J.taps[(u64)l * ch + c] + (dr ? dr[l] : 0.f)) * v;
    }
    y[(u64)ti * ch + c] = acc * P.norm;
}
// The last min(t, ring) inputs of the pass into the ring.
extern "C" __global__ void sconv_hist(ConvJobs P) {
    const ConvJob& J = P.j[blockIdx.z];
    u32 ch = P.ch, t = P.t;
    int pos = P.info[0];
    u32 n = min(t, P.ring);
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)n * ch) return;
    u32 r = (u32)(i / ch), c = (u32)(i % ch);
    u32 ti = t - n + r;
    J.hist[ring_row(pos + (int)ti, P.k, P.ring) * ch + c] = J.x[(u64)ti * ch + c];
}

// Per-vector post-processing of n-value vectors (a warp each; nv per token, rows `stride` apart):
// mode 0: times `scale` (per head, [nv][n]; may be null), clipped to L2 norm `clip`, times tau of
// the position when `alpha` > 0; mode 1: RMS-normed (no gain). Up to 4 jobs per launch (job i
// from block b0).
struct VecJob {
    float* x;
    const float* scale;
    double alpha;
    u32 n, nv, stride, total, mode, b0;
    float clip, _p;
};
struct VecJobs {
    VecJob j[4];
    const int* info;
    double floor_;
    float eps;
    u32 n;
    // 1: the tokens are rows of a pass of rows, token i at position info[4 i].
    u32 rows, _p;
};
extern "C" __global__ void vec_post(VecJobs P) {
    u32 jb = 0;
    for (u32 i = 1; i < P.n; i++)
        if (blockIdx.x >= P.j[i].b0) jb = i;
    const VecJob& J = P.j[jb];
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 v = (blockIdx.x - J.b0) * 8 + warp;
    if (v >= J.total) return;
    u32 n = J.n, tok = v / J.nv, hh = v % J.nv;
    float* p = J.x + (u64)tok * J.stride + (u64)hh * n;
    float ss = 0.f;
    for (u32 i = lane; i < n; i += 32) {
        float a = p[i];
        if (J.mode == 0 && J.scale) a *= J.scale[hh * n + i];
        p[i] = a;
        ss += a * a;
    }
    ss = warp_sum(ss);
    float f;
    if (J.mode == 0) {
        f = J.clip / (sqrtf(ss) + 1e-6f);
        if (f >= 1.f) f = 1.f;
        if (J.alpha > 0.0) {
            double nn = (double)(P.rows ? (u32)P.info[4 * tok] + 1 : P.info[0] + tok + 1) / P.floor_;
            if (nn < 1.0) nn = 1.0;
            f *= (float)(1.0 + J.alpha * log(nn));
        }
    } else {
        f = 1.f / sqrtf(ss / (float)n + P.eps);
    }
    if (f != 1.f)
        for (u32 i = lane; i < n; i += 32) p[i] *= f;
}

// Appends t rows of keys and values ([t][kw]) to a cache at rows (pos % cap). Formats: 0 f32,
// 1 f16, 2 int8 with an f32 scale per 32 (amax / 127, rounded half away from zero).
__device__ __forceinline__ void kv_put(const float* src, void* c, float* sc, u64 row, u32 kw, u32 gi, u32 fmt) {
    u32 groups = kw / 32;
    u64 at = row * kw + 32 * gi;
    if (fmt == 0) {
        float* d = (float*)c + at;
        for (int j = 0; j < 32; j++) d[j] = src[j];
    } else if (fmt == 1) {
        u16* d = (u16*)c + at;
        for (int j = 0; j < 32; j++) {
            u16 hb;
            asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hb) : "f"(src[j]));
            d[j] = hb;
        }
    } else {
        float amax = 0.f;
        for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(src[j]));
        float dd = amax / 127.f, inv = dd > 0.f ? 1.f / dd : 0.f;
        signed char* d = (signed char*)c + at;
        for (int j = 0; j < 32; j++) d[j] = (signed char)roundf(src[j] * inv);
        sc[row * groups + gi] = dd;
    }
}
extern "C" __global__ void kv_store(const float* k, const float* v, void* kc, void* vc, float* ksc, float* vsc, u32 kw, u32 t, u32 cap, u32 fmt,
                                    const int* info) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x; // a group of 32 values
    u32 groups = kw / 32;
    if (i >= 2 * t * groups) return;
    u32 which = i / (t * groups), rem = i % (t * groups);
    u32 tok = rem / groups, gi = rem % groups;
    const float* src = (which ? v : k) + (u64)tok * kw + 32 * gi;
    u64 row = (u64)((info[0] + tok) % cap);
    kv_put(src, which ? vc : kc, which ? vsc : ksc, row, kw, gi, fmt);
}
// `kv_store` of one token for each of `t` rows, each into its own session's caches.
extern "C" __global__ void kv_store_r(const float* k, const float* v, const RowSt* tab, u32 kw, u32 t, u32 fmt, const int* info) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    u32 groups = kw / 32;
    if (i >= 2 * t * groups) return;
    u32 which = i / (t * groups), rem = i % (t * groups);
    u32 tok = rem / groups, gi = rem % groups;
    const float* src = (which ? v : k) + (u64)tok * kw + 32 * gi;
    const RowSt& R = tab[tok];
    u64 row = (u64)((u32)info[4 * tok] % R.cap);
    kv_put(src, which ? R.vc : R.kc, which ? R.vs : R.ks, row, kw, gi, fmt);
}

template <int F>
__device__ __forceinline__ float4 kv_load(const void* c, const float* sc, u64 row, u32 kw, u32 col) {
    if constexpr (F == 0) {
        return *(const float4*)((const float*)c + row * kw + col);
    } else if constexpr (F == 1) {
        uint2 u = *(const uint2*)((const u16*)c + row * kw + col);
        return make_float4(h2f(u.x & 0xffff), h2f(u.x >> 16), h2f(u.y & 0xffff), h2f(u.y >> 16));
    } else {
        u32 u = *(const u32*)((const signed char*)c + row * kw + col);
        float d = sc[row * (kw / 32) + col / 32];
        return make_float4(sbyte(u, 0) * d, sbyte(u, 1) * d, sbyte(u, 2) * d, sbyte(u, 3) * d);
    }
}

// Attention with relative bias over a cache: a block (4 warps) per (key/value head, token,
// split of the keys); each warp takes every 4th key, a lane 4 dims of each of the G <= 4 query
// heads of the group (head_dim 128). Writes per (token, head, split) the running max, the sum and
// the 128 accumulators. Keys of query p: [p + 1 - window, p] (window 0: all), at cache rows j % cap.
struct AttP {
    const float* q;
    const float* r;
    const void* kc;
    const void* vc;
    const float* ks;
    const float* vs;
    const float* rel;
    float* part;
    const int* info;
    u32 nh, nkv, dr, extent, window, cap, ns, qs, rs;
    float scaling;
};

// (`kc`, `vc`, `ks`, `vs`, `cap`: the caches of the token's session; `pos`: its position.)
template <int F, int G>
__device__ __forceinline__ void attn_core(const AttP& p, const void* kc, const void* vc, const float* ks, const float* vs, u32 cap, u32 pos) {
    __shared__ float sm[G][4][130];
    u32 g = blockIdx.x, tok = blockIdx.y, sp = blockIdx.z;
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 kw = p.nkv * 128;
    u32 lo = p.window && pos + 1 > p.window ? pos + 1 - p.window : 0, hi = pos + 1;
    u32 n = hi - lo;
    u32 j0 = lo + (u32)((u64)n * sp / p.ns), j1 = lo + (u32)((u64)n * (sp + 1) / p.ns);
    float4 qv[G];
    float rv[G], m[G], l[G];
    float4 acc[G];
#pragma unroll
    for (u32 h = 0; h < G; h++) {
        u32 hh = g * G + h;
        qv[h] = *(const float4*)(p.q + (u64)tok * p.qs + hh * 128 + 4 * lane);
        qv[h].x *= p.scaling;
        qv[h].y *= p.scaling;
        qv[h].z *= p.scaling;
        qv[h].w *= p.scaling;
        rv[h] = lane < p.dr ? p.r[(u64)tok * p.rs + hh * p.dr + lane] : 0.f;
        m[h] = -INFINITY;
        l[h] = 0.f;
        acc[h] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    for (u32 j = j0 + warp; j < j1; j += 4) {
        u64 row = j % cap;
        float4 kv = kv_load<F>(kc, ks, row, kw, g * 128 + 4 * lane);
        float4 vv = kv_load<F>(vc, vs, row, kw, g * 128 + 4 * lane);
        u32 dist = pos - j;
        float rel = lane < p.dr && dist < p.extent ? p.rel[(u64)lane * p.extent + dist] : 0.f;
        float sc[G];
#pragma unroll
        for (u32 h = 0; h < G; h++) sc[h] = qv[h].x * kv.x + qv[h].y * kv.y + qv[h].z * kv.z + qv[h].w * kv.w + rv[h] * rel;
        // The G reductions interleaved.
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (u32 h = 0; h < G; h++) sc[h] += __shfl_xor_sync(0xffffffffu, sc[h], o);
#pragma unroll
        for (u32 h = 0; h < G; h++) {
            float mn = fmaxf(m[h], sc[h]);
            float a = __expf(m[h] - mn), e = __expf(sc[h] - mn);
            l[h] = l[h] * a + e;
            acc[h].x = acc[h].x * a + e * vv.x;
            acc[h].y = acc[h].y * a + e * vv.y;
            acc[h].z = acc[h].z * a + e * vv.z;
            acc[h].w = acc[h].w * a + e * vv.w;
            m[h] = mn;
        }
    }
#pragma unroll
    for (u32 h = 0; h < G; h++) {
        sm[h][warp][4 * lane] = acc[h].x;
        sm[h][warp][4 * lane + 1] = acc[h].y;
        sm[h][warp][4 * lane + 2] = acc[h].z;
        sm[h][warp][4 * lane + 3] = acc[h].w;
        if (lane == 0) {
            sm[h][warp][128] = m[h];
            sm[h][warp][129] = l[h];
        }
    }
    __syncthreads();
    // Warp h (< G) merges head h's four warps.
    if (warp < G) {
        u32 h = warp;
        float M = -INFINITY;
        for (u32 w = 0; w < 4; w++) M = fmaxf(M, sm[h][w][128]);
        float* out = p.part + (((u64)tok * p.nh + g * G + h) * p.ns + sp) * 130;
        if (M == -INFINITY) {
            if (lane == 0) {
                out[128] = -INFINITY;
                out[129] = 0.f;
            }
            return;
        }
        float L = 0.f, c[4];
        for (u32 w = 0; w < 4; w++) {
            c[w] = sm[h][w][128] == -INFINITY ? 0.f : __expf(sm[h][w][128] - M);
            L += c[w] * sm[h][w][129];
        }
        for (u32 i = lane; i < 128; i += 32) {
            float a = 0.f;
            for (u32 w = 0; w < 4; w++) a += c[w] * sm[h][w][i];
            out[i] = a;
        }
        if (lane == 0) {
            out[128] = M;
            out[129] = L;
        }
    }
}
template <int F, int G>
__device__ __forceinline__ void attn_body(const AttP& p) {
    attn_core<F, G>(p, p.kc, p.vc, p.ks, p.vs, p.cap, (u32)p.info[0] + blockIdx.y);
}
// A pass of rows: grid y the row, its session's caches from `tab`.
template <int F, int G>
__device__ __forceinline__ void attnr_body(const AttP& p, const RowSt* tab) {
    const RowSt& R = tab[blockIdx.y];
    attn_core<F, G>(p, R.kc, R.vc, R.ks, R.vs, R.cap, (u32)p.info[4 * blockIdx.y]);
}
#define ATTN(G)                                                                                     \
    extern "C" __global__ void __launch_bounds__(128) attn_f32_##G(AttP p) { attn_body<0, G>(p); } \
    extern "C" __global__ void __launch_bounds__(128) attn_f16_##G(AttP p) { attn_body<1, G>(p); } \
    extern "C" __global__ void __launch_bounds__(128) attn_q8_##G(AttP p) { attn_body<2, G>(p); }  \
    extern "C" __global__ void __launch_bounds__(128) attnr_f32_##G(AttP p, const RowSt* tab) { attnr_body<0, G>(p, tab); } \
    extern "C" __global__ void __launch_bounds__(128) attnr_f16_##G(AttP p, const RowSt* tab) { attnr_body<1, G>(p, tab); } \
    extern "C" __global__ void __launch_bounds__(128) attnr_q8_##G(AttP p, const RowSt* tab) { attnr_body<2, G>(p, tab); }
ATTN(1)
ATTN(2)
ATTN(3)
ATTN(4)

// Prefill attention, tiled: a block (4 warps) takes QT = 8 consecutive queries of one key/value
// head (each warp 2 of them, with the G query heads of the group) and walks their keys 32 at a
// time, the keys and values staged in shared memory once for all the queries. Scores with a
// lane per key (the queries' rows broadcast from shared memory), an online softmax per row, the
// values with a lane per 4 dimensions. Writes the same partial results as `attn_*` (split
// `blockIdx.z` of the keys from the first query's lowest key to the last query's position).
#define AQT 8
#define AKT 32
template <int F, int G>
__device__ __forceinline__ void attnt_body(const AttP& p, u32 t) {
    // Keys transposed (a lane per key reads consecutive words), values, the queries' rows and
    // relative vectors: 46 KB for G = 3 (static shared memory stops at 48).
    __shared__ float Kt[128][AKT];
    __shared__ __align__(16) float Vs[AKT][128];
    __shared__ float Qs[AQT * G][128];
    __shared__ float Rs[AQT * G][16];
    u32 g = blockIdx.x, q0 = blockIdx.y * AQT, sp = blockIdx.z;
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 kw = p.nkv * 128, nq = min((u32)AQT, t - q0);
    u32 base = (u32)p.info[0];
    // This block's key range: [lowest key of its first query, position of its last query].
    u32 plast = base + q0 + nq - 1, pfirst = base + q0;
    u32 lo_all = p.window && pfirst + 1 > p.window ? pfirst + 1 - p.window : 0;
    u32 n = plast + 1 - lo_all;
    u32 j0 = lo_all + (u32)((u64)n * sp / p.ns), j1 = lo_all + (u32)((u64)n * (sp + 1) / p.ns);
    // The queries' rows (pre-scaled) and relative vectors.
    for (u32 i = threadIdx.x; i < AQT * G * 128; i += blockDim.x) {
        u32 row = i / 128, d = i % 128, qi = row / G, h = row % G;
        Qs[row][d] = qi < nq ? p.q[(u64)(q0 + qi) * p.qs + (g * G + h) * 128 + d] * p.scaling : 0.f;
    }
    for (u32 i = threadIdx.x; i < AQT * G * 16; i += blockDim.x) {
        u32 row = i / 16, z = i % 16, qi = row / G, h = row % G;
        Rs[row][z] = qi < nq && z < p.dr ? p.r[(u64)(q0 + qi) * p.rs + (g * G + h) * p.dr + z] : 0.f;
    }
    // Warp w: queries 2w, 2w + 1, rows (query, head).
    constexpr u32 RW = 2 * G;
    float m[RW], l[RW];
    float4 acc[RW];
#pragma unroll
    for (u32 r = 0; r < RW; r++) {
        m[r] = -INFINITY;
        l[r] = 0.f;
        acc[r] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();
    for (u32 k0 = j0; k0 < j1; k0 += AKT) {
        // Stage keys k0 .. k0 + 31 (decoded to f32).
        for (u32 i = threadIdx.x; i < AKT * 32; i += blockDim.x) {
            u32 kk = i / 32, c4 = i % 32, j = k0 + kk;
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
            if (j < j1) {
                u64 row = j % p.cap;
                kv = kv_load<F>(p.kc, p.ks, row, kw, g * 128 + 4 * c4);
                vv = kv_load<F>(p.vc, p.vs, row, kw, g * 128 + 4 * c4);
            }
            Kt[4 * c4][kk] = kv.x, Kt[4 * c4 + 1][kk] = kv.y, Kt[4 * c4 + 2][kk] = kv.z, Kt[4 * c4 + 3][kk] = kv.w;
            *(float4*)&Vs[kk][4 * c4] = vv;
        }
        __syncthreads();
        u32 j = k0 + lane;
        // Scores: lane = key, eight partial sums per score added as a tree (one f32 chain of 128
        // products is 10x less accurate, enough to move near-tied expert choices downstream).
        float sc[RW];
        {
            float ps[RW][8];
#pragma unroll
            for (u32 r = 0; r < RW; r++)
#pragma unroll
                for (u32 u = 0; u < 8; u++) ps[r][u] = 0.f;
            for (u32 d = 0; d < 128; d += 8) {
#pragma unroll
                for (u32 u = 0; u < 8; u++) {
                    float kd = Kt[d + u][lane];
#pragma unroll
                    for (u32 r = 0; r < RW; r++) ps[r][u] += Qs[warp * RW + r][d + u] * kd;
                }
            }
#pragma unroll
            for (u32 r = 0; r < RW; r++) sc[r] = ((ps[r][0] + ps[r][1]) + (ps[r][2] + ps[r][3])) + ((ps[r][4] + ps[r][5]) + (ps[r][6] + ps[r][7]));
        }
#pragma unroll
        for (u32 r = 0; r < RW; r++) {
            u32 qi = warp * 2 + r / G;
            u32 pos = base + q0 + qi;
            u32 lo = p.window && pos + 1 > p.window ? pos + 1 - p.window : 0;
            bool ok = qi < nq && j < j1 && j <= pos && j >= lo;
            float s = -INFINITY;
            if (ok) {
                u32 dist = pos - j;
                float b = 0.f;
                if (dist < p.extent)
                    for (u32 z = 0; z < p.dr; z++) b += Rs[warp * RW + r][z] * p.rel[(u64)z * p.extent + dist];
                s = sc[r] + b;
            }
            float bm = warp_max(s);
            float mn = fmaxf(m[r], bm);
            float e = s == -INFINITY ? 0.f : __expf(s - mn);
            float a = m[r] == -INFINITY ? 0.f : __expf(m[r] - mn);
            float es = warp_sum(e);
            if (mn == -INFINITY) {
                sc[r] = 0.f;
                continue;
            }
            l[r] = l[r] * a + es;
            m[r] = mn;
            acc[r].x *= a, acc[r].y *= a, acc[r].z *= a, acc[r].w *= a;
            sc[r] = e;
        }
        // Values: lane = dims 4 lane .. 4 lane + 3; this tile's sum apart, then added to the running
        // one (a single chain over all the keys is several times less accurate).
        float4 ta[RW];
#pragma unroll
        for (u32 r = 0; r < RW; r++) ta[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        for (u32 kk = 0; kk < AKT; kk++) {
            float4 vv = *(const float4*)&Vs[kk][4 * lane];
#pragma unroll
            for (u32 r = 0; r < RW; r++) {
                float pr = __shfl_sync(0xffffffffu, sc[r], kk);
                ta[r].x += pr * vv.x, ta[r].y += pr * vv.y, ta[r].z += pr * vv.z, ta[r].w += pr * vv.w;
            }
        }
#pragma unroll
        for (u32 r = 0; r < RW; r++) acc[r].x += ta[r].x, acc[r].y += ta[r].y, acc[r].z += ta[r].z, acc[r].w += ta[r].w;
        __syncthreads();
    }
#pragma unroll
    for (u32 r = 0; r < RW; r++) {
        u32 qi = warp * 2 + r / G, h = r % G;
        if (qi >= nq) continue;
        float* out = p.part + (((u64)(q0 + qi) * p.nh + g * G + h) * p.ns + sp) * 130;
        out[4 * lane] = acc[r].x, out[4 * lane + 1] = acc[r].y, out[4 * lane + 2] = acc[r].z, out[4 * lane + 3] = acc[r].w;
        if (lane == 0) {
            out[128] = m[r];
            out[129] = m[r] == -INFINITY ? 0.f : l[r];
        }
    }
}
#define ATTNT(G)                                                                                               \
    extern "C" __global__ void __launch_bounds__(128) attnt_f32_##G(AttP p, u32 t) { attnt_body<0, G>(p, t); } \
    extern "C" __global__ void __launch_bounds__(128) attnt_f16_##G(AttP p, u32 t) { attnt_body<1, G>(p, t); } \
    extern "C" __global__ void __launch_bounds__(128) attnt_q8_##G(AttP p, u32 t) { attnt_body<2, G>(p, t); }
ATTNT(1)
ATTNT(2)
ATTNT(3)

// Merges the splits with the sink (a logit with a zero value) and gates the result:
// out[tok][hh * 128 + c] = o * sigmoid(gate). A block of 128 threads per (token, head).
extern "C" __global__ void attn_merge(const float* part, const float* sink, const float* gate, float* out, u32 nh, u32 ns, u32 sink_s, u32 gate_s) {
    u32 tok = blockIdx.y, hh = blockIdx.x, c = threadIdx.x;
    const float* pp = part + ((u64)tok * nh + hh) * ns * 130;
    float s0 = sink[(u64)tok * sink_s + hh];
    float m = s0;
    for (u32 s = 0; s < ns; s++) m = fmaxf(m, pp[s * 130 + 128]);
    float l = __expf(s0 - m), o = 0.f;
    for (u32 s = 0; s < ns; s++) {
        float ms = pp[s * 130 + 128];
        if (ms == -INFINITY) continue;
        float w = __expf(ms - m);
        l += w * pp[s * 130 + 129];
        o += w * pp[s * 130 + c];
    }
    float gv = gate[(u64)tok * gate_s + hh * 128 + c];
    out[(u64)tok * nh * 128 + hh * 128 + c] = o / l / (1.f + __expf(-gv));
}

// A float as an unsigned integer in the same order (NaN below everything, -inf above it).
__device__ __forceinline__ u32 ord_key(float f) {
    u32 b = __float_as_uint(f);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Sigmoid routing: per token (a warp), the k experts with the largest sigmoid(logit) + bias (ties
// to the lower index), in that order, weighted by their sigmoid scores renormalized, times scale.
// The choice compares integer keys (score order, then the lower index), so NaN scores (the
// lowest) cannot leave a slot empty.
extern "C" __global__ void route_k(const float* logits, const float* bias, int* ids, float* wts, u32 ne, u32 k, float scale, u32 t) {
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 tok = blockIdx.x * (blockDim.x >> 5) + warp;
    if (tok >= t) return;
    float sv[8];
    u64 key[8];
    u32 per = (ne + 31) / 32;
    for (u32 i = 0; i < per; i++) {
        u32 e = lane + 32 * i;
        float lg = e < ne ? logits[(u64)tok * ne + e] : 0.f;
        sv[i] = 1.f / (1.f + expf(-lg));
        key[i] = e < ne ? ((u64)(ord_key(sv[i] + bias[e]) + 1) << 32) | (0xffffffffu - e) : 0;
    }
    float sum = 0.f;
    for (u32 kk = 0; kk < k; kk++) {
        u64 best = 0;
        for (u32 i = 0; i < per; i++) best = key[i] > best ? key[i] : best;
        for (int o = 16; o > 0; o >>= 1) {
            u64 ob = __shfl_xor_sync(0xffffffffu, best, o);
            best = ob > best ? ob : best;
        }
        u32 bi = 0xffffffffu - (u32)best;
        float s = 0.f;
        if (bi % 32 == lane) {
            s = sv[bi / 32];
            key[bi / 32] = 0;
        }
        s = __shfl_sync(0xffffffffu, s, bi % 32);
        s = s == s ? s : 0.f;
        sum += s;
        if (lane == 0) {
            ids[tok * k + kk] = (int)bi;
            wts[tok * k + kk] = s;
        }
    }
    __syncwarp();
    if (lane < k) wts[tok * k + lane] = sum > 0.f ? wts[tok * k + lane] / sum * scale : 0.f;
}

// The MoE segments of a prefill pass (one block of 1024 threads): per expert its routed slots
// (tok * k + i), contiguous from offs[e] (the order inside a segment is not fixed; nothing depends
// on it), inv[slot] its row; tiles of up to 64 rows per expert.
extern "C" __global__ void moe_plan(const int* ids, u32 n, u32 ne, int* perm, int* inv, Tile* tiles, u32* ntiles, u32* cnt) {
    __shared__ u32 c[256], off[257], fill[256], toff[257];
    for (u32 e = threadIdx.x; e < ne; e += blockDim.x) {
        c[e] = 0;
        fill[e] = 0;
    }
    __syncthreads();
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) atomicAdd(&c[ids[i]], 1u);
    __syncthreads();
    if (threadIdx.x == 0) {
        off[0] = 0;
        toff[0] = 0;
        for (u32 e = 0; e < ne; e++) {
            off[e + 1] = off[e] + c[e];
            toff[e + 1] = toff[e] + (c[e] + 63) / 64;
        }
        *ntiles = toff[ne];
    }
    __syncthreads();
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
        u32 e = ids[i];
        u32 at = off[e] + atomicAdd(&fill[e], 1u);
        perm[at] = (int)i;
        inv[i] = (int)at;
    }
    __syncthreads();
    for (u32 e = threadIdx.x; e < ne; e += blockDim.x) {
        cnt[e] = c[e];
        for (u32 tt = 0; tt < (c[e] + 63) / 64; tt++) {
            Tile tl;
            tl.e = e;
            tl.r0 = off[e] + 64 * tt;
            tl.n = min(64u, c[e] - 64 * tt);
            tiles[toff[e] + tt] = tl;
        }
    }
}

// perm (slot ids) to the tokens the rows read, and their routing weights.
extern "C" __global__ void moe_rows(const int* perm, const float* wts, int* tok, float* wrow, u32 n, u32 k) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        tok[i] = perm[i] / (int)k;
        wrow[i] = wts[perm[i]];
    }
}

// y[tok] = sum over its k slots (in order) of d[inv[slot]].
extern "C" __global__ void moe_combine(const float* d, const int* inv, float* y, u32 h, u32 k, u32 t) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t * h) return;
    u32 tok = i / h, c = i % h;
    float a = 0.f;
    for (u32 s = 0; s < k; s++) a += d[(u64)inv[tok * k + s] * h + c];
    y[i] = a;
}

// logits[tok][0..u] = cap tanh(l / cap), compacted from rows of v.
// A pass's rows after `moe_dnt_K`: y[tok][r] = the sum over the token's slots, in their order,
// of weight times d[slot][r], as `moe_dn_K` adds them.
extern "C" __global__ void moe_dsum(W w, const int* ids, const float* wts, const float* d, float* y, u32 h, u32 k, u32 t, u32 ys) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t * h) return;
    u32 tok = i / h, r = i % h;
    float tot = 0.f;
    for (u32 sl = 0; sl < k; sl++) {
        u32 slot = tok * k + sl;
        tot = __fmaf_rn(dn_wf(w, wts, slot, ids[slot]), d[(u64)slot * h + r], tot);
    }
    y[(u64)tok * ys + r] = tot;
}

extern "C" __global__ void softcap_k(const float* l, float* out, u32 v, u32 u, u32 t, float cap) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)t * u) return;
    u64 tok = i / u, c = i % u;
    float x = l[tok * v + c];
    out[i] = cap > 0.f ? cap * tanh_acc(x / cap) : x;
}

// LoRA updates beside projections: y[tok] += st[0] * B (A x[tok]) for each job, `a` [r, n_in],
// `bt` B transposed [r, n_out], r <= 256, n_in a multiple of 4; `st` the update's strength,
// written by the host before each pass; the jobs of a launch have different outputs. A block
// per (token, 2048 columns of y, job) of whole warps: warp w takes the ranks w, w + nw, ..., its
// lanes four elements in every 128 of A[k] . x; then every thread adds four columns of B^T u.
// The sums are the same whatever the pass's token count, so a token of a pass of several is the
// token of a pass of its own.
struct LoraJob {
    const float* a;
    const float* bt;
    const float* st;
    const float* x;
    float* y;
    u32 n_in, n_out, r, xs, ys, pad;
};
struct LoraJobs {
    LoraJob j[8];
};
extern "C" __global__ void __launch_bounds__(512) lora_k(LoraJobs p) {
    __shared__ float u[256];
    const LoraJob& q = p.j[blockIdx.z];
    u32 c0 = blockIdx.y * 2048u;
    if (c0 >= q.n_out) return;
    u32 tok = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const float* xr = q.x + (u64)tok * q.xs;
    float s = q.st[0];
    for (u32 k = warp; k < q.r; k += nw) {
        const float* ak = q.a + (u64)k * q.n_in;
        float acc = 0.f;
#pragma unroll 4
        for (u32 i = 4 * lane; i < q.n_in; i += 128) {
            float4 av = *(const float4*)(ak + i), xv = *(const float4*)(xr + i);
            acc += av.x * xv.x + av.y * xv.y + av.z * xv.z + av.w * xv.w;
        }
        acc = warp_sum(acc);
        if (lane == 0) u[k] = acc * s;
    }
    __syncthreads();
    float* yr = q.y + (u64)tok * q.ys;
    u32 c1 = min(q.n_out, c0 + 2048u);
    if (((q.n_out | q.ys) & 3) == 0) {
        u32 o = c0 + 4 * threadIdx.x;
        if (o < c1) {
            float4 acc = *(float4*)(yr + o);
#pragma unroll 8
            for (u32 k = 0; k < q.r; k++) {
                float4 b = *(const float4*)(q.bt + (u64)k * q.n_out + o);
                float uk = u[k];
                acc.x += uk * b.x;
                acc.y += uk * b.y;
                acc.z += uk * b.z;
                acc.w += uk * b.w;
            }
            *(float4*)(yr + o) = acc;
        }
    } else {
        // (Rows that are not whole float4s: a column at a time.)
        for (u32 o = c0 + threadIdx.x; o < c1; o += blockDim.x) {
            float acc = 0.f;
            for (u32 k = 0; k < q.r; k++) acc += u[k] * q.bt[(u64)k * q.n_out + o];
            yr[o] += acc;
        }
    }
}
#endif // GGML_ONLY

// (`Backend::matvec_packed`'s launch: `mvj_201` of the module compiled with `PACKED_MXFP4`.)
