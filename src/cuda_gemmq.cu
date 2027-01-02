// The int8 prefill GEMM of the language models' plans (`gemmq*_K`, and `gemmqp*_K` over a gate /
// up pair; appended to `inkling_cuda.cu` in the `GGML_ONLY` modules, for the formats whose stored
// values are 8-bit integers with a scale per 16 or 32: Q4_K, Q5_K, Q6_K, Q8_0, Q3_K, IQ4_XS,
// IQ4_NL, IQ3_S, IQ3_XXS, and on request IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M).
//
// Y[m][n] (+)= sum_k X[m][k] W[n][k] with X rounded to int8 per block of 32 as the decode plans'
// int8 matvecs round it (`dq8_x`: q = round(x 127 / amax), per block d = amax / 127 and d sum q)
// and the weights as the integers the format stores. A 32-wide K step is one
// `mma.m16n8k32.s8` per 16 x 8 outputs (two `m16n8k16` for the formats with a scale per 16), and
// the step's integer sums are scaled in f32: sum += (float)C * d_x[m] * s_w[n], plus for the
// formats with a minimum d_x sum_q[m] * min_w[n]. Against the f16 GEMM (`gemmh_K`) a step is half
// the MMAs, an integer MMA with nothing carried in issues faster than an f16 one summing in f32,
// the weights' unpacking is shifts and masks, and the activations' tile is half the bytes; the
// price is the rounding of x to 8 bits a block, the decode kernels' and llama.cpp's.
//
// Stream-K as `gemmhk_K` (the grid's blocks take equal shares of every tile's steps, tiles in
// order, rows fastest), without the second pass: a block that takes a tile from a later step on
// (only its first tile) leaves its sums in `fix` and then writes `seq` to its word of `st`; the
// block that began the tile (it ends its share there) waits for the words of the blocks after
// it up to the tile's end and adds their sums in the blocks' order, so the results do not
// depend on timing, and then applies whatever follows the sums (the pair's activation). The
// blocks of a launch are all resident (one per SM: `gemmq_launch` in `cuda.rs`); a block that
// waited 2^24 polls sets `*flag` and the host declines the step.

#define QLD 48 // bytes per shared row of 32 int8: ldmatrix rows on distinct banks
struct GemmQ {
    const u8* xq;     // rows of n_in int8, n_in apart
    const float2* xd; // rows of n_in / 32: (d, d sum q)
    float* y;
    u32* st;
    u32* flag;
    u32 n_in, n_out, rows, ys, mode, seq;
    // A pair's outputs also rounded as `dq8_t` rounds them (rows of n_out int8 and n_out / 32
    // pairs), for the int8 GEMM after it; null: not. Tiles whose warps hold 32 outputs only.
    u8* oq;
    float2* od;
};

template <int K>
__device__ __forceinline__ constexpr bool has_gemmq() {
    return K == K_Q4_K || K == K_Q5_K || K == K_Q6_K || K == K_Q8_0 || K == K_Q3_K || K == K_IQ4_XS || K == K_IQ4_NL || K == K_IQ3_S ||
           K == K_IQ3_XXS || K == K_IQ2_XXS || K == K_IQ2_XS || K == K_IQ2_S || K == K_IQ1_S || K == K_IQ1_M;
}
// Formats with a scale per 16 values: two 16-wide MMAs a step.
template <int K>
__device__ __forceinline__ constexpr bool gq_k16() {
    return K == K_Q6_K || K == K_Q3_K || K == K_IQ2_XS || K == K_IQ2_S || K == K_IQ1_M;
}
// Formats with a minimum per block.
template <int K>
__device__ __forceinline__ constexpr bool gq_min() {
    return K == K_Q4_K || K == K_Q5_K;
}

// The bytes of half `h` (16 values) of block `b` of a row, and for h = 0 the block's header.
struct GqRaw {
    uint4 hd;
    u32 a[5], c[5];
    u32 fs;
};
// 16 bytes at a 2-byte aligned p as 4 aligned words and the last two bytes: nothing past
// p + 16 is read (`ld32x8_h`'s reason: a matrix may end with its allocation's page).
__device__ __forceinline__ void gq_ld16(const u8* p, u32* r) {
    u32 odd = (u32)(u64)p & 2;
    const u32* a = (const u32*)((u64)p & ~(u64)3);
#pragma unroll
    for (int j = 0; j < 4; j++) r[j] = a[j];
    r[4] = *(const u16*)((const u8*)(a + 4) - (2 - odd));
}
// Four 4-bit indices (a byte each) as their four values of IQ4's table (`kvalues_iq4nl_w`: the
// 16 values as 4 words): the low three bits select among 8 bytes, the fourth the half.
__device__ __forceinline__ u32 gq_iq4(u32 idx) {
    u32 t = (idx | (idx >> 4)) & 0x00ff00ffu, sel = (t | (t >> 8)) & 0xffffu;
    u32 lo = __byte_perm(kvalues_iq4nl_w[0], kvalues_iq4nl_w[1], sel), hi = __byte_perm(kvalues_iq4nl_w[2], kvalues_iq4nl_w[3], sel);
    u32 m = ((idx >> 3) & 0x01010101u) * 0xffu;
    return (lo & ~m) | (hi & m);
}
// Four magnitudes (a byte each) negated where the bit of `s4` is set.
__device__ __forceinline__ u32 gq_signs(u32 gw, u32 s4) {
    u32 m = ((s4 * 0x00204081u) & 0x01010101u) * 0xffu;
    return __vsub4(gw ^ m, m);
}
template <int K>
__device__ __forceinline__ void gq_load(const u8* row, u32 b, u32 h, GqRaw& r) {
    u32 sub = b & 7;
    if constexpr (K == K_Q3_K) {
        const u8* B = row + 110 * (b >> 3);
        const u8* pq = B + 32 + 32 * (sub >> 2) + 16 * h;
        r.fs = 8 * ((u32)(u64)pq & 2);
        gq_ld16(pq, r.a);
        gq_ld16(B + 16 * h, r.c);
        if (h == 0) {
            r.hd.x = __float_as_uint(dqs<K>(row, b, 0).x);
            r.hd.y = __float_as_uint(dqs<K>(row, b, 1).x);
        }
    } else if constexpr (K == K_IQ4_XS) {
        // The block's 16 bytes: the low nibbles are its first 16 values, the high ones the rest.
        const uint2* B = (const uint2*)(row + 136 * (b >> 3));
        uint2 u0 = B[1 + 2 * sub], u1 = B[2 + 2 * sub];
        r.a[0] = u0.x, r.a[1] = u0.y, r.a[2] = u1.x, r.a[3] = u1.y;
        if (h == 0) r.hd.x = __float_as_uint(dqs<K>(row, b, 0).x);
    } else if constexpr (K == K_IQ4_NL) {
        const u8* B = row + 18 * b;
        r.fs = 8 * ((u32)(u64)(B + 2) & 2);
        gq_ld16(B + 2, r.a);
        if (h == 0) r.hd.x = rd16(B);
    } else if constexpr (K == K_IQ1_S || K == K_IQ1_M) {
        // Each 8-value grid has an offset of +/- 1/8. Keep the values as exact integers
        // (8 * grid +/- 1, as in MQ::load) and apply the factor of 1/8 in the scale.
        if constexpr (K == K_IQ1_S) {
            const u8* B = row + 50 * (b >> 3);
            r.a[0] = rd16(B + 2 + 4 * sub + 2 * h);
            r.a[1] = rd16(B + 34 + 2 * sub);
        } else {
            const u8* B = row + 56 * (b >> 3);
            r.a[0] = rd16(B + 4 * sub + 2 * h);
            r.a[1] = B[32 + 2 * sub + h];
        }
        if (h == 0) {
            r.hd.x = __float_as_uint(dqs<K>(row, b, 0).x * 0.125f);
            if constexpr (gq_k16<K>()) r.hd.y = __float_as_uint(dqs<K>(row, b, 1).x * 0.125f);
        }
    } else if constexpr (K == K_IQ2_XS || K == K_IQ2_S || K == K_IQ2_XXS) {
        // Two 8-value grids per half. Gather the indices before the table lookups.
        if constexpr (K == K_IQ2_XS) {
            const u8* B = row + 74 * (b >> 3);
            r.a[0] = rd32h(B + 2 + 8 * sub + 4 * h);
        } else if constexpr (K == K_IQ2_S) {
            const u8* B = row + 82 * (b >> 3);
            r.a[0] = rd16(B + 2 + 4 * sub + 2 * h);
            r.a[1] = B[66 + sub];
            r.a[2] = rd16(B + 34 + 4 * sub + 2 * h);
        } else {
            const u8* B = row + 66 * (b >> 3);
            r.a[0] = rd16(B + 2 + 8 * sub + 2 * h);
            r.a[1] = rd32h(B + 6 + 8 * sub);
        }
        if (h == 0) {
            r.hd.x = __float_as_uint(dqs<K>(row, b, 0).x);
            if constexpr (gq_k16<K>()) r.hd.y = __float_as_uint(dqs<K>(row, b, 1).x);
        }
    } else if constexpr (K == K_IQ3_S) {
        const u8* B = row + 110 * (b >> 3);
        r.a[0] = rd32h(B + 2 + 8 * sub + 4 * h);
        r.a[1] = B[66 + sub];
        r.a[2] = rd16(B + 74 + 4 * sub + 2 * h);
        if (h == 0) r.hd.x = __float_as_uint(dqs<K>(row, b, 0).x);
    } else if constexpr (K == K_IQ3_XXS) {
        const u8* B = row + 98 * (b >> 3);
        r.a[0] = rd32h(B + 2 + 8 * sub + 4 * h);
        r.a[1] = rd32h(B + 66 + 4 * sub);
        if (h == 0) r.hd.x = __float_as_uint(dqs<K>(row, b, 0).x);
    } else if constexpr (K == K_Q4_K) {
        const u8* B = row + 144 * (b >> 3);
        uint4 u = *(const uint4*)(B + 16 + 32 * (sub >> 1) + 16 * h);
        r.a[0] = u.x, r.a[1] = u.y, r.a[2] = u.z, r.a[3] = u.w;
        if (h == 0) r.hd = *(const uint4*)B;
    } else if constexpr (K == K_Q5_K) {
        const u8* B = row + 176 * (b >> 3);
        uint4 u = *(const uint4*)(B + 48 + 32 * (sub >> 1) + 16 * h);
        uint4 v = *(const uint4*)(B + 16 + 16 * h);
        r.a[0] = u.x, r.a[1] = u.y, r.a[2] = u.z, r.a[3] = u.w;
        r.c[0] = v.x, r.c[1] = v.y, r.c[2] = v.z, r.c[3] = v.w;
        if (h == 0) r.hd = *(const uint4*)B;
    } else if constexpr (K == K_Q6_K) {
        const u8* B = row + 210 * (b >> 3);
        u32 n = sub >> 2, qq = sub & 3;
        const u8* pl = B + 64 * n + 32 * (qq & 1) + 16 * h;
        r.fs = 8 * ((u32)(u64)pl & 2);
        gq_ld16(pl, r.a);
        gq_ld16(B + 128 + 32 * n + 16 * h, r.c);
        // The two halves' scale bytes and d.
        if (h == 0) r.hd.x = rd16(B + 192 + 8 * n + 2 * qq) | (rd16(B + 208) << 16);
    } else {
        const u8* B = row + 34 * b;
        const u8* p = B + 2 + 16 * h;
        r.fs = 8 * ((u32)(u64)p & 2);
        gq_ld16(p, r.a);
        if (h == 0) r.hd.x = rd16(B);
    }
}
// The 16 values as int8 (`q`), and for h = 0 the block's scales (`s`): (scale, minimum), or the
// scales of its two halves (gq_k16).
template <int K>
__device__ __forceinline__ void gq_unpack(u32 b, u32 h, const GqRaw& r, uint4& q, float2& s) {
    u32 sub = b & 7;
    if constexpr (K == K_Q3_K) {
        // Two bits and a bit of the mask a value: q - 4 without the bit.
        u32 n = sub >> 2, jj = sub & 3;
        u32 v[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            u32 u = __funnelshift_r(r.a[i], r.a[i + 1], r.fs + 2 * jj);
            u32 hm = __funnelshift_r(r.c[i], r.c[i + 1], r.fs + 4 * n + jj);
            v[i] = (u & 0x03030303u) | ((~hm & 0x01010101u) * 0xfcu);
        }
        q = make_uint4(v[0], v[1], v[2], v[3]);
        if (h == 0) s = make_float2(__uint_as_float(r.hd.x), __uint_as_float(r.hd.y));
    } else if constexpr (K == K_IQ4_XS || K == K_IQ4_NL) {
        u32 v[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            u32 w = K == K_IQ4_NL ? __funnelshift_r(r.a[i], r.a[i + 1], r.fs) : r.a[i];
            v[i] = gq_iq4((w >> (4 * h)) & 0x0f0f0f0fu);
        }
        q = make_uint4(v[0], v[1], v[2], v[3]);
        if (h == 0) s = make_float2(K == K_IQ4_NL ? h2f((u16)r.hd.x) : __uint_as_float(r.hd.x), 0.f);
    } else if constexpr (K == K_IQ1_S || K == K_IQ1_M) {
        u32 v[4];
#pragma unroll
        for (int l = 0; l < 2; l++) {
            u32 hh = K == K_IQ1_S ? 3 * (2 * h + l) : 4 * l;
            u32 sign = K == K_IQ1_S ? 15 : 4 * l + 3;
            u32 delta = ((r.a[1] >> sign) & 1) ? 0xffffffffu : 0x01010101u;
            u64 grid = iq1s_grid[((r.a[0] >> (8 * l)) & 255) | (((r.a[1] >> hh) & 7) << 8)];
            v[2 * l] = iq1x8((u32)grid, delta);
            v[2 * l + 1] = iq1x8((u32)(grid >> 32), delta);
        }
        q = make_uint4(v[0], v[1], v[2], v[3]);
        if (h == 0) s = make_float2(__uint_as_float(r.hd.x), gq_k16<K>() ? __uint_as_float(r.hd.y) : 0.f);
    } else if constexpr (K == K_IQ2_XS || K == K_IQ2_S || K == K_IQ2_XXS) {
        u32 v[4];
#pragma unroll
        for (int l = 0; l < 2; l++) {
            u64 grid;
            u32 sg;
            if constexpr (K == K_IQ2_XS) {
                u32 x = (r.a[0] >> (16 * l)) & 0xffffu;
                grid = iq2xs_grid[x & 511];
                sg = ksign(x >> 9);
            } else if constexpr (K == K_IQ2_S) {
                grid = iq2s_grid[((r.a[0] >> (8 * l)) & 255) | ((r.a[1] << (8 - 4 * h - 2 * l)) & 0x300)];
                sg = (r.a[2] >> (8 * l)) & 255;
            } else {
                grid = iq2xxs_grid[(r.a[0] >> (8 * l)) & 255];
                sg = ksign((r.a[1] >> (7 * (2 * h + l))) & 127);
            }
            v[2 * l] = gq_signs((u32)grid, sg & 15);
            v[2 * l + 1] = gq_signs((u32)(grid >> 32), sg >> 4);
        }
        q = make_uint4(v[0], v[1], v[2], v[3]);
        if (h == 0) s = make_float2(__uint_as_float(r.hd.x), gq_k16<K>() ? __uint_as_float(r.hd.y) : 0.f);
    } else if constexpr (K == K_IQ3_S || K == K_IQ3_XXS) {
        // Four grid entries of four magnitudes, a sign bit a value.
        u32 v[4];
#pragma unroll
        for (int l = 0; l < 4; l++) {
            u32 ix = (r.a[0] >> (8 * l)) & 255u;
            if constexpr (K == K_IQ3_S) {
                ix |= (r.a[1] << (8 - (4 * h + l))) & 256u;
                v[l] = gq_signs(iq3s_grid[ix], (r.a[2] >> (4 * l)) & 15u);
            } else {
                u32 sg = ksign((r.a[1] >> (7 * (2 * h + (l >> 1)))) & 127u);
                v[l] = gq_signs(iq3xxs_grid[ix], (sg >> (4 * (l & 1))) & 15u);
            }
        }
        q = make_uint4(v[0], v[1], v[2], v[3]);
        if (h == 0) s = make_float2(__uint_as_float(r.hd.x), 0.f);
    } else if constexpr (K == K_Q4_K || K == K_Q5_K) {
        u32 sh = 4 * (sub & 1);
        u32 v[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            v[i] = (r.a[i] >> sh) & 0x0f0f0f0fu;
            if constexpr (K == K_Q5_K) v[i] |= ((r.c[i] >> sub) & 0x01010101u) << 4;
        }
        q = make_uint4(v[0], v[1], v[2], v[3]);
        if (h == 0) {
            const uint4 hd = r.hd;
            u32 sh8 = 8 * (sub & 3), sc, mn;
            if (sub < 4) {
                sc = (hd.y >> sh8) & 63;
                mn = (hd.z >> sh8) & 63;
            } else {
                u32 c = hd.w >> sh8;
                sc = (c & 15) | (((hd.y >> sh8) >> 6 & 3) << 4);
                mn = ((c >> 4) & 15) | (((hd.z >> sh8) >> 6 & 3) << 4);
            }
            s = make_float2(h2f(hd.x & 0xffff) * (float)sc, -h2f(hd.x >> 16) * (float)mn);
        }
    } else if constexpr (K == K_Q6_K) {
        u32 qq = sub & 3;
        u32 v[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            u32 ul = __funnelshift_r(r.a[i], r.a[i + 1], r.fs) >> (4 * (qq >> 1));
            u32 uh = __funnelshift_r(r.c[i], r.c[i + 1], r.fs) >> (2 * qq);
            v[i] = __vsub4((ul & 0x0f0f0f0fu) | ((uh & 0x03030303u) << 4), 0x20202020u);
        }
        q = make_uint4(v[0], v[1], v[2], v[3]);
        if (h == 0) {
            float d = h2f((u16)(r.hd.x >> 16));
            s = make_float2(d * (float)(signed char)(r.hd.x & 255), d * (float)(signed char)((r.hd.x >> 8) & 255));
        }
    } else {
        u32 v[4];
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] = __funnelshift_r(r.a[i], r.a[i + 1], r.fs);
        q = make_uint4(v[0], v[1], v[2], v[3]);
        if (h == 0) s = make_float2(h2f((u16)r.hd.x), 0.f);
    }
}

__device__ __forceinline__ void gq_mma32(int* c, const u32* a, u32 b0, u32 b1) {
    int z = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
}
__device__ __forceinline__ void gq_mma16(int* c, u32 a0, u32 a1, u32 b) {
    int z = 0;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b), "r"(z));
}
__device__ __forceinline__ void gq_cp(void* dst, const void* src, bool ok) {
    u32 a = (u32)__cvta_generic_to_shared(dst);
    int n = ok ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(a), "l"(src), "r"(n));
}

// The blocks' shares: block g of G takes units [k0, k1) of tiles * ceil(n_in / 32 / ku), a unit
// being `ku` 32-wide steps, over tiles of bm rows x bn outputs.
__device__ __forceinline__ u64 gq_units(const GemmQ& p, u32 bm, u32 bn, u32 ku) {
    u64 tiles = (u64)((p.n_out + bn - 1) / bn) * ((p.rows + bm - 1) / bm);
    return tiles * ((p.n_in / 32 + ku - 1) / ku);
}
__device__ __forceinline__ void gq_range(const GemmQ& p, u32 g, u32 G, u32 bm, u32 bn, u32 ku, u64& k0, u64& k1) {
    u64 W = gq_units(p, bm, bn, ku);
    k0 = W * g / G;
    k1 = W * (g + 1) / G;
}

// A tile is BM rows x BN weight rows on NTH / 32 warps, WNW of them along the weight rows: each
// warp (BM / (NTH / 32 / WNW)) rows x (BN / WNW) weight rows, MT x NT MMA tiles of 16 x 8.
// PAIR (a gate / up pair, `gemmqp*_K`): the first half of a warp's weight rows are rows of the
// gate matrix and the second half the same rows of the up matrix, so a thread holds both sums
// of an output and writes act(gate) * up; the tile then covers BN / 2 outputs.

// Weight row `pos` of the tile whose outputs start at n0: its bytes, and whether it exists.
template <int BN, int WNW, bool PAIR>
__device__ __forceinline__ const u8* gq_wrow(const W& w, const W& w2, const GemmQ& p, u32 n0, u32 pos, bool& ok) {
    if constexpr (PAIR) {
        constexpr u32 CW = BN / WNW, H = CW / 2;
        u32 c = pos % CW, r = n0 + (pos / CW) * H + c % H;
        ok = r < p.n_out;
        const W& m = c >= H ? w2 : w;
        return m.q + (u64)min(r, p.n_out - 1) * m.rb;
    } else {
        u32 r = n0 + pos;
        ok = r < p.n_out;
        return w.q + (u64)min(r, p.n_out - 1) * w.rb;
    }
}

// A 32-wide step of a warp: `A` / `B` the tile's activation / weight rows at the step's 32
// bytes (rows `qs` bytes apart), `Ax` / `Bx` the step's scales (the activations' with rows g and
// g + 8 of a group of 16 side by side).
template <int K, int MT, int NT>
__device__ __forceinline__ void gq_step(float (&acc)[MT][NT][4], const u8* A, const float2* Ax, const u8* B, const float2* Bx, u32 qs,
                                        u32 wm, u32 wn, u32 lane) {
    u32 g8 = lane >> 2, c4 = lane & 3;
    u32 af[MT][4];
    float4 xs[MT];
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
        u32 r = wm + 16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1);
        ldsm_x4(af[mt], A + r * qs + 16 * (lane >> 4));
        xs[mt] = *(const float4*)(Ax + wm + 16 * mt + 2 * g8);
    }
#pragma unroll
    for (int np = 0; np < NT / 2; np++) {
        u32 r = wn + 16 * np + (lane & 7) + 8 * (lane >> 4);
        u32 t4[4];
        ldsm_x4(t4, B + r * qs + 16 * ((lane >> 3) & 1));
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            int nt = 2 * np + hh;
            // The scales of weight rows 2 c4 and 2 c4 + 1 of the 8.
            float4 ws = *(const float4*)(Bx + wn + 8 * nt + 2 * c4);
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                float* a = acc[mt][nt];
                float d0 = xs[mt].x, d1 = xs[mt].z;
                if constexpr (gq_k16<K>()) {
                    int c0[4], c1[4];
                    gq_mma16(c0, af[mt][0], af[mt][1], t4[2 * hh]);
                    gq_mma16(c1, af[mt][2], af[mt][3], t4[2 * hh + 1]);
                    a[0] = fmaf((float)c1[0] * d0, ws.y, fmaf((float)c0[0] * d0, ws.x, a[0]));
                    a[1] = fmaf((float)c1[1] * d0, ws.w, fmaf((float)c0[1] * d0, ws.z, a[1]));
                    a[2] = fmaf((float)c1[2] * d1, ws.y, fmaf((float)c0[2] * d1, ws.x, a[2]));
                    a[3] = fmaf((float)c1[3] * d1, ws.w, fmaf((float)c0[3] * d1, ws.z, a[3]));
                } else {
                    int c[4];
                    gq_mma32(c, af[mt], t4[2 * hh], t4[2 * hh + 1]);
                    a[0] = fmaf((float)c[0] * d0, ws.x, a[0]);
                    a[1] = fmaf((float)c[1] * d0, ws.z, a[1]);
                    a[2] = fmaf((float)c[2] * d1, ws.x, a[2]);
                    a[3] = fmaf((float)c[3] * d1, ws.z, a[3]);
                    if constexpr (gq_min<K>()) {
                        float s0 = xs[mt].y, s1 = xs[mt].w;
                        a[0] = fmaf(s0, ws.y, a[0]);
                        a[1] = fmaf(s0, ws.w, a[1]);
                        a[2] = fmaf(s1, ws.y, a[2]);
                        a[3] = fmaf(s1, ws.w, a[3]);
                    }
                }
            }
        }
    }
}

// The end of a block's units of a tile. `part`: the block took the tile from a later unit on,
// and its sums go to its scratch tile, then its word; else it writes the outputs, after adding
// (`open`: the tile's units end in later blocks' shares, `kend` the tile's last unit + 1) the
// parts of those blocks, in order.
template <int BM, int BN, int NTH, int WNW, bool PAIR, int KU>
__device__ __forceinline__ void gq_finish(const W& w, const W& w2, const GemmQ& p, float (&acc)[BM / (NTH / 32 / WNW) / 16][BN / (8 * WNW)][4],
                                          u32 m0, u32 n0, bool part, bool open, float* fix, u64 kend, const u32* map = nullptr) {
    constexpr int WMW = NTH / 32 / WNW, RPW = BM / WMW, MT = RPW / 16, NT = BN / (8 * WNW);
    constexpr int BNE = PAIR ? BN / 2 : BN;
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, c4 = lane & 3;
    u32 wm = (warp / WNW) * RPW, wn = (warp % WNW) * (BN / WNW);
    // A 256-row tile keeps 128 accumulators per thread. Bundling
    // those values into vectors spills registers on paired projections.
    constexpr bool vector_sums = BM <= 128;
    u32 g = blockIdx.x;
    if (part) {
        if constexpr (vector_sums) {
            // The block reading these sums owns the same MMA fragments.
            // Store one float4 per thread in thread order so both transfers
            // are contiguous. The scratch still holds exactly one tile.
            static_assert(MT * NT * NTH * 4 == BM * BN);
            float4* f = (float4*)(fix + (u64)g * BM * BN);
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    const float* a = acc[mt][nt];
                    f[(mt * NT + nt) * NTH + tid] = make_float4(a[0], a[1], a[2], a[3]);
                }
        } else {
            float* f = fix + (u64)g * BM * BN;
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        u32 lr = wm + 16 * mt + g8 + 8 * (q >> 1), lc = wn + 8 * nt + 2 * c4 + (q & 1);
                        f[lr * BN + lc] = acc[mt][nt][q];
                    }
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            *(volatile u32*)(p.st + g) = p.seq;
        }
        return;
    }
    if (open) {
        // floor(W * h / G) < kend iff W * h < kend * G. Only when
        // W < G can a block own no units and publish no partial sum.
        const u64 G = gridDim.x, W = gq_units(p, BM, BNE, KU);
        for (u32 h = g + 1; h < G && W * h < kend * G; h++) {
            if (W < G && W * h / G == W * (h + 1) / G) continue;
            if (tid == 0) {
                u32 n = 0;
                while (*(volatile u32*)(p.st + h) != p.seq)
                    if (++n >> 24) {
                        *p.flag = 1u;
                        break;
                    }
            }
            __syncthreads();
            if constexpr (vector_sums) {
                const float4* f = (const float4*)(fix + (u64)h * BM * BN);
#pragma unroll
                for (int mt = 0; mt < MT; mt++)
#pragma unroll
                    for (int nt = 0; nt < NT; nt++) {
                        float4 v = f[(mt * NT + nt) * NTH + tid];
                        acc[mt][nt][0] += v.x;
                        acc[mt][nt][1] += v.y;
                        acc[mt][nt][2] += v.z;
                        acc[mt][nt][3] += v.w;
                    }
            } else {
                const float* f = fix + (u64)h * BM * BN;
#pragma unroll
                for (int mt = 0; mt < MT; mt++)
#pragma unroll
                    for (int nt = 0; nt < NT; nt++)
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            u32 lr = wm + 16 * mt + g8 + 8 * (q >> 1), lc = wn + 8 * nt + 2 * c4 + (q & 1);
                            acc[mt][nt][q] += f[lr * BN + lc];
                        }
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < (PAIR ? NT / 2 : NT); nt++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                u32 rr = m0 + wm + 16 * mt + g8 + 8 * (q >> 1);
                u32 cc = n0 + (PAIR ? wn / 2 : wn) + 8 * nt + 2 * c4 + (q & 1);
                float v = acc[mt][nt][q] * w.f;
                if constexpr (PAIR) {
                    // dglu's: SiLU, or the tanh GELU (mode 1). (The output stays in the gate's
                    // place for the rounding below.)
                    float act = p.mode ? v / (1.0f + expf(-2.0f * (0.7978845608f * (v + 0.044715f * v * v * v)))) : v / (1.0f + expf(-v));
                    v = act * (acc[mt][nt + NT / 2][q] * w2.f);
                    acc[mt][nt][q] = v;
                    // Grouped pairs only need the rounded values below.
                    if (!map && rr < p.rows && cc < p.n_out) p.y[(u64)rr * p.ys + cc] = v;
                } else if (rr < p.rows && cc < p.n_out) {
                    float* o = p.y + (u64)(map ? map[rr] : rr) * p.ys + cc;
                    *o = p.mode ? *o + v : v;
                }
            }
    if constexpr (PAIR && BN / WNW == 64) {
        // A warp's outputs of a row are 32 in a row (a block of 32 for the GEMM after): the
        // quad of lanes g8 holds them, 8 a lane. `dq8_t`'s rounding (max |v|, 127 / max rounded,
        // q = round(v that), d = max / 127, d sum q), its bits, and its flag for values that are
        // not finite.
        if (p.oq) {
            u32 cb = n0 + wn / 2, nbo = p.n_out / 32;
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int hr = 0; hr < 2; hr++) {
                    u32 rr = m0 + wm + 16 * mt + g8 + 8 * hr;
                    float am = 0.f;
                    u32 top = 0;
#pragma unroll
                    for (int nt = 0; nt < NT / 2; nt++)
#pragma unroll
                        for (int j = 0; j < 2; j++) {
                            float v = acc[mt][nt][2 * hr + j];
                            am = fmaxf(am, fabsf(v));
                            top = max(top, __float_as_uint(v) & 0x7fffffffu);
                        }
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    top = max(top, __shfl_xor_sync(0xffffffffu, top, 1));
                    top = max(top, __shfl_xor_sync(0xffffffffu, top, 2));
                    float inv = am > 0.f ? __fdiv_rn(127.f, am) : 0.f;
                    int sq = 0;
                    u32 by[NT / 2];
#pragma unroll
                    for (int nt = 0; nt < NT / 2; nt++) {
                        int q0 = (int)roundf(__fmul_rn(acc[mt][nt][2 * hr], inv)), q1 = (int)roundf(__fmul_rn(acc[mt][nt][2 * hr + 1], inv));
                        sq += q0 + q1;
                        by[nt] = (u32)(q0 & 255) | ((u32)(q1 & 255) << 8);
                    }
                    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
                    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
                    if (rr < p.rows && cb < p.n_out) {
                        u32 row = map ? map[rr] : rr;
                        u8* orow = p.oq + (u64)row * p.n_out + cb;
#pragma unroll
                        for (int nt = 0; nt < NT / 2; nt++) *(u16*)(orow + 8 * nt + 2 * c4) = (u16)by[nt];
                        if (c4 == 0) {
                            float d = __fdiv_rn(am, 127.f);
                            p.od[(u64)row * nbo + cb / 32] = make_float2(d, __fmul_rn(d, (float)sq));
                            if (top >= 0x7f800000u) *p.flag = 1u;
                        }
                    }
                }
        }
    }
}

// ---- `gemmq*_K` with a step at a time: steps [kb0, kb1) of the tile at rows m0 and outputs n0.
// Two stages of shared memory: the next step's activations come in by cp.async and its weight
// bytes are loaded into registers before the current step's MMAs, and unpacked after them.
// On GB10 a pair of consecutive Q4_K or Q5_K steps shares a load.
template <int K>
__device__ __forceinline__ constexpr bool gq_packed_pair() {
#if __CUDA_ARCH__ == 1210
    return K == K_Q4_K || K == K_Q5_K;
#else
    return false;
#endif
}
template <int K, int BM, int BN, int NTH, int WNW, bool PAIR>
__device__ __forceinline__ void gemmq_seg(const W& w, const W& w2, const GemmQ& p, u32 m0, u32 n0, u32 kb0, u32 kb1, float* fix, u64 kend) {
    constexpr int WMW = NTH / 32 / WNW, RPW = BM / WMW;
    constexpr int MT = RPW / 16, NT = BN / (8 * WNW);
    constexpr int AR = BM > NTH ? BM / NTH : 1, BU = 2 * BN > NTH ? 2 * BN / NTH : 1;
    extern __shared__ __align__(16) u8 gq_dyn[];
    u8* const Aq = gq_dyn;
    float2* const Ax = (float2*)(Aq + 2 * BM * QLD);
    u8* const Bq = (u8*)(Ax + 2 * BM);
    float2* const Bx = (float2*)(Bq + 2 * BN * QLD);
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    u32 nb = p.n_in / 32;
    auto load_a = [&](u32 b, u32 st) {
        if constexpr (!PAIR) {
            // A row's 32 bytes by two neighbouring threads: a warp's copy is 16 whole sectors,
            // where a thread's two copies of 16 bytes were each half of 32 sectors. (Measured
            // per kernel: the pairs ran slower so, 4096 x 12288 Q4_K 709 -> 781 us.)
#pragma unroll
            for (int i = 0; i < 2 * AR; i++) {
                u32 e = tid + NTH * i, r = e >> 1, hf = e & 1;
                if (BM < NTH && r >= BM) break;
                bool ok = m0 + r < p.rows;
                u64 row = min(m0 + r, p.rows - 1);
                cp16(Aq + (st * BM + r) * QLD + 16 * hf, p.xq + row * p.n_in + 32 * b + 16 * hf, ok);
            }
        }
#pragma unroll
        for (int i = 0; i < AR; i++) {
            u32 r = tid + NTH * i;
            if (BM < NTH && r >= BM) break;
            bool ok = m0 + r < p.rows;
            u64 row = min(m0 + r, p.rows - 1);
            if constexpr (PAIR) {
                const u8* s = p.xq + row * p.n_in + 32 * b;
                u8* d = Aq + (st * BM + r) * QLD;
                cp16(d, s, ok);
                cp16(d + 16, s + 16, ok);
            }
            gq_cp(Ax + st * BM + ((r & ~15u) | ((r & 7) << 1) | ((r >> 3) & 1)), p.xd + row * nb + b, ok);
        }
        asm volatile("cp.async.commit_group;");
    };
    GqRaw raw[BU];
    const u8* wrow[BU];
    bool bok[BU];
#pragma unroll
    for (int i = 0; i < BU; i++) {
        u32 u = tid + NTH * i;
        wrow[i] = gq_wrow<BN, WNW, PAIR>(w, w2, p, n0, min(u >> 1, (u32)BN - 1), bok[i]);
        bok[i] = bok[i] && u < 2 * BN;
    }
    auto raw_b = [&](u32 b) {
#if __CUDA_ARCH__ == 1210
        // GB10: the wide Q8_0 matrices in Qwen4 benefit from both operands
        // two steps ahead. Two threads touch the ends of a 34-byte block.
        if constexpr (K == K_Q8_0 && !PAIR && BM == 256 && BN == 128 && NTH == 256) {
            bool ahead = (p.n_in == 2048 && p.n_out >= 8192) || (p.n_in == 8192 && (p.n_out == 256 || p.n_out >= 2048));
            if (ahead && b + 2 < kb1) {
                if (bok[0]) prefetch_l1(wrow[0] + (b + 2) * 34 + 32 * (tid & 1));
                if (m0 + tid < p.rows) prefetch_l1(p.xq + (u64)(m0 + tid) * p.n_in + 32 * (b + 2));
            }
        }
#endif
#pragma unroll
        for (int i = 0; i < BU; i++)
            if (bok[i]) gq_load<K>(wrow[i], b, (tid + NTH * i) & 1, raw[i]);
    };
    auto store_b = [&](u32 b, u32 st) {
#pragma unroll
        for (int i = 0; i < BU; i++) {
            u32 u = tid + NTH * i, br = u >> 1, h = u & 1;
            if (u >= 2 * BN) break;
            uint4 q = make_uint4(0u, 0u, 0u, 0u);
            float2 s = make_float2(0.f, 0.f);
            if (bok[i]) gq_unpack<K>(b, h, raw[i], q, s);
            *(uint4*)(Bq + (st * BN + br) * QLD + 16 * h) = q;
            if (h == 0) Bx[st * BN + br] = s;
        }
    };
    float acc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
        for (int b = 0; b < NT; b++)
#pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;
    u32 wm = (warp / WNW) * RPW, wn = (warp % WNW) * (BN / WNW);
    load_a(kb0, kb0 & 1);
    raw_b(kb0);
    store_b(kb0, kb0 & 1);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    for (u32 b = kb0; b < kb1; b++) {
        u32 st = b & 1;
        bool more = b + 1 < kb1;
        if (more) {
            // In Q4_K and Q5_K, two 32-column steps read the exact
            // same bytes. The first step of each segment always loads
            // its bytes above, even if Stream-K splits a pair.
            if (!gq_packed_pair<K>() || st) raw_b(b + 1);
            load_a(b + 1, st ^ 1);
        }
        gq_step<K, MT, NT>(acc, Aq + st * BM * QLD, Ax + st * BM, Bq + st * BN * QLD, Bx + st * BN, QLD, wm, wn, lane);
        if (more) store_b(b + 1, st ^ 1);
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
    }
    gq_finish<BM, BN, NTH, WNW, PAIR, 1>(w, w2, p, acc, m0, n0, kb0 != 0, kb1 < nb, fix, kend);
}
template <int K, int BM, int BN, int NTH, int WNW, bool PAIR>
__device__ __forceinline__ void gemmq_body(const W& w, const W& w2, const GemmQ& p, float* fix) {
    constexpr int BNE = PAIR ? BN / 2 : BN;
    u32 nb = p.n_in / 32, ntm = (p.rows + BM - 1) / BM;
    u64 k0, k1;
    gq_range(p, blockIdx.x, gridDim.x, BM, BNE, 1, k0, k1);
    while (k0 < k1) {
        u32 tile = (u32)(k0 / nb), kb0 = (u32)(k0 % nb);
        u32 kb1 = (u32)min((u64)nb, kb0 + (k1 - k0));
        gemmq_seg<K, BM, BN, NTH, WNW, PAIR>(w, w2, p, (tile % ntm) * BM, (tile / ntm) * BNE, kb0, kb1, fix, (u64)(tile + 1) * nb);
        k0 += kb1 - kb0;
    }
}

// Formats with GB10 tiles for small groups of routed experts.
template <int K>
__device__ __forceinline__ constexpr bool gq_small_group() {
#if __CUDA_ARCH__ == 1210
    return K == K_Q4_K || K == K_Q5_K || K == K_Q6_K || K == K_IQ4_XS;
#else
    return false;
#endif
}

// ---- `gemmq*_K` over groups of KS steps (a 256-wide superblock at KS 8): one stage of shared
// memory holds a group of the tile's activations and weights, every load of the group is issued
// at once (their latencies overlap: a step with its own loads and barrier is bound by them when
// its MMAs are few, as in a tile of 64 rows), then the group's steps run back to back. The
// blocks' shares are of groups [kg0, kg1). Two threads a weight row.
// `map` (`gemmqx_K`): tile row i reads activation row map[i] / adiv and writes output row map[i].
template <int K, int BM, int BN, int NTH, int WNW, bool PAIR, int KS>
__device__ __forceinline__ void gemmg_seg(const W& w, const W& w2, const GemmQ& p, u32 m0, u32 n0, u32 kg0, u32 kg1, float* fix, u64 kend,
                                          const u32* map = nullptr, u32 adiv = 1) {
    constexpr int WMW = NTH / 32 / WNW, RPW = BM / WMW;
    constexpr int MT = RPW / 16, NT = BN / (8 * WNW);
    constexpr int QS = 32 * KS + 16; // bytes per shared row: ldmatrix rows on distinct banks
    constexpr int TPA = NTH / BM > KS ? KS : NTH / BM; // threads per row of activations
    constexpr int UB = 4;            // weight blocks loaded before they are unpacked
    static_assert(NTH == 2 * BN && NTH % BM == 0 && KS % TPA == 0 && KS % UB == 0, "tile");
    extern __shared__ __align__(16) u8 gq_dyn[];
    u8* const Aq = gq_dyn;
    float2* const Ax = (float2*)(Aq + BM * QS); // [KS][BM]
    u8* const Bq = (u8*)(Ax + KS * BM);
    float2* const Bx = (float2*)(Bq + BN * QS); // [KS][BN]
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    u32 nb = p.n_in / 32, ng = (nb + KS - 1) / KS;
    // Activations: row tid / TPA, the blocks of the group that are tid % TPA modulo TPA.
    u32 ar = tid / TPA, ap = tid % TPA;
    bool aok = m0 + ar < p.rows;
    u64 arow = min(m0 + ar, p.rows - 1);
    if (map) arow = map[arow] / adiv;
    const u8* xq = p.xq + arow * p.n_in;
    const float2* xd = p.xd + arow * nb;
    u32 apos = (ar & ~15u) | ((ar & 7) << 1) | ((ar >> 3) & 1);
    // Weights: row tid / 2, half tid % 2 of each block of the group.
    u32 br = tid >> 1, bh = tid & 1;
    bool bok;
    const u8* wrow = gq_wrow<BN, WNW, PAIR>(w, w2, p, n0, br, bok);
    auto prefetch = [&](u32 kg) {
        // Fetch a whole superblock once even when it takes two groups.
        // A partial group might end at the last byte of the allocation.
        constexpr u32 groups = qgroup<K>() > KS ? qgroup<K>() / KS : 1;
        if (kg < kg1 && kg % groups == 0 && (kg + groups) * KS <= nb && bok) {
            constexpr u32 GB = qgbytes<K>() * (KS * groups / qgroup<K>());
            for (u32 o = 64 * bh; o < GB + 64; o += 128) prefetch_l1(wrow + (u64)GB * (kg / groups) + min(o, GB - 1));
        }
    };
    // Start the first weight loads before the activation copies.
    if constexpr (gq_small_group<K>()) {
        if (map) prefetch(kg0);
    }
    float acc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
        for (int b = 0; b < NT; b++)
#pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;
    u32 wm = (warp / WNW) * RPW, wn = (warp % WNW) * (BN / WNW);
    for (u32 kg = kg0; kg < kg1; kg++) {
        // A GGUF row holds whole superblocks. When a group evenly divides one, all KS
        // steps exist even in the last group. Keep the tail check for smaller blocks.
        u32 b0 = kg * KS, jn = qgroup<K>() % KS == 0 ? KS : min((u32)KS, nb - b0);
#pragma unroll
        for (int i = 0; i < KS / TPA; i++) {
            // Only the first BM * TPA threads stage activations on a short tile.
            if constexpr (NTH / TPA > BM) {
                if (ar >= BM) break;
            }
            u32 j = ap + TPA * i;
            bool ok = aok && j < jn;
            cp16(Aq + ar * QS + 32 * j, xq + 32 * (b0 + j), ok);
            cp16(Aq + ar * QS + 32 * j + 16, xq + 32 * (b0 + j) + 16, ok);
            gq_cp(Ax + j * BM + apos, xd + min(b0 + j, nb - 1), ok);
        }
        asm volatile("cp.async.commit_group;");
#pragma unroll
        for (int i0 = 0; i0 < KS; i0 += UB) {
            GqRaw raw[UB];
#pragma unroll
            for (int i = 0; i < UB; i++)
                if (bok && i0 + i < jn) gq_load<K>(wrow, b0 + i0 + i, bh, raw[i]);
#pragma unroll
            for (int i = 0; i < UB; i++) {
                u32 j = i0 + i;
                uint4 q = make_uint4(0u, 0u, 0u, 0u);
                float2 s = make_float2(0.f, 0.f);
                if (bok && j < jn) gq_unpack<K>(b0 + j, bh, raw[i], q, s);
                *(uint4*)(Bq + br * QS + 32 * j + 16 * bh) = q;
                if (bh == 0) Bx[j * BN + br] = s;
            }
        }
        prefetch(kg + 1);
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        for (u32 j = 0; j < jn; j++) gq_step<K, MT, NT>(acc, Aq + 32 * j, Ax + j * BM, Bq + 32 * j, Bx + j * BN, QS, wm, wn, lane);
        __syncthreads();
    }
    gq_finish<BM, BN, NTH, WNW, PAIR, KS>(w, w2, p, acc, m0, n0, kg0 != 0, kg1 < ng, fix, kend, map);
}
template <int K, int BM, int BN, int NTH, int WNW, bool PAIR, int KS>
__device__ __forceinline__ void gemmg_body(const W& w, const W& w2, const GemmQ& p, float* fix) {
    constexpr int BNE = PAIR ? BN / 2 : BN;
    u32 ng = (p.n_in / 32 + KS - 1) / KS, ntm = (p.rows + BM - 1) / BM;
    u64 k0, k1;
    gq_range(p, blockIdx.x, gridDim.x, BM, BNE, KS, k0, k1);
    while (k0 < k1) {
        u32 tile = (u32)(k0 / ng), kg0 = (u32)(k0 % ng);
        u32 kg1 = (u32)min((u64)ng, kg0 + (k1 - k0));
        gemmg_seg<K, BM, BN, NTH, WNW, PAIR, KS>(w, w2, p, (tile % ntm) * BM, (tile / ntm) * BNE, kg0, kg1, fix, (u64)(tile + 1) * ng);
        k0 += kg1 - kg0;
    }
}

// The routed experts of a prefill step grouped by expert on int8 (`gemmqx_K`, as `gemmhx_K`:
// `tiles` their count then (expert, first entry, entries) per tile of at most 64 entries of one
// expert, `list` the entries by expert; block (n tile, tile) multiplies expert e's matrix by the
// int8 rows of its entries (`map[i] / adiv`) into the entries' output rows), a whole tile per
// block over groups of 8 or 4 steps.
template <int K, int KS = 8>
__device__ __forceinline__ void gemmqx_body(const W* tab, GemmQ p, const u32* list, const u32* tiles, u32 adiv) {
    u32 tile = blockIdx.y;
    if (tile >= tiles[0]) return;
    const u32* d = tiles + 1 + 3 * tile;
    u32 n0 = blockIdx.x * 128;
    if (n0 >= p.n_out) return;
    p.rows = d[2];
    const W w = tab[d[0]];
    u32 ng = (p.n_in / 32 + KS - 1) / KS;
    // Short groups and the tails of busy experts often leave half a tile empty. Keep
    // the same weight loads and order of sums, with one row of MMAs per warp in place
    // of two. All threads of the block take the same branch.
    if constexpr (gq_small_group<K>()) {
        if (p.rows <= 16) {
            gemmg_seg<K, 16, 128, 256, 8, false, KS>(w, w, p, 0, n0, 0, ng, nullptr, 0, list + d[1], adiv);
            return;
        }
    }
    if (p.rows <= 32)
        gemmg_seg<K, 32, 128, 256, 4, false, KS>(w, w, p, 0, n0, 0, ng, nullptr, 0, list + d[1], adiv);
    else
        gemmg_seg<K, 64, 128, 256, 4, false, KS>(w, w, p, 0, n0, 0, ng, nullptr, 0, list + d[1], adiv);
}

// GB10: four steps (half a K superblock) leave room for a second
// resident block. The MMAs and their order of additions stay the same.
#if __CUDA_ARCH__ == 1210
#define GEMMQX4(K)                                                                                                                \
    extern "C" __global__ void __launch_bounds__(256, 2) gemmqx4_##K(const W* tab, GemmQ p, const u32* list, const u32* tiles,     \
                                                                     u32 adiv) {                                                   \
        gemmqx_body<K, 4>(tab, p, list, tiles, adiv);                                                                             \
    }
#ifdef HAS_12
GEMMQX4(12)
// Pair the Q4_K gate and up matrices and write only the rounded
// activations, in the original entry order for the down projection.
extern "C" __global__ void __launch_bounds__(256, 2) gemmqxp4_12(const W* gate, const W* up, GemmQ p, const u32* list,
                                                                const u32* tiles, u32 adiv) {
    u32 tile = blockIdx.y;
    if (tile >= tiles[0]) return;
    const u32* d = tiles + 1 + 3 * tile;
    p.rows = d[2];
    gemmg_seg<12, 64, 128, 256, 2, true, 4>(gate[d[0]], up[d[0]], p, 0, blockIdx.x * 64, 0, p.n_in / 128, nullptr, 0, list + d[1], adiv);
}
#endif
#ifdef HAS_13
GEMMQX4(13)
#endif
#ifdef HAS_14
GEMMQX4(14)
#endif
#endif

// The tiles (`GEMMQ_TILES` in `cuda.rs`): rows x weight rows, threads, warps along the weight
// rows (and steps a group); `gemmqp*_K` their gate / up pairs.
// For Q4_K and Q5_K the 256-row single-matrix tile avoids register spills
// with four warps along N. Pairs keep 64 columns per warp for gq_finish.
#define GEMMQ1(K, SFX, BM, BN, NTH, PER, WNW)                                                                                    \
    extern "C" __global__ void __launch_bounds__(NTH, PER) gemmq##SFX##_##K(W w, GemmQ p, float* fix) {                          \
        gemmq_body<K, BM, BN, NTH, (BM == 256 && gq_packed_pair<K>()) ? 4 : WNW, false>(w, w, p, fix);                           \
    }                                                                                                                             \
    extern "C" __global__ void __launch_bounds__(NTH, PER) gemmqp##SFX##_##K(W w, W w2, GemmQ p, float* fix) {                   \
        gemmq_body<K, BM, BN, NTH, WNW, true>(w, w2, p, fix);                                                                    \
    }
#define GEMMQG(K, SFX, BM, BN, NTH, PER, WNW, KS)                                                                                \
    extern "C" __global__ void __launch_bounds__(NTH, PER) gemmq##SFX##_##K(W w, GemmQ p, float* fix) {                          \
        gemmg_body<K, BM, BN, NTH, WNW, false, KS>(w, w, p, fix);                                                                \
    }                                                                                                                             \
    extern "C" __global__ void __launch_bounds__(NTH, PER) gemmqp##SFX##_##K(W w, W w2, GemmQ p, float* fix) {                   \
        gemmg_body<K, BM, BN, NTH, WNW, true, KS>(w, w2, p, fix);                                                                \
    }
#define GEMMQ(K)                                                                                                                  \
    GEMMQ1(K, , 256, 128, 256, 1, 2)                                                                                              \
    GEMMQ1(K, s, 128, 128, 256, 1, 2)                                                                                             \
    GEMMQG(K, g, 64, 128, 256, 1, 4, 8)                                                                                           \
    extern "C" __global__ void __launch_bounds__(256) gemmqx_##K(const W* tab, GemmQ p, const u32* list, const u32* tiles, u32 adiv) { \
        gemmqx_body<K>(tab, p, list, tiles, adiv);                                                                                \
    }
#ifdef HAS_8
GEMMQ(8)
#if __CUDA_ARCH__ == 1210
// Qwen4-Exp on GB10. A block projects 64 tokens of 256 channels onto 16
// gates of each of four streams and immediately mixes those streams. Each
// warp owns all four gates of its 16 x 16 outputs. The projection alone
// would write 8192 floats per token, all read by dew_one(kind 4).
extern "C" __global__ void __launch_bounds__(128, 2) gemmq_hc_8(W w, GemmQ p, const float* xn, u32 xs, u32 tile_m, u32 blocks) {
    constexpr u32 QS = 272;
    __shared__ __align__(16) u8 A[64 * QS], B[64 * QS];
    __shared__ __align__(16) float2 Ax[8 * 64], Bx[8 * 64];
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    u32 m0 = blockIdx.y * 64, n0 = blockIdx.x * 16;
    u32 r = tid >> 1, h = tid & 1;
    u32 row = min(m0 + r, p.rows - 1);
    u32 pos = (r & ~15u) | ((r & 7) << 1) | ((r >> 3) & 1);
#pragma unroll
    for (u32 i = 0; i < 8; i += 2) {
        u32 j = i + h;
        cp16(A + r * QS + 32 * j, p.xq + row * 256 + 32 * j, true);
        cp16(A + r * QS + 32 * j + 16, p.xq + row * 256 + 32 * j + 16, true);
        gq_cp(Ax + j * 64 + pos, p.xd + row * 8 + j, true);
    }
    asm volatile("cp.async.commit_group;");
    // Eight Q8_0 blocks of 34 bytes per row of the projection.
    u32 col = n0 + r % 16 + r / 16 * 2048;
    const u8* wr = w.q + col * 272;
#pragma unroll
    for (u32 j = 0; j < 8; j++) {
        GqRaw raw;
        uint4 q;
        float2 s;
        gq_load<K_Q8_0>(wr, j, h, raw);
        gq_unpack<K_Q8_0>(j, h, raw, q, s);
        *(uint4*)(B + r * QS + 32 * j + 16 * h) = q;
        if (h == 0) Bx[j * 64 + r] = s;
    }

    // Preserve the Stream-K order of sums. A 128-column tile takes eight
    // steps and can cross at most one block boundary. Find the first
    // boundary strictly past its start (gq_range). With a multiple of four
    // blocks the same cut repeats 2048 columns later in each stream.
    u32 ntm = (p.rows + tile_m - 1) / tile_m;
    u32 steps = 64 * ntm * 8, start = (n0 / 128 * ntm + m0 / tile_m) * 8;
    u32 next = ((start + 1) * blocks + steps - 1) / steps;
    u32 cut = min(8u, next * steps / blocks - start);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    float acc[1][8][4] = {};
    for (u32 j = 0; j < cut; j++) gq_step<K_Q8_0>(acc, A + 32 * j, Ax + j * 64, B + 32 * j, Bx + j * 64, QS, warp * 16, 0, lane);
    if (cut < 8) {
        float extra[1][8][4] = {};
        for (u32 j = cut; j < 8; j++) gq_step<K_Q8_0>(extra, A + 32 * j, Ax + j * 64, B + 32 * j, Bx + j * 64, QS, warp * 16, 0, lane);
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[0][nt][i] += extra[0][nt][i];
    }
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
        u32 rr = m0 + warp * 16 + (lane >> 2) + 8 * (i >> 1);
        if (rr >= p.rows) continue;
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            u32 cc = n0 + 8 * nt + 2 * (lane & 3);
            float2 s = make_float2(0.f, 0.f);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float gx = acc[0][nt + 2 * j][i] * w.f, gy = acc[0][nt + 2 * j][i + 1] * w.f;
                float2 z = *(const float2*)(xn + (u64)rr * xs + 2048 * j + cc);
                s.x += (1.f / (1.f + expf(-gx))) * z.x;
                s.y += (1.f / (1.f + expf(-gy))) * z.y;
            }
            *(float2*)(p.y + (u64)rr * p.ys + cc) = make_float2(s.x * 0.25f, s.y * 0.25f);
        }
    }
}
#endif
#endif
#ifdef HAS_11
GEMMQ(11)
#endif
#ifdef HAS_16
GEMMQ(16)
#endif
#ifdef HAS_17
GEMMQ(17)
#endif
#ifdef HAS_19
GEMMQ(19)
#endif
#ifdef HAS_22
GEMMQ(22)
#endif
#ifdef HAS_29
GEMMQ(29)
#endif
#ifdef HAS_18
GEMMQ(18)
#endif
#ifdef HAS_20
GEMMQ(20)
#endif
#ifdef HAS_21
GEMMQ(21)
#endif
#ifdef HAS_23
GEMMQ(23)
#endif
#ifdef HAS_12
GEMMQ(12)
#endif
#ifdef HAS_13
GEMMQ(13)
#endif
#ifdef HAS_14
GEMMQ(14)
#endif

// `dq8_x` (the int8 GEMM's rows: grid (blocks, rows), a warp per block of 32, the same values)
// that also sets *flag when a value is not finite: the host then declines the step.
extern "C" __global__ void __launch_bounds__(256) dq8_t(const float* x, u32 n, u32 xs, u8* xq, float2* xd, u32* flag) {
    const float* r = x + (u64)blockIdx.y * xs;
    u32 lane = threadIdx.x & 31, nb = n / 32;
    u32 b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= nb) return;
    float v = r[32 * b + lane];
    float amax = warp_max(fabsf(v));
    u32 top = __reduce_max_sync(0xffffffffu, __float_as_uint(v) & 0x7fffffffu);
    float inv = amax > 0.f ? __fdiv_rn(127.f, amax) : 0.f;
    int q = (int)roundf(__fmul_rn(v, inv));
    int s = __reduce_add_sync(0xffffffffu, q);
    u32 by = (u32)(q & 255) << (8 * (lane & 3));
    by |= __shfl_xor_sync(0xffffffffu, by, 1);
    by |= __shfl_xor_sync(0xffffffffu, by, 2);
    if ((lane & 3) == 0) ((u32*)(xq + (u64)blockIdx.y * n + 32 * b))[lane >> 2] = by;
    if (lane == 0) {
        float d = __fdiv_rn(amax, 127.f);
        xd[(u64)blockIdx.y * nb + b] = make_float2(d, __fmul_rn(d, (float)s));
        if (top >= 0x7f800000u) *flag = 1u;
    }
}

// `dq8_t` in `np` planes (the CPU's `ActPlanes`: plane 0 the rounding above, each further one the
// residual x - d q of the planes before it rounded the same way, with scales of its own; three
// planes carry a float's bits). Plane p's bytes are `qs` bytes after plane p - 1's and its
// blocks' (d, d sum q) `ds` pairs after: every plane is a set of rows as `dq8_t` writes them, so
// the int8 GEMMs and matvecs take a plane as they take x, and the planes' products add up to
// the product with x. `flag` may be null (the matvecs' rows: nothing declines a step there).
extern "C" __global__ void __launch_bounds__(256) dq8_p(const float* x, u32 n, u32 xs, u8* xq, float2* xd, u32* flag, u32 np, u64 qs,
                                                        u64 ds) {
    const float* r = x + (u64)blockIdx.y * xs;
    u32 lane = threadIdx.x & 31, nb = n / 32;
    u32 b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= nb) return;
    float v = r[32 * b + lane];
    u32 top = __reduce_max_sync(0xffffffffu, __float_as_uint(v) & 0x7fffffffu);
    if (flag && lane == 0 && top >= 0x7f800000u) *flag = 1u;
    for (u32 p = 0; p < np; p++) {
        float amax = warp_max(fabsf(v));
        float inv = amax > 0.f ? __fdiv_rn(127.f, amax) : 0.f;
        int q = (int)roundf(__fmul_rn(v, inv));
        int s = __reduce_add_sync(0xffffffffu, q);
        u32 by = (u32)(q & 255) << (8 * (lane & 3));
        by |= __shfl_xor_sync(0xffffffffu, by, 1);
        by |= __shfl_xor_sync(0xffffffffu, by, 2);
        if ((lane & 3) == 0) ((u32*)(xq + p * qs + (u64)blockIdx.y * n + 32 * b))[lane >> 2] = by;
        float d = __fdiv_rn(amax, 127.f);
        if (lane == 0) xd[p * ds + (u64)blockIdx.y * nb + b] = make_float2(d, __fmul_rn(d, (float)s));
        // (Not fused: the residual of the value the plane stands for, d q rounded to f32.)
        v = __fsub_rn(v, __fmul_rn(d, (float)q));
    }
}
