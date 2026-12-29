// The GEMMs MAGI-2's CUDA sessions share (`cuda_magi2_refiner.rs`, `cuda_magi2.rs`), compiled
// after `minimax_h3/cuda.cu` (its half conversions, `mma16816`, `smem_addr`).

// ---- y = xh W^T over f16 rows and bf16 weights (as f16 after `ldmatrix`), f32 sums on the
// tensor cores (`m2hg_*`): a
// block of 8 warps takes 128 rows x 256 outputs in 32-wide steps, both operands brought into
// shared memory by cp.async M2HG_ST steps ahead (rows of 64 bytes, the 16-byte piece c of row r
// at c ^ ((r >> 1) & 3)), each warp 64 rows x 64 outputs from `ldmatrix` fragments. xh rows of
// lda halves, W rows of n_in halves (n_in a multiple of 32; rows and n_out any). A 1D grid in
// groups of M2HG_GM row tiles: a group's blocks take every output tile of its rows (row tiles
// fastest), so its rows' tiles stay in L2 while the weights stream through once per group (a
// 21840 x 4096 weight is more than the L2 holds). The outputs, with f = the weights' factor:
// - EPI 0: y[r][c] = acc f (rows of ldy floats);
// - EPI 1: h[r][c] += acc f rs[r] (rs null: 1; rows of ldy floats): the residual add;
// - EPI 2: interleaved gate / value columns (2 j, 2 j + 1) into the clamped SwiGLU,
//   gh[r][j] = f16(swiglu7(g f rs[r], v f rs[r]) 2^8) (rows of ldy halves; |swiglu7| <= 56, so
//   the rows need no scale of their own: the consumer's is 2^-8).
#define M2HG_BM 128
#define M2HG_BN 256
#define M2HG_ST 3
#define M2HG_GM 16
#define M2HG_SMEM (M2HG_ST * (M2HG_BM + M2HG_BN) * 64)

struct M2Hg {
    const u16* xh;
    const u16* w;
    void* y;
    const float* rs;
    u32 rows, n_out, n_in, lda, ldy;
    float f;
};

__device__ __forceinline__ void m2hg_cp16(u32 dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void m2hg_ldm4(u32* r, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
// Two bf16 values as two f16 (exact in f16's normal range; what `gemmh*_K` does per tile).
__device__ __forceinline__ u32 m2hg_bf2h(u32 v) { return pack_h2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)); }
__device__ __forceinline__ float m2hg_swiglu7(float g, float v) {
    g = fminf(g, 7.f);
    v = fminf(fmaxf(v, -7.f), 7.f);
    return g / (1.f + expf(-1.702f * g)) * (v + 1.f);
}
__device__ __forceinline__ u32 m2hg_sw(u32 r, u32 c) { return r * 64 + ((c ^ ((r >> 1) & 3)) << 4); }

template <int EPI>
__device__ __forceinline__ void m2hg_body(const M2Hg& p) {
    extern __shared__ __align__(128) u8 hsm[];
    const u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const u32 mt = (p.rows + M2HG_BM - 1) / M2HG_BM, nt = (p.n_out + M2HG_BN - 1) / M2HG_BN;
    const u32 pid = blockIdx.x, gr = pid / (M2HG_GM * nt), fm = gr * M2HG_GM, gs = min(mt - fm, (u32)M2HG_GM);
    const u32 m0 = (fm + (pid % (M2HG_GM * nt)) % gs) * M2HG_BM, n0 = ((pid % (M2HG_GM * nt)) / gs) * M2HG_BN;
    const u32 sA = smem_addr(hsm), sB = sA + M2HG_ST * M2HG_BM * 64;
    const u32 kt_n = p.n_in / 32;
    // Loads: A 128 rows x 4 pieces (2 a thread), B 256 rows x 4 pieces (4 a thread).
    const u16* ga[2];
    bool oka[2];
    u32 da[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        u32 j = tid + 256 * i, r = j >> 2, c = j & 3;
        oka[i] = m0 + r < p.rows;
        ga[i] = p.xh + (u64)min(m0 + r, p.rows - 1) * p.lda + 8 * c;
        da[i] = m2hg_sw(r, c);
    }
    const u16* gb[4];
    bool okb[4];
    u32 db[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        u32 j = tid + 256 * i, r = j >> 2, c = j & 3;
        okb[i] = n0 + r < p.n_out;
        gb[i] = p.w + (u64)min(n0 + r, p.n_out - 1) * p.n_in + 8 * c;
        db[i] = m2hg_sw(r, c);
    }
    auto load = [&](u32 kt, u32 st) {
#pragma unroll
        for (int i = 0; i < 2; i++) m2hg_cp16(sA + st * (M2HG_BM * 64) + da[i], ga[i] + 32 * kt, oka[i]);
#pragma unroll
        for (int i = 0; i < 4; i++) m2hg_cp16(sB + st * (M2HG_BN * 64) + db[i], gb[i] + 32 * kt, okb[i]);
    };
#pragma unroll
    for (int s = 0; s < M2HG_ST - 1; s++) {
        if ((u32)s < kt_n) load(s, s);
        asm volatile("cp.async.commit_group;");
    }
    float acc[4][8][4];
#pragma unroll
    for (int a = 0; a < 4; a++)
#pragma unroll
        for (int b = 0; b < 8; b++)
#pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;
    const u32 wm = (warp >> 2) * 64, wn = (warp & 3) * 64;
    // ldmatrix rows of this lane: A row wm + 16 mt + lane % 16, piece 2 ks + lane / 16; B row
    // wn + 16 np + 8 (lane / 16) + lane % 8, piece 2 ks + (lane / 8) % 2.
    const u32 ar = wm + (lane & 15), ah = lane >> 4;
    const u32 br = wn + 8 * (lane >> 4) + (lane & 7), bh = (lane >> 3) & 1;
    for (u32 kt = 0; kt < kt_n; kt++) {
        asm volatile("cp.async.wait_group %0;" ::"n"(M2HG_ST - 2));
        __syncthreads();
        u32 nk = kt + M2HG_ST - 1;
        if (nk < kt_n) load(nk, nk % M2HG_ST);
        asm volatile("cp.async.commit_group;");
        const u32 st = kt % M2HG_ST;
        const u32 a0 = sA + st * (M2HG_BM * 64), b0 = sB + st * (M2HG_BN * 64);
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            u32 af[4][4], bf[4][4];
#pragma unroll
            for (int mt = 0; mt < 4; mt++) m2hg_ldm4(af[mt], a0 + m2hg_sw(ar + 16 * mt, 2 * ks + ah));
#pragma unroll
            for (int np = 0; np < 4; np++) {
                m2hg_ldm4(bf[np], b0 + m2hg_sw(br + 16 * np, 2 * ks + bh));
#pragma unroll
                for (int q = 0; q < 4; q++) bf[np][q] = m2hg_bf2h(bf[np][q]);
            }
#pragma unroll
            for (int mt = 0; mt < 4; mt++)
#pragma unroll
                for (int np = 0; np < 4; np++) {
                    mma16816(acc[mt][2 * np], af[mt], bf[np]);
                    mma16816(acc[mt][2 * np + 1], af[mt], bf[np] + 2);
                }
        }
    }
    asm volatile("cp.async.wait_group 0;");
    const u32 g = lane >> 2, c4 = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 4; mt++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            u32 r = m0 + wm + 16 * mt + g + 8 * h;
            if (r >= p.rows) continue;
            float sc = p.f * (EPI != 0 && p.rs ? p.rs[r] : 1.f);
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                u32 c = n0 + wn + 8 * nt + 2 * c4;
                if (c >= p.n_out) continue;
                float v0 = acc[mt][nt][2 * h] * sc, v1 = acc[mt][nt][2 * h + 1] * sc;
                if constexpr (EPI == 0) {
                    *(float2*)((float*)p.y + (u64)r * p.ldy + c) = make_float2(v0, v1);
                } else if constexpr (EPI == 1) {
                    float2* o = (float2*)((float*)p.y + (u64)r * p.ldy + c);
                    float2 a = *o;
                    a.x += v0, a.y += v1;
                    *o = a;
                } else {
                    ((u16*)p.y)[(u64)r * p.ldy + c / 2] = (u16)(pack_h2(m2hg_swiglu7(v0, v1) * 256.f, 0.f) & 0xffffu);
                }
            }
        }
}

extern "C" __global__ void __launch_bounds__(256, 1) m2hg_store(M2Hg p) { m2hg_body<0>(p); }
extern "C" __global__ void __launch_bounds__(256, 1) m2hg_add(M2Hg p) { m2hg_body<1>(p); }
extern "C" __global__ void __launch_bounds__(256, 1) m2hg_swiglu(M2Hg p) { m2hg_body<2>(p); }
