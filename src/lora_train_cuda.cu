// LoRA training of the dense Qwen3.5 models on CUDA (`lora_train_cuda.rs`): the forward pass with
// what the backward reads, the backward through the frozen products (transposed, on the weights
// as stored), the adapters' products, the norms, SwiGLU, gated attention and the gated delta
// rule, the head's loss, and AdamW. Every reduction runs in a fixed order (no atomics), so a pass
// gives the same bits every time.

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// The sum of `v` over the block (blockDim a multiple of 32, at most 1024), the same in every
// thread; `sh` holds 33 floats.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    u32 lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (u32 i = 0; i < nw; i++) s += sh[i];
        sh[32] = s;
    }
    __syncthreads();
    return sh[32];
}

// ---- Products on the tensor cores against bf16 weights ----
// Y[m][n] (+)= X[m][k] op(W): NT (the forward) W is [n][k], NN (the backward, W^T's product) W is
// [k][n]; X is f32, each value split into two bf16 (hi + lo, about 16 bits), each product of a
// 32-wide step summed apart in f32. 64 x 128 tiles, 8 warps of 32 x 32. With `kchunk` < k, block
// z covers k in [z kchunk, (z + 1) kchunk) and writes its part to y + z m n (then `gemm_red`).

struct GemmB {
    const float* x;
    const u16* w;
    float* y;
    u32 m, n, k, ldx, ldw, ldy, add, kchunk;
};

__device__ __forceinline__ u32 pack_bf2(float lo_k, float hi_k) {
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi_k), "f"(lo_k));
    return r;
}

__device__ __forceinline__ void split_bf2(float a, float b, u32& hi, u32& lo) {
    hi = pack_bf2(a, b);
    float ha = __uint_as_float(hi << 16), hb = __uint_as_float(hi & 0xffff0000u);
    lo = pack_bf2(a - ha, b - hb);
}

__device__ __forceinline__ void mma_bf(float* c, const u32* a, const u32* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

#define TBM 64
#define TBN 128
#define TBK 32
#define XLD 20   // u32 (bf16 pairs) per shared X row: 16 + 4
#define WLDT 20  // NT: u32 per shared W row (an output)
#define WLDN 136 // NN: bf16 per shared W row (a k): 128 + 8, ldmatrix rows on distinct banks

template <bool NN>
__device__ __forceinline__ void gemm_bf_body(const GemmB& p) {
    __shared__ __align__(16) u32 Xh[TBM * XLD];
    __shared__ __align__(16) u32 Xl[TBM * XLD];
    __shared__ __align__(16) u32 Ws[NN ? TBK * WLDN / 2 : TBN * WLDT];
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    u32 g = lane >> 2, c4 = lane & 3;
    u32 m0 = blockIdx.y * TBM, n0 = blockIdx.x * TBN;
    u32 kb0 = blockIdx.z * p.kchunk, kb1 = min(p.k, kb0 + p.kchunk);
    u32 wm = (warp >> 2) * 32, wn = (warp & 3) * 32;
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 4; b++)
#pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;
    for (u32 k0 = kb0; k0 < kb1; k0 += TBK) {
        {
            u32 r = tid >> 2, c = (tid & 3) * 8, gr = m0 + r, gk = k0 + c;
            float v[8];
            if (gr < p.m && gk + 8 <= kb1 && (((u64)gr * p.ldx + gk) & 3) == 0) {
                const float4* xp = (const float4*)(p.x + (u64)gr * p.ldx + gk);
                float4 a = xp[0], b = xp[1];
                v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
            } else {
#pragma unroll
                for (int e = 0; e < 8; e++) v[e] = (gr < p.m && gk + e < kb1) ? p.x[(u64)gr * p.ldx + gk + e] : 0.f;
            }
#pragma unroll
            for (int i = 0; i < 4; i++) split_bf2(v[2 * i], v[2 * i + 1], Xh[r * XLD + c / 2 + i], Xl[r * XLD + c / 2 + i]);
        }
#pragma unroll
        for (int s = 0; s < 2; s++) {
            u32 idx = tid + 256 * s;
            if (!NN) {
                u32 n = idx >> 2, kq = (idx & 3) * 8, gn = n0 + n, gk = k0 + kq;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (gn < p.n && gk + 8 <= kb1) {
                    v = *(const uint4*)(p.w + (u64)gn * p.ldw + gk);
                } else if (gn < p.n) {
                    u16 e[8];
#pragma unroll
                    for (int i = 0; i < 8; i++) e[i] = gk + i < kb1 ? p.w[(u64)gn * p.ldw + gk + i] : (u16)0;
                    v = make_uint4(e[0] | (u32)e[1] << 16, e[2] | (u32)e[3] << 16, e[4] | (u32)e[5] << 16, e[6] | (u32)e[7] << 16);
                }
                *(uint4*)&Ws[n * WLDT + kq / 2] = v;
            } else {
                u32 kr = idx >> 4, nq = (idx & 15) * 8, gk = k0 + kr, gn = n0 + nq;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (gk < kb1 && gn + 8 <= p.n) {
                    v = *(const uint4*)(p.w + (u64)gk * p.ldw + gn);
                } else if (gk < kb1) {
                    u16 e[8];
#pragma unroll
                    for (int i = 0; i < 8; i++) e[i] = gn + i < p.n ? p.w[(u64)gk * p.ldw + gn + i] : (u16)0;
                    v = make_uint4(e[0] | (u32)e[1] << 16, e[2] | (u32)e[3] << 16, e[4] | (u32)e[5] << 16, e[6] | (u32)e[7] << 16);
                }
                *(uint4*)((u16*)Ws + kr * WLDN + nq) = v;
            }
        }
        __syncthreads();
        float st[2][4][4];
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int b = 0; b < 4; b++)
#pragma unroll
                for (int c = 0; c < 4; c++) st[a][b][c] = 0.f;
#pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            u32 kb = 8 * kk;
            u32 ah[2][4], al[2][4], bf[4][2];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                u32 rb = (wm + 16 * mt + g) * XLD + kb + c4;
                ah[mt][0] = Xh[rb], ah[mt][1] = Xh[rb + 8 * XLD], ah[mt][2] = Xh[rb + 4], ah[mt][3] = Xh[rb + 8 * XLD + 4];
                al[mt][0] = Xl[rb], al[mt][1] = Xl[rb + 8 * XLD], al[mt][2] = Xl[rb + 4], al[mt][3] = Xl[rb + 8 * XLD + 4];
            }
            if (!NN) {
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    u32 cb = (wn + 8 * nt + g) * WLDT + kb + c4;
                    bf[nt][0] = Ws[cb];
                    bf[nt][1] = Ws[cb + 4];
                }
            } else {
#pragma unroll
                for (int np = 0; np < 2; np++) {
                    u32 mi = lane >> 3, rr = lane & 7;
                    u32 k = 16 * kk + (mi & 1) * 8 + rr, n = wn + 8 * (2 * np + (mi >> 1));
                    u32 addr = (u32)__cvta_generic_to_shared((u16*)Ws + k * WLDN + n);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(bf[2 * np][0]), "=r"(bf[2 * np][1]), "=r"(bf[2 * np + 1][0]), "=r"(bf[2 * np + 1][1])
                                 : "r"(addr));
                }
            }
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    mma_bf(st[mt][nt], ah[mt], bf[nt]);
                    mma_bf(st[mt][nt], al[mt], bf[nt]);
                }
        }
        __syncthreads();
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int b = 0; b < 4; b++)
#pragma unroll
                for (int c = 0; c < 4; c++) acc[a][b][c] += st[a][b][c];
    }
    float* y = p.y + (u64)blockIdx.z * p.m * p.ldy;
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            u32 r = m0 + wm + 16 * mt + g, c = n0 + wn + 8 * nt + 2 * c4;
#pragma unroll
            for (int h = 0; h < 2; h++) {
                u32 rr = r + 8 * h;
                if (rr >= p.m) continue;
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    if (c + e >= p.n) continue;
                    float* o = y + (u64)rr * p.ldy + c + e;
                    *o = (p.add ? *o : 0.f) + acc[mt][nt][2 * h + e];
                }
            }
        }
}

extern "C" __global__ void __launch_bounds__(256) gemm_nt(GemmB p) { gemm_bf_body<false>(p); }
extern "C" __global__ void __launch_bounds__(256) gemm_nn(GemmB p) { gemm_bf_body<true>(p); }

// y (+)= the sum of the `parts` partial products (`m x n` each, rows of n) in order.
extern "C" __global__ void gemm_red(const float* part, u32 parts, u32 m, u32 n, float* y, u32 ldy, u32 add) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)m * n) return;
    u32 r = i / n, c = i % n;
    float s = 0.f;
    for (u32 z = 0; z < parts; z++) s += part[(u64)z * m * n + i];
    float* o = y + (u64)r * ldy + c;
    *o = (add ? *o : 0.f) + s;
}

// ---- f32 products of the adapters' small matrices ----
// C[m][n] = alpha op(A) op(B) (+ C with `add`): op(A)[i][k] = A[i lda + k], or A[k lda + i] with
// `ta`; op(B)[k][j] = B[k ldb + j], or B[j ldb + k] with `tb`. 64 x 64 tiles, 4 x 4 per thread.
struct SgP {
    const float* a;
    const float* b;
    float* c;
    u32 m, n, k, lda, ldb, ldc, ta, tb, add;
    float alpha;
};

extern "C" __global__ void __launch_bounds__(256) sgemm(SgP p) {
    __shared__ float As[16][68];
    __shared__ float Bs[16][68];
    u32 tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    u32 i0 = blockIdx.y * 64, j0 = blockIdx.x * 64;
    float acc[4][4];
#pragma unroll
    for (int a = 0; a < 4; a++)
#pragma unroll
        for (int b = 0; b < 4; b++) acc[a][b] = 0.f;
    for (u32 k0 = 0; k0 < p.k; k0 += 16) {
#pragma unroll
        for (int s = 0; s < 4; s++) {
            u32 e = tid + 256 * s, i, kk;
            if (p.ta) kk = e >> 6, i = e & 63;
            else i = e >> 4, kk = e & 15;
            u32 gi = i0 + i, gk = k0 + kk;
            As[kk][i] = (gi < p.m && gk < p.k) ? (p.ta ? p.a[(u64)gk * p.lda + gi] : p.a[(u64)gi * p.lda + gk]) : 0.f;
            u32 j;
            if (p.tb) j = e >> 4, kk = e & 15;
            else kk = e >> 6, j = e & 63;
            u32 gj = j0 + j;
            gk = k0 + kk;
            Bs[kk][j] = (gj < p.n && gk < p.k) ? (p.tb ? p.b[(u64)gj * p.ldb + gk] : p.b[(u64)gk * p.ldb + gj]) : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; kk++) {
            float a[4], b[4];
#pragma unroll
            for (int q = 0; q < 4; q++) a[q] = As[kk][ty * 4 + q], b[q] = Bs[kk][tx * 4 + q];
#pragma unroll
            for (int x = 0; x < 4; x++)
#pragma unroll
                for (int y = 0; y < 4; y++) acc[x][y] += a[x] * b[y];
        }
        __syncthreads();
    }
#pragma unroll
    for (int x = 0; x < 4; x++)
#pragma unroll
        for (int y = 0; y < 4; y++) {
            u32 i = i0 + ty * 4 + x, j = j0 + tx * 4 + y;
            if (i < p.m && j < p.n) {
                float* o = p.c + (u64)i * p.ldc + j;
                *o = (p.add ? *o : 0.f) + p.alpha * acc[x][y];
            }
        }
}

// ---- Norms and element-wise steps ----

// y = x / rms(x) * w per row of n (a block per row).
extern "C" __global__ void __launch_bounds__(256) rms_fwd(const float* x, const float* w, float* y, u32 n, float eps) {
    __shared__ float sh[33];
    const float* xr = x + (u64)blockIdx.x * n;
    float s = 0.f;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    float r = 1.f / sqrtf(s / n + eps);
    float* yr = y + (u64)blockIdx.x * n;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}

// gx (+)= the gradient of rms_fwd's input given gy.
extern "C" __global__ void __launch_bounds__(256) rms_back(const float* x, const float* w, const float* gy, float* gx, u32 n, float eps, u32 add) {
    __shared__ float sh[33];
    u64 o = (u64)blockIdx.x * n;
    float s = 0.f, c = 0.f;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) s += x[o + i] * x[o + i];
    s = block_sum(s, sh);
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) c += gy[o + i] * w[i] * x[o + i];
    c = block_sum(c, sh);
    float r = 1.f / sqrtf(s / n + eps);
    float k = r * r * r * c / n;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
        float v = r * w[i] * gy[o + i] - x[o + i] * k;
        gx[o + i] = (add ? gx[o + i] : 0.f) + v;
    }
}

// act = silu(g) u.
extern "C" __global__ void silu_mul(const float* g, const float* u, float* act, u64 n) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) act[i] = g[i] * sigm(g[i]) * u[i];
}

// From ga (the gradient of silu(g) u): gg, and gu in place of ga.
extern "C" __global__ void swiglu_back(const float* g, const float* u, float* ga_gu, float* gg, u64 n) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = g[i], sg = sigm(x), ga = ga_gu[i];
    gg[i] = ga * u[i] * sg * (1.f + x * (1.f - sg));
    ga_gu[i] = ga * x * sg;
}

// ---- Gated DeltaNet ----

// The causal depthwise convolution from a zero state, then SiLU: a thread per (token, channel).
extern "C" __global__ void conv_fwd(const float* qkv, const float* w, float* pre, float* c, u32 t, u32 cd, u32 kc) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (u64)t * cd) return;
    u32 i = e / cd, ch = e % cd;
    float s = 0.f;
    for (u32 j = 0; j < kc; j++) {
        int src = (int)(i + j) - (int)(kc - 1);
        if (src < 0) continue;
        s += w[ch * kc + j] * qkv[(u64)src * cd + ch];
    }
    pre[e] = s;
    c[e] = s * sigm(s);
}

// g (the gradient of the SiLU's output) becomes that of its input, in place.
extern "C" __global__ void silu_back(float* g, const float* pre, u64 n) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float p = pre[i], sg = sigm(p);
    g[i] *= sg * (1.f + p * (1.f - sg));
}

// The convolution's backward: gx[src][ch] = sum_j w[ch][j] gp[src + kc - 1 - j][ch].
extern "C" __global__ void conv_back(const float* gp, const float* w, float* gx, u32 t, u32 cd, u32 kc) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (u64)t * cd) return;
    u32 src = e / cd, ch = e % cd;
    float s = 0.f;
    for (u32 j = 0; j < kc; j++) {
        u32 i = src + kc - 1 - j;
        if (i >= t) continue;
        s += w[ch * kc + j] * gp[(u64)i * cd + ch];
    }
    gx[e] = s;
}

// The rule's normalized queries (times qscale) and keys: a warp per (token, key head, q or k).
extern "C" __global__ void gdn_prep_qk(const float* c, float* qn, float* kn, u32 t, u32 nk, u32 hdk, u32 cd, float qscale) {
    u32 wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (wid >= t * nk * 2) return;
    u32 which = wid & 1, row = wid >> 1, i = row / nk, hk = row % nk;
    const float* x = c + (u64)i * cd + (which ? nk * hdk : 0) + hk * hdk;
    float s = 0.f;
    for (u32 d = lane; d < hdk; d += 32) s += x[d] * x[d];
    s = warp_sum(s);
    float inv = 1.f / sqrtf(s + 1e-6f), sc = which ? 1.f : qscale;
    float* o = (which ? kn : qn) + (u64)row * hdk;
    for (u32 d = lane; d < hdk; d += 32) o[d] = x[d] * inv * sc;
}

// beta = sigmoid(b), decay = exp(coef softplus(a + dt_bias)): a thread per (token, value head).
extern "C" __global__ void gdn_prep_ab(const float* b, const float* a, const float* coef, const float* dtb, float* beta, float* decay, u32 t, u32 nv) {
    u32 e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= t * nv) return;
    u32 hv = e % nv;
    beta[e] = sigm(b[e]);
    float ga = a[e] + dtb[hv];
    float sp = ga > 20.f ? ga : logf(1.f + expf(ga));
    decay[e] = expf(coef[hv] * sp);
}

struct GdnP {
    const float* qn;    // [t][nk][128]
    const float* kn;    // [t][nk][128]
    const float* c;     // [t][cd]: values at 2 nk 128 + hv 128
    const float* beta;  // [t][nv]
    const float* decay; // [t][nv]
    float* out;         // [t][nv 128] (forward)
    float* states;      // [chunks][nv][128 x 128]: the state before tokens 0, CH, 2 CH, ...
    const float* go;    // [t][nv 128] (backward)
    float* scr;         // [nv][GG][CH][128 x GCW] (backward)
    float* gqn;         // [GG][nv][t][128]: each column group's part
    float* gkn;         // [GG][nv][t][128]
    float* gc;          // [t][cd]: the values' gradients
    float* gbp;         // [GG][t][nv]: parts of d beta
    float* gdp;         // [GG][t][nv]: parts of d decay
    u32 t, nk, nv, cd, ch;
};

// The state of value head blockIdx.x is 128 x 128 (rows d: key dimension, columns j: value
// dimension); its columns are independent in the forward, so GG blocks (blockIdx.y) take GCW
// columns each, as 32 x 8 threads of 4 x 4. In the backward the sums over the columns (the query's
// and key's gradients, d beta, d decay) are written per group and added after, in order.
#define GD 128
#define GCW 32
#define GG (GD / GCW)
#define RLD 36

// One token of the rule on the thread's tile: S *= decay, kv = S^T k, delta = beta (v - kv),
// S += k delta^T, and with `out`, o = S^T q written there (the group's columns).
__device__ __forceinline__ void gdn_step(float (&S)[4][4], const float* ks, const float* qs, const float* vs, float* red, float* dl,
                                         float beta, float decay, float* out) {
    u32 tid = threadIdx.x, ty = tid >> 3, tx = tid & 7;
    float p[4];
#pragma unroll
    for (int c = 0; c < 4; c++) p[c] = 0.f;
#pragma unroll
    for (int r = 0; r < 4; r++) {
        float kd = ks[4 * ty + r];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            S[r][c] *= decay;
            p[c] += S[r][c] * kd;
        }
    }
#pragma unroll
    for (int c = 0; c < 4; c++) red[ty * RLD + 4 * tx + c] = p[c];
    __syncthreads();
    if (tid < GCW) {
        float kv = 0.f;
        for (int y = 0; y < 32; y++) kv += red[y * RLD + tid];
        dl[tid] = (vs[tid] - kv) * beta;
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 4; c++) p[c] = 0.f;
#pragma unroll
    for (int r = 0; r < 4; r++) {
        float kd = ks[4 * ty + r], qd = out ? qs[4 * ty + r] : 0.f;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            S[r][c] += kd * dl[4 * tx + c];
            p[c] += S[r][c] * qd;
        }
    }
    if (out) {
#pragma unroll
        for (int c = 0; c < 4; c++) red[ty * RLD + 4 * tx + c] = p[c];
        __syncthreads();
        if (tid < GCW) {
            float o = 0.f;
            for (int y = 0; y < 32; y++) o += red[y * RLD + tid];
            out[tid] = o;
        }
    }
}

// Loads token i's query and key (whole) and the group's values of head hv into shared memory.
__device__ __forceinline__ void gdn_load(const GdnP& p, u32 i, u32 hv, u32 j0, float* qs, float* ks, float* vs) {
    u32 tid = threadIdx.x, hk = hv / (p.nv / p.nk);
    if (tid < GD) {
        qs[tid] = p.qn[((u64)i * p.nk + hk) * GD + tid];
        ks[tid] = p.kn[((u64)i * p.nk + hk) * GD + tid];
    } else if (tid < GD + GCW) {
        vs[tid - GD] = p.c[(u64)i * p.cd + 2 * p.nk * GD + hv * GD + j0 + tid - GD];
    }
}

extern "C" __global__ void __launch_bounds__(256) gdn_fwd(GdnP p) {
    __shared__ float qs[GD], ks[GD], vs[GCW], dl[GCW], red[32 * RLD];
    u32 hv = blockIdx.x, j0 = blockIdx.y * GCW, tid = threadIdx.x, ty = tid >> 3, tx = tid & 7;
    u64 hs = GD * GD;
    float S[4][4];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int c = 0; c < 4; c++) S[r][c] = 0.f;
    for (u32 i = 0; i < p.t; i++) {
        if (p.states && i % p.ch == 0) {
            float* st = p.states + ((u64)(i / p.ch) * p.nv + hv) * hs + j0;
#pragma unroll
            for (int r = 0; r < 4; r++)
#pragma unroll
                for (int c = 0; c < 4; c++) st[(4 * ty + r) * GD + 4 * tx + c] = S[r][c];
        }
        gdn_load(p, i, hv, j0, qs, ks, vs);
        float beta = p.beta[(u64)i * p.nv + hv], decay = p.decay[(u64)i * p.nv + hv];
        __syncthreads();
        gdn_step(S, ks, qs, vs, red, dl, beta, decay, p.out + (u64)i * p.nv * GD + hv * GD + j0);
        __syncthreads();
    }
}

// The rule's backward over head blockIdx.x, columns blockIdx.y: per chunk (last first), its states
// again from the one kept before it (into `scr`), then its tokens backwards with the running dS in
// registers.
extern "C" __global__ void __launch_bounds__(256) gdn_back(GdnP p) {
    __shared__ float qs[GD], ks[GD], vs[GCW], gos[GCW], dl[GCW], vmk[GCW], dkv[GCW], red[32 * RLD], sh[8];
    u32 hv = blockIdx.x, grp = blockIdx.y, j0 = grp * GCW;
    u32 tid = threadIdx.x, ty = tid >> 3, tx = tid & 7, lane = tid & 31, warp = tid >> 5;
    u64 hs = GD * GD, ts = GD * GCW;
    float* scr = p.scr + ((u64)hv * GG + grp) * p.ch * ts;
    float dS[4][4], S[4][4];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int c = 0; c < 4; c++) dS[r][c] = 0.f;
    u32 nch = (p.t + p.ch - 1) / p.ch;
    for (int chn = (int)nch - 1; chn >= 0; chn--) {
        u32 c0 = chn * p.ch, c1 = min(p.t, c0 + p.ch);
        const float* st = p.states + ((u64)chn * p.nv + hv) * hs + j0;
#pragma unroll
        for (int r = 0; r < 4; r++)
#pragma unroll
            for (int c = 0; c < 4; c++) S[r][c] = st[(4 * ty + r) * GD + 4 * tx + c];
        for (u32 i = c0; i < c1; i++) {
            float* sp = scr + (u64)(i - c0) * ts;
#pragma unroll
            for (int r = 0; r < 4; r++) *(float4*)&sp[(4 * ty + r) * GCW + 4 * tx] = make_float4(S[r][0], S[r][1], S[r][2], S[r][3]);
            gdn_load(p, i, hv, j0, qs, ks, vs);
            float beta = p.beta[(u64)i * p.nv + hv], decay = p.decay[(u64)i * p.nv + hv];
            __syncthreads();
            gdn_step(S, ks, qs, vs, red, dl, beta, decay, nullptr);
            __syncthreads();
        }
        for (int i = (int)c1 - 1; i >= (int)c0; i--) {
            const float* sp = scr + (u64)(i - c0) * ts;
#pragma unroll
            for (int r = 0; r < 4; r++) {
                float4 v = *(const float4*)&sp[(4 * ty + r) * GCW + 4 * tx];
                S[r][0] = v.x, S[r][1] = v.y, S[r][2] = v.z, S[r][3] = v.w;
            }
            gdn_load(p, i, hv, j0, qs, ks, vs);
            if (tid < GCW) gos[tid] = p.go[(u64)i * p.nv * GD + hv * GD + j0 + tid];
            u64 bi = (u64)i * p.nv + hv;
            float beta = p.beta[bi], decay = p.decay[bi];
            __syncthreads();
            // kv = (decay S0)^T k, delta = beta (v - kv).
            float pc[4];
#pragma unroll
            for (int c = 0; c < 4; c++) pc[c] = 0.f;
#pragma unroll
            for (int r = 0; r < 4; r++) {
                float kd = ks[4 * ty + r];
#pragma unroll
                for (int c = 0; c < 4; c++) pc[c] += S[r][c] * kd;
            }
#pragma unroll
            for (int c = 0; c < 4; c++) red[ty * RLD + 4 * tx + c] = pc[c];
            __syncthreads();
            if (tid < GCW) {
                float kv = 0.f;
                for (int y = 0; y < 32; y++) kv += red[y * RLD + tid];
                kv *= decay;
                vmk[tid] = vs[tid] - kv;
                dl[tid] = vmk[tid] * beta;
            }
            __syncthreads();
            // o = S^T q with S = decay S0 + k delta^T: dq = S do; dS += q do^T; then
            // d delta = dS^T k and the key's first part dS delta.
            float gq[4], gk[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                float kd = ks[4 * ty + r], qd = qs[4 * ty + r], a = 0.f, b = 0.f;
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    float dlc = dl[4 * tx + c], goc = gos[4 * tx + c];
                    a += (decay * S[r][c] + kd * dlc) * goc;
                    dS[r][c] += qd * goc;
                    b += dS[r][c] * dlc;
                }
                gq[r] = a;
                gk[r] = b;
            }
#pragma unroll
            for (int c = 0; c < 4; c++) pc[c] = 0.f;
#pragma unroll
            for (int r = 0; r < 4; r++) {
                float kd = ks[4 * ty + r];
#pragma unroll
                for (int c = 0; c < 4; c++) pc[c] += dS[r][c] * kd;
            }
            __syncthreads();
#pragma unroll
            for (int c = 0; c < 4; c++) red[ty * RLD + 4 * tx + c] = pc[c];
            __syncthreads();
            if (tid < GCW) {
                float dd = 0.f;
                for (int y = 0; y < 32; y++) dd += red[y * RLD + tid];
                p.gc[(u64)i * p.cd + 2 * p.nk * GD + hv * GD + j0 + tid] = beta * dd;
                float gbeta = warp_sum(dd * vmk[tid]);
                if (tid == 0) sh[0] = gbeta;
                dkv[tid] = -beta * dd;
            }
            __syncthreads();
            // kv = (decay S0)^T k: dS' = dS + k dkv^T, dk += decay S0 dkv; S' = decay S0:
            // d decay = <dS', S0>, dS0 = decay dS'.
            float gd = 0.f;
#pragma unroll
            for (int r = 0; r < 4; r++) {
                float kd = ks[4 * ty + r], a = 0.f;
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    float dk = dkv[4 * tx + c];
                    a += S[r][c] * dk;
                    dS[r][c] += kd * dk;
                    gd += dS[r][c] * S[r][c];
                    dS[r][c] *= decay;
                }
                gk[r] += decay * a;
            }
            // Rows' sums over the group's columns (the 8 lanes tx of a row of tiles).
#pragma unroll
            for (int r = 0; r < 4; r++) {
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    gq[r] += __shfl_xor_sync(0xffffffffu, gq[r], o, 8);
                    gk[r] += __shfl_xor_sync(0xffffffffu, gk[r], o, 8);
                }
            }
            if (tx == 0) {
                u64 o = (((u64)grp * p.nv + hv) * p.t + i) * GD + 4 * ty;
                *(float4*)&p.gqn[o] = make_float4(gq[0], gq[1], gq[2], gq[3]);
                *(float4*)&p.gkn[o] = make_float4(gk[0], gk[1], gk[2], gk[3]);
            }
            gd = warp_sum(gd);
            if (lane == 0) red[warp] = gd;
            __syncthreads();
            if (tid == 0) {
                float g = 0.f;
                for (int w = 0; w < 8; w++) g += red[w];
                u64 o = ((u64)grp * p.t + i) * p.nv + hv;
                p.gbp[o] = sh[0];
                p.gdp[o] = g;
            }
            __syncthreads();
        }
    }
}

// d b and d a from the column groups' parts of d beta and d decay: a thread per (token, head).
extern "C" __global__ void gdn_ab_back(const float* gbp, const float* gdp, const float* beta, const float* decay, const float* a,
                                       const float* coef, const float* dtb, float* gb, float* ga, u32 t, u32 nv) {
    u32 e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= t * nv) return;
    u32 hv = e % nv;
    float sb = 0.f, sd = 0.f;
    for (u32 g = 0; g < GG; g++) {
        sb += gbp[(u64)g * t * nv + e];
        sd += gdp[(u64)g * t * nv + e];
    }
    float b = beta[e], ga_in = a[e] + dtb[hv];
    float dsoft = ga_in > 20.f ? 1.f : 1.f / (1.f + expf(-ga_in));
    gb[e] = sb * b * (1.f - b);
    ga[e] = sd * decay[e] * coef[hv] * dsoft;
}

// The L2 normalization's backward: a warp per (token, key head, q or k), the value heads reading
// that key head (each in its column groups' parts) summed in order.
extern "C" __global__ void gdn_prep_back(const float* c, const float* gqn, const float* gkn, float* gc, u32 t, u32 nk, u32 nv, u32 hdk, u32 cd,
                                         float qscale) {
    u32 wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (wid >= t * nk * 2) return;
    u32 which = wid & 1, row = wid >> 1, i = row / nk, hk = row % nk, rep = nv / nk;
    u32 off = (which ? nk * hdk : 0) + hk * hdk;
    const float* x = c + (u64)i * cd + off;
    const float* src = which ? gkn : gqn;
    float gv[8], xv[8];
    float ss = 0.f, xg = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
        u32 d = lane + 32 * e;
        gv[e] = 0.f, xv[e] = 0.f;
        if (d >= hdk) continue;
        for (u32 hv = hk * rep; hv < (hk + 1) * rep; hv++)
            for (u32 g = 0; g < GG; g++) gv[e] += src[(((u64)g * nv + hv) * t + i) * hdk + d];
        xv[e] = x[d];
        ss += xv[e] * xv[e];
        xg += xv[e] * gv[e];
    }
    ss = warp_sum(ss);
    xg = warp_sum(xg);
    float inv = 1.f / sqrtf(ss + 1e-6f), k3 = inv * inv * inv * xg, sc = which ? 1.f : qscale;
#pragma unroll
    for (int e = 0; e < 8; e++) {
        u32 d = lane + 32 * e;
        if (d < hdk) gc[(u64)i * cd + off + d] = sc * (inv * gv[e] - xv[e] * k3);
    }
}

// o_n = o / rms(o) * w * silu(z): a warp per (token, value head) row of `n`.
extern "C" __global__ void gnorm_fwd(const float* o, const float* z, const float* w, float* on, u32 rows, u32 n, float eps) {
    u32 wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (wid >= rows) return;
    u64 b = (u64)wid * n;
    float s = 0.f;
    for (u32 j = lane; j < n; j += 32) s += o[b + j] * o[b + j];
    s = warp_sum(s);
    float r = 1.f / sqrtf(s / n + eps);
    for (u32 j = lane; j < n; j += 32) {
        float g = z[b + j];
        on[b + j] = o[b + j] * r * w[j] * (g * sigm(g));
    }
}

extern "C" __global__ void gnorm_back(const float* o, const float* z, const float* w, const float* gn, float* go, float* gz, u32 rows, u32 n,
                                      float eps) {
    u32 wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (wid >= rows) return;
    u64 b = (u64)wid * n;
    float s = 0.f, c = 0.f;
    for (u32 j = lane; j < n; j += 32) s += o[b + j] * o[b + j];
    s = warp_sum(s);
    float r = 1.f / sqrtf(s / n + eps);
    for (u32 j = lane; j < n; j += 32) {
        float zz = z[b + j], sg = sigm(zz), wz = w[j] * zz * sg;
        gz[b + j] = gn[b + j] * o[b + j] * r * w[j] * sg * (1.f + zz * (1.f - sg));
        c += gn[b + j] * wz * o[b + j];
    }
    c = warp_sum(c);
    float k = r * r * r * c / n;
    for (u32 j = lane; j < n; j += 32) {
        float zz = z[b + j], wz = w[j] * zz * sigm(zz);
        go[b + j] = r * wz * gn[b + j] - o[b + j] * k;
    }
}

// ---- Gated attention ----

// RoPE on the first 2 half values of v (shared memory), into out (sin negated: the inverse).
__device__ __forceinline__ float rope_at(const float* v, u32 d, u32 half, const float* cs, const float* sn, u32 il, float sgn) {
    if (d >= 2 * half) return v[d];
    if (il) {
        u32 i = d >> 1;
        float x1 = v[2 * i], x2 = v[2 * i + 1];
        return (d & 1) ? x2 * cs[i] + x1 * sgn * sn[i] : x1 * cs[i] - x2 * sgn * sn[i];
    }
    if (d < half) return v[d] * cs[d] - v[d + half] * sgn * sn[d];
    return v[d] * cs[d - half] + v[d - half] * sgn * sn[d - half];
}

struct HeadP {
    const float* src; // rows: token i, head h at src + i ss + h hs
    float* dst;       // [t][nh][hd]
    const float* w;   // norm weight, or null
    const float* cs;  // [t][half]
    const float* sn;
    u32 nh, hd, ss, hs, half, il;
    float eps, scale;
};

// Per (token, head): normed (with w), rotated, scaled (a block of 128 threads per row).
extern "C" __global__ void __launch_bounds__(128) head_fwd(HeadP p) {
    __shared__ float v[512], sh[33];
    u32 row = blockIdx.x, i = row / p.nh, h = row % p.nh;
    const float* x = p.src + (u64)i * p.ss + (u64)h * p.hs;
    float s = 0.f;
    for (u32 d = threadIdx.x; d < p.hd; d += blockDim.x) s += x[d] * x[d];
    s = block_sum(s, sh);
    float r = p.w ? 1.f / sqrtf(s / p.hd + p.eps) : 1.f;
    for (u32 d = threadIdx.x; d < p.hd; d += blockDim.x) v[d] = p.w ? x[d] * r * p.w[d] : x[d];
    __syncthreads();
    const float *cs = p.cs + (u64)i * p.half, *sn = p.sn + (u64)i * p.half;
    for (u32 d = threadIdx.x; d < p.hd; d += blockDim.x) p.dst[(u64)row * p.hd + d] = rope_at(v, d, p.half, cs, sn, p.il, 1.f) * p.scale;
}

// head_fwd's backward: from g (`dst`'s layout, [t][nh][hd]) into the source's layout (`gsrc`).
extern "C" __global__ void __launch_bounds__(128) head_back(HeadP p, const float* g, float* gsrc) {
    __shared__ float v[512], u[512], sh[33];
    u32 row = blockIdx.x, i = row / p.nh, h = row % p.nh;
    const float* x = p.src + (u64)i * p.ss + (u64)h * p.hs;
    for (u32 d = threadIdx.x; d < p.hd; d += blockDim.x) v[d] = g[(u64)row * p.hd + d] * p.scale;
    __syncthreads();
    const float *cs = p.cs + (u64)i * p.half, *sn = p.sn + (u64)i * p.half;
    for (u32 d = threadIdx.x; d < p.hd; d += blockDim.x) u[d] = rope_at(v, d, p.half, cs, sn, p.il, -1.f);
    __syncthreads();
    float* o = gsrc + (u64)i * p.ss + (u64)h * p.hs;
    if (!p.w) {
        for (u32 d = threadIdx.x; d < p.hd; d += blockDim.x) o[d] = u[d];
        return;
    }
    float s = 0.f, c = 0.f;
    for (u32 d = threadIdx.x; d < p.hd; d += blockDim.x) {
        s += x[d] * x[d];
        c += u[d] * p.w[d] * x[d];
    }
    s = block_sum(s, sh);
    c = block_sum(c, sh);
    float r = 1.f / sqrtf(s / p.hd + p.eps), k = r * r * r * c / p.hd;
    for (u32 d = threadIdx.x; d < p.hd; d += blockDim.x) o[d] = r * p.w[d] * u[d] - x[d] * k;
}

struct AttP {
    const float* q;  // [t][nh][hd], scaled
    const float* k;  // [t][nkv][hd]
    const float* v;  // [t][nkv][hd]
    float* out;      // [t][nh][hd]
    float* stats;    // [t][nh][2]: the scores' maximum and the inverse of the exponentials' sum
    const float* ga; // the output's gradient (backward)
    float* gq;
    float* dd;       // [t][nh]: sum_j p_j dp_j
    float* gk;
    float* gv;
    u32 t, nh, nkv, hd;
};

// Causal attention, a warp per (query, head), hd / 32 (at most 8) values per lane.
extern "C" __global__ void __launch_bounds__(256) attn_fwd(AttP p) {
    u32 wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (wid >= p.t * p.nh) return;
    u32 i = wid / p.nh, h = wid % p.nh, kvh = h / (p.nh / p.nkv), E = p.hd / 32;
    u32 kw = p.nkv * p.hd;
    float qv[8], acc[8];
#pragma unroll
    for (int e = 0; e < 8; e++) {
        qv[e] = e < E ? p.q[(u64)wid * p.hd + lane * E + e] : 0.f;
        acc[e] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    for (u32 j = 0; j <= i; j++) {
        const float* kr = p.k + (u64)j * kw + kvh * p.hd + lane * E;
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++)
            if (e < E) s += qv[e] * kr[e];
        s = warp_sum(s);
        if (s > m) {
            float corr = expf(m - s);
            l *= corr;
#pragma unroll
            for (int e = 0; e < 8; e++) acc[e] *= corr;
            m = s;
        }
        float pe = expf(s - m);
        l += pe;
        const float* vr = p.v + (u64)j * kw + kvh * p.hd + lane * E;
#pragma unroll
        for (int e = 0; e < 8; e++)
            if (e < E) acc[e] += pe * vr[e];
    }
    float inv = 1.f / l;
#pragma unroll
    for (int e = 0; e < 8; e++)
        if (e < E) p.out[(u64)wid * p.hd + lane * E + e] = acc[e] * inv;
    if (lane == 0) {
        p.stats[2 * (u64)wid] = m;
        p.stats[2 * (u64)wid + 1] = inv;
    }
}

// The backward's first pass, a warp per (query, head): D = sum_j p_j dp_j, then the query's
// gradient sum_j p_j (dp_j - D) k_j.
extern "C" __global__ void __launch_bounds__(256) attn_back_q(AttP p) {
    u32 wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (wid >= p.t * p.nh) return;
    u32 i = wid / p.nh, h = wid % p.nh, kvh = h / (p.nh / p.nkv), E = p.hd / 32;
    u32 kw = p.nkv * p.hd;
    float qv[8], gav[8], gq[8];
#pragma unroll
    for (int e = 0; e < 8; e++) {
        qv[e] = e < E ? p.q[(u64)wid * p.hd + lane * E + e] : 0.f;
        gav[e] = e < E ? p.ga[(u64)wid * p.hd + lane * E + e] : 0.f;
        gq[e] = 0.f;
    }
    float m = p.stats[2 * (u64)wid], inv = p.stats[2 * (u64)wid + 1];
    float D = 0.f;
    for (int pass = 0; pass < 2; pass++) {
        for (u32 j = 0; j <= i; j++) {
            const float* kr = p.k + (u64)j * kw + kvh * p.hd + lane * E;
            const float* vr = p.v + (u64)j * kw + kvh * p.hd + lane * E;
            float s = 0.f, dp = 0.f;
#pragma unroll
            for (int e = 0; e < 8; e++)
                if (e < E) {
                    s += qv[e] * kr[e];
                    dp += gav[e] * vr[e];
                }
            s = warp_sum(s);
            dp = warp_sum(dp);
            float pj = expf(s - m) * inv;
            if (pass == 0) {
                D += pj * dp;
            } else {
                float gs = pj * (dp - D);
#pragma unroll
                for (int e = 0; e < 8; e++)
                    if (e < E) gq[e] += gs * kr[e];
            }
        }
    }
#pragma unroll
    for (int e = 0; e < 8; e++)
        if (e < E) p.gq[(u64)wid * p.hd + lane * E + e] = gq[e];
    if (lane == 0) p.dd[wid] = D;
}

// The second pass, a block of 8 warps per (key, key / value head): the key's and the value's
// gradients over the queries that see it, each warp a share of them, summed in a fixed order.
extern "C" __global__ void __launch_bounds__(256) attn_back_kv(AttP p) {
    __shared__ float part[8][2][256];
    u32 j = blockIdx.x / p.nkv, kvh = blockIdx.x % p.nkv;
    u32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5, E = p.hd / 32, rep = p.nh / p.nkv;
    u32 kw = p.nkv * p.hd;
    float kv[8], vv[8], gk[8], gv[8];
#pragma unroll
    for (int e = 0; e < 8; e++) {
        kv[e] = e < E ? p.k[(u64)j * kw + kvh * p.hd + lane * E + e] : 0.f;
        vv[e] = e < E ? p.v[(u64)j * kw + kvh * p.hd + lane * E + e] : 0.f;
        gk[e] = gv[e] = 0.f;
    }
    u32 n = (p.t - j) * rep;
    for (u32 idx = warp; idx < n; idx += 8) {
        u32 i = j + idx / rep, h = kvh * rep + idx % rep, row = i * p.nh + h;
        const float* qr = p.q + (u64)row * p.hd + lane * E;
        const float* gr = p.ga + (u64)row * p.hd + lane * E;
        float s = 0.f, dp = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++)
            if (e < E) {
                s += qr[e] * kv[e];
                dp += gr[e] * vv[e];
            }
        s = warp_sum(s);
        dp = warp_sum(dp);
        float pj = expf(s - p.stats[2 * (u64)row]) * p.stats[2 * (u64)row + 1];
        float gs = pj * (dp - p.dd[row]);
#pragma unroll
        for (int e = 0; e < 8; e++)
            if (e < E) {
                gk[e] += gs * qr[e];
                gv[e] += pj * gr[e];
            }
    }
#pragma unroll
    for (int e = 0; e < 8; e++)
        if (e < E) {
            part[warp][0][lane * E + e] = gk[e];
            part[warp][1][lane * E + e] = gv[e];
        }
    __syncthreads();
    for (u32 d = threadIdx.x; d < 2 * p.hd; d += blockDim.x) {
        u32 which = d / p.hd, dd = d % p.hd;
        float s = 0.f;
        for (int w = 0; w < 8; w++) s += part[w][which][dd];
        (which ? p.gv : p.gk)[(u64)j * kw + kvh * p.hd + dd] = s;
    }
}

// att = att_pre * sigmoid(gate), the gate of (token i, head h) at qg + i qwg + h 2 hd + hd.
extern "C" __global__ void gate_fwd(const float* pre, const float* qg, float* att, u32 t, u32 nh, u32 hd) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (u64)t * nh * hd) return;
    u32 i = e / (nh * hd), r = e % (nh * hd), h = r / hd, d = r % hd;
    att[e] = pre[e] * sigm(qg[(u64)i * 2 * nh * hd + h * 2 * hd + hd + d]);
}

// ga (the gradient of att) becomes that of att_pre, in place; the gate's gradient into gqg.
extern "C" __global__ void gate_back(float* ga, const float* pre, const float* qg, float* gqg, u32 t, u32 nh, u32 hd) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (u64)t * nh * hd) return;
    u32 i = e / (nh * hd), r = e % (nh * hd), h = r / hd, d = r % hd;
    u64 go = (u64)i * 2 * nh * hd + h * 2 * hd + hd + d;
    float sg = sigm(qg[go]);
    gqg[go] = ga[e] * pre[e] * sg * (1.f - sg);
    ga[e] *= sg;
}

// ---- The head's loss ----

// One completion token per block: its row of logits becomes k times the loss's gradient (see
// `token_loss` in lora_train.rs), its loss into loss[row].
extern "C" __global__ void __launch_bounds__(1024) tok_loss(float* logits, const u32* target, u32 vocab, u32 positive, float neg_clip, float k,
                                                         double* loss) {
    __shared__ float shf[33];
    __shared__ double shd[33];
    u32 row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    float* z = logits + (u64)row * vocab;
    float mx = -INFINITY;
    for (u32 j = tid; j < vocab; j += blockDim.x) mx = fmaxf(mx, z[j]);
    mx = warp_max(mx);
    if (lane == 0) shf[w] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        for (u32 i = 0; i < blockDim.x / 32; i++) m = fmaxf(m, shf[i]);
        shf[32] = m;
    }
    __syncthreads();
    mx = shf[32];
    double s = 0.0;
    for (u32 j = tid; j < vocab; j += blockDim.x) s += (double)expf(z[j] - mx);
    s = warp_sum_d(s);
    if (lane == 0) shd[w] = s;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (u32 i = 0; i < blockDim.x / 32; i++) t += shd[i];
        double lse = (double)mx + log(t);
        double logp = (double)z[target[row]] - lse;
        double l, coef;
        if (positive) {
            l = -logp, coef = 1.0;
        } else {
            double pp = exp(logp), c = neg_clip;
            if (pp < c * (1.0 - pp)) {
                l = -log1p(-pp), coef = -pp / (1.0 - pp);
            } else {
                double p0 = c / (1.0 + c);
                l = -log1p(-p0) + c * (logp - log(p0)), coef = -c;
            }
        }
        loss[row] = l;
        shd[32] = lse;
        shd[31] = coef;
    }
    __syncthreads();
    double lse = shd[32], coef = shd[31];
    float lsef = (float)lse, cf = (float)(coef * k);
    if (k != 0.f)
        for (u32 j = tid; j < vocab; j += blockDim.x) z[j] = cf * expf(z[j] - lsef);
    __syncthreads();
    if (tid == 0 && k != 0.f) z[target[row]] -= cf;
}

// ---- The optimizer ----

// Per block, the sum of squares of its share of g, in double.
extern "C" __global__ void __launch_bounds__(256) sumsq(const float* g, u64 n, double* part) {
    __shared__ double sh[8];
    double s = 0.0;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) s += (double)g[i] * g[i];
    s = warp_sum_d(s);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int i = 0; i < 8; i++) t += sh[i];
        part[blockIdx.x] = t;
    }
}

// AdamW (PyTorch's: decoupled weight decay, bias-corrected moments) on gradients scaled by gs.
extern "C" __global__ void adamw(float* p, const float* g, float* m, float* v, u64 n, float lr, float wd, float c1, float c2, float gs) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float gi = g[i] * gs;
    float mi = b1 * m[i] + (1.f - b1) * gi;
    float vi = b2 * v[i] + (1.f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float x = p[i];
    x -= lr * wd * x;
    x -= lr / c1 * mi / (sqrtf(vi) / c2 + eps);
    p[i] = x;
}
