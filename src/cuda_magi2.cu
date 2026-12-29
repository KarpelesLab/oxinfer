// MAGI-2-preview's transformer passes on CUDA (`cuda_magi2.rs`), compiled by NVRTC at first use
// after `minimax_h3/cuda.cu` (its flash attention with FLASH_SINK, value planes and helpers).
// The linear layers are the fast GEMMs of `inkling_cuda.cu` over f16 rows (`gemmh*_K`, and the
// routed experts grouped by expert, `gemmhx_K`); the kernels here are what sits between them.
// Activations are f32 rows sorted by modality (video, audio, text); attention reads and writes
// token order (`perm`: the token of each sorted row). A GEMM's input rows are f16 after a power
// of two per row (the largest |value| in [2^13, 2^14)) whose inverse `rs[row]` the consumer of
// the GEMM's outputs multiplies them by.

__device__ __forceinline__ float m2_sig(float x) { return 1.f / (1.f + expf(-x)); }

// `swiglu7`: min(g, 7) sigmoid(1.702 min(g, 7)) (clamp(l, -7, 7) + 1).
__device__ __forceinline__ float m2_swiglu7(float g, float l) {
    g = fminf(g, 7.f);
    l = fminf(fmaxf(l, -7.f), 7.f);
    return g / (1.f + expf(-1.702f * g)) * (l + 1.f);
}

// The weight set of sorted row r (rows [0, c0) video, [c0, c1) audio, the rest text; one set:
// 0).
__device__ __forceinline__ u32 m2_set(u32 r, u32 c0, u32 c1, u32 sets) { return sets <= 1 ? 0u : (r < c0 ? 0u : (r < c1 ? 1u : 2u)); }

__device__ __forceinline__ float m2_wmax(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// The f16 rows of a block's row: f the power of two of its largest |value| m (rs = 1 / f); a
// value past f32's range sets *flag. False: skip the row.
__device__ __forceinline__ bool m2_scale(float m, float& f, float* rs, u32* flag) {
    if (!(m <= 3.0e38f)) {
        if (threadIdx.x == 0) *flag = 1u;
        return false;
    }
    float inv;
    pow2_for(m, f, inv);
    if (threadIdx.x == 0) *rs = inv;
    return true;
}

// ---- mHC, before a sublayer: per row of the streams s ([rows][4 c]), f = rms(s) (1 + w_m) phi
// (`nw` 0: no weights; `phi` [sets][4 c][24], set m with sets 3), then h_pre = sigmoid(a0 f[0..4]
// + b), h_post = 2 sigmoid(a1 f[4..8] + b), h_res = Sinkhorn(a2 f[8..24] + b) (20 iterations);
// `par`: a0, a1, a2, then the 24 biases. Writes coef[row] = (h_post, h_res) and the sublayer's
// input xin[row] = sum_j h_pre[j] s[j] (rows of c). Row r's weights are those of sorted row
// row0 + r. One 256-thread block per M2_MT rows.
#define M2_MT 4
extern "C" __global__ void __launch_bounds__(256) m2_mhc_pre(const float* s, u32 rows, u32 c, const float* nw, u32 nws, const float* phi, u32 sets,
                                                             const float* par, u32 c0, u32 c1, u32 row0, float eps, float* coef, float* xin) {
    __shared__ float red[8][M2_MT * 25];
    __shared__ float tot[M2_MT * 25];
    __shared__ float pre[M2_MT][4];
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    u32 rb = blockIdx.x * M2_MT;
    u32 w = 4 * c;
    float acc[M2_MT][24], sq[M2_MT];
    u32 st[M2_MT];
#pragma unroll
    for (int t = 0; t < M2_MT; t++) {
        sq[t] = 0.f;
        st[t] = m2_set(row0 + rb + t, c0, c1, 3);
#pragma unroll
        for (int j = 0; j < 24; j++) acc[t][j] = 0.f;
    }
    for (u32 i = tid; i < w; i += 256) {
        float ph[24];
        if (sets <= 1) {
            const float4* p4 = (const float4*)(phi + (u64)i * 24);
#pragma unroll
            for (int q = 0; q < 6; q++) {
                float4 v = p4[q];
                ph[4 * q] = v.x, ph[4 * q + 1] = v.y, ph[4 * q + 2] = v.z, ph[4 * q + 3] = v.w;
            }
        }
#pragma unroll
        for (int t = 0; t < M2_MT; t++) {
            if (rb + t >= rows) break;
            float x = s[(u64)(rb + t) * w + i];
            sq[t] += x * x;
            float v = nws ? x * (1.f + nw[(u64)(nws > 1 ? st[t] : 0u) * w + i]) : x;
            if (sets > 1) {
                const float4* p4 = (const float4*)(phi + ((u64)st[t] * w + i) * 24);
#pragma unroll
                for (int q = 0; q < 6; q++) {
                    float4 u = p4[q];
                    ph[4 * q] = u.x, ph[4 * q + 1] = u.y, ph[4 * q + 2] = u.z, ph[4 * q + 3] = u.w;
                }
            }
#pragma unroll
            for (int j = 0; j < 24; j++) acc[t][j] += v * ph[j];
        }
    }
#pragma unroll
    for (int t = 0; t < M2_MT; t++) {
#pragma unroll
        for (int j = 0; j < 24; j++) {
            float v = warp_sum(acc[t][j]);
            if (lane == 0) red[warp][t * 25 + j] = v;
        }
        float v = warp_sum(sq[t]);
        if (lane == 0) red[warp][t * 25 + 24] = v;
    }
    __syncthreads();
    if (tid < M2_MT * 25) {
        float v = 0.f;
        for (int k = 0; k < 8; k++) v += red[k][tid];
        tot[tid] = v;
    }
    __syncthreads();
    if (tid < M2_MT && rb + tid < rows) {
        u32 t = tid;
        float inv = 1.f / sqrtf(tot[t * 25 + 24] / (float)w + eps);
        float f[24];
        for (int j = 0; j < 24; j++) f[j] = tot[t * 25 + j] * inv;
        const float* b = par + 3;
        float* co = coef + (u64)(rb + t) * 20;
        for (int j = 0; j < 4; j++) {
            pre[t][j] = m2_sig(par[0] * f[j] + b[j]);
            co[j] = 2.f * m2_sig(par[1] * f[4 + j] + b[4 + j]);
        }
        float r[16], mx = -3.0e38f;
        for (int j = 0; j < 16; j++) {
            r[j] = par[2] * f[8 + j] + b[8 + j];
            mx = fmaxf(mx, r[j]);
        }
        for (int j = 0; j < 16; j++) r[j] = expf(r[j] - mx);
        for (int it = 0; it < 20; it++) {
            for (int col = 0; col < 4; col++) {
                float z = r[col] + r[4 + col] + r[8 + col] + r[12 + col] + 1e-12f;
                for (int row = 0; row < 4; row++) r[row * 4 + col] /= z;
            }
            for (int row = 0; row < 4; row++) {
                float z = r[row * 4] + r[row * 4 + 1] + r[row * 4 + 2] + r[row * 4 + 3] + 1e-12f;
                for (int col = 0; col < 4; col++) r[row * 4 + col] /= z;
            }
        }
        for (int j = 0; j < 16; j++) co[4 + j] = r[j];
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < M2_MT; t++) {
        if (rb + t >= rows) break;
        const float* sr = s + (u64)(rb + t) * w;
        float* o = xin + (u64)(rb + t) * c;
        for (u32 i = tid; i < c; i += 256) {
            float v = 0.f;
            v += pre[t][0] * sr[i];
            v += pre[t][1] * sr[c + i];
            v += pre[t][2] * sr[2 * c + i];
            v += pre[t][3] * sr[3 * c + i];
            o[i] = v;
        }
    }
}

// ---- mHC, after a sublayer: s[i] = h_post[i] y + sum_j h_res[i][j] s[j] in place over the rows
// of s ([rows][4 c]), y = y1 r1 (+ (y2 r2 + y3 r3)), rows of c (y2, y3 null: none). One block per
// row.
extern "C" __global__ void __launch_bounds__(256) m2_mhc_post(float* s, u32 c, const float* coef, const float* y1, const float* r1, const float* y2,
                                                              const float* r2, const float* y3, const float* r3) {
    u32 r = blockIdx.x;
    const float* cf = coef + (u64)r * 20;
    float p[4], m[16];
#pragma unroll
    for (int j = 0; j < 4; j++) p[j] = cf[j];
#pragma unroll
    for (int j = 0; j < 16; j++) m[j] = cf[4 + j];
    float a1 = r1[r], a2 = y2 ? r2[r] : 0.f, a3 = y3 ? r3[r] : 0.f;
    float* sr = s + (u64)r * 4 * c;
    for (u32 i = threadIdx.x; i < c; i += 256) {
        float y = y1[(u64)r * c + i] * a1;
        if (y2) y += y2[(u64)r * c + i] * a2 + (y3 ? y3[(u64)r * c + i] * a3 : 0.f);
        float x0 = sr[i], x1 = sr[c + i], x2 = sr[2 * c + i], x3 = sr[3 * c + i];
#pragma unroll
        for (int a = 0; a < 4; a++) {
            float v = p[a] * y;
            v += m[4 * a] * x0;
            v += m[4 * a + 1] * x1;
            v += m[4 * a + 2] * x2;
            v += m[4 * a + 3] * x3;
            sr[a * c + i] = v;
        }
    }
}

// ---- rows of x (n wide, ld apart) RMS-normed with weights (1 + w_m) (`nws` sets of n, row r
// those of sorted row row0 + r; 0: none) as f16 rows after their power of two (rs = 1 / f). n
// even. One block per row.
extern "C" __global__ void __launch_bounds__(256) m2_norm_half(const float* x, u32 n, u32 ld, const float* w, u32 nws, u32 c0, u32 c1, u32 row0, float eps,
                                                               u16* xh, float* rs, u32* flag) {
    __shared__ float red[256];
    u32 r = blockIdx.x, tid = threadIdx.x;
    const float* row = x + (u64)r * ld;
    const float* wm = w && nws ? w + (u64)m2_set(row0 + r, c0, c1, nws) * n : nullptr;
    float s = 0.f;
    for (u32 i = tid; i < n; i += 256) s += row[i] * row[i];
    float inv = 1.f / sqrtf(block_sum256(s, red) / (float)n + eps);
    float m = 0.f;
    for (u32 i = tid; i < n; i += 256) m = fmaxf(m, fabsf(row[i] * inv * (wm ? 1.f + wm[i] : 1.f)));
    m = block_max256(m, red);
    float f;
    if (!m2_scale(m, f, rs + r, flag)) return;
    u32* o = (u32*)(xh + (u64)r * n);
    for (u32 i = tid; 2 * i < n; i += 256) {
        float a = row[2 * i] * inv, b = row[2 * i + 1] * inv;
        if (wm) a *= 1.f + wm[2 * i], b *= 1.f + wm[2 * i + 1];
        o[i] = pack_h2(a * f, b * f);
    }
}

// ---- rows of x (n wide, even) times rs_in[r] (null: 1) as f16 rows after their power of two.
// One block per row.
extern "C" __global__ void __launch_bounds__(256) m2_half(const float* x, u32 n, const float* rs_in, u16* xh, float* rs, u32* flag) {
    __shared__ float red[256];
    u32 r = blockIdx.x, tid = threadIdx.x;
    const float* row = x + (u64)r * n;
    float in = rs_in ? rs_in[r] : 1.f;
    float m = 0.f;
    for (u32 i = tid; i < n; i += 256) m = fmaxf(m, fabsf(row[i] * in));
    m = block_max256(m, red);
    float f;
    if (!m2_scale(m, f, rs + r, flag)) return;
    u32* o = (u32*)(xh + (u64)r * n);
    for (u32 i = tid; 2 * i < n; i += 256) o[i] = pack_h2(row[2 * i] * in * f, row[2 * i + 1] * in * f);
}

// ---- swiglu7 of rows u (2 f wide: interleaved gate / value pairs, or with `halves` the gate
// values then the value ones) times rs_in[r], as f16 rows of f after their power of two. One
// block per row.
extern "C" __global__ void __launch_bounds__(256) m2_swiglu(const float* u, u32 f, u32 halves, const float* rs_in, u16* xh, float* rs, u32* flag) {
    __shared__ float red[256];
    u32 r = blockIdx.x, tid = threadIdx.x;
    const float* row = u + (u64)r * 2 * f;
    float in = rs_in[r];
    auto val = [&](u32 j) -> float {
        float g = halves ? row[j] : row[2 * j], l = halves ? row[f + j] : row[2 * j + 1];
        return m2_swiglu7(g * in, l * in);
    };
    float m = 0.f;
    for (u32 j = tid; j < f; j += 256) m = fmaxf(m, fabsf(val(j)));
    m = block_max256(m, red);
    float sc;
    if (!m2_scale(m, sc, rs + r, flag)) return;
    u32* o = (u32*)(xh + (u64)r * f);
    for (u32 i = tid; 2 * i < f; i += 256) o[i] = pack_h2(val(2 * i) * sc, val(2 * i + 1) * sc);
}

// ---- the attention's operands from the rows of y (the qkv products, [rows][(hq + 2 hkv) 128]
// times rs[r]): queries and keys RMS-normed per head with (1 + w_m) (`qn` / `kn`: `nws` sets of
// 128), their first 2 half channels rotated in the rotate-half layout by the row's angles (cs /
// sn: rows of `half`), written as half planes [head][np][64 words] (with `ql` / `kl` their
// second halves too) at the row's token perm[r]; the values times rs into rows vout[token]
// (hkv 128 wide) and each head's largest |value| into vmax (float bits, atomicMax). Heads of
// 128, half a multiple of 4 and at most 64. One 256-thread block per row, a warp per head in turn
// (lane l: channels 4 l .. 4 l + 3).
extern "C" __global__ void __launch_bounds__(256) m2_heads(const float* y, const float* rs, u32 hq, u32 hkv, const float* qn, const float* kn, u32 nws, u32 c0,
                                                           u32 c1, u32 row0, float eps, const float* cs, const float* sn, u32 half, const u32* perm, u32 np,
                                                           u32* qh, u32* ql, u32* kh, u32* kl, float* vout, u32* vmax) {
    u32 r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 set = m2_set(row0 + r, c0, c1, nws);
    float in = rs[r];
    u32 tok = perm[r];
    const float* row = y + (u64)r * (hq + 2 * hkv) * 128;
    const float* c = cs + (u64)r * half;
    const float* sv = sn + (u64)r * half;
    u32 sh = half / 4;
    for (u32 h = warp; h < hq + 2 * hkv; h += 8) {
        float4 x4 = *(const float4*)(row + (u64)h * 128 + 4 * lane);
        float x[4] = {x4.x * in, x4.y * in, x4.z * in, x4.w * in};
        if (h >= hq + hkv) {
            u32 vh = h - hq - hkv;
            *(float4*)(vout + (u64)tok * hkv * 128 + vh * 128 + 4 * lane) = make_float4(x[0], x[1], x[2], x[3]);
            float m = m2_wmax(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
            if (lane == 0) atomicMax(vmax + vh, __float_as_uint(m));
            continue;
        }
        bool isq = h < hq;
        const float* wn = (isq ? qn : kn) + (u64)set * 128 + 4 * lane;
        float ss = warp_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
        float inv = 1.f / sqrtf(ss / 128.f + eps);
#pragma unroll
        for (int q = 0; q < 4; q++) x[q] = x[q] * inv * (1.f + wn[q]);
        // The partner of channel i < half is i + half (lane l + half / 4), and back.
        u32 src = lane < sh ? lane + sh : (lane < 2 * sh ? lane - sh : lane);
        float o[4];
#pragma unroll
        for (int q = 0; q < 4; q++) o[q] = __shfl_sync(0xffffffffu, x[q], src);
        if (lane < 2 * sh) {
            u32 a = lane < sh ? 4 * lane : 4 * (lane - sh);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                float cq = c[a + q], sq = sv[a + q];
                x[q] = lane < sh ? x[q] * cq - o[q] * sq : x[q] * cq + o[q] * sq;
            }
        }
        u32 head = isq ? h : h - hq;
        u64 at = ((u64)head * np + tok) * 64 + 2 * lane;
        u32* hi = isq ? qh : kh;
        u32* lo = isq ? ql : kl;
        if (lo) {
            split_h2(x[0], x[1], hi[at], lo[at]);
            split_h2(x[2], x[3], hi[at + 1], lo[at + 1]);
        } else {
            hi[at] = pack_h2(x[0], x[1]);
            hi[at + 1] = pack_h2(x[2], x[3]);
        }
    }
}

// ---- vs[h] = 1 / f, f the power of two that brings vmax[h] (float bits) into [2^13, 2^14) (as
// `v_scale` writes it); vmax reset to zero. One thread per head.
extern "C" __global__ void m2_vs_fin(u32* vmax, u32 heads, float* vs) {
    u32 h = threadIdx.x;
    if (h >= heads) return;
    float f, inv;
    pow2_for(__uint_as_float(vmax[h]), f, inv);
    vs[h] = inv;
    vmax[h] = 0u;
}

// ---- g[r][h] = sigmoid(l[r][h] rs[r]) (the gate's GEMM, rows of `heads`). One thread a value.
extern "C" __global__ void __launch_bounds__(256) m2_gate_fin(const float* l, const float* rs, u32 heads, u32 rows, float* g) {
    u32 i = blockIdx.x * 256 + threadIdx.x;
    if (i >= heads * rows) return;
    g[i] = m2_sig(l[i] * rs[i / heads]);
}

// ---- the attention's output rows of the sorted rows: att[perm[r]] (token order, heads hd wide)
// times the heads' gates g[r][h], as f16 rows after their power of two. One block per row.
extern "C" __global__ void __launch_bounds__(256) m2_attn_out(const float* att, const u32* perm, const float* g, u32 heads, u32 hd, u16* xh, float* rs,
                                                              u32* flag) {
    __shared__ float red[256];
    u32 r = blockIdx.x, tid = threadIdx.x, n = heads * hd;
    const float* row = att + (u64)perm[r] * n;
    const float* gr = g + (u64)r * heads;
    float m = 0.f;
    for (u32 i = tid; i < n; i += 256) m = fmaxf(m, fabsf(row[i] * gr[i / hd]));
    m = block_max256(m, red);
    float f;
    if (!m2_scale(m, f, rs + r, flag)) return;
    u32* o = (u32*)(xh + (u64)r * n);
    for (u32 i = tid; 2 * i < n; i += 256) o[i] = pack_h2(row[2 * i] * gr[2 * i / hd] * f, row[2 * i + 1] * gr[(2 * i + 1) / hd] * f);
}

// ---- the MoE's routing (`compute_topk_probs_and_indices`) of head-rows: x = mi[r][h dh ..] rs[r]
// (rows of nh dh), scores_e = x . gate[h][e] (`gt`: [nh][dh][ne]), probabilities sigmoid(scores)
// (else their softmax), the top k of probability + bias[h ne + e] (ties: the lower e), weights
// the probabilities (over their sum with `norm`) times `scale`, written in that order:
// sel[hr k + j] = h ne + e, selw[...] the weight, hr = r nh + h. Also the head-row as an f16 row
// mh[hr] (dh) after its power of two (rsm[hr]). Grid (rows / M2_RB, nh); ne at most 256, dh at
// most 256, k at most 32.
#define M2_RB 16
extern "C" __global__ void __launch_bounds__(256) m2_route(const float* mi, const float* rs, u32 rows, u32 nh, u32 dh, const float* gt, const float* bias,
                                                           u32 ne, u32 k, u32 sig, u32 norm, float scale, u32* sel, float* selw, u16* mh, float* rsm,
                                                           u32* flag) {
    __shared__ float xs[M2_RB][256];
    __shared__ float sc[M2_RB][257];
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    u32 h = blockIdx.y, r0 = blockIdx.x * M2_RB;
    for (u32 i = tid; i < M2_RB * dh; i += 256) {
        u32 rr = i / dh, cc = i % dh;
        xs[rr][cc] = r0 + rr < rows ? mi[(u64)(r0 + rr) * nh * dh + h * dh + cc] * rs[r0 + rr] : 0.f;
    }
    __syncthreads();
    if (tid < ne) {
        float acc[M2_RB];
#pragma unroll
        for (int q = 0; q < M2_RB; q++) acc[q] = 0.f;
        const float* g = gt + (u64)h * dh * ne + tid;
        for (u32 i = 0; i < dh; i++) {
            float gv = g[(u64)i * ne];
#pragma unroll
            for (int q = 0; q < M2_RB; q++) acc[q] += xs[q][i] * gv;
        }
#pragma unroll
        for (int q = 0; q < M2_RB; q++) sc[q][tid] = acc[q];
    }
    __syncthreads();
    for (u32 q = warp; q < M2_RB; q += 8) {
        u32 r = r0 + q;
        if (r >= rows) break;
        u32 hr = r * nh + h;
        // The f16 head-row.
        float m = 0.f;
        for (u32 i = lane; i < dh; i += 32) m = fmaxf(m, fabsf(xs[q][i]));
        m = m2_wmax(m);
        if (!(m <= 3.0e38f)) {
            if (lane == 0) *flag = 1u;
            continue;
        }
        float f, inv;
        pow2_for(m, f, inv);
        if (lane == 0) rsm[hr] = inv;
        u32* o = (u32*)(mh + (u64)hr * dh);
        for (u32 i = lane; 2 * i < dh; i += 32) o[i] = pack_h2(xs[q][2 * i] * f, xs[q][2 * i + 1] * f);
        // Probabilities, the lane's experts lane + 32 j.
        float p[8], v[8];
        float mx = -3.0e38f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            u32 e = lane + 32 * j;
            p[j] = e < ne ? sc[q][e] : -3.0e38f;
            mx = fmaxf(mx, p[j]);
        }
        if (sig) {
#pragma unroll
            for (int j = 0; j < 8; j++) p[j] = m2_sig(p[j]);
        } else {
            mx = m2_wmax(mx);
            float z = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                p[j] = lane + 32 * j < ne ? expf(p[j] - mx) : 0.f;
                z += p[j];
            }
            z = warp_sum(z);
#pragma unroll
            for (int j = 0; j < 8; j++) p[j] /= z;
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            u32 e = lane + 32 * j;
            v[j] = e < ne ? p[j] + bias[h * ne + e] : -3.0e38f;
        }
        u32 picked = 0u;
        float wsum = 0.f, mine = 0.f;
        u32 mine_j = 0;
        for (u32 s = 0; s < k; s++) {
            // The lane's best unpicked (value, expert), then the warp's.
            float bv = -3.4e38f;
            u32 be = 0xffffffffu;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                u32 e = lane + 32 * j;
                if (e < ne && !(picked >> j & 1u) && (v[j] > bv || (v[j] == bv && e < be))) bv = v[j], be = e;
            }
            for (int o2 = 16; o2 > 0; o2 >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, o2);
                u32 oe = __shfl_xor_sync(0xffffffffu, be, o2);
                if (ov > bv || (ov == bv && oe < be)) bv = ov, be = oe;
            }
            float pw = 0.f;
            if (be != 0xffffffffu && be % 32 == lane) {
                u32 j = be / 32;
                picked |= 1u << j;
#pragma unroll
                for (int jj = 0; jj < 8; jj++)
                    if ((u32)jj == j) pw = p[jj];
            }
            pw = __shfl_sync(0xffffffffu, pw, be % 32);
            wsum += pw;
            if (lane == s) mine = pw, mine_j = be;
        }
        float nf = norm ? 1.f / fmaxf(wsum, 1e-12f) : 1.f;
        if (lane < k) {
            sel[(u64)hr * k + lane] = h * ne + mine_j;
            selw[(u64)hr * k + lane] = mine * nf * scale;
        }
    }
}

// ---- the routed experts' entries (head-row hr's slot j is hr k + j, its expert sel[...])
// grouped by expert as `gemmhx_K` takes them: list[] the entries by expert (any order within
// one), tiles[0] their count then (expert, first entry, entries) per tile of at most bm entries
// of one expert. One block of 1024 threads; at most 4096 experts.
extern "C" __global__ void __launch_bounds__(1024) m2_group(const u32* sel, u32 n, u32 n_exp, u32 bm, u32* list, u32* tiles) {
    __shared__ u32 cnt[4096], at[4096];
    for (u32 e = threadIdx.x; e < n_exp; e += blockDim.x) cnt[e] = 0u;
    __syncthreads();
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) atomicAdd(&cnt[min(sel[i], n_exp - 1)], 1u);
    __syncthreads();
    if (threadIdx.x == 0) {
        u32 o = 0, nt = 0;
        for (u32 e = 0; e < n_exp; e++) {
            at[e] = o;
            for (u32 b = 0; b < cnt[e]; b += bm) {
                tiles[1 + 3 * nt] = e;
                tiles[2 + 3 * nt] = o + b;
                tiles[3 + 3 * nt] = min(bm, cnt[e] - b);
                nt++;
            }
            o += cnt[e];
        }
        tiles[0] = nt;
    }
    __syncthreads();
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) list[atomicAdd(&at[min(sel[i], n_exp - 1)], 1u)] = i;
}

// ---- an expert entry's activation: swiglu7(raw[e][j] a, raw[e][de + j] a) (the gate / up GEMM's
// gate rows then up rows), a = rsm[e / k] (its head-row's scale), as f16 rows of de after their
// power of two (rsa[e]). One block per entry.
extern "C" __global__ void __launch_bounds__(256) m2_moe_act(const float* raw, const float* rsm, u32 k, u32 de, u16* acth, float* rsa, u32* flag) {
    __shared__ float red[256];
    u64 e = blockIdx.x;
    u32 tid = threadIdx.x;
    const float* row = raw + e * 2 * de;
    float a = rsm[e / k];
    float m = 0.f;
    for (u32 j = tid; j < de; j += 256) m = fmaxf(m, fabsf(m2_swiglu7(row[j] * a, row[de + j] * a)));
    m = block_max256(m, red);
    float f;
    if (!m2_scale(m, f, rsa + e, flag)) return;
    u32* o = (u32*)(acth + e * de);
    for (u32 i = tid; 2 * i < de; i += 256)
        o[i] = pack_h2(m2_swiglu7(row[2 * i] * a, row[de + 2 * i] * a) * f, m2_swiglu7(row[2 * i + 1] * a, row[de + 2 * i + 1] * a) * f);
}

// ---- out[hr][c] = sum_j selw[hr k + j] d[hr k + j][c] rsa[hr k + j] (the down GEMM's rows of
// dh, slots in order). One block per head-row.
extern "C" __global__ void __launch_bounds__(256) m2_moe_comb(const float* d, const float* rsa, const float* selw, u32 k, u32 dh, float* out) {
    u64 hr = blockIdx.x;
    for (u32 c = threadIdx.x; c < dh; c += 256) {
        float acc = 0.f;
        for (u32 j = 0; j < k; j++) {
            u64 e = hr * k + j;
            acc += selw[e] * (d[e * dh + c] * rsa[e]);
        }
        out[hr * dh + c] = acc;
    }
}

// ---- attention of each query of the packed sequence lo..hi over that sequence's keys (`flash_body`
// of `minimax_h3/cuda.cu` with the sinks: planes of p.n rows per head). `half`: f16 operands in
// blocks of 128 queries; `split`: pairs of halves, blocks of 64.
extern "C" __global__ void __launch_bounds__(512) m2_attn_half(AttP p, u32 lo, u32 hi) { flash_body<128, 1, 128>(p, lo, hi, lo, hi); }
extern "C" __global__ void __launch_bounds__(256) m2_attn_split(AttP p, u32 lo, u32 hi) { flash_body<128, 3>(p, lo, hi, lo, hi); }
