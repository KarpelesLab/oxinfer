// Cohere Transcribe 2 encoder passes on CUDA (`cuda_cohere.rs`, `crate::gpu::cohere`), compiled by
// NVRTC at first use. The matrix products are the fast prefill GEMM of `inkling_cuda.cu`
// (`gemmh*_K`: f16 input rows, the weights' values as f16, f32 sums); the kernels here are what
// sits between them. A GEMM's input rows are written as f16 with a power-of-two scale per row
// (its maximum below 2^14), the scale's inverse in `rs`; the GEMM's outputs are left scaled, and
// the kernel that reads them multiplies a row by the inverse its input row had (`yrs`).
// Activations (the residual stream, the GEMMs' outputs, attention) are f32 rows of the n
// positions.

typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;

// Two floats as f16x2 (a in the low half).
__device__ __forceinline__ u32 co_h2(float a, float b) {
    u32 h;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h) : "f"(a), "f"(b));
    return h;
}
__device__ __forceinline__ float co_silu(float v) { return v / (1.0f + __expf(-v)); }

// Sums / maxima over a block of blockDim.x threads (a multiple of 32, at most 1024).
__device__ __forceinline__ float co_sum(float v, float* red) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
    for (u32 i = 0; i < blockDim.x / 32; i++) s += red[i];
    return s;
}
__device__ __forceinline__ float co_max(float v, float* red) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
    for (u32 i = 0; i < blockDim.x / 32; i++) s = fmaxf(s, red[i]);
    return s;
}

// The row's scale for a maximum magnitude m: 2^e with m 2^e in [2^13, 2^14) (1 for 0 or not
// finite); its inverse into inv.
__device__ __forceinline__ float co_row_scale(float m, float& inv) {
    int e = 0;
    if (m > 0.f && isfinite(m)) {
        frexpf(m, &e);
        e = min(max(14 - e, -100), 100);
    }
    inv = ldexpf(1.0f, -e);
    return ldexpf(1.0f, e);
}

// ---- x[r] += scale (y[r] yrs[r] + b) (flags & 1), a copy of the new x[r] into tap (non-null),
// then (flags & 2) the RMSNorm of x[r] (weight w): as scaled f16 rows (xh, rs) or, with flags & 4,
// f32 rows of `out`. One block of 256 threads per row; d a multiple of 4.
extern "C" __global__ void __launch_bounds__(256) co_res_norm(float* x, const float* y, const float* yrs, const float* b, const float* w, u16* xh,
                                                              float* rs, float* out, float* tap, u32 d, float scale, float eps, u32 flags) {
    __shared__ float red[32];
    u32 r = blockIdx.x, tid = threadIdx.x, d4 = d / 4;
    float4* xr = (float4*)(x + (u64)r * d);
    float ys = (flags & 1u) ? yrs[r] : 1.f;
    float ss = 0.f;
    for (u32 c = tid; c < d4; c += 256) {
        float4 v = xr[c];
        if (flags & 1u) {
            float4 a = ((const float4*)(y + (u64)r * d))[c], bb = ((const float4*)b)[c];
            v.x += scale * (a.x * ys + bb.x);
            v.y += scale * (a.y * ys + bb.y);
            v.z += scale * (a.z * ys + bb.z);
            v.w += scale * (a.w * ys + bb.w);
            xr[c] = v;
        }
        if (tap) ((float4*)(tap + (u64)r * d))[c] = v;
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    if (!(flags & 2u)) return;
    float inv = rsqrtf(co_sum(ss, red) / (float)d + eps);
    const float4* w4 = (const float4*)w;
    if (flags & 4u) {
        float4* o = (float4*)(out + (u64)r * d);
        for (u32 c = tid; c < d4; c += 256) {
            float4 v = xr[c], ww = w4[c];
            o[c] = make_float4(v.x * inv * ww.x, v.y * inv * ww.y, v.z * inv * ww.z, v.w * inv * ww.w);
        }
        return;
    }
    float mx = 0.f;
    for (u32 c = tid; c < d4; c += 256) {
        float4 v = xr[c], ww = w4[c];
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x * inv * ww.x), fabsf(v.y * inv * ww.y)), fmaxf(fabsf(v.z * inv * ww.z), fabsf(v.w * inv * ww.w))));
    }
    float sinv, s = co_row_scale(co_max(mx, red), sinv);
    uint2* o = (uint2*)(xh + (u64)r * d);
    for (u32 c = tid; c < d4; c += 256) {
        float4 v = xr[c], ww = w4[c];
        float k = inv * s;
        o[c] = make_uint2(co_h2(v.x * k * ww.x, v.y * k * ww.y), co_h2(v.z * k * ww.z, v.w * k * ww.w));
    }
    if (tid == 0) rs[r] = sinv;
}

// ---- The feed-forwards' hidden rows: silu(g rs + gb) (u rs + ub) as scaled f16 rows (xh, rs2).
// g and u are the gate and up GEMMs' outputs (rows of n, scaled by the input rows' 1 / rs). One
// block of 256 threads per row; n a multiple of 4.
extern "C" __global__ void __launch_bounds__(256) co_glu(const float* g, const float* u, const float* rs, const float* gb, const float* ub, u16* xh,
                                                         float* rs2, u32 n) {
    __shared__ float red[32];
    u32 r = blockIdx.x, tid = threadIdx.x, n4 = n / 4;
    const float4* g4 = (const float4*)(g + (u64)r * n);
    const float4* u4 = (const float4*)(u + (u64)r * n);
    const float4* gb4 = (const float4*)gb;
    const float4* ub4 = (const float4*)ub;
    float k = rs[r];
    auto val = [&](u32 c) {
        float4 a = g4[c], b = u4[c], ga = gb4[c], ua = ub4[c];
        return make_float4(co_silu(a.x * k + ga.x) * (b.x * k + ua.x), co_silu(a.y * k + ga.y) * (b.y * k + ua.y),
                           co_silu(a.z * k + ga.z) * (b.z * k + ua.z), co_silu(a.w * k + ga.w) * (b.w * k + ua.w));
    };
    float mx = 0.f;
    for (u32 c = tid; c < n4; c += 256) {
        float4 v = val(c);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    float inv, s = co_row_scale(co_max(mx, red), inv);
    uint2* o = (uint2*)(xh + (u64)r * n);
    for (u32 c = tid; c < n4; c += 256) {
        float4 v = val(c);
        o[c] = make_uint2(co_h2(v.x * s, v.y * s), co_h2(v.z * s, v.w * s));
    }
    if (tid == 0) rs2[r] = inv;
}

// ---- f32 rows (d values) as scaled f16 rows (xh, rs2): the attention's output. One block of 256
// threads per row.
extern "C" __global__ void __launch_bounds__(256) co_half(const float* x, u16* xh, float* rs2, u32 d) {
    __shared__ float red[32];
    u32 r = blockIdx.x, tid = threadIdx.x, d4 = d / 4;
    const float4* xr = (const float4*)(x + (u64)r * d);
    float mx = 0.f;
    for (u32 c = tid; c < d4; c += 256) {
        float4 v = xr[c];
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    float inv, s = co_row_scale(co_max(mx, red), inv);
    uint2* o = (uint2*)(xh + (u64)r * d);
    for (u32 c = tid; c < d4; c += 256) {
        float4 v = xr[c];
        o[c] = make_uint2(co_h2(v.x * s, v.y * s), co_h2(v.z * s, v.w * s));
    }
    if (tid == 0) rs2[r] = inv;
}

// ---- Block (row, head, j): j = 0 the query (times rs[row], + bias, the head's RMSNorm, rotate-
// half RoPE, times `scale`), 1 the key (the same without the scale), 2 the value (times rs[row],
// + bias), in place. cs / sn: `[n][hd / 2]` of the rows' positions. hd threads (a multiple of 32,
// at most 256).
extern "C" __global__ void co_qk(float* q, float* k, float* v, const float* rs, const float* qb, const float* kb, const float* vb, const float* qn,
                                 const float* kn, const float* cs, const float* sn, u32 d, u32 hd, float eps, float scale, u32 has_bias) {
    __shared__ float red[32];
    __shared__ float hv[256];
    u32 r = blockIdx.x, h = blockIdx.y, j = blockIdx.z, i = threadIdx.x;
    float* m = j == 0 ? q : (j == 1 ? k : v);
    const float* bias = j == 0 ? qb : (j == 1 ? kb : vb);
    u64 at = (u64)r * d + h * hd + i;
    float x = m[at] * rs[r];
    if (has_bias) x += bias[h * hd + i];
    if (j == 2) {
        m[at] = x;
        return;
    }
    float inv = rsqrtf(co_sum(x * x, red) / (float)hd + eps);
    float xn = x * inv * (j == 0 ? qn[i] : kn[i]);
    hv[i] = xn;
    __syncthreads();
    u32 half_d = hd / 2;
    float o;
    if (i < half_d) {
        float c = cs[(u64)r * half_d + i], s = sn[(u64)r * half_d + i];
        o = xn * c - hv[i + half_d] * s;
    } else {
        u32 t = i - half_d;
        float c = cs[(u64)r * half_d + t], s = sn[(u64)r * half_d + t];
        o = xn * c + hv[t] * s;
    }
    m[at] = j == 0 ? o * scale : o;
}

// ---- Unmasked attention over the n positions, f32 (q already scaled). Block (query block,
// head), 4 warps of CO_QPW queries each; the keys go by tiles of 32 through shared memory (rows
// padded to hd + 4 floats: a lane's float4 reads of its key fall on distinct banks), a lane a
// key for the scores, then each query's online softmax and the 32 values' weighted sum, a lane
// owning dims lane, lane + 32, ... (the value rows read from global memory, coalesced).
// ND = hd / 32 (2, 4 or 5).
template <int ND, int CO_QPW = 4>
__device__ __forceinline__ void co_attn_body(const float* q, const float* k, const float* v, float* o, u32 n, u32 d) {
    constexpr u32 HD = 32 * ND, HD4 = HD / 4, KS = HD + 4, CO_QPB = 4 * CO_QPW;
    constexpr bool overlap = CO_QPW == 6;
    __shared__ __align__(16) float qs[CO_QPB * HD];
    __shared__ __align__(16) float ks[32 * KS];
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    u32 row0 = blockIdx.x * CO_QPB, h = blockIdx.y;
    for (u32 t = tid; t < CO_QPB * HD4; t += 128) {
        u32 i = t / HD4, c = t % HD4;
        ((float4*)qs)[t] = ((const float4*)(q + (u64)min(row0 + i, n - 1) * d + h * HD))[c];
    }
    float m[CO_QPW], l[CO_QPW], acc[CO_QPW][ND];
#pragma unroll
    for (int i = 0; i < CO_QPW; i++) {
        m[i] = -1e30f;
        l[i] = 0.f;
#pragma unroll
        for (int c = 0; c < ND; c++) acc[i][c] = 0.f;
    }
    const float4* qw = (const float4*)(qs + warp * CO_QPW * HD);
    auto stage = [&](u32 kb) {
        for (u32 t = tid; t < 32 * HD4; t += 128) {
            u32 jj = t / HD4, c = t % HD4;
            float* dst = ks + jj * KS + c * 4;
            const float* src = k + (u64)min(kb + jj, n - 1) * d + h * HD + c * 4;
            if constexpr (overlap) {
                u32 addr = (u32)__cvta_generic_to_shared(dst);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
            } else {
                *(float4*)dst = *(const float4*)src;
            }
        }
        if constexpr (overlap) asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if constexpr (overlap) stage(0);
    for (u32 kb = 0; kb < n; kb += 32) {
        if constexpr (overlap) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        } else {
            __syncthreads();
            stage(kb);
        }
        __syncthreads();
        u32 j = kb + lane;
        float a[CO_QPW];
#pragma unroll
        for (int i = 0; i < CO_QPW; i++) a[i] = 0.f;
        const float4* kr = (const float4*)(ks + lane * KS);
#pragma unroll 4
        for (u32 c = 0; c < HD4; c++) {
            float4 kv = kr[c];
#pragma unroll
            for (int i = 0; i < CO_QPW; i++) {
                float4 qv = qw[i * HD4 + c];
                a[i] += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            }
        }
        // On GB10 the next keys can use the same tile once all the
        // scores are in registers. Overlap the copy with softmax and V.
        if constexpr (overlap) {
            __syncthreads();
            if (kb + 32 < n) stage(kb + 32);
        }
        float p[CO_QPW];
#pragma unroll
        for (int i = 0; i < CO_QPW; i++) {
            float s = j < n ? a[i] : -1e30f;
            float mx = s;
            for (int o2 = 16; o2; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
            float mn = fmaxf(m[i], mx);
            float corr = __expf(m[i] - mn);
            p[i] = j < n ? __expf(s - mn) : 0.f;
            float ps = p[i];
            for (int o2 = 16; o2; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
            l[i] = l[i] * corr + ps;
#pragma unroll
            for (int c = 0; c < ND; c++) acc[i][c] *= corr;
            m[i] = mn;
        }
        u32 cnt = min(32u, n - kb);
#if __CUDA_ARCH__ == 1210
#pragma unroll (overlap ? 8 : 1)
#endif
        for (u32 jj = 0; jj < cnt; jj++) {
            const float* vr = v + (u64)(kb + jj) * d + h * HD + lane;
            float vv[ND];
#pragma unroll
            for (int c = 0; c < ND; c++) vv[c] = vr[32 * c];
#pragma unroll
            for (int i = 0; i < CO_QPW; i++) {
                float pj = __shfl_sync(0xffffffffu, p[i], jj);
#pragma unroll
                for (int c = 0; c < ND; c++) acc[i][c] += pj * vv[c];
            }
        }
    }
#pragma unroll
    for (int i = 0; i < CO_QPW; i++) {
        u32 row = row0 + warp * CO_QPW + i;
        if (row >= n) continue;
        float il = 1.0f / l[i];
        float* orow = o + (u64)row * d + h * HD + lane;
#pragma unroll
        for (int c = 0; c < ND; c++) orow[32 * c] = acc[i][c] * il;
    }
}
#define CO_ATTN(ND) \
    extern "C" __global__ void __launch_bounds__(128) co_attn_##ND(const float* q, const float* k, const float* v, float* o, u32 n, u32 d) { co_attn_body<ND>(q, k, v, o, n, d); }
CO_ATTN(2)
CO_ATTN(4)
CO_ATTN(5)
#if __CUDA_ARCH__ == 1210
extern "C" __global__ void __launch_bounds__(128)
    co_attn_5x24(const float* q, const float* k, const float* v, float* o, u32 n, u32 d) {
    co_attn_body<5, 6>(q, k, v, o, n, d);
}
#endif

// ---- The convolution module's middle: the GLU of the pointwise output a (`[n][2 d]`, scaled by
// the input rows' 1 / rs, + b1: a * sigmoid of the second half), the depthwise convolution over
// time (kernel kc, "same" padding, positions before 0 and from n on zero; weights `[d][kc]`, bias
// dwb), the batch norm (scale bns, shift bnh), SiLU, as scaled f16 rows (xh, rs2). One block of
// 256 threads per row; d <= 2048.
extern "C" __global__ void __launch_bounds__(256) co_conv(const float* a, const float* rs, const float* b1, const float* dw, const float* dwb,
                                                          const float* bns, const float* bnh, u16* xh, float* rs2, u32 d, u32 n, u32 kc, u32 has_dwb) {
    __shared__ float red[32];
    __shared__ float row[2048];
    u32 r = blockIdx.x, tid = threadIdx.x;
    int pad = (int)(kc - 1) / 2;
    float mx = 0.f;
    for (u32 c = tid; c < d; c += 256) {
        float s = has_dwb ? dwb[c] : 0.f;
        float ba = b1[c], bg = b1[d + c];
        for (u32 j = 0; j < kc; j++) {
            int src = (int)r + (int)j - pad;
            if (src < 0 || src >= (int)n) continue;
            const float* ar = a + (u64)src * 2 * d;
            float sc = rs[src];
            float gv = (ar[c] * sc + ba) / (1.0f + __expf(-(ar[d + c] * sc + bg)));
            s += dw[c * kc + j] * gv;
        }
        float y = co_silu(s * bns[c] + bnh[c]);
        row[c] = y;
        mx = fmaxf(mx, fabsf(y));
    }
    float inv, sc = co_row_scale(co_max(mx, red), inv);
    u32* o = (u32*)(xh + (u64)r * d);
    for (u32 c = tid; 2 * c < d; c += 256) o[c] = co_h2(row[2 * c] * sc, row[2 * c + 1] * sc);
    if (tid == 0) rs2[r] = inv;
}

// ---- Autoregressive decoder (cuda_cohere_dec.rs). One row per live recording.
#if __CUDA_ARCH__ == 1210
// In the BF16 decoder each warp handles a gate row and its corresponding
// up row. Load adjacent 16-byte vectors, then transpose through shared
// memory so each lane still sums 32 consecutive inputs, just like mvp_30.
__device__ __forceinline__ float co_dot4(u32 a, u32 b, float4 x) {
    return __uint_as_float(a << 16) * x.x + __uint_as_float(a & 0xffff0000u) * x.y +
           __uint_as_float(b << 16) * x.z + __uint_as_float(b & 0xffff0000u) * x.w;
}

extern "C" __global__ void __launch_bounds__(128) co_dec_gate(
    const uint4* gate, const uint4* up, const float4* x, float* y, u32 width, u32 nt) {
    __shared__ uint4 weights[4][2][4][32];
    __shared__ float4 input[8][8][32];
    const u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const u32 row = blockIdx.x * 4 + warp;
    // XOR the low row bits with the vector index so the transpose
    // writes to separate banks without padding the 48 KiB tile.
#pragma unroll
    for (u32 i = 0; i < 4; i++) {
        const u32 p = 32 * i + lane, j = p & 3, r = (p >> 2) ^ (j << 1);
        weights[warp][0][j][r] = gate[row * 128 + p];
        weights[warp][1][j][r] = up[row * 128 + p];
    }
    for (u32 i = tid; i < 256 * nt; i += 128) input[i >> 8][i & 7][((i >> 3) & 31) ^ (i & 7)] = x[i];
    __syncthreads();
    float gs[8] = {}, us[8] = {};
#pragma unroll
    for (u32 i = 0; i < 4; i++) {
        const uint4 g = weights[warp][0][i][lane ^ (i << 1)], u = weights[warp][1][i][lane ^ (i << 1)];
#pragma unroll
        for (u32 t = 0; t < 8; t++) {
            if (t >= nt) break;
            float4 a = input[t][i * 2][lane ^ (i * 2)], b = input[t][i * 2 + 1][lane ^ (i * 2 + 1)];
            gs[t] += co_dot4(g.x, g.y, a);
            gs[t] += co_dot4(g.z, g.w, b);
            us[t] += co_dot4(u.x, u.y, a);
            us[t] += co_dot4(u.z, u.w, b);
        }
    }
#pragma unroll
    for (u32 t = 0; t < 8; t++) {
        if (t >= nt) break;
        float g = gs[t], u = us[t];
        for (int d = 16; d; d >>= 1) {
            g += __shfl_xor_sync(0xffffffffu, g, d);
            u += __shfl_xor_sync(0xffffffffu, u, d);
        }
        if (lane == 0) y[t * width + row] = co_silu(g) * u;
    }
}
#endif

// Decode cross-cache projections. Both the bridge and its result were
// scaled into half precision. Undo their two scales in place and normalize
// keys independently in each head.
extern "C" __global__ void co_dec_cross(float* k, float* v, const float* rs, const float* rs2,
                                        const float* norm, float eps) {
    __shared__ float red[8];
    const u32 r = blockIdx.x, i = threadIdx.x;
    const u64 at = ((u64)r * gridDim.y + blockIdx.y) * blockDim.x + i;
    const float scale = rs[r] * rs2[r];
    float x = k[at] * scale;
    const float inv = rsqrtf(co_sum(x * x, red) / (float)blockDim.x + eps);
    k[at] = x * inv * norm[i];
    v[at] *= scale;
}

// meta[t] holds its self-cache offset in rows, number of self keys including this
// token, offset in the concatenated cross rows and number of cross keys.
extern "C" __global__ void co_dec_qk(float* q, const float* k, const float* v, float* kc, float* vc,
                                     const float* qn, const float* kn, const float* cs, const float* sn,
                                     const uint4* meta, u32 nh, u32 nkv, float eps, float scale) {
    __shared__ float red[8], rotated[256];
    const u32 t = blockIdx.y, i = threadIdx.x, hd = blockDim.x, h = blockIdx.x;
    const bool query = h < nh;
    const u32 at = (query ? t * nh + h : t * nkv + h - nh) * hd + i;
    float x = query ? q[at] : k[at];
    x *= rsqrtf(co_sum(x * x, red) / (float)hd + eps) * (query ? qn[i] : kn[i]);
    if (nkv != 0) { // The cross-attention queries are normalized but not rotated.
        rotated[i] = x;
        __syncthreads();
        const u32 mid = hd / 2, j = t * mid + i % mid;
        x = i < mid ? x * cs[j] - rotated[i + mid] * sn[j] : x * cs[j] + rotated[i - mid] * sn[j];
    }
    if (query) {
        q[at] = x * scale;
    } else {
        const uint4 m = meta[t];
        const u64 dst = (((u64)m.x + m.y - 1) * nkv + h - nh) * hd + i;
        kc[dst] = x;
        vc[dst] = v[at];
    }
}

// One block per query head. Eight consecutive lanes score a key, reusing the
// query across the sequence. Each warp sums an eighth of the values, then the
// first warp merges those sums. 32 <= hd <= 256, a multiple of 32.
extern "C" __global__ void __launch_bounds__(256) co_dec_attn(
    const float* q, const float* kc, const float* vc, float* out, const uint4* meta,
    u32 nh, u32 nkv, u32 hd, u32 cross) {
    __shared__ float scores[4096], red[8];
    __shared__ float4 query[64], part[256];
    const u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const u32 h = blockIdx.x, t = blockIdx.y, kh = h / (nh / nkv);
    const uint4 m = meta[t];
    const u32 len = cross ? m.w : m.y, step = nkv * (hd / 4), span = hd / 4;
    const u64 base = (u64)(cross ? m.z : m.x) * step + kh * span;
    const float4* keys = (const float4*)kc + base;
    const float4* vals = (const float4*)vc + base;
    const u32 off = (t * nh + h) * span;
    if (tid < span) query[tid] = ((const float4*)q)[off + tid];
    __syncthreads();
    float mx = -1.e30f;
    for (u32 j = tid / 8; j < len; j += 32) {
        float a = 0.f;
        for (u32 c = tid % 8; c < span; c += 8) {
            float4 k = keys[j * step + c], x = query[c];
            a += x.x * k.x + x.y * k.y + x.z * k.z + x.w * k.w;
        }
        const u32 mask = 255u << (lane & 24);
        for (u32 o = 4; o; o >>= 1) a += __shfl_xor_sync(mask, a, o, 8);
        if (!(tid % 8)) scores[j] = a;
        mx = fmaxf(a, mx);
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    for (int i = 0; i < 8; i++) mx = fmaxf(mx, red[i]);
    float sum = 0.f;
    for (u32 j = tid; j < len; j += 256) {
        float p = __expf(scores[j] - mx);
        scores[j] = p;
        sum += p;
    }
    const float inv = 1.f / co_sum(sum, red);
    for (u32 b = 0; b < span; b += 32) {
        const u32 c = b + lane;
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
        if (c < span) {
            for (u32 j = warp; j < len; j += 8) {
                float4 v = vals[j * step + c];
                float a = scores[j];
                s.x += a * v.x; s.y += a * v.y; s.z += a * v.z; s.w += a * v.w;
            }
        }
        part[tid] = s;
        __syncthreads();
        if (warp == 0 && c < span) {
#pragma unroll
            for (int w = 1; w < 8; w++) {
                float4 v = part[w * 32 + lane];
                s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
            }
            ((float4*)out)[off + c] = make_float4(s.x * inv, s.y * inv, s.z * inv, s.w * inv);
        }
        __syncthreads();
    }
}

// ---- Subsampling, 128 mel bins and three stride-two 3x3 convolutions.
// One block of channels per output position and frequency. Scale the result
// of each depthwise convolution for the pointwise GEMM.
__device__ __forceinline__ void co_sub_half(float value, u16* xh, float* rs, float* red) {
    const u32 r = blockIdx.x, c = threadIdx.x;
    float inv;
    const float v = value * co_row_scale(co_max(fabsf(value), red), inv);
    const float other = __shfl_xor_sync(0xffffffffu, v, 1);
    if (!(c & 1)) ((u32*)xh)[(r * blockDim.x + c) / 2] = co_h2(v, other);
    if (c == 0) rs[r] = inv;
}

// Fuse the first convolution and the following depthwise one. Recomputing
// overlapping windows avoids materializing 100 MiB of intermediate features
// per full chunk. The filter taps are stored channel-last.
extern "C" __global__ void co_sub_first(const float* mel, const float* conv, const float* bias,
                                       const float* dw, const float* dwb, u16* xh, float* rs, int valid) {
    __shared__ float red[8];
    const int c = threadIdx.x, ch = blockDim.x;
    const int t = blockIdx.x / 32, f = blockIdx.x % 32;
    float w[9];
#pragma unroll
    for (int j = 0; j < 9; j++) w[j] = conv[j * ch + c];
    float a = dwb[c];
    for (int j = 0; j < 9; j++) {
        const int ti = 2 * t + j / 3 - 1, fi = 2 * f + j % 3 - 1;
        if (ti < 0 || 2 * ti >= valid || fi < 0 || fi >= 64) continue;
        float v = bias[c];
#pragma unroll
        for (int k = 0; k < 9; k++) {
            const int tm = 2 * ti + k / 3 - 1, fm = 2 * fi + k % 3 - 1;
            if (tm >= 0 && tm < valid && fm >= 0 && fm < 128) v += w[k] * mel[tm * 128 + fm];
        }
        a += dw[j * ch + c] * co_silu(v);
    }
    co_sub_half(a, xh, rs, red);
}

// Bias and activate the first pointwise output while reading each window
// for the next depthwise convolution.
extern "C" __global__ void co_sub_next(const float* x, const float* scale, const float* bias,
                                      const float* dw, const float* dwb, u16* xh, float* rs, int len) {
    __shared__ float red[8];
    const int c = threadIdx.x, ch = blockDim.x;
    const int t = blockIdx.x / 16, f = blockIdx.x % 16;
    float a = dwb[c];
#pragma unroll
    for (int j = 0; j < 9; j++) {
        const int ti = 2 * t + j / 3 - 1, fi = 2 * f + j % 3 - 1;
        if (ti >= 0 && ti < len && fi >= 0 && fi < 32) {
            const int r = ti * 32 + fi;
            a += dw[j * ch + c] * co_silu(x[r * ch + c] * scale[r] + bias[c]);
        }
    }
    co_sub_half(a, xh, rs, red);
}

// Project from channel-major rows. The extra column avoids shared-memory
// bank conflicts during the transpose. One block per subsampled position.
extern "C" __global__ void co_sub_flat(const float* x, const float* scale, const float* bias, u16* xh, float* rs) {
    __shared__ float red[8], row[256][17];
    const u32 t = blockIdx.x, c = threadIdx.x, ch = blockDim.x;
    float mx = 0.f;
#pragma unroll
    for (u32 j = 0; j < 16; j++) {
        const u32 r = t * 16 + j;
        const float y = co_silu(x[r * ch + c] * scale[r] + bias[c]);
        row[c][j] = y;
        mx = fmaxf(mx, fabsf(y));
    }
    float inv;
    const float s = co_row_scale(co_max(mx, red), inv);
    if (c == 0) rs[t] = inv;
    for (u32 j = c; j < ch * 8; j += ch) {
        const u32 i = 2 * (j % 8);
        ((u32*)xh)[t * ch * 8 + j] = co_h2(row[j / 8][i] * s, row[j / 8][i + 1] * s);
    }
}

extern "C" __global__ void co_sub_bias(float* out, const float* scale, const float* bias, u32 d) {
    const u32 t = blockIdx.x;
    for (u32 i = threadIdx.x; i < d; i += blockDim.x) {
        out[t * d + i] = out[t * d + i] * scale[t] + bias[i];
    }
}
