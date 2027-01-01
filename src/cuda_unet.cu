// Stable Diffusion UNet passes on CUDA (`cuda_unet.rs`), compiled by NVRTC after
// `minimax_h3/cuda.cu` (helpers, flash attention) and `cuda_flux.cu` with `FLASH_BIAS` defined.
// Activations are f32 rows `[image][pixel][channel]` on the device; the products are the split
// GEMM `u_bf16` below or `gemmi_K` of `inkling_cuda.cu` (inputs as pairs of halves)
// and the flash attention over pairs of halves. The kernels here write the GEMMs' input rows
// (with the group or layer norm, SiLU, 2x upsampling and the convolution's taps folded in), the
// attention's planes, and finish outputs (biases, residuals).
//
// A GEMM input row value of 32768 or more (or not finite) sets *flag; the host then declines the
// pass.

__device__ __forceinline__ void u_check(float v, u32* flag) {
    if (!(fabsf(v) < 32768.f)) *flag = 1u;
}

// ---- group-norm statistics of `nb` images of `npix` pixels of `c` channels in `groups` groups:
// st[(b groups + g) 2] = mean, 1 / sqrt(var + eps); sums in double. Grid (groups, nb).
extern "C" __global__ void __launch_bounds__(256) u_gn_stats(const float* x, u32 c, u32 npix, u32 groups, float eps, float* st) {
    __shared__ double r1[256], r2[256];
    u32 g = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, cpg = c / groups;
    const float* base = x + (u64)b * npix * c + g * cpg;
    u64 total = (u64)npix * cpg;
    double s = 0.0, s2 = 0.0;
    for (u64 i = tid; i < total; i += 256) {
        double v = base[(i / cpg) * c + i % cpg];
        s += v;
        s2 += v * v;
    }
    r1[tid] = s;
    r2[tid] = s2;
    __syncthreads();
    for (u32 k = 128; k > 0; k >>= 1) {
        if (tid < k) {
            r1[tid] += r1[tid + k];
            r2[tid] += r2[tid + k];
        }
        __syncthreads();
    }
    if (tid == 0) {
        double mean = r1[0] / (double)total;
        double var = r2[0] / (double)total - mean * mean;
        if (var < 0.0) var = 0.0;
        st[(b * groups + g) * 2] = (float)mean;
        st[(b * groups + g) * 2 + 1] = (float)(1.0 / sqrt(var + (double)eps));
    }
}

// ---- a convolution's input rows: row r (image r / (oh ow), output pixel (oy, ox)) holds, per
// tap (ky, kx) of k x k, the c channels of input pixel (oy stride - pad + ky, ox stride - pad + kx)
// of the h x w frame (2h x 2w with `up`: its nearest upsampling), zero outside it and after the
// k k c values up to n_in. With `st` the input is group-normed first (stats of `groups` groups,
// gains `gamma`, `beta`), then SiLU'd with `silu`. Grid (ceil(n_in / 256), rows).
struct ColP {
    const float* x;
    float* out;
    const float* st;
    const float* gamma;
    const float* beta;
    u32* flag;
    u32 c, h, w, k, stride, pad, up, oh, ow, n_in, groups, silu;
};
extern "C" __global__ void __launch_bounds__(256) u_im2col(ColP p) {
    u32 r = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    if (j >= p.n_in) return;
    u32 npo = p.oh * p.ow, b = r / npo, o = r % npo, oy = o / p.ow, ox = o % p.ow;
    u32 t = j / p.c, ch = j % p.c;
    float v = 0.f;
    if (t < p.k * p.k) {
        u32 ih = p.up ? 2 * p.h : p.h, iw = p.up ? 2 * p.w : p.w;
        int iy = (int)(oy * p.stride) - (int)p.pad + (int)(t / p.k), ix = (int)(ox * p.stride) - (int)p.pad + (int)(t % p.k);
        if (iy >= 0 && ix >= 0 && iy < (int)ih && ix < (int)iw) {
            u32 sy = p.up ? (u32)iy >> 1 : (u32)iy, sx = p.up ? (u32)ix >> 1 : (u32)ix;
            v = p.x[((u64)b * p.h * p.w + (u64)sy * p.w + sx) * p.c + ch];
            if (p.st) {
                u32 g = ch / (p.c / p.groups);
                const float* s = p.st + (b * p.groups + g) * 2;
                v = (v - s[0]) * s[1] * p.gamma[ch] + p.beta[ch];
                if (p.silu) v = v / (1.f + expf(-v));
            }
        }
    }
    u_check(v, p.flag);
    p.out[(u64)r * p.n_in + j] = v;
}

// ---- out[r][j] = y[r][j] (rows ys apart) + bias (per image of npix rows with `per_image`) + add[r][j],
// over rows of n. In place when out == y and ys == n. Grid (ceil(n / 256), rows).
extern "C" __global__ void __launch_bounds__(256) u_epi(const float* y, u32 ys, u32 n, u32 npix, const float* bias, u32 per_image, const float* add, float* out) {
    u32 r = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    if (j >= n) return;
    float v = y[(u64)r * ys + j];
    if (bias) v += bias[(per_image ? (r / npix) * n : 0) + j];
    if (add) v += add[(u64)r * n + j];
    out[(u64)r * n + j] = v;
}

// ---- out[r] = [a[r] | b[r]]. Grid (ceil((ca + cb) / 256), rows).
extern "C" __global__ void __launch_bounds__(256) u_concat(const float* a, u32 ca, const float* b, u32 cb, float* out) {
    u32 r = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, n = ca + cb;
    if (j >= n) return;
    out[(u64)r * n + j] = j < ca ? a[(u64)r * ca + j] : b[(u64)r * cb + j - ca];
}

// ---- the layer norm of each row of x (c floats) with gains and biases, into rows of out. One
// block per row.
extern "C" __global__ void __launch_bounds__(256) u_ln(const float* x, u32 c, const float* gamma, const float* beta, float eps, float* out, u32* flag) {
    __shared__ float red[256];
    u32 r = blockIdx.x, tid = threadIdx.x;
    const float* row = x + (u64)r * c;
    float s = 0.f;
    for (u32 i = tid; i < c; i += 256) s += row[i];
    float mean = block_sum256(s, red) / (float)c;
    float v = 0.f;
    for (u32 i = tid; i < c; i += 256) {
        float d = row[i] - mean;
        v += d * d;
    }
    float inv = 1.f / sqrtf(block_sum256(v, red) / (float)c + eps);
    for (u32 i = tid; i < c; i += 256) {
        float y = (row[i] - mean) * inv * gamma[i] + beta[i];
        u_check(y, flag);
        out[(u64)r * c + i] = y;
    }
}

// ---- GEGLU: out[r][j] = (g[r][j] + b[j]) gelu(g[r][n + j] + b[n + j]) (exact erf), rows of 2n
// in, n out. Grid (ceil(n / 256), rows).
extern "C" __global__ void __launch_bounds__(256) u_geglu(const float* g, const float* bias, u32 n, float* out, u32* flag) {
    u32 r = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    if (j >= n) return;
    const float* row = g + (u64)r * 2 * n;
    float a = row[j] + (bias ? bias[j] : 0.f), x = row[n + j] + (bias ? bias[n + j] : 0.f);
    float y = a * (0.5f * x * (1.f + erff(x * 0.70710678118654752f)));
    u_check(y, flag);
    out[(u64)r * n + j] = y;
}

// ---- out[r][j] = gelu(g[r][j] + b[j]). SigLIP uses the tanh approximation (0),
// CLIP uses QuickGELU (1) or erf (2). Grid (ceil(n / 256), rows).
extern "C" __global__ void __launch_bounds__(256) u_gelu(const float* g, const float* bias, u32 n, float* out, u32* flag, u32 kind) {
    u32 r = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    if (j >= n) return;
    float x = g[(u64)r * n + j] + (bias ? bias[j] : 0.f);
    float y;
    if (kind == 2) {
        y = 0.5f * x * (1.f + erff(x * 0.70710678118654752f));
    } else {
        float u = kind == 1 ? 1.702f * x : 2.f * 0.7978846f * (x + 0.044715f * x * x * x);
        y = x / (1.f + expf(-u));
    }
    u_check(y, flag);
    out[(u64)r * n + j] = y;
}

// CLIP text attention, up to 128 tokens with 64 channels per head. Each block handles
// one query and one head. Keep the scores in shared memory and include the projection
// biases here, avoiding the packing and padding of the longer image sequences.
extern "C" __global__ void __launch_bounds__(256) u_clip_attn(const float* q, const float* k, const float* v,
        const float* bq, const float* bk, const float* bv, u32 dim, float* out, u32* flag) {
    __shared__ float scores[128], red[256];
    u32 i = blockIdx.x, h = blockIdx.y * 64, tid = threadIdx.x, lane = tid & 31;
    u32 d = h + lane;
    float q0 = q[i * dim + d] + bq[d], q1 = q[i * dim + d + 32] + bq[d + 32];
    for (u32 j = tid >> 5; j <= i; j += 8) {
        float a = k[j * dim + d] + bk[d], b = k[j * dim + d + 32] + bk[d + 32];
        float dot = warp_sum(q0 * a + q1 * b);
        if (lane == 0) scores[j] = dot * 0.125f;
    }
    __syncthreads();
    float s = tid <= i ? scores[tid] : -__int_as_float(0x7f800000);
    float m = block_max256(s, red);
    float p = expf(s - m);
    float sum = block_sum256(p, red);
    if (tid <= i) scores[tid] = p / sum;
    __syncthreads();
    if (tid < 64) {
        float y = 0.f;
        for (u32 j = 0; j <= i; j++) y += scores[j] * (v[j * dim + h + tid] + bv[h + tid]);
        u_check(y, flag);
        out[i * dim + h + tid] = y;
    }
}

// ---- queries or keys as pairs of half planes: rows of src (xs floats apart, nr rows per image
// of nb), head h's dh values (plus `bias`) at [(b heads + h) ps + row][hd / 2] of the planes,
// zero from dh to hd. One warp per (row, head).
extern "C" __global__ void __launch_bounds__(32) u_qk(const float* src, u32 xs, const float* bias, u32 nr, u32 heads, u32 dh, u32 hd, u32 ps, u32* hi, u32* lo, u32* flag) {
    u32 r = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    u32 b = r / nr, q = r % nr;
    const float* v = src + (u64)r * xs + h * dh;
    u64 base = ((u64)(b * heads + h) * ps + q) * (hd / 2);
    for (u32 i = lane; i < hd / 2; i += 32) {
        u32 c = 2 * i;
        float x0 = c < dh ? v[c] + (bias ? bias[h * dh + c] : 0.f) : 0.f;
        float x1 = c + 1 < dh ? v[c + 1] + (bias ? bias[h * dh + c + 1] : 0.f) : 0.f;
        u_check(x0, flag);
        u_check(x1, flag);
        split_h2(x0, x1, hi[base + i], lo[base + i]);
    }
}

// ---- vs[b heads + h] = 1 / f, f the power of two that brings the head's largest |value|
// (plus bias) into [2^13, 2^14). One block per (head, image).
extern "C" __global__ void __launch_bounds__(256) u_vscale(const float* src, u32 xs, const float* bias, u32 nr, u32 heads, u32 dh, float* vs) {
    __shared__ float red[256];
    u32 h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    float m = 0.f;
    u64 total = (u64)nr * dh;
    for (u64 i = tid; i < total; i += 256) {
        u32 c = i % dh;
        m = fmaxf(m, fabsf(src[((u64)b * nr + i / dh) * xs + h * dh + c] + (bias ? bias[h * dh + c] : 0.f)));
    }
    m = block_max256(m, red);
    float f, inv;
    pow2_for(m, f, inv);
    if (tid == 0) vs[b * heads + h] = inv;
}

// ---- the values transposed as pairs of half planes [b heads + h][hd][nk / 2] (rows past nr and
// channels past dh zero), scaled by 1 / vs. Grid (ceil(nk / 512), nb heads hd).
extern "C" __global__ void __launch_bounds__(256) u_v(const float* src, u32 xs, const float* bias, u32 nr, u32 heads, u32 dh, u32 hd, u32 nk, const float* vs, u32* hi, u32* lo) {
    u32 hc = blockIdx.y, bh = hc / hd, c = hc % hd, b = bh / heads, h = bh % heads;
    u32 i = blockIdx.x * 256 + threadIdx.x;
    if (i >= nk / 2) return;
    float f = 1.f / vs[bh], bv = c < dh && bias ? bias[h * dh + c] : 0.f;
    const float* col = src + (u64)b * nr * xs + h * dh + c;
    u32 j = 2 * i;
    float a = c < dh && j < nr ? (col[(u64)j * xs] + bv) * f : 0.f;
    float d = c < dh && j + 1 < nr ? (col[(u64)(j + 1) * xs] + bv) * f : 0.f;
    split_h2(a, d, hi[(u64)hc * (nk / 2) + i], lo[(u64)hc * (nk / 2) + i]);
}

// ---- the attention of queries 0..nq against keys 0..nkeys (operands as pairs of halves; p.n is
// the planes' rows per head, at least both).
extern "C" __global__ void __launch_bounds__(256) u_attn48(AttP p, u32 nq, u32 nkeys) { flash_body<48, 3>(p, 0, nq, 0, nkeys); }
extern "C" __global__ void __launch_bounds__(256) u_attn64(AttP p, u32 nq, u32 nkeys) { flash_body<64, 3>(p, 0, nq, 0, nkeys); }
extern "C" __global__ void __launch_bounds__(256) u_attn80(AttP p, u32 nq, u32 nkeys) { flash_body<80, 3>(p, 0, nq, 0, nkeys); }
extern "C" __global__ void __launch_bounds__(256) u_attn96(AttP p, u32 nq, u32 nkeys) { flash_body<96, 3>(p, 0, nq, 0, nkeys); }
extern "C" __global__ void __launch_bounds__(256) u_attn128(AttP p, u32 nq, u32 nkeys) { flash_body<128, 3>(p, 0, nq, 0, nkeys); }
extern "C" __global__ void __launch_bounds__(128) u_attn160(AttP p, u32 nq, u32 nkeys) { flash_body<160, 3, 32>(p, 0, nq, 0, nkeys); }

// ---- rows of heads * hd (heads padded to hd) to rows of heads * dh. Grid (ceil(heads dh / 256), rows).
extern "C" __global__ void __launch_bounds__(256) u_unpad(const float* a, u32 heads, u32 dh, u32 hd, float* out) {
    u32 r = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    if (j >= heads * dh) return;
    out[(u64)r * heads * dh + j] = a[(u64)r * heads * hd + (j / dh) * hd + j % dh];
}

// Dense bf16 with the same three tensor-core products per step as
// inkling_cuda.cu's gemm_body<K_BF16, true>. The rows here are contiguous:
// no routing, per-expert scales or gate/up epilogue. Load the four planes
// with ldmatrix, and keep the high and low sums separate across K steps.
// A block handles 64 rows x 64 outputs, each warp 32 x 32. ni is a multiple of 32.
// If every weight is exact in f16, the low weight plane and its product
// are all zeros. Omit those, keeping both input planes and their accumulation.
template<bool WLO>
__device__ __forceinline__ void u_bf16_body(
    const float* x, const u32* w, float* y, u32 ni, u32 no, u32 rows, u32 xs, u32 ys, u32 add) {
    __shared__ __align__(16) u32 ah[64 * GLD], al[64 * GLD], bh[64 * GLD], bl[WLO ? 64 * GLD : 4];
    const u32 t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const u32 m = blockIdx.y * 64, n = blockIdx.x * 64;
    const u32 lr = t / 2, half = t % 2, at = lr * GLD + half * 8;
    const u32 wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    const u32 la = (wm + (lane & 15)) * GLD + 4 * (lane >> 4);
    const u32 lb = (wn + (lane & 7) + 8 * (lane >> 4)) * GLD + 4 * ((lane >> 3) & 1);
    float sum[2][4][4] = {}, error[2][4][4] = {};
    for (u32 k = 0; k < ni; k += 32) {
        const float4* xp = (const float4*)(x + (u64)(m + lr) * xs + k + half * 16);
        const uint4* wp = (const uint4*)(w + ((u64)(n + lr) * ni + k) / 2 + half * 8);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 v = m + lr < rows ? xp[j] : make_float4(0.f, 0.f, 0.f, 0.f);
            split_h2(v.x, v.y, ah[at + 2 * j], al[at + 2 * j]);
            split_h2(v.z, v.w, ah[at + 2 * j + 1], al[at + 2 * j + 1]);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint4 v = n + lr < no ? wp[j] : make_uint4(0, 0, 0, 0);
            u32 bits[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                u32 pos = at + 4 * j + i;
                float a = __uint_as_float(bits[i] << 16), b = __uint_as_float(bits[i] & 0xffff0000u);
                if constexpr (WLO) split_h2(a, b, bh[pos], bl[pos]);
                else bh[pos] = pack_h2(a, b);
            }
        }
        __syncthreads();
        float hi[2][4][4] = {}, lo[2][4][4] = {};
#pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            u32 ax[2][4], axl[2][4], bw[2][4], bwl[2][4];
#pragma unroll
            for (int j = 0; j < 2; j++) {
                ldmatrix4(ax[j], ah + la + 16 * j * GLD + 8 * kk);
                ldmatrix4(axl[j], al + la + 16 * j * GLD + 8 * kk);
                ldmatrix4(bw[j], bh + lb + 16 * j * GLD + 8 * kk);
                if constexpr (WLO) ldmatrix4(bwl[j], bl + lb + 16 * j * GLD + 8 * kk);
            }
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    mma16816(hi[r][c], ax[r], bw[c / 2] + 2 * (c % 2));
                    mma16816(lo[r][c], axl[r], bw[c / 2] + 2 * (c % 2));
                    if constexpr (WLO) mma16816(lo[r][c], ax[r], bwl[c / 2] + 2 * (c % 2));
                }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sum[r][c][j] += hi[r][c][j];
                    error[r][c][j] += lo[r][c][j];
                }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                u32 row = m + wm + 16 * r + (lane >> 2) + 8 * (j / 2);
                u32 col = n + wn + 8 * c + 2 * (lane & 3) + (j % 2);
                if (row >= rows || col >= no) continue;
                float v = sum[r][c][j] + error[r][c][j] * (1.f / 2048.f);
                float* o = y + (u64)row * ys + col;
                if (add) v += *o;
                *o = v;
            }
}

extern "C" __global__ void __launch_bounds__(128, 3) u_bf16(
    const float* x, const u32* w, float* y, u32 ni, u32 no, u32 rows, u32 xs, u32 ys, u32 add) {
    u_bf16_body<true>(x, w, y, ni, no, rows, xs, ys, add);
}

extern "C" __global__ void __launch_bounds__(128, 4) u_bf16_h(
    const float* x, const u32* w, float* y, u32 ni, u32 no, u32 rows, u32 xs, u32 ys, u32 add) {
    u_bf16_body<false>(x, w, y, ni, no, rows, xs, ys, add);
}
