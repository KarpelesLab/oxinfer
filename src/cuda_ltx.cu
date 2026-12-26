// LTX-2.5 / LTX-2.3 transformer passes on CUDA (`cuda_ltx.rs`), compiled by NVRTC at first use
// after `minimax_h3/cuda.cu` (its flash attention, value planes and helpers). The linear layers
// are the fast GEMMs of `inkling_cuda.cu` over f16 rows; the kernels here are what sits between
// them. Activations are f32 rows. A GEMM's input rows are f16 after a power of two per row
// (`lt_prep`: the largest |value| in [2^13, 2^14)) whose inverse `rs[row]` the GEMM's consumer
// multiplies its outputs by.

// GELU (tanh form) as x sigmoid(2 t), as `fx_gelu1`.
__device__ __forceinline__ float lt_gelu1(float a) {
    float t = 0.7978845608028654f * (a + 0.044715f * a * a * a);
    return a / (1.f + expf(-2.f * t));
}

// ---- y = (norm ? rms(x) : x) * (1 + tab[c][sc + i]) + tab[c][sh + i] over rows of n (x rows
// ld_x apart), c = cls[row] (cls null: 0; tab null: no modulation), into f32 rows of n.
// One 256-thread block per row.
extern "C" __global__ void __launch_bounds__(256) lt_rms_mod(const float* x, u32 ld_x, u32 n, u32 norm, float eps, const float* tab, u32 ld_tab, u32 sc, u32 sh,
                                                             const u32* cls, float* out) {
    __shared__ float red[256];
    u32 r = blockIdx.x, tid = threadIdx.x;
    const float* row = x + (u64)r * ld_x;
    float inv = 1.f;
    if (norm) {
        float s = 0.f;
        for (u32 i = tid; i < n; i += 256) s += row[i] * row[i];
        inv = 1.f / sqrtf(block_sum256(s, red) / (float)n + eps);
    }
    float* o = out + (u64)r * n;
    if (tab) {
        const float* t = tab + (u64)(cls ? cls[r] : 0u) * ld_tab;
        for (u32 i = tid; i < n; i += 256) o[i] = row[i] * inv * (1.f + t[sc + i]) + t[sh + i];
    } else {
        for (u32 i = tid; i < n; i += 256) o[i] = row[i] * inv;
    }
}

// The 4-point butterfly of ConvRot's regular Hadamard transform across lanes `1 << b` and
// `2 << b` apart (`dit_h4_lanes` of metal_dit.metal).
__device__ __forceinline__ float lt_h4_lanes(float x, u32 b) {
    float s = x + __shfl_xor_sync(0xffffffffu, x, 1u << b);
    s += __shfl_xor_sync(0xffffffffu, s, 2u << b);
    return s - 2.f * __shfl_xor_sync(0xffffffffu, x, 3u << b);
}

// Up to four column ranges of a side path's rank scaled by their gains (`start` increasing).
struct LtGain {
    u32 n;
    u32 start[4];
    float gain[4];
};

// The transformed value i of a row (see `lt_prep`).
__device__ __forceinline__ float lt_val(float v, u32 i, u32 r, float in, const float* bias, u32 act, const float* g, u32 hd, u32 heads, const LtGain& gn) {
    v *= in;
    if (bias) v += bias[i];
    if (act) v = lt_gelu1(v);
    if (g) v *= g[(u64)r * heads + i / hd];
    for (u32 j = 0; j < gn.n; j++)
        if (i >= gn.start[j] && (j + 1 == gn.n || i < gn.start[j + 1])) v *= gn.gain[j];
    return v;
}

// ---- a GEMM's input rows: v = x[r][i] (times rs_in[r], plus bias[i], GELU with `act`, times
// the head's gate g[r][i / hd] with `g`, times the gains of `gn`), then with `rot` the normalized
// regular Hadamard transform over consecutive groups of 256 (x is then overwritten with v, then
// with its transform; without `rot` x is read twice and left as it is), as f16 rows xh after the
// power of two f of the row (rs[r] = 1 / f). A row that is not finite sets *flag. One 256-thread
// block per row; n a multiple of 4 (of 256 with rot).
extern "C" __global__ void __launch_bounds__(256) lt_prep(float* x, u32 n, const float* rs_in, const float* bias, u32 act, const float* g, u32 hd, u32 heads,
                                                          LtGain gn, u32 rot, u16* xh, float* rs, u32* flag) {
    __shared__ float red[256];
    u32 r = blockIdx.x, tid = threadIdx.x;
    float* row = x + (u64)r * n;
    float in = rs_in ? rs_in[r] : 1.f;
    bool any = rs_in || bias || act || g || gn.n;
    float m = 0.f;
    if (rot) {
        if (any) {
            for (u32 i = tid; i < n; i += 256) row[i] = lt_val(row[i], i, r, in, bias, act, g, hd, heads, gn);
        }
        __syncthreads();
        u32 warp = tid >> 5, lane = tid & 31;
        for (u32 g0 = warp * 256; g0 < n; g0 += 8 * 256) {
            float* gp = row + g0 + lane * 8;
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; j++) v[j] = gp[j];
#pragma unroll
            for (int q = 0; q < 8; q += 4) {
                float t = v[q] + v[q + 1] + v[q + 2] + v[q + 3];
                float a = v[q], b = v[q + 1], c = v[q + 2], d = v[q + 3];
                v[q] = t - 2.f * d, v[q + 1] = t - 2.f * c, v[q + 2] = t - 2.f * b, v[q + 3] = t - 2.f * a;
            }
            float u[8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float t = v[j] + v[j ^ 4];
                t += __shfl_xor_sync(0xffffffffu, t, 1u);
                u[j] = t - 2.f * __shfl_xor_sync(0xffffffffu, v[j ^ 4], 1u);
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float y = lt_h4_lanes(u[j], 1);
                y = lt_h4_lanes(y, 3) * 0.0625f;
                gp[j] = y;
                m = fmaxf(m, fabsf(y));
            }
        }
        __syncthreads();
        any = false;
    } else {
        for (u32 i = 4 * tid; i < n; i += 4 * 256) {
            float4 v = *(const float4*)(row + i);
            if (any) {
                v.x = lt_val(v.x, i, r, in, bias, act, g, hd, heads, gn);
                v.y = lt_val(v.y, i + 1, r, in, bias, act, g, hd, heads, gn);
                v.z = lt_val(v.z, i + 2, r, in, bias, act, g, hd, heads, gn);
                v.w = lt_val(v.w, i + 3, r, in, bias, act, g, hd, heads, gn);
            }
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    m = block_max256(m, red);
    if (!(m <= 3.0e38f)) {
        if (tid == 0) *flag = 1u;
        return;
    }
    float f, inv;
    pow2_for(m, f, inv);
    uint2* o = (uint2*)(xh + (u64)r * n);
    for (u32 i = 4 * tid; i < n; i += 4 * 256) {
        float4 v = *(const float4*)(row + i);
        if (any) {
            v.x = lt_val(v.x, i, r, in, bias, act, g, hd, heads, gn);
            v.y = lt_val(v.y, i + 1, r, in, bias, act, g, hd, heads, gn);
            v.z = lt_val(v.z, i + 2, r, in, bias, act, g, hd, heads, gn);
            v.w = lt_val(v.w, i + 3, r, in, bias, act, g, hd, heads, gn);
        }
        o[i / 4] = make_uint2(pack_h2(v.x * f, v.y * f), pack_h2(v.z * f, v.w * f));
    }
    if (tid == 0) rs[r] = inv;
}

// ---- `lt_rms_mod` then `lt_prep` of its rows in one pass, for rows of at most 4096 values
// (the row in shared memory; with `rot` n a multiple of 256): the modulated row, rotated with
// `rot`, as f16 rows xh after the power of two of the row (rs[r] = 1 / f). One 256-thread block
// per row.
extern "C" __global__ void __launch_bounds__(256) lt_rms_half(const float* x, u32 ld_x, u32 n, u32 norm, float eps, const float* tab, u32 ld_tab, u32 sc, u32 sh,
                                                              const u32* cls, u32 rot, u16* xh, float* rs, u32* flag) {
    __shared__ float red[256];
    __shared__ __align__(16) float buf[4096];
    u32 r = blockIdx.x, tid = threadIdx.x;
    const float* row = x + (u64)r * ld_x;
    float inv = 1.f;
    if (norm) {
        float s = 0.f;
        for (u32 i = tid; i < n; i += 256) s += row[i] * row[i];
        inv = 1.f / sqrtf(block_sum256(s, red) / (float)n + eps);
    }
    const float* t = tab ? tab + (u64)(cls ? cls[r] : 0u) * ld_tab : nullptr;
    float m = 0.f;
    for (u32 i = tid; i < n; i += 256) {
        float v = row[i] * inv;
        if (t) v = v * (1.f + t[sc + i]) + t[sh + i];
        buf[i] = v;
        m = fmaxf(m, fabsf(v));
    }
    __syncthreads();
    if (rot) {
        m = 0.f;
        u32 warp = tid >> 5, lane = tid & 31;
        for (u32 g0 = warp * 256; g0 < n; g0 += 8 * 256) {
            float* gp = buf + g0 + lane * 8;
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; j++) v[j] = gp[j];
#pragma unroll
            for (int q = 0; q < 8; q += 4) {
                float tt = v[q] + v[q + 1] + v[q + 2] + v[q + 3];
                float a = v[q], b = v[q + 1], c = v[q + 2], d = v[q + 3];
                v[q] = tt - 2.f * d, v[q + 1] = tt - 2.f * c, v[q + 2] = tt - 2.f * b, v[q + 3] = tt - 2.f * a;
            }
            float u[8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float tt = v[j] + v[j ^ 4];
                tt += __shfl_xor_sync(0xffffffffu, tt, 1u);
                u[j] = tt - 2.f * __shfl_xor_sync(0xffffffffu, v[j ^ 4], 1u);
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float y = lt_h4_lanes(u[j], 1);
                y = lt_h4_lanes(y, 3) * 0.0625f;
                gp[j] = y;
                m = fmaxf(m, fabsf(y));
            }
        }
        __syncthreads();
    }
    m = block_max256(m, red);
    if (!(m <= 3.0e38f)) {
        if (tid == 0) *flag = 1u;
        return;
    }
    float f, finv;
    pow2_for(m, f, finv);
    u32* o = (u32*)(xh + (u64)r * n);
    for (u32 i = tid; 2 * i < n; i += 256) o[i] = pack_h2(buf[2 * i] * f, buf[2 * i + 1] * f);
    if (tid == 0) rs[r] = finv;
}

// ---- attention operands as half planes: row r of src (n = heads hd values) times rs[r] plus
// bias, RMS-normed over all n values with weights w (w null: not), each head's halves (i,
// i + hd / 2) rotated by the row's angles (cs / sn: n / 2 per row, head h at h hd / 2; null: not),
// written at [head][r][hd / 2 words] of planes of `np` rows per head (`lo` null: the first halves
// only). One 256-thread block per row.
extern "C" __global__ void __launch_bounds__(256) lt_heads(const float* src, u32 n, const float* rs, const float* bias, const float* w, float eps,
                                                           const float* cs, const float* sn, u32 hd, u32 np, u32* hi, u32* lo) {
    __shared__ float red[256];
    u32 r = blockIdx.x, tid = threadIdx.x;
    const float* row = src + (u64)r * n;
    float in = rs[r];
    float inv = 1.f;
    if (w) {
        float s = 0.f;
        for (u32 i = tid; i < n; i += 256) {
            float v = row[i] * in + bias[i];
            s += v * v;
        }
        inv = 1.f / sqrtf(block_sum256(s, red) / (float)n + eps);
    }
    u32 h2 = hd / 2, q4 = hd / 4;
    const float* c = cs ? cs + (u64)r * (n / 2) : nullptr;
    const float* s = sn ? sn + (u64)r * (n / 2) : nullptr;
    for (u32 j = tid; j < n / 4; j += 256) {
        u32 h = j / q4, i = 2 * (j % q4);
        u32 a = h * hd + i, b = a + h2;
        float va0 = row[a] * in + bias[a], va1 = row[a + 1] * in + bias[a + 1];
        float vb0 = row[b] * in + bias[b], vb1 = row[b + 1] * in + bias[b + 1];
        if (w) {
            va0 *= inv * w[a], va1 *= inv * w[a + 1], vb0 *= inv * w[b], vb1 *= inv * w[b + 1];
        }
        if (c) {
            u32 t = h * h2 + i;
            float c0 = c[t], s0 = s[t], c1 = c[t + 1], s1 = s[t + 1];
            float x0 = va0 * c0 - s0 * vb0, y0 = vb0 * c0 + s0 * va0;
            float x1 = va1 * c1 - s1 * vb1, y1 = vb1 * c1 + s1 * va1;
            va0 = x0, vb0 = y0, va1 = x1, vb1 = y1;
        }
        u64 base = ((u64)h * np + r) * h2;
        if (lo) {
            split_h2(va0, va1, hi[base + i / 2], lo[base + i / 2]);
            split_h2(vb0, vb1, hi[base + (h2 + i) / 2], lo[base + (h2 + i) / 2]);
        } else {
            hi[base + i / 2] = pack_h2(va0, va1);
            hi[base + (h2 + i) / 2] = pack_h2(vb0, vb1);
        }
    }
}

// ---- out[r][i] = y[r][i] rs[r] + bias[i] (bias null: none) over rows of n; with `vmax` the
// largest |value| of each `hd` wide head (a multiple of 32) as float bits (atomicMax: zero before).
// Grid (blocks, rows).
extern "C" __global__ void __launch_bounds__(256) lt_rows(const float* y, u32 n, const float* rs, const float* bias, float* out, u32* vmax, u32 hd) {
    u32 r = blockIdx.y;
    float in = rs[r];
    for (u32 i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        float v = y[(u64)r * n + i] * in;
        if (bias) v += bias[i];
        out[(u64)r * n + i] = v;
        if (vmax) {
            u32 m = __float_as_uint(fabsf(v));
            for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
            if ((threadIdx.x & 31) == 0) atomicMax(vmax + i / hd, m);
        }
    }
}

// ---- vs[h] = 1 / f, f the power of two that brings vmax[h] (float bits) into [2^13, 2^14), as
// `v_scale` writes it; vmax reset to zero. One thread per head.
extern "C" __global__ void lt_vs_fin(u32* vmax, u32 heads, float* vs) {
    u32 h = threadIdx.x;
    if (h >= heads) return;
    float f, inv;
    pow2_for(__uint_as_float(vmax[h]), f, inv);
    vs[h] = inv;
    vmax[h] = 0u;
}

// ---- g[r][h] = 2 sigmoid(l[r][h] rs[r] + b[h]) from the gate's GEMM (rows of `ld` logits).
// Grid (rows / 4); 4 rows of up to 64 heads a block.
extern "C" __global__ void __launch_bounds__(256) lt_gate_fin(const float* l, u32 ld, const float* rs, const float* b, u32 heads, u32 rows, float* g) {
    u32 r = blockIdx.x * 4 + threadIdx.x / 64, h = threadIdx.x % 64;
    if (r >= rows || h >= heads) return;
    g[(u64)r * heads + h] = 2.f / (1.f + expf(-(l[(u64)r * ld + h] * rs[r] + b[h])));
}

// ---- g[r][h] = 2 sigmoid(dot(x[r], W[h]) + b[h]) for `heads` (at most 64) rows of W (n wide, a
// multiple of 32), `rows` rows of x. A 256-thread block per 32 rows; thread t computes rows t / 8
// for heads t % 8 + 8 k.
extern "C" __global__ void __launch_bounds__(256) lt_gate_logits(const float* x, u32 n, const float* gw, const float* gb, u32 heads, u32 rows, float* g) {
    __shared__ float xs[32][33];
    __shared__ float ws[64][33];
    u32 tid = threadIdx.x, r0 = blockIdx.x * 32;
    u32 tr = tid / 8, th = tid % 8;
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; k++) acc[k] = 0.f;
    for (u32 k0 = 0; k0 < n; k0 += 32) {
        for (u32 i = tid; i < 32 * 32; i += 256) {
            u32 rr = i / 32, cc = i % 32;
            xs[rr][cc] = r0 + rr < rows ? x[(u64)(r0 + rr) * n + k0 + cc] : 0.f;
        }
        for (u32 i = tid; i < 64 * 32; i += 256) {
            u32 hh = i / 32, cc = i % 32;
            ws[hh][cc] = hh < heads ? gw[(u64)hh * n + k0 + cc] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (u32 c = 0; c < 32; c++) {
            float xv = xs[tr][c];
#pragma unroll
            for (int k = 0; k < 8; k++) acc[k] += xv * ws[th + 8 * k][c];
        }
        __syncthreads();
    }
    if (r0 + tr >= rows) return;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        u32 hh = th + 8 * k;
        if (hh < heads) g[(u64)(r0 + tr) * heads + hh] = 2.f / (1.f + expf(-(acc[k] + gb[hh])));
    }
}

// ---- h[r][c] += (y[r][c] rs[r] + b[c]) gate, gate = tab[cls[r]][off + c] (cls null: class 0; tab
// null: 1), over rows of n. Grid (blocks, rows).
extern "C" __global__ void __launch_bounds__(256) lt_gated_add(float* h, const float* y, const float* rs, const float* b, const float* tab, u32 ld_tab, u32 off,
                                                               const u32* cls, u32 n) {
    u32 r = blockIdx.y;
    float in = rs[r];
    const float* t = tab ? tab + (u64)(cls ? cls[r] : 0u) * ld_tab + off : nullptr;
    for (u32 c = blockIdx.x * 256 + threadIdx.x; c < n; c += gridDim.x * 256) {
        float v = y[(u64)r * n + c] * in;
        if (b) v += b[c];
        h[(u64)r * n + c] += t ? v * t[c] : v;
    }
}

// ---- y[r][c] += ys[r][c] rs[r] over rows of n (a side path's product, its input's row scale).
// Grid (blocks, rows).
extern "C" __global__ void __launch_bounds__(256) lt_side_add(float* y, const float* ys, const float* rs, u32 n) {
    u32 r = blockIdx.y;
    float in = rs[r];
    for (u32 c = blockIdx.x * 256 + threadIdx.x; c < n; c += gridDim.x * 256) y[(u64)r * n + c] += ys[(u64)r * n + c] * in;
}

// ---- attention of queries 0..nq over keys 0..nk (`flash_body` of `minimax_h3/cuda.cu`; planes of
// p.n rows per head, p.n at least nq and nk). `half`: f16 operands in blocks of 128 queries;
// `split`: pairs of halves, blocks of 64.
extern "C" __global__ void __launch_bounds__(512) lt_attn_half(AttP p, u32 nq, u32 nk) { flash_body<128, 1, 128>(p, 0, nq, 0, nk); }
extern "C" __global__ void __launch_bounds__(256) lt_attn_split(AttP p, u32 nq, u32 nk) { flash_body<128, 3>(p, 0, nq, 0, nk); }
extern "C" __global__ void __launch_bounds__(512) lt_attn_half64(AttP p, u32 nq, u32 nk) { flash_body<64, 1, 128>(p, 0, nq, 0, nk); }
extern "C" __global__ void __launch_bounds__(256) lt_attn_split64(AttP p, u32 nq, u32 nk) { flash_body<64, 3>(p, 0, nq, 0, nk); }

// ---- LTX's vocoder (`cuda_ltx_voc.rs`): signals are f32 rows of `c` channels, `t` steps after a
// guard of `g` zero rows (and as many after).

// A layer's input steps relative to its output step, one per tap.
struct LvOffs {
    u32 taps;
    int off[16];
};

// out[s][j c + ch] = x[g + s + off[j]][ch] for the t steps s (im2col of a 1-D convolution).
// One thread per output value.
extern "C" __global__ void __launch_bounds__(256) lb_cols(const float* x, u32 c, u32 g, u32 t, LvOffs o, float* out) {
    u64 i = (u64)blockIdx.x * 256 + threadIdx.x;
    u64 w = (u64)o.taps * c;
    if (i >= (u64)t * w) return;
    u32 s = (u32)(i / w), k = (u32)(i % w), j = k / c, ch = k % c;
    out[i] = x[(u64)((int)(g + s) + o.off[j]) * c + ch];
}

// The anti-aliased SnakeBeta activation (`lb_act` of metal_ltx.metal): x (t steps of c channels
// after g guard rows) upsampled 2x by `filt[0..k]`, x + 1 / beta sin^2(alpha x), downsampled by
// `filt[k..2k]`; into out's rows (guard rows zero). One thread per value of `rows` rows.
extern "C" __global__ void __launch_bounds__(256) lb_act(const float* x, float* out, const float* ab, const float* filt, u32 t, u32 g, u32 c, u32 k, u32 rows) {
    u64 i = (u64)blockIdx.x * 256 + threadIdx.x;
    u32 row = (u32)(i / c), ch = (u32)(i % c);
    if (row >= rows) return;
    if (row < g || row >= g + t) {
        out[i] = 0.f;
        return;
    }
    int s = (int)(row - g);
    int kk = (int)k, pad = kk / 2 - 1, pad_left = pad * 2 + (kk - 2) / 2, tt = (int)t;
    float alpha = ab[ch], inv = ab[c + ch];
    const float* up = filt;
    const float* down = filt + k;
    const float* xc = x + (u64)g * c + ch;
    float acc = 0.f;
    for (int j = 0; j < kk; j++) {
        int m = min(max(2 * s + j - pad, 0), 2 * tt - 1);
        int n = m + pad_left;
        float u = 0.f;
        for (int q = n % 2; q < kk; q += 2) {
            int src = min(max((n - q) / 2 - pad, 0), tt - 1);
            u += up[q] * xc[(u64)src * c];
        }
        float sv = sinf(alpha * u);
        acc += down[j] * (u + inv * sv * sv);
    }
    out[i] = acc;
}

// y[r][ch] += bias[ch] (+ add[r][ch]) over `rows` rows of c (y and add rows c apart).
extern "C" __global__ void __launch_bounds__(256) lb_bias(float* y, const float* bias, const float* add, u32 c, u32 rows) {
    u64 i = (u64)blockIdx.x * 256 + threadIdx.x;
    if (i >= (u64)rows * c) return;
    float v = y[i] + bias[i % c];
    if (add) v += add[i];
    y[i] = v;
}

// y = (a + b + c) / 3 over n values (the mean of a stage's AMP blocks).
extern "C" __global__ void __launch_bounds__(256) lb_mean3(const float* a, const float* b, const float* c, float* y, u64 n) {
    u64 i = (u64)blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = (a[i] + b[i] + c[i]) * (1.f / 3.f);
}
