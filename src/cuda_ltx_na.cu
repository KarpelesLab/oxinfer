// LTX-2.5's DiffVAE blocks on CUDA (`cuda_ltx_na.rs`), compiled by NVRTC after
// `minimax_h3/cuda.cu` (its half conversions and block reductions). Rows are f32; a GEMM's input
// rows are f16 after a power of two per row (the largest |value| in [2^13, 2^14)) whose inverse
// `rs[row]` the GEMM's consumer multiplies its outputs by, as in `cuda_ltx.cu`.

#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

// ---- RMS norm (weight w, eps) of rows of n, then `* (1 + sc) + sh` when sc is not null, into
// scaled f16 rows `xh` and their inverse scales `rs`; with w null the rows as they are. One
// 256-thread block per row.
extern "C" __global__ void __launch_bounds__(256) na_rms(const float* x, u32 n, u32 norm, const float* w, const float* sc, const float* sh, float eps, u16* xh,
                                                         float* rs) {
    __shared__ float red[256];
    u32 r = blockIdx.x, tid = threadIdx.x;
    const float* row = x + (u64)r * n;
    float inv = 1.f;
    if (norm) {
        float s = 0.f;
        for (u32 i = tid; i < n; i += 256) s += row[i] * row[i];
        inv = 1.f / sqrtf(block_sum256(s, red) / (float)n + eps);
    }
#define NA_RM(i) (sc ? row[i] * inv * (w ? w[i] : 1.f) * (1.f + sc[i]) + sh[i] : row[i] * inv * (w ? w[i] : 1.f))
    float m = 0.f;
    for (u32 i = tid; i < n; i += 256) m = fmaxf(m, fabsf(NA_RM(i)));
    m = block_max256(m, red);
    float f, finv;
    pow2_for(m, f, finv);
    u32* o = (u32*)(xh + (u64)r * n);
    for (u32 i = tid; 2 * i < n; i += 256) o[i] = pack_h2(NA_RM(2 * i) * f, NA_RM(2 * i + 1) * f);
    if (tid == 0) rs[r] = finv;
#undef NA_RM
}

// Fused q / k / v rows (f32, `3 dim` wide, rows r0.. of the grid, times rs[row] and the biases
// still to apply) to the attention's half operands: per 64-wide head the RMS-normed queries
// (weight qn, times `scale`) and keys (weight kn), rotated by absolute RoPE (adjacent pairs: the
// first pt pairs by time, the next ph by height, the rest by width; tables at tab + o* of cos
// then sin per position), and the values. Keys and values go to a grid `kw` wide (the query's
// column plus `halo`); the edge columns are also written to the halo columns past their edge,
// rotated at those positions (`dv_qkv_heads` of metal_ltx.metal). A warp per head (lane = pair),
// 256 threads per row.
struct NaQh {
    u32 dim, heads, qh, qw, kw, halo, r0, pt, ph, ot, oh, ow;
    float scale, eps;
    u32 nt, nh, nw, pad;
};
__device__ __forceinline__ float2 na_rot(float2 x, const float* tab, u32 n, u32 idx) {
    float c = tab[idx], s = tab[n + idx];
    return make_float2(x.x * c - x.y * s, x.x * s + x.y * c);
}
__device__ __forceinline__ void na_put(u16* o, u64 at, float2 v) { *(u32*)(o + at) = pack_h2(v.x, v.y); }
extern "C" __global__ void __launch_bounds__(256) na_heads(const float* src, const float* rs, const float* bias, const float* qn, const float* kn, const float* tab,
                                                           u16* qo, u16* ko, u16* vo, NaQh p) {
    u32 ri = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 r = p.r0 + ri;
    u32 w = r % p.qw, h = (r / p.qw) % p.qh, t = r / (p.qw * p.qh);
    const float* row = src + (u64)ri * 3 * p.dim;
    float sr = rs[r];
    u32 pw = 32 - p.pt - p.ph;
    const float* tb;
    u32 n, base, pi;
    bool wax = false;
    if (lane < p.pt) {
        tb = tab + p.ot, n = p.nt * p.pt, base = t * p.pt, pi = lane;
    } else if (lane < p.pt + p.ph) {
        tb = tab + p.oh, n = p.nh * p.ph, base = h * p.ph, pi = lane - p.pt;
    } else {
        tb = tab + p.ow, n = p.nw * pw, base = (w + p.halo) * pw, pi = lane - p.pt - p.ph, wax = true;
    }
    u64 kr0 = ((u64)t * p.qh + h) * p.kw;
    u64 kr = kr0 + w + p.halo;
    for (u32 hd = warp; hd < p.heads; hd += 8) {
        u32 c = hd * 64 + 2 * lane;
        float2 q = make_float2(row[c] * sr + bias[c], row[c + 1] * sr + bias[c + 1]);
        float2 k = make_float2(row[p.dim + c] * sr + bias[p.dim + c], row[p.dim + c + 1] * sr + bias[p.dim + c + 1]);
        float2 v = make_float2(row[2 * p.dim + c] * sr + bias[2 * p.dim + c], row[2 * p.dim + c + 1] * sr + bias[2 * p.dim + c + 1]);
        float sq = warp_sum(q.x * q.x + q.y * q.y), sk = warp_sum(k.x * k.x + k.y * k.y);
        float fq = rsqrtf(sq / 64.f + p.eps) * p.scale, fk = rsqrtf(sk / 64.f + p.eps);
        q = make_float2(q.x * fq * qn[2 * lane], q.y * fq * qn[2 * lane + 1]);
        k = make_float2(k.x * fk * kn[2 * lane], k.y * fk * kn[2 * lane + 1]);
        q = na_rot(q, tb, n, base + pi);
        float2 kq = na_rot(k, tb, n, base + pi);
        na_put(qo, (u64)r * p.dim + c, q);
        na_put(ko, kr * p.dim + c, kq);
        na_put(vo, kr * p.dim + c, v);
        if (p.halo > 0 && (w == 0 || w == p.qw - 1)) {
            for (u32 j = 0; j < p.halo; j++) {
                u32 col = w == 0 ? j : w + p.halo + 1 + j;
                float2 kk = wax ? na_rot(k, tb, n, col * pw + pi) : kq;
                u64 oc = (kr0 + col) * p.dim + c;
                na_put(ko, oc, kk);
                na_put(vo, oc, v);
            }
        }
    }
}

// ---- 3D neighborhood attention over half operands (NATTEN's windows: each query attends to the
// kt_ x kh_ x KW keys around it, the window shifted inward at the borders; keys over the same
// frames and rows, `ow` extra columns before the queries'), the output as half rows (the next
// GEMM's input, unscaled). Blocks of 4 warps: 32 consecutive queries (a lane each) of 4
// consecutive rows of one frame and one head; each key row any of them needs is staged once in
// shared memory. The scores and the running softmax in f32 (`dv_na3d_k*` of metal_ltx.metal).
struct NaAt {
    u32 qt, qh, qw, kt, kh, kw, ow, kt_, kh_, heads, dim, hblocks, row0, wtiles, pad0, pad1;
};
__device__ __forceinline__ u32 na_start(u32 i, u32 off, u32 k, u32 len) {
    int s = (int)(i + off) - (int)(k / 2);
    int hi = (int)len - (int)k;
    return (u32)(s < 0 ? 0 : (s > hi ? hi : s));
}
__device__ __forceinline__ float2 h2f2(u32 v) { return make_float2(h2f((u16)(v & 0xffffu)), h2f((u16)(v >> 16))); }
template <u32 KW>
__device__ __forceinline__ void na_attn(const u16* q, const u16* k, const u16* v, u16* o, const NaAt& p) {
    __shared__ __align__(16) uint4 ks[(32 + KW - 1) * 8];
    __shared__ __align__(16) uint4 vs[(32 + KW - 1) * 8];
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    u32 head = blockIdx.x / p.wtiles, w0 = (blockIdx.x % p.wtiles) * 32;
    u32 g = blockIdx.y + p.row0, t = g / p.hblocks, h0 = (g % p.hblocks) * 4;
    u32 h = h0 + warp;
    bool hv = h < p.qh;
    u32 hc = min(h, p.qh - 1), hl = min(h0 + 3, p.qh - 1);
    u32 w = w0 + lane;
    bool valid = hv && w < p.qw;
    u32 wc = min(w, p.qw - 1), wl = min(w0 + 31, p.qw - 1);
    u32 st = na_start(t, 0, p.kt_, p.kt), sh = na_start(hc, 0, p.kh_, p.kh);
    u32 sh0 = na_start(h0, 0, p.kh_, p.kh), sh1 = na_start(hl, 0, p.kh_, p.kh) + p.kh_;
    u32 sw = na_start(wc, p.ow, KW, p.kw);
    u32 u0 = na_start(w0, p.ow, KW, p.kw), u1 = na_start(wl, p.ow, KW, p.kw) + KW;
    u32 nu = u1 - u0;
    u64 qi = ((u64)t * p.qh + hc) * p.qw + wc;
    const uint4* qr = (const uint4*)(q + qi * p.dim + head * 64);
    float qv[64], acc[64];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        uint4 x = qr[i];
        float2 a = h2f2(x.x), b = h2f2(x.y), c = h2f2(x.z), d = h2f2(x.w);
        qv[8 * i] = a.x, qv[8 * i + 1] = a.y, qv[8 * i + 2] = b.x, qv[8 * i + 3] = b.y;
        qv[8 * i + 4] = c.x, qv[8 * i + 5] = c.y, qv[8 * i + 6] = d.x, qv[8 * i + 7] = d.y;
    }
#pragma unroll
    for (int i = 0; i < 64; i++) acc[i] = 0.f;
    float m = -INFINITY, l = 0.f;
    u32 j0 = sw - u0;
    for (u32 a = 0; a < p.kt_; a++) {
        for (u32 b = sh0; b < sh1; b++) {
            u64 base = (((u64)(st + a) * p.kh + b) * p.kw + u0) * p.dim + head * 64;
            __syncthreads();
            for (u32 i = tid; i < nu * 8; i += 128) {
                u32 j = i / 8, c = i % 8;
                ks[i] = *((const uint4*)(k + base + (u64)j * p.dim) + c);
                vs[i] = *((const uint4*)(v + base + (u64)j * p.dim) + c);
            }
            __syncthreads();
            if (b < sh || b >= sh + p.kh_) continue;
            float s[KW];
            float mx = m;
#pragma unroll
            for (u32 c = 0; c < KW; c++) {
                const uint4* kr = ks + (j0 + c) * 8;
                float d = 0.f;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint4 x = kr[i];
                    float2 e0 = h2f2(x.x), e1 = h2f2(x.y), e2 = h2f2(x.z), e3 = h2f2(x.w);
                    d = fmaf(qv[8 * i], e0.x, d);
                    d = fmaf(qv[8 * i + 1], e0.y, d);
                    d = fmaf(qv[8 * i + 2], e1.x, d);
                    d = fmaf(qv[8 * i + 3], e1.y, d);
                    d = fmaf(qv[8 * i + 4], e2.x, d);
                    d = fmaf(qv[8 * i + 5], e2.y, d);
                    d = fmaf(qv[8 * i + 6], e3.x, d);
                    d = fmaf(qv[8 * i + 7], e3.y, d);
                }
                s[c] = d;
                mx = fmaxf(mx, d);
            }
            float sc = __expf(m - mx);
            l *= sc;
#pragma unroll
            for (int i = 0; i < 64; i++) acc[i] *= sc;
#pragma unroll
            for (u32 c = 0; c < KW; c++) {
                float pc = __expf(s[c] - mx);
                l += pc;
                const uint4* vr = vs + (j0 + c) * 8;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint4 x = vr[i];
                    float2 e0 = h2f2(x.x), e1 = h2f2(x.y), e2 = h2f2(x.z), e3 = h2f2(x.w);
                    acc[8 * i] = fmaf(pc, e0.x, acc[8 * i]);
                    acc[8 * i + 1] = fmaf(pc, e0.y, acc[8 * i + 1]);
                    acc[8 * i + 2] = fmaf(pc, e1.x, acc[8 * i + 2]);
                    acc[8 * i + 3] = fmaf(pc, e1.y, acc[8 * i + 3]);
                    acc[8 * i + 4] = fmaf(pc, e2.x, acc[8 * i + 4]);
                    acc[8 * i + 5] = fmaf(pc, e2.y, acc[8 * i + 5]);
                    acc[8 * i + 6] = fmaf(pc, e3.x, acc[8 * i + 6]);
                    acc[8 * i + 7] = fmaf(pc, e3.y, acc[8 * i + 7]);
                }
            }
            m = mx;
        }
    }
    if (!valid) return;
    u32* orow = (u32*)(o + qi * p.dim + head * 64);
    float inv = 1.f / l;
#pragma unroll
    for (int i = 0; i < 32; i++) orow[i] = pack_h2(acc[2 * i] * inv, acc[2 * i + 1] * inv);
}
#define NA_ATTN(KW)                                                                                                       \
    extern "C" __global__ void __launch_bounds__(128) na_attn_k##KW(const u16* q, const u16* k, const u16* v, u16* o, NaAt p) { \
        na_attn<KW>(q, k, v, o, p);                                                                                       \
    }
NA_ATTN(3)
NA_ATTN(5)
NA_ATTN(7)
NA_ATTN(11)

// ---- h[r][c] += y[r][c] rs[r] (rs null: 1) + bias[c] (null: 0) over rows of n. One 256-thread
// block per row.
extern "C" __global__ void __launch_bounds__(256) na_add(float* h, const float* y, const float* rs, const float* bias, u32 n) {
    u32 r = blockIdx.x;
    float s = rs ? rs[r] : 1.f;
    for (u32 c = threadIdx.x; c < n; c += 256) {
        float v = y[(u64)r * n + c] * s;
        if (bias) v += bias[c];
        h[(u64)r * n + c] += v;
    }
}

// ---- SwiGLU's middle: rows of silu(g rs + gb) * (u rs + ub) (f32 rows of f; the biases
// nullable) to scaled half rows. One 256-thread block per row.
extern "C" __global__ void __launch_bounds__(256) na_silu_mul(const float* g, const float* u, const float* rs, const float* gb, const float* ub, u16* out, float* ors,
                                                              u32 f) {
    __shared__ float red[256];
    u32 r = blockIdx.x, tid = threadIdx.x;
    const float* gr = g + (u64)r * f;
    const float* ur = u + (u64)r * f;
    float s = rs[r];
#define NA_SM(i) ((gr[i] * s + (gb ? gb[i] : 0.f)) / (1.f + expf(-(gr[i] * s + (gb ? gb[i] : 0.f)))) * (ur[i] * s + (ub ? ub[i] : 0.f)))
    float m = 0.f;
    for (u32 i = tid; i < f; i += 256) m = fmaxf(m, fabsf(NA_SM(i)));
    m = block_max256(m, red);
    float sc, inv;
    pow2_for(m, sc, inv);
    u32* o = (u32*)(out + (u64)r * f);
    for (u32 i = tid; 2 * i < f; i += 256) o[i] = pack_h2(NA_SM(2 * i) * sc, NA_SM(2 * i + 1) * sc);
    if (tid == 0) ors[r] = inv;
#undef NA_SM
}
