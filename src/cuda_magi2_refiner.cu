// MAGI-2-preview's refiner on CUDA (`cuda_magi2_refiner.rs`), compiled by NVRTC at first use
// after `minimax_h3/cuda.cu` (its half conversions, block reductions, tensor-core steps of the
// flash attention and `v_planes`). The residual rows are f32; a GEMM's input rows are f16 after
// a power of two per row (the largest |value| in [2^13, 2^14)) whose inverse `rs[row]` the GEMM's
// consumer multiplies its outputs by, as in `cuda_ltx.cu`. Rows are in the session's order:
// the video tokens block by block (8 x 4 x 4 latent positions in raster order inside each), then
// the audio rows, then the text rows.

#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

// ---- RMS norm of rows of n (at most 4096) times (1 + w), as f16 rows xh after the power of two
// of the row (rs[r] = 1 / f). A row that is not finite sets *flag. One 256-thread block per row.
extern "C" __global__ void __launch_bounds__(256) rf_rms_half(const float* x, u32 n, const float* w, float eps, u16* xh, float* rs, u32* flag) {
    __shared__ float red[256];
    __shared__ __align__(16) float buf[4096];
    u32 r = blockIdx.x, tid = threadIdx.x;
    const float* row = x + (u64)r * n;
    float s = 0.f;
    for (u32 i = tid; i < n; i += 256) {
        float v = row[i];
        buf[i] = v;
        s += v * v;
    }
    float inv = 1.f / sqrtf(block_sum256(s, red) / (float)n + eps);
    float m = 0.f;
    for (u32 i = tid; i < n; i += 256) {
        float v = buf[i] * inv * (1.f + w[i]);
        buf[i] = v;
        m = fmaxf(m, fabsf(v));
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

// ---- out = rms(x) (1 + w) over rows of n, f32. One 256-thread block per row.
extern "C" __global__ void __launch_bounds__(256) rf_rms(const float* x, u32 n, const float* w, float eps, float* out) {
    __shared__ float red[256];
    u32 r = blockIdx.x, tid = threadIdx.x;
    const float* row = x + (u64)r * n;
    float s = 0.f;
    for (u32 i = tid; i < n; i += 256) s += row[i] * row[i];
    float inv = 1.f / sqrtf(block_sum256(s, red) / (float)n + eps);
    float* o = out + (u64)r * n;
    for (u32 i = tid; i < n; i += 256) o[i] = row[i] * inv * (1.f + w[i]);
}

// ---- the attention's operands from rows ri of the q / k / v product t (f32, `(hq + 2 hkv) 128`
// wide, times rs[ri]; session row r0 + ri): per 128-wide head the queries and keys RMS-normed
// with (1 + qn) / (1 + kn), their first 2 `half` channels rotated half against half by the row's
// angles (sn / cs: `half` per row), as f16 planes [head][row][64 words] of `n` rows per head (with
// ql / kl, pairs of halves: the second halves there; null: the first only); the
// values as f32 rows vf (`hkv 128` wide) with each key head's largest |value| into vmax (float
// bits, atomicMax); the gates sigmoid(gl[ri][h] rs[ri]) (gl rows 64 wide) into gate[row][h].
// One 256-thread block per row, a warp per head, lane = 4 channels.
struct RfHp {
    u32 hq, hkv, n, half, r0;
    float eps;
};
extern "C" __global__ void __launch_bounds__(256) rf_heads(const float* t, const float* rs, const float* gl, RfHp p, const float* qn, const float* kn, const float* sn,
                                                           const float* cs, u32* qp, u32* kp, u32* ql, u32* kl, float* vf, u32* vmax, float* gate) {
    u32 ri = blockIdx.x, r = p.r0 + ri, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 nh = p.hq + 2 * p.hkv;
    float in = rs[ri];
    const float* row = t + (u64)ri * nh * 128;
    if (threadIdx.x < p.hq) gate[(u64)r * p.hq + threadIdx.x] = 1.f / (1.f + expf(-gl[(u64)ri * 64 + threadIdx.x] * in));
    const float* s = sn + (u64)r * p.half;
    const float* c = cs + (u64)r * p.half;
    u32 hl = p.half / 4; // lanes of each rotated half
    for (u32 h = warp; h < nh; h += 8) {
        float4 x4 = *(const float4*)(row + h * 128 + 4 * lane);
        float v[4] = {x4.x * in, x4.y * in, x4.z * in, x4.w * in};
        if (h >= p.hq + p.hkv) {
            u32 kv = h - p.hq - p.hkv;
            *(float4*)(vf + (u64)r * p.hkv * 128 + kv * 128 + 4 * lane) = make_float4(v[0], v[1], v[2], v[3]);
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            if (lane == 0) atomicMax(vmax + kv, __float_as_uint(m));
            continue;
        }
        const float* w = h < p.hq ? qn : kn;
        float ss = warp_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
        float inv = 1.f / sqrtf(ss / 128.f + p.eps);
#pragma unroll
        for (int j = 0; j < 4; j++) v[j] *= inv * (1.f + w[4 * lane + j]);
        u32 src = lane < hl ? lane + hl : (lane < 2 * hl ? lane - hl : lane);
        float o[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float pv = __shfl_sync(0xffffffffu, v[j], src);
            u32 ch = 4 * lane + j;
            if (lane < hl)
                o[j] = v[j] * c[ch] - pv * s[ch];
            else if (lane < 2 * hl)
                o[j] = v[j] * c[ch - p.half] + pv * s[ch - p.half];
            else
                o[j] = v[j];
        }
        u64 at = (h < p.hq ? (u64)h * p.n + r : (u64)(h - p.hq) * p.n + r) * 64 + 2 * lane;
        u32* hi = h < p.hq ? qp : kp;
        u32* lo = h < p.hq ? ql : kl;
        if (lo) {
            uint2 a, b;
            split_h2(o[0], o[1], a.x, b.x);
            split_h2(o[2], o[3], a.y, b.y);
            *(uint2*)(hi + at) = a;
            *(uint2*)(lo + at) = b;
        } else {
            *(uint2*)(hi + at) = make_uint2(pack_h2(o[0], o[1]), pack_h2(o[2], o[3]));
        }
    }
}

// ---- vs[h] = 1 / f, f the power of two that brings vmax[h] (float bits) into [2^13, 2^14);
// vmax reset to zero. One thread per head.
extern "C" __global__ void rf_vs_fin(u32* vmax, u32 heads, float* vs) {
    u32 h = threadIdx.x;
    if (h >= heads) return;
    float f, inv;
    pow2_for(__uint_as_float(vmax[h]), f, inv);
    vs[h] = inv;
    vmax[h] = 0u;
}

// ---- swiglu7 of rows of u (f32, interleaved gate / value pairs, 2 f wide, times rs[r]):
// min(g, 7) sigmoid(1.702 min(g, 7)) (clamp(v, -7, 7) + 1), as f16 rows of fp (f rounded up to
// a multiple of 32; zeros past f) after the power of two of the row (grs[r] = 1 / f). A row that
// is not finite sets *flag. One 256-thread block per row.
__device__ __forceinline__ float rf_swiglu7(float g, float v) {
    g = fminf(g, 7.f);
    v = fminf(fmaxf(v, -7.f), 7.f);
    return g / (1.f + expf(-1.702f * g)) * (v + 1.f);
}
extern "C" __global__ void __launch_bounds__(256) rf_swiglu(const float* u, u32 f, u32 fp, const float* rs, u16* gh, float* grs, u32* flag) {
    __shared__ float red[256];
    u32 r = blockIdx.x, tid = threadIdx.x;
    const float2* row = (const float2*)(u + (u64)r * 2 * f);
    float in = rs[r];
    float m = 0.f;
    for (u32 i = tid; i < f; i += 256) {
        float2 a = row[i];
        m = fmaxf(m, fabsf(rf_swiglu7(a.x * in, a.y * in)));
    }
    m = block_max256(m, red);
    if (!(m <= 3.0e38f)) {
        if (tid == 0) *flag = 1u;
        return;
    }
    float sc, inv;
    pow2_for(m, sc, inv);
    u32* o = (u32*)(gh + (u64)r * fp);
    for (u32 i = tid; 2 * i < fp; i += 256) {
        float a = 0.f, b = 0.f;
        if (2 * i < f) {
            float2 x = row[2 * i];
            a = rf_swiglu7(x.x * in, x.y * in) * sc;
        }
        if (2 * i + 1 < f) {
            float2 x = row[2 * i + 1];
            b = rf_swiglu7(x.x * in, x.y * in) * sc;
        }
        o[i] = pack_h2(a, b);
    }
    if (tid == 0) grs[r] = inv;
}

// ---- h[r][c] += y[r][c] rs[r] (rs null: 1) over rows of n. One 256-thread block per row.
extern "C" __global__ void __launch_bounds__(256) rf_add(float* h, const float* y, const float* rs, u32 n) {
    u32 r = blockIdx.x;
    float in = rs ? rs[r] : 1.f;
    float4* hr = (float4*)(h + (u64)r * n);
    const float4* yr = (const float4*)(y + (u64)r * n);
    for (u32 i = threadIdx.x; i < n / 4; i += 256) {
        float4 a = hr[i], b = yr[i];
        a.x += b.x * in, a.y += b.y * in, a.z += b.z * in, a.w += b.w * in;
        hr[i] = a;
    }
}

// ---- y[r][o] = b[o] + sum_k x[r][k] w[o][k] in f32 (b null: none; x rows ldx apart, y rows ldy
// apart): the embedders and the output heads. A 256-thread block computes 64 rows x 64 outputs
// in 16-wide steps, 4 x 4 per thread.
extern "C" __global__ void __launch_bounds__(256) rf_sgemm(const float* x, u32 ldx, const float* w, const float* b, u32 n_out, u32 n_in, u32 rows, float* y, u32 ldy) {
    __shared__ float xs[16][65];
    __shared__ float ws[16][65];
    u32 tid = threadIdx.x, tr = tid / 16, tc = tid % 16;
    u32 r0 = blockIdx.y * 64, o0 = blockIdx.x * 64;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    for (u32 k0 = 0; k0 < n_in; k0 += 16) {
        for (u32 i = tid; i < 64 * 16; i += 256) {
            u32 rr = i / 16, kk = i % 16;
            u32 gr = r0 + rr, gk = k0 + kk, go = o0 + rr;
            xs[kk][rr] = gr < rows && gk < n_in ? x[(u64)gr * ldx + gk] : 0.f;
            ws[kk][rr] = go < n_out && gk < n_in ? w[(u64)go * n_in + gk] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (u32 kk = 0; kk < 16; kk++) {
            float a[4], c[4];
#pragma unroll
            for (int i = 0; i < 4; i++) a[i] = xs[kk][tr + 16 * i], c[i] = ws[kk][tc + 16 * i];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * c[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        u32 gr = r0 + tr + 16 * i;
        if (gr >= rows) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            u32 go = o0 + tc + 16 * j;
            if (go < n_out) y[(u64)gr * ldy + go] = acc[i][j] + (b ? b[go] : 0.f);
        }
    }
}

// ---- the block window's attention without the score matrix (`flash_body` of
// `minimax_h3/cuda.cu`, its steps unchanged): one block per (query tile, query head). A tile is
// queries q0..q1 of one video block (or of the text rows) and the key ranges r0..r1 of `ranges`
// (pairs, increasing): its neighbourhood's blocks, merged where they touch, then every
// non-video row. Grouped-query: query head h reads key head h / rep. q, k: planes
// [head][n][HD / 2 words]; v: planes [key head][HD][nk / 2 words] scaled by 1 / vs[key head].
// The output, times the row's gate for the head, as f16 rows of hq HD.
struct RfTile {
    u32 q0, q1, r0, r1;
};
struct RfAtt {
    const u32* qh;
    const u32* ql;
    const u32* kh;
    const u32* kl;
    const u32* vh;
    const u32* vl;
    const float* vs;
    const float* gate;
    u16* out;
    const RfTile* tiles;
    const u32* ranges;
    u32 n, nk, hq, rep;
    float scale;
    u32 pad;
};

template <int HD, int NP = 3, int FQ = 64>
__device__ __forceinline__ void rf_body(const RfAtt& p) {
    const u32 HW = HD / 2, QLD = HW + 4;
    const u32 BW = FK * QLD > HD * PLD ? FK * QLD : HD * PLD;
    const int NO = (HD / 8 + 3) / 4;
    extern __shared__ __align__(16) u32 sm[];
    u32* Qh = sm;
    const u32 L2 = NP == 1 ? 0 : 1;
    u32* Ql = Qh + L2 * FQ * QLD;
    u32* Bh = Ql + FQ * QLD;
    u32* Bl = Bh + L2 * BW;
    u32* Ph = Bl + BW;
    u32* Pl = Ph + L2 * FQ * PLD;
    float* rmax = (float*)(Pl + FQ * PLD);
    float* rsum = rmax + 4 * FQ;
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    RfTile tile = p.tiles[blockIdx.x];
    u32 head = blockIdx.y, kvh = head / p.rep;
    u32 q0 = tile.q0, qhi = tile.q1;
    if (q0 >= qhi || tile.r0 >= tile.r1) return;
    u32 nq = min((u32)FQ, qhi - q0);
    static_assert(HD % 32 == 0 && (4 * FQ) % HD == 0, "rf_body: HD");
    constexpr u32 QR = (HW / 4) % 8 == 0 ? 8 : 4;
    u32 tr = tid >> 2, to = (HW / 4) * (tid & 3);
#pragma unroll
    for (u32 i = 0; i < HW / 4; i += QR) {
        u32* qd = Qh + tr * QLD + to + i;
        u32* qe = Ql + tr * QLD + to + i;
        if (tr < nq) {
            u64 at = ((u64)head * p.n + q0 + tr) * HW + to + i;
            if constexpr (QR == 8) {
                put8(qd, p.qh + at);
                if constexpr (NP == 3) put8(qe, p.ql + at);
            } else {
                store4(qd, *(const uint4*)(p.qh + at));
                if constexpr (NP == 3) store4(qe, *(const uint4*)(p.ql + at));
            }
        } else if constexpr (QR == 8) {
            zero8(qd);
            if constexpr (NP == 3) zero8(qe);
        } else {
            store4(qd, make_uint4(0u, 0u, 0u, 0u));
            if constexpr (NP == 3) store4(qe, make_uint4(0u, 0u, 0u, 0u));
        }
    }
    const u32 TPK = 4 * FQ / FK;
    u32 tk = tid / TPK, tko = (HW / TPK) * (tid % TPK);
    const u32 TPR = 4 * FQ / HD;
    u32 vr = tid / TPR, vo = (32 / TPR) * (tid % TPR);
    u32 wm = (warp >> 2) * 32, kw = warp & 3, wn = kw * 16;
    u32 cn = kw * (HD / 4), ntu = NO;
    u32 g = lane >> 2, c4 = lane & 3;
    const float ninf = -__int_as_float(0x7f800000);
    float o[2][NO][4], m[2][2], l[2][2];
#pragma unroll
    for (int a = 0; a < 2; a++) {
#pragma unroll
        for (int b = 0; b < NO; b++)
#pragma unroll
            for (int c = 0; c < 4; c++) o[a][b][c] = 0.f;
        m[a][0] = m[a][1] = ninf;
        l[a][0] = l[a][1] = 0.f;
    }
    u32 half_nk = p.nk / 2;
    const int KN = HW / (4 * TPK), VN = 8 / TPR;
    uint4 kr[2][KN], vq[2][VN];
    auto read_keys = [&](u32 k0) {
#pragma unroll
        for (int i = 0; i < KN; i++) {
            if (k0 + tk < p.n) {
                u64 at = ((u64)kvh * p.n + k0 + tk) * HW + tko + 4 * i;
                kr[0][i] = *(const uint4*)(p.kh + at);
                if constexpr (NP == 3) kr[1][i] = *(const uint4*)(p.kl + at);
            } else {
                kr[0][i] = kr[1][i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    u32 ri = tile.r0;
    u32 klo = p.ranges[2 * ri], khi = p.ranges[2 * ri + 1];
    u32 k0 = klo / FK * FK;
    read_keys(k0);
    while (true) {
#pragma unroll
        for (int i = 0; i < KN; i++) {
            store4(Bh + tk * QLD + tko + 4 * i, kr[0][i]);
            if constexpr (NP == 3) store4(Bl + tk * QLD + tko + 4 * i, kr[1][i]);
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < VN; i++) {
            u32 w0 = k0 / 2 + vo + 4 * i;
            if (w0 < half_nk) {
                u64 at = ((u64)kvh * HD + vr) * half_nk + w0;
                vq[0][i] = *(const uint4*)(p.vh + at);
                if constexpr (NP == 3) vq[1][i] = *(const uint4*)(p.vl + at);
            } else {
                vq[0][i] = vq[1][i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        float s[2][2][4];
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int b = 0; b < 2; b++)
#pragma unroll
                for (int c = 0; c < 4; c++) s[a][b][c] = 0.f;
#pragma unroll
        for (u32 k = 0; k < HW; k += 16) flash_step<2, NP, NP != 1>(s, Qh, Ql, QLD, Bh, Bl, QLD, wm, wn, g, c4, k);
        // The scaled scores (keys outside the range: -inf) and each row's maximum over this
        // warp's keys.
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            float mx[2] = {ninf, ninf};
#pragma unroll
            for (int nt = 0; nt < 2; nt++)
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    u32 kc = k0 + wn + 8 * nt + 2 * c4 + (q & 1);
                    float v = kc >= klo && kc < khi ? s[mt][nt][q] * p.scale : ninf;
                    s[mt][nt][q] = v;
                    mx[q >> 1] = fmaxf(mx[q >> 1], v);
                }
#pragma unroll
            for (int hq = 0; hq < 2; hq++) {
                float v = mx[hq];
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
                if (c4 == 0) rmax[kw * FQ + wm + 16 * mt + g + 8 * hq] = v;
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < VN; i++) {
            store4(Bh + vr * PLD + vo + 4 * i, vq[0][i]);
            if constexpr (NP == 3) store4(Bl + vr * PLD + vo + 4 * i, vq[1][i]);
        }
        float alpha[2][2];
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
#pragma unroll
            for (int hq = 0; hq < 2; hq++) {
                u32 rr = wm + 16 * mt + g + 8 * hq;
                float mn = fmaxf(fmaxf(m[mt][hq], rmax[rr]), fmaxf(rmax[FQ + rr], fmaxf(rmax[2 * FQ + rr], rmax[3 * FQ + rr])));
                // (A row whose keys so far were all outside: no rescale, its sums are zero.)
                alpha[mt][hq] = mn == ninf ? 1.f : flash_exp<NP>(m[mt][hq] - mn);
                m[mt][hq] = mn;
            }
            float sum[2] = {0.f, 0.f};
#pragma unroll
            for (int nt = 0; nt < 2; nt++)
#pragma unroll
                for (int hq = 0; hq < 2; hq++) {
                    float e0 = m[mt][hq] == ninf ? 0.f : flash_exp<NP>(s[mt][nt][2 * hq] - m[mt][hq]);
                    float e1 = m[mt][hq] == ninf ? 0.f : flash_exp<NP>(s[mt][nt][2 * hq + 1] - m[mt][hq]);
                    sum[hq] += e0 + e1;
                    u32 at = (wm + 16 * mt + g + 8 * hq) * PLD + (wn >> 1) + 4 * nt + c4;
                    if constexpr (NP == 1)
                        Ph[at] = pack_h2(e0 * 16384.f, e1 * 16384.f);
                    else
                        split_h2(e0 * 16384.f, e1 * 16384.f, Ph[at], Pl[at]);
                }
#pragma unroll
            for (int hq = 0; hq < 2; hq++) {
                float v = sum[hq];
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                if (c4 == 0) rsum[kw * FQ + wm + 16 * mt + g + 8 * hq] = v;
            }
        }
        __syncthreads();
        // The next step's keys: the next tile of this range, or the first of the next range.
        u32 nk0 = k0 + FK, nlo = klo, nhi = khi, nri = ri;
        if (nk0 >= khi) {
            nri++;
            if (nri < tile.r1) {
                nlo = p.ranges[2 * nri];
                nhi = p.ranges[2 * nri + 1];
                nk0 = nlo / FK * FK;
            }
        }
        bool more = nri < tile.r1;
        if (more) read_keys(nk0);
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
#pragma unroll
            for (int hq = 0; hq < 2; hq++) {
                u32 rr = wm + 16 * mt + g + 8 * hq;
                l[mt][hq] = l[mt][hq] * alpha[mt][hq] + ((rsum[rr] + rsum[FQ + rr]) + (rsum[2 * FQ + rr] + rsum[3 * FQ + rr]));
            }
            if (alpha[mt][0] != 1.f || alpha[mt][1] != 1.f) {
#pragma unroll
                for (int nt = 0; nt < NO; nt++)
#pragma unroll
                    for (int q = 0; q < 4; q++) o[mt][nt][q] *= alpha[mt][q >> 1];
            }
        }
        flash_step<NO, NP>(o, Ph, Pl, PLD, Bh, Bl, PLD, wm, cn, g, c4, 0, ntu);
        flash_step<NO, NP>(o, Ph, Pl, PLD, Bh, Bl, PLD, wm, cn, g, c4, 16, ntu);
        __syncthreads();
        if (!more) break;
        k0 = nk0, klo = nlo, khi = nhi, ri = nri;
    }
    float f = p.vs[kvh] * (1.f / 16384.f);
    u32 ow = p.hq * HD;
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            u32 rr = wm + 16 * mt + g + 8 * hh;
            if (rr >= nq) continue;
            u32 row = q0 + rr;
            float sc = f / l[mt][hh] * p.gate[(u64)row * p.hq + head];
#pragma unroll
            for (int nt = 0; nt < NO; nt++) {
                u32 cc = cn + 8 * nt + 2 * c4;
                *(u32*)(p.out + (u64)row * ow + (u64)head * HD + cc) = pack_h2(o[mt][nt][2 * hh] * sc, o[mt][nt][2 * hh + 1] * sc);
            }
        }
}

// f16 operands in blocks of 128 queries; pairs of halves in blocks of 64.
extern "C" __global__ void __launch_bounds__(512) rf_attn_half(RfAtt p) { rf_body<128, 1, 128>(p); }
extern "C" __global__ void __launch_bounds__(256) rf_attn_split(RfAtt p) { rf_body<128, 3, 64>(p); }

// cp.async of 16 bytes (zeros when !ok) and four 8 x 8 tiles by ldmatrix.
__device__ __forceinline__ void rf_cp16(u32 dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void rf_ldm4(u32* r, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// ---- the block window's attention as FlashAttention-2 lays it out (`m2_fa` of `cuda_magi2.cu`
// over a tile's key ranges): one block of 8 warps per (query tile of at most 128, query head),
// 16 queries a warp, the scores and the softmax in registers, the keys and values of each 64-key
// step double-buffered in shared memory by cp.async (rows swizzled), the value products summed
// per step in float32. The steps walk the tile's ranges (a step that two ranges share is taken
// once for each, its keys masked to the range). f16 operands; the output times the row's gate,
// f16 rows of hq 128. Shared memory: 96 KiB (`RF_FA_SMEM`).
#define RF_FA_SMEM (128 * 256 + 2 * 64 * 256 + 2 * 128 * 64 * 2)
extern "C" __global__ void __launch_bounds__(256) rf_fa(RfAtt p) {
    extern __shared__ __align__(128) u8 fsm[];
    const u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c4 = lane & 3;
    const RfTile tile = p.tiles[blockIdx.x];
    const u32 head = blockIdx.y, kvh = head / p.rep;
    const u32 q0 = tile.q0, qhi = tile.q1;
    if (q0 >= qhi || tile.r0 >= tile.r1) return;
    const u32 sQ = smem_addr(fsm), sK = sQ + 128 * 256, sV = sK + 2 * 64 * 256;
    const u32 HW = 64, hnk = p.nk / 2;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        u32 j = tid + 256 * i, r = j >> 4, c = j & 15;
        u32 q = q0 + r;
        const u32* src = p.qh + ((u64)head * p.n + min(q, p.n - 1)) * HW + 4 * c;
        rf_cp16(sQ + r * 256 + ((c ^ (r & 7)) << 4), src, q < qhi);
    }
    auto load = [&](u32 k0, u32 buf) {
        u32 kb = sK + buf * (64 * 256), vb = sV + buf * (128 * 64 * 2);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            u32 j = tid + 256 * i, r = j >> 4, c = j & 15;
            u32 k = k0 + r;
            const u32* src = p.kh + ((u64)kvh * p.n + min(k, p.n - 1)) * HW + 4 * c;
            rf_cp16(kb + r * 256 + ((c ^ (r & 7)) << 4), src, k < p.n);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            u32 j = tid + 256 * i, r = j >> 3, c = j & 7;
            const u32* src = p.vh + ((u64)kvh * 128 + r) * hnk + k0 / 2 + 4 * c;
            rf_cp16(vb + r * 128 + ((c ^ (r & 7)) << 4), src, true);
        }
    };
    u32 ri = tile.r0, klo = p.ranges[2 * ri], khi = p.ranges[2 * ri + 1];
    u32 k0 = klo / 64 * 64;
    load(k0, 0);
    asm volatile("cp.async.commit_group;");
    const float ninf = -__int_as_float(0x7f800000);
    const float sl2 = p.scale * 1.4426950408889634f;
    float o[16][4], m[2] = {ninf, ninf}, l[2] = {0.f, 0.f};
#pragma unroll
    for (int a = 0; a < 16; a++)
#pragma unroll
        for (int b = 0; b < 4; b++) o[a][b] = 0.f;
    const u32 wq = warp * 16;
    const u32 ar = wq + (lane & 15), ah = lane >> 4;
    const u32 br = 8 * (lane >> 4) + (lane & 7), bh = (lane >> 3) & 1;
    for (u32 it = 0;; it++) {
        const u32 buf = it & 1;
        // The next step: the next 64 keys of this range, or the first of the next range.
        u32 nk0 = k0 + 64, nlo = klo, nhi = khi, nri = ri;
        if (nk0 >= khi) {
            nri++;
            if (nri < tile.r1) {
                nlo = p.ranges[2 * nri];
                nhi = p.ranges[2 * nri + 1];
                nk0 = nlo / 64 * 64;
            }
        }
        const bool more = nri < tile.r1;
        if (more) load(nk0, buf ^ 1);
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
        const u32 kb = sK + buf * (64 * 256), vb = sV + buf * (128 * 64 * 2);
        float s[8][4];
#pragma unroll
        for (int a = 0; a < 8; a++)
#pragma unroll
            for (int b = 0; b < 4; b++) s[a][b] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            u32 af[4];
            u32 pc = 2 * ks + ah;
            rf_ldm4(af, sQ + ar * 256 + ((pc ^ (ar & 7)) << 4));
#pragma unroll
            for (int np = 0; np < 4; np++) {
                u32 r = 16 * np + br, pk = 2 * ks + bh, bf[4];
                rf_ldm4(bf, kb + r * 256 + ((pk ^ (r & 7)) << 4));
                mma16816(s[2 * np], af, bf);
                mma16816(s[2 * np + 1], af, bf + 2);
            }
        }
        const bool edge = k0 < klo || k0 + 64 > khi;
        float mx[2] = {m[0], m[1]};
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                float v = s[nt][q] * sl2;
                if (edge) {
                    u32 kc = k0 + 8 * nt + 2 * c4 + (q & 1);
                    if (kc < klo || kc >= khi) v = ninf;
                }
                s[nt][q] = v;
                mx[q >> 1] = fmaxf(mx[q >> 1], v);
            }
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 1));
            mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 2));
            alpha[h] = exp2f(m[h] - mx[h]);
            m[h] = mx[h];
        }
        u32 pa[4][4];
        float sum[2] = {0.f, 0.f};
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            float e0 = exp2f(s[nt][0] - m[0]), e1 = exp2f(s[nt][1] - m[0]);
            float e2 = exp2f(s[nt][2] - m[1]), e3 = exp2f(s[nt][3] - m[1]);
            sum[0] += e0 + e1;
            sum[1] += e2 + e3;
            pa[nt >> 1][(nt & 1) * 2] = pack_h2(e0 * 16384.f, e1 * 16384.f);
            pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(e2 * 16384.f, e3 * 16384.f);
        }
#pragma unroll
        for (int h = 0; h < 2; h++) l[h] = l[h] * alpha[h] + sum[h];
        float f[16][4];
#pragma unroll
        for (int a = 0; a < 16; a++)
#pragma unroll
            for (int b = 0; b < 4; b++) f[a][b] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ks++)
#pragma unroll
            for (int np = 0; np < 8; np++) {
                u32 r = 16 * np + br, pk = 2 * ks + bh, bf[4];
                rf_ldm4(bf, vb + r * 128 + ((pk ^ (r & 7)) << 4));
                mma16816(f[2 * np], pa[ks], bf);
                mma16816(f[2 * np + 1], pa[ks], bf + 2);
            }
#pragma unroll
        for (int a = 0; a < 16; a++)
#pragma unroll
            for (int b = 0; b < 4; b++) o[a][b] = o[a][b] * alpha[b >> 1] + f[a][b];
        __syncthreads();
        if (!more) break;
        k0 = nk0, klo = nlo, khi = nhi, ri = nri;
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 1);
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 2);
    }
    const float fv = p.vs[kvh] * (1.f / 16384.f);
    const u32 ow = p.hq * 128;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        u32 row = q0 + wq + g + 8 * h;
        if (row >= qhi) continue;
        float sc = fv / l[h] * p.gate[(u64)row * p.hq + head];
        u16* out = p.out + (u64)row * ow + (u64)head * 128 + 2 * c4;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) *(u32*)(out + 8 * nt) = pack_h2(o[nt][2 * h] * sc, o[nt][2 * h + 1] * sc);
    }
}

// ---- `rf_fa` for two query heads of one key head at once (`rf_fa2h`, grouped-query attention
// with an even `rep`): a block of 8 warps per (query tile of at most 128, pair of query heads
// 2 j, 2 j + 1), 32 queries a warp (warps 0..3 the first head's tile, 4..7 the second's), keys
// 32 a step. Each key and value fragment read from shared memory serves two 16-query tiles, and
// a key head's tiles come from L2 once for both query heads. The value products accumulate in
// the outputs on the tensor cores. Shared memory: 96 KiB (`RF_FA2H_SMEM`).
#define RF_FA2H_SMEM (256 * 256 + 2 * 32 * 256 + 2 * 128 * 32 * 2)
extern "C" __global__ void __launch_bounds__(256, 1) rf_fa2h(RfAtt p) {
    extern __shared__ __align__(128) u8 fsm[];
    const u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c4 = lane & 3;
    const RfTile tile = p.tiles[blockIdx.x];
    const u32 h0 = 2 * blockIdx.y, kvh = h0 / p.rep, head = h0 + (warp >> 2);
    const u32 q0 = tile.q0, qhi = tile.q1;
    if (q0 >= qhi || tile.r0 >= tile.r1) return;
    const u32 sQ = smem_addr(fsm), sK = sQ + 256 * 256, sV = sK + 2 * 32 * 256;
    const u32 HW = 64, hnk = p.nk / 2;
    // Query rows 0..127 of head h0, then 128..255 of head h0 + 1.
#pragma unroll
    for (int i = 0; i < 16; i++) {
        u32 j = tid + 256 * i, r = j >> 4, c = j & 15;
        u32 q = q0 + (r & 127), hh = h0 + (r >> 7);
        const u32* src = p.qh + ((u64)hh * p.n + min(q, p.n - 1)) * HW + 4 * c;
        rf_cp16(sQ + r * 256 + ((c ^ (r & 7)) << 4), src, q < qhi);
    }
    auto load = [&](u32 k0, u32 buf) {
        u32 kb = sK + buf * (32 * 256), vb = sV + buf * (128 * 64);
#pragma unroll
        for (int i = 0; i < 2; i++) {
            u32 j = tid + 256 * i, r = j >> 4, c = j & 15;
            u32 k = k0 + r;
            const u32* src = p.kh + ((u64)kvh * p.n + min(k, p.n - 1)) * HW + 4 * c;
            rf_cp16(kb + r * 256 + ((c ^ (r & 7)) << 4), src, k < p.n);
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            u32 j = tid + 256 * i, r = j >> 2, c = j & 3;
            const u32* src = p.vh + ((u64)kvh * 128 + r) * hnk + k0 / 2 + 4 * c;
            rf_cp16(vb + r * 64 + ((c ^ ((r >> 1) & 3)) << 4), src, true);
        }
    };
    u32 ri = tile.r0, klo = p.ranges[2 * ri], khi = p.ranges[2 * ri + 1];
    u32 k0 = klo / 32 * 32;
    load(k0, 0);
    asm volatile("cp.async.commit_group;");
    const float ninf = -__int_as_float(0x7f800000);
    const float sl2 = p.scale * 1.4426950408889634f;
    float o[2][16][4], m[2][2], l[2][2];
#pragma unroll
    for (int t = 0; t < 2; t++) {
#pragma unroll
        for (int a = 0; a < 16; a++)
#pragma unroll
            for (int b = 0; b < 4; b++) o[t][a][b] = 0.f;
        m[t][0] = m[t][1] = ninf;
        l[t][0] = l[t][1] = 0.f;
    }
    const u32 wq = warp * 32;
    const u32 ah = lane >> 4;
    const u32 br = 8 * (lane >> 4) + (lane & 7), bh = (lane >> 3) & 1;
    for (u32 it = 0;; it++) {
        const u32 buf = it & 1;
        u32 nk0 = k0 + 32, nlo = klo, nhi = khi, nri = ri;
        if (nk0 >= khi) {
            nri++;
            if (nri < tile.r1) {
                nlo = p.ranges[2 * nri];
                nhi = p.ranges[2 * nri + 1];
                nk0 = nlo / 32 * 32;
            }
        }
        const bool more = nri < tile.r1;
        if (more) load(nk0, buf ^ 1);
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
        const u32 kb = sK + buf * (32 * 256), vb = sV + buf * (128 * 64);
        float s[2][4][4];
#pragma unroll
        for (int t = 0; t < 2; t++)
#pragma unroll
            for (int a = 0; a < 4; a++)
#pragma unroll
                for (int b = 0; b < 4; b++) s[t][a][b] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            u32 bf[2][4];
#pragma unroll
            for (int np = 0; np < 2; np++) {
                u32 r = 16 * np + br, pk = 2 * ks + bh;
                rf_ldm4(bf[np], kb + r * 256 + ((pk ^ (r & 7)) << 4));
            }
#pragma unroll
            for (int t = 0; t < 2; t++) {
                u32 af[4];
                u32 ar = wq + 16 * t + (lane & 15), pc = 2 * ks + ah;
                rf_ldm4(af, sQ + ar * 256 + ((pc ^ (ar & 7)) << 4));
#pragma unroll
                for (int np = 0; np < 2; np++) {
                    mma16816(s[t][2 * np], af, bf[np]);
                    mma16816(s[t][2 * np + 1], af, bf[np] + 2);
                }
            }
        }
        const bool edge = k0 < klo || k0 + 32 > khi;
        u32 pa[2][2][4];
#pragma unroll
        for (int t = 0; t < 2; t++) {
            float mx[2] = {m[t][0], m[t][1]};
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    float v = s[t][nt][q] * sl2;
                    if (edge) {
                        u32 kc = k0 + 8 * nt + 2 * c4 + (q & 1);
                        if (kc < klo || kc >= khi) v = ninf;
                    }
                    s[t][nt][q] = v;
                    mx[q >> 1] = fmaxf(mx[q >> 1], v);
                }
            float alpha[2];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 1));
                mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 2));
                // (A row whose keys so far were all outside the ranges: nothing to rescale.)
                alpha[h] = mx[h] == ninf ? 1.f : exp2f(m[t][h] - mx[h]);
                m[t][h] = mx[h];
            }
            float sum[2] = {0.f, 0.f};
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                float e0 = m[t][0] == ninf ? 0.f : exp2f(s[t][nt][0] - m[t][0]), e1 = m[t][0] == ninf ? 0.f : exp2f(s[t][nt][1] - m[t][0]);
                float e2 = m[t][1] == ninf ? 0.f : exp2f(s[t][nt][2] - m[t][1]), e3 = m[t][1] == ninf ? 0.f : exp2f(s[t][nt][3] - m[t][1]);
                sum[0] += e0 + e1;
                sum[1] += e2 + e3;
                pa[t][nt >> 1][(nt & 1) * 2] = pack_h2(e0 * 16384.f, e1 * 16384.f);
                pa[t][nt >> 1][(nt & 1) * 2 + 1] = pack_h2(e2 * 16384.f, e3 * 16384.f);
            }
#pragma unroll
            for (int h = 0; h < 2; h++) l[t][h] = l[t][h] * alpha[h] + sum[h];
#pragma unroll
            for (int a = 0; a < 16; a++)
#pragma unroll
                for (int b = 0; b < 4; b++) o[t][a][b] *= alpha[b >> 1];
        }
#pragma unroll
        for (int ks = 0; ks < 2; ks++)
#pragma unroll
            for (int np = 0; np < 8; np++) {
                u32 r = 16 * np + br, pk = 2 * ks + bh, bf[4];
                rf_ldm4(bf, vb + r * 64 + ((pk ^ ((r >> 1) & 3)) << 4));
#pragma unroll
                for (int t = 0; t < 2; t++) {
                    mma16816(o[t][2 * np], pa[t][ks], bf);
                    mma16816(o[t][2 * np + 1], pa[t][ks], bf + 2);
                }
            }
        __syncthreads();
        if (!more) break;
        k0 = nk0, klo = nlo, khi = nhi, ri = nri;
    }
    const float fv = p.vs[kvh] * (1.f / 16384.f);
    const u32 ow = p.hq * 128;
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            float lv = l[t][h];
            lv += __shfl_xor_sync(0xffffffffu, lv, 1);
            lv += __shfl_xor_sync(0xffffffffu, lv, 2);
            u32 row = q0 + ((wq + 16 * t + g + 8 * h) & 127);
            if (row >= qhi) continue;
            float sc = fv / lv * p.gate[(u64)row * p.hq + head];
            u16* out = p.out + (u64)row * ow + (u64)head * 128 + 2 * c4;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) *(u32*)(out + 8 * nt) = pack_h2(o[t][nt][2 * h] * sc, o[t][nt][2 * h + 1] * sc);
        }
}
