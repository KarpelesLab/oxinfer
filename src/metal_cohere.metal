// ---- Cohere Transcribe 2 encoder passes (metal_cohere.rs, crate::gpu::cohere) ----
// Row kernels around the half GEMMs (x_half's scaled half rows: a power-of-two scale per row, its
// inverse in `rs`). Activations are f32 rows of the positions, `rows` of them padded to the GEMM
// tile; rows from `n` on are kept at zero where a kernel writes them. Up to 256 threads per row.
inline float ca_row_scale(float m, thread float& inv) {
    int e = 0;
    if (m > 0.f && isfinite(m)) { frexp(m, e); e = clamp(14 - e, -100, 100); }
    inv = ldexp(1.0f, -e);
    return ldexp(1.0f, e);
}
inline float ca_tg_sum(float v, uint sg, uint lane, uint nt, threadgroup float* red) {
    v = simd_sum(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.f;
    for (uint i = 0; i < nt / 32; i++) s += red[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}
inline float ca_tg_max(float v, uint sg, uint lane, uint nt, threadgroup float* red) {
    v = simd_max(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.f;
    for (uint i = 0; i < nt / 32; i++) s = max(s, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}
inline float ca_amax4(float4 v) { v = abs(v); return max(max(v.x, v.y), max(v.z, v.w)); }
inline float4 ca_silu4(float4 v) { return v / (1.0f + exp(-v)); }

// ---- FastConformer subsampling. Each threadgroup processes a time-frequency
// point with one or two channels per thread (two to eight SIMD groups). Store scaled
// half rows for the pointwise GEMMs, including zeros up to the tile boundary.
inline float ca_sub_scale(float m, device float* rs, uint r, uint c, uint nt, threadgroup float* red) {
    m = simd_max(m);
    if (c % 32 == 0) red[c / 32] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < nt / 32; i++) m = max(m, red[i]);
    float inv, scale = ca_row_scale(m, inv);
    if (c == 0) rs[r] = inv;
    return scale;
}
inline float ca_sub_silu(float v) { return v / (1.f + exp(-v)); }

// Fuse the first 3x3 convolution and the next depthwise convolution. Their
// overlapping windows cost less than materializing 100 MiB of intermediates
// for 32 seconds. Filters are channel last, followed by each filter's bias.
kernel void ca_sub_first(device const float* mel [[buffer(0)]], device const float* w [[buffer(1)]],
                         device half* xh [[buffer(2)]], device float* rs [[buffer(3)]],
                         constant int2& shape [[buffer(4)]],
                         uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint nt [[threads_per_threadgroup]]) {
    const uint ch = shape.y;
    const int valid = shape.x;
    threadgroup float red[8];
    const int t = int(r / 32), f = int(r % 32);
    float row[2], m = 0.f;
    for (uint c = tid, u = 0; c < ch; c += nt, u++) {
        float a = 0.f;
        if (4 * t < valid) {
            float taps[9];
            for (int i = 0; i < 9; i++) taps[i] = w[i * ch + c];
            a = w[19 * ch + c];
            for (int j = 0; j < 9; j++) {
                int ti = 2 * t + j / 3 - 1, fi = 2 * f + j % 3 - 1;
                if (ti < 0 || 2 * ti >= valid || fi < 0 || fi >= 64) continue;
                float v = w[9 * ch + c];
                for (int k = 0; k < 9; k++) {
                    int tm = 2 * ti + k / 3 - 1, fm = 2 * fi + k % 3 - 1;
                    if (tm >= 0 && tm < valid && fm >= 0 && fm < 128) v += mel[tm * 128 + fm] * taps[k];
                }
                a += w[(10 + j) * ch + c] * ca_sub_silu(v);
            }
        }
        row[u] = a;
        m = max(m, abs(a));
    }
    float scale = ca_sub_scale(m, rs, r, tid, nt, red);
    for (uint c = tid, u = 0; c < ch; c += nt, u++) xh[r * ch + c] = half(row[u] * scale);
}

// Bias and activate the first pointwise projection while reading the second
// depthwise convolution's input window. GEMM already undid the row scaling.
kernel void ca_sub_next(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                        device half* xh [[buffer(2)]], device float* rs [[buffer(3)]],
                        constant int2& shape [[buffer(4)]],
                        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint nt [[threads_per_threadgroup]]) {
    const uint ch = shape.y;
    const int len = shape.x;
    threadgroup float red[8];
    const int t = int(r / 16), f = int(r % 16);
    float row[2], m = 0.f;
    for (uint c = tid, u = 0; c < ch; c += nt, u++) {
        float a = 0.f;
        if (2 * t < len) {
            a = w[29 * ch + c];
            for (int j = 0; j < 9; j++) {
                int ti = 2 * t + j / 3 - 1, fi = 2 * f + j % 3 - 1;
                if (ti >= 0 && ti < len && fi >= 0 && fi < 32) {
                    float v = x[(ti * 32 + fi) * ch + c] + w[30 * ch + c];
                    a += w[(20 + j) * ch + c] * ca_sub_silu(v);
                }
            }
        }
        row[u] = a;
        m = max(m, abs(a));
    }
    float scale = ca_sub_scale(m, rs, r, tid, nt, red);
    for (uint c = tid, u = 0; c < ch; c += nt, u++) xh[r * ch + c] = half(row[u] * scale);
}

// Gather all sixteen frequencies for each channel, then write them
// together for the output projection from channel-major rows.
kernel void ca_sub_flat(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                        device half4* xh [[buffer(2)]], device float* rs [[buffer(3)]],
                        constant uint2& shape [[buffer(4)]],
                        uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint nt [[threads_per_threadgroup]]) {
    const uint ch = shape.y;
    const uint n = shape.x;
    threadgroup float red[8];
    float4 row[2][4];
    float m = 0.f;
    for (uint c = tid, u = 0; c < ch; c += nt, u++) {
        for (uint i = 0; i < 4; i++) {
            float4 v = 0.f;
            if (t < n) {
                for (uint j = 0; j < 4; j++) v[j] = x[(t * 16 + 4 * i + j) * ch + c];
                v = ca_silu4(v + w[31 * ch + c]);
            }
            row[u][i] = v;
            m = max(m, ca_amax4(v));
        }
    }
    float s = ca_sub_scale(m, rs, t, tid, nt, red);
    for (uint c = tid, u = 0; c < ch; c += nt, u++) {
        for (uint i = 0; i < 4; i++) xh[(t * ch + c) * 4 + i] = half4(row[u][i] * s);
    }
}

kernel void ca_sub_bias(device float4* x [[buffer(0)]], device const float4* bias [[buffer(1)]],
                        constant uint& d4 [[buffer(2)]], uint t [[threadgroup_position_in_grid]],
                        uint c [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    for (uint i = c; i < d4; i += nt) x[t * d4 + i] += bias[i];
}

// x[r] += scale * (y[r] + b) (with `has_y`), then with `norm` x[r]'s RMSNorm (weight w) into
// scaled half rows (xh, rs) or, with `to_f32`, f32 rows of `out`. Rows from n on: zero outputs.
struct CohRN { uint d; uint n; float scale; float eps; uint has_y; uint norm; uint to_f32; uint _p; };
kernel void ca_res_norm(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                        device const float* b [[buffer(2)]], device const float* w [[buffer(3)]],
                        device half* xh [[buffer(4)]], device float* rs [[buffer(5)]], device float* out [[buffer(6)]],
                        constant CohRN& p [[buffer(7)]],
                        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint nt [[threads_per_threadgroup]]) {
    threadgroup float red[8];
    uint d4 = p.d / 4;
    device float4* xr = (device float4*)(x + (ulong)r * p.d);
    if (r >= p.n) {
        if (p.norm == 0) return;
        if (p.to_f32 != 0) {
            for (uint c = tid; c < d4; c += nt) ((device float4*)(out + (ulong)r * p.d))[c] = float4(0.f);
        } else {
            for (uint c = tid; c < d4; c += nt) ((device half4*)(xh + (ulong)r * p.d))[c] = half4(0.f);
            if (tid == 0) rs[r] = 1.f;
        }
        return;
    }
    float ss = 0.f;
    for (uint c = tid; c < d4; c += nt) {
        float4 v = xr[c];
        if (p.has_y != 0) {
            v += p.scale * (((device const float4*)(y + (ulong)r * p.d))[c] + ((device const float4*)b)[c]);
            xr[c] = v;
        }
        ss += dot(v, v);
    }
    if (p.norm == 0) return;
    float inv = 1.0f / sqrt(ca_tg_sum(ss, sg, lane, nt, red) / float(p.d) + p.eps);
    device const float4* w4 = (device const float4*)w;
    if (p.to_f32 != 0) {
        device float4* o = (device float4*)(out + (ulong)r * p.d);
        for (uint c = tid; c < d4; c += nt) o[c] = xr[c] * inv * w4[c];
        return;
    }
    float mx = 0.f;
    for (uint c = tid; c < d4; c += nt) mx = max(mx, ca_amax4(xr[c] * inv * w4[c]));
    mx = ca_tg_max(mx, sg, lane, nt, red);
    float sinv, s = ca_row_scale(mx, sinv);
    device half4* o = (device half4*)(xh + (ulong)r * p.d);
    for (uint c = tid; c < d4; c += nt) o[c] = half4(xr[c] * inv * w4[c] * s);
    if (tid == 0) rs[r] = sinv;
}

// silu(g + gb) * (u + ub) of rows of n into scaled half rows (the feed-forwards' hidden layer).
struct CohGL { uint n; uint rows_valid; uint _p0; uint _p1; };
kernel void ca_glu_half(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                        device const float* gb [[buffer(2)]], device const float* ub [[buffer(3)]],
                        device half* xh [[buffer(4)]], device float* rs [[buffer(5)]], constant CohGL& p [[buffer(6)]],
                        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint nt [[threads_per_threadgroup]]) {
    threadgroup float red[8];
    uint n4 = p.n / 4;
    device half4* o = (device half4*)(xh + (ulong)r * p.n);
    if (r >= p.rows_valid) {
        for (uint c = tid; c < n4; c += nt) o[c] = half4(0.f);
        if (tid == 0) rs[r] = 1.f;
        return;
    }
    device const float4* g4 = (device const float4*)(g + (ulong)r * p.n);
    device const float4* u4 = (device const float4*)(u + (ulong)r * p.n);
    device const float4* gb4 = (device const float4*)gb;
    device const float4* ub4 = (device const float4*)ub;
    float mx = 0.f;
    for (uint c = tid; c < n4; c += nt) mx = max(mx, ca_amax4(ca_silu4(g4[c] + gb4[c]) * (u4[c] + ub4[c])));
    mx = ca_tg_max(mx, sg, lane, nt, red);
    float inv, s = ca_row_scale(mx, inv);
    for (uint c = tid; c < n4; c += nt) o[c] = half4(ca_silu4(g4[c] + gb4[c]) * (u4[c] + ub4[c]) * s);
    if (tid == 0) rs[r] = inv;
}

// Threadgroup (row, head, j): j = 0 the query (+ bias, RMSNorm of the head, rotate-half RoPE,
// times `scale`), 1 the key (the same without the scale), 2 the value (+ bias), in place.
// cos / sin: `[n][hd / 2]` of the rows' positions. Up to hd threads per head.
struct CohQK { uint d; uint hd; uint n; float eps; float scale; uint has_bias; uint _p0; uint _p1; };
kernel void ca_qk(device float* q [[buffer(0)]], device float* k [[buffer(1)]], device float* v [[buffer(2)]],
                  device const float* qb [[buffer(3)]], device const float* kb [[buffer(4)]], device const float* vb [[buffer(5)]],
                  device const float* qn [[buffer(6)]], device const float* kn [[buffer(7)]],
                  device const float* cs [[buffer(8)]], device const float* sn [[buffer(9)]], constant CohQK& p [[buffer(10)]],
                  uint3 g [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                  uint3 size [[threads_per_threadgroup]]) {
    const uint nt = size.x;
    threadgroup float red[8];
    threadgroup float hv[256];
    uint r = g.x, h = g.y, j = g.z;
    if (r >= p.n) return;
    device float* m = j == 0 ? q : (j == 1 ? k : v);
    device const float* bias = j == 0 ? qb : (j == 1 ? kb : vb);
    ulong at = (ulong)r * p.d + h * p.hd;
    float ss = 0.f;
    for (uint c = i; c < p.hd; c += nt) {
        float x = m[at + c];
        if (p.has_bias != 0) x += bias[h * p.hd + c];
        if (j == 2) m[at + c] = x;
        else {
            hv[c] = x;
            ss += x * x;
        }
    }
    if (j == 2) return;
    // The reduction's barrier publishes both rotary partners, even if a
    // single lane had to handle two columns on a smaller device.
    float inv = 1.0f / sqrt(ca_tg_sum(ss, sg, lane, nt, red) / float(p.hd) + p.eps);
    device const float* norm = j == 0 ? qn : kn;
    uint half_d = p.hd / 2;
    for (uint c = i; c < p.hd; c += nt) {
        uint t = c < half_d ? c : c - half_d;
        uint other = c < half_d ? t + half_d : t;
        float co = cs[(ulong)r * half_d + t], sv = sn[(ulong)r * half_d + t];
        float a = hv[c] * inv * norm[c], b = hv[other] * inv * norm[other];
        float out = c < half_d ? a * co - b * sv : a * co + b * sv;
        m[at + c] = j == 0 ? out * p.scale : out;
    }
}

// Unmasked attention over the n positions, f32. A threadgroup takes CA_QPS query rows of a head
// (grid: query blocks, heads); its 4 SIMD-groups split the keys (blocks of 32, every fourth one
// each), then their partial softmax states are merged. In a SIMD-group the lanes take 32 keys at
// a time (each key row read once for the CA_QPS queries), then each query's online softmax and
// the 32 values' weighted sum, a lane owning dims lane, lane + 32, ... (hd <= 256, a multiple of
// 32). q is already scaled.
#define CA_QPS 4
struct CohAT { uint n; uint d; uint hd; uint _p; };
// (ND = hd / 32 a compile-time constant: the per-lane accumulators indexed by runtime bounds
// went to stack memory, 25x slower.) Right-size the threadgroup arrays as well:
// the released 160-wide heads need 12.5 KiB for qs and part together, versus
// 20 KiB with padding to the widest supported head.
template <uint ND>
inline void ca_attn_body(device const float* q, device const float* k, device const float* v, device float* o,
                         constant CohAT& p, uint2 g, uint sg, uint lane, uint tid,
                         threadgroup float4 (*qs)[8 * ND],
                         threadgroup float (*ml)[CA_QPS][2], threadgroup float (*part)[CA_QPS][32 * ND]) {
    uint row0 = g.x * CA_QPS, h = g.y;
    constexpr uint hd4 = ND * 8, nd = ND;
    for (uint t = tid; t < CA_QPS * hd4; t += 128) {
        uint i = t / hd4, c = t % hd4;
        qs[i][c] = ((device const float4*)(q + (ulong)min(row0 + i, p.n - 1) * p.d + h * p.hd))[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m[CA_QPS], l[CA_QPS], acc[CA_QPS][ND];
    for (uint i = 0; i < CA_QPS; i++) {
        m[i] = -INFINITY;
        l[i] = 0.f;
        for (uint c = 0; c < ND; c++) acc[i][c] = 0.f;
    }
    for (uint kb = sg * 32; kb < p.n; kb += 128) {
        uint j = kb + lane;
        float4 a[CA_QPS];
        for (uint i = 0; i < CA_QPS; i++) a[i] = float4(0.f);
        if (j < p.n) {
            device const float4* kr = (device const float4*)(k + (ulong)j * p.d + h * p.hd);
            for (uint c = 0; c < hd4; c++) {
                float4 kv = kr[c];
                for (uint i = 0; i < CA_QPS; i++) a[i] = fma(qs[i][c], kv, a[i]);
            }
        }
        float pr[CA_QPS];
        for (uint i = 0; i < CA_QPS; i++) {
            float s = j < p.n ? a[i].x + a[i].y + a[i].z + a[i].w : -INFINITY;
            float mn = max(m[i], simd_max(s));
            float corr = exp(m[i] - mn);
            pr[i] = j < p.n ? exp(s - mn) : 0.f;
            l[i] = l[i] * corr + simd_sum(pr[i]);
            for (uint c = 0; c < nd; c++) acc[i][c] *= corr;
            m[i] = mn;
        }
        uint cnt = min(32u, p.n - kb);
        for (uint jj = 0; jj < cnt; jj++) {
            device const float* vr = v + (ulong)(kb + jj) * p.d + h * p.hd + lane;
            float pj[CA_QPS];
            for (uint i = 0; i < CA_QPS; i++) pj[i] = simd_shuffle(pr[i], jj);
            for (uint c = 0; c < nd; c++) {
                float vv = vr[32 * c];
                for (uint i = 0; i < CA_QPS; i++) acc[i][c] = fma(pj[i], vv, acc[i][c]);
            }
        }
    }
    // Merge the 4 SIMD-groups' states (a SIMD-group without keys has m = -inf, l = 0).
    for (uint i = 0; i < CA_QPS; i++) {
        if (lane == 0) { ml[sg][i][0] = m[i]; ml[sg][i][1] = l[i]; }
        for (uint c = 0; c < nd; c++) part[sg][i][lane + 32 * c] = acc[i][c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // SIMD-group i writes query i.
    for (uint i = sg; i < CA_QPS; i += 4) {
        if (row0 + i >= p.n) continue;
        float mx = max(max(ml[0][i][0], ml[1][i][0]), max(ml[2][i][0], ml[3][i][0]));
        float w[4], lt = 0.f;
        for (uint s = 0; s < 4; s++) {
            w[s] = ml[s][i][1] > 0.f ? exp(ml[s][i][0] - mx) : 0.f;
            lt += w[s] * ml[s][i][1];
        }
        float il = 1.0f / lt;
        device float* orow = o + (ulong)(row0 + i) * p.d + h * p.hd;
        for (uint c = lane; c < 32 * ND; c += 32) {
            float a = 0.f;
            for (uint s = 0; s < 4; s++) a += w[s] * part[s][i][c];
            orow[c] = a * il;
        }
    }
}

#define CA_ATTN(ND) \
kernel void ca_attn_##ND(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]], \
                         device float* o [[buffer(3)]], constant CohAT& p [[buffer(4)]], \
                         uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                         uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float4 qs[CA_QPS][8 * ND]; \
    threadgroup float ml[4][CA_QPS][2]; \
    threadgroup float part[4][CA_QPS][32 * ND]; \
    ca_attn_body<ND>(q, k, v, o, p, g, sg, lane, tid, qs, ml, part); }
CA_ATTN(2) CA_ATTN(4) CA_ATTN(5) CA_ATTN(8)

// The convolution module's middle: GLU of the pointwise output a (`[rows][2 d]` + b1: a * sigmoid
// of the second half), the depthwise convolution over time (kernel kc, "same" padding, positions
// from n on and before 0 zero; weights `[d][kc]`, bias dwb), the batch norm (scale, shift), SiLU,
// into scaled half rows. d <= 2048.
struct CohCV { uint d; uint n; uint kc; uint has_dwb; };
kernel void ca_conv_half(device const float* a [[buffer(0)]], device const float* b1 [[buffer(1)]],
                         device const float* dw [[buffer(2)]], device const float* dwb [[buffer(3)]],
                         device const float* bns [[buffer(4)]], device const float* bnh [[buffer(5)]],
                         device half* xh [[buffer(6)]], device float* rs [[buffer(7)]], constant CohCV& p [[buffer(8)]],
                         uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint nt [[threads_per_threadgroup]]) {
    threadgroup float red[8];
    threadgroup float row[2048];
    device half* o = xh + (ulong)r * p.d;
    if (r >= p.n) {
        for (uint c = tid; c < p.d; c += nt) o[c] = half(0.f);
        if (tid == 0) rs[r] = 1.f;
        return;
    }
    int pad = int(p.kc - 1) / 2;
    float mx = 0.f;
    for (uint c = tid; c < p.d; c += nt) {
        float s = p.has_dwb != 0 ? dwb[c] : 0.f;
        float ba = b1[c], bg = b1[p.d + c];
        for (uint j = 0; j < p.kc; j++) {
            int src = int(r) + int(j) - pad;
            if (src < 0 || src >= int(p.n)) continue;
            device const float* ar = a + (ulong)src * 2 * p.d;
            float gv = (ar[c] + ba) / (1.0f + exp(-(ar[p.d + c] + bg)));
            s += dw[c * p.kc + j] * gv;
        }
        float y = s * bns[c] + bnh[c];
        y = y / (1.0f + exp(-y));
        row[c] = y;
        mx = max(mx, abs(y));
    }
    mx = ca_tg_max(mx, sg, lane, nt, red);
    float inv, sc = ca_row_scale(mx, inv);
    for (uint c = tid; c < p.d; c += nt) o[c] = half(row[c] * sc);
    if (tid == 0) rs[r] = inv;
}

// dst = src (n floats; taps of the block outputs).
kernel void ca_copy(device const float4* src [[buffer(0)]], device float4* dst [[buffer(1)]], constant uint& n4 [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < n4) dst[i] = src[i];
}

// ---- Decoder steps (`MetalCohereDec` in metal_cohere.rs): rows of several sequences, one token
// each. Row t's (slot, position, cross-attention row offset, cross-attention length) in `meta`.
// The self-attention caches: per layer, per slot, `max_len` rows of `nkv * hd`; the cross ones:
// per layer, every slot's rows one after the other (`sum_n` rows of `nh * hd`).

#define CD_MAXK 4096
struct CDA { uint nh; uint nkv; uint hd; uint max_len; uint slots; uint layer; uint sum_n; float eps; float scale; };

// One group per query head and active chunk. Keep this step's query and key in the group,
// including the RMSNorm and rotary transforms. All query heads sharing a key compute the
// same row. Only the first one writes it to the cache and no group reads it until next step.
template <bool CROSS>
inline void cd_attn(device const float* q, device float* kc, device float* vc, device float* out,
                    device const uint4* meta, constant CDA& p, device const float* qn, device const float* kn,
                    device const float* cs, device const float* k, device const float* v,
                    uint2 tg, uint i, uint sg, uint lane, threadgroup float* sc, threadgroup float4* qv,
                    threadgroup float4* kv, threadgroup float* red) {
    const uint h = tg.x, t = tg.y, hd = p.hd, nt = hd, kvd = p.nkv * hd, nsg = hd / 32;
    const uint4 m = meta[t];
    const uint kh = h / (p.nh / p.nkv);
    ulong base = CROSS ? ((ulong)p.layer * p.sum_n + m.z) * kvd : (ulong)(p.layer * p.slots + m.x) * p.max_len * kvd;
    device float* K = kc + base + kh * hd;
    device float* V = vc + base + kh * hd;
    const uint past = CROSS ? m.w : m.y;
    const uint len = CROSS ? past : past + 1;
    const ulong qi = ((ulong)t * p.nh + h) * hd + i;
    const ulong ki = (ulong)t * kvd + kh * hd + i;
    float query = q[qi], key = CROSS ? 0.f : k[ki];
    float qss = simd_sum(query * query);
    if (lane == 0) red[sg] = qss;
    if (!CROSS) {
        float kss = simd_sum(key * key);
        if (lane == 0) red[8 + sg] = kss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float qs = 0.f, ks = 0.f;
    for (uint j = 0; j < nsg; j++) {
        qs += red[j];
        if (!CROSS) ks += red[8 + j];
    }
    query *= powr(qs / float(hd) + p.eps, -0.5f) * qn[i];
    threadgroup float* qr = (threadgroup float*)qv;
    threadgroup float* kr = (threadgroup float*)kv;
    float val = 0.f;
    if (!CROSS) {
        key *= powr(ks / float(hd) + p.eps, -0.5f) * kn[i];
        qr[i] = query;
        kr[i] = key;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint hr = hd / 2, f = i % hr;
        float c = cs[(ulong)t * hd + f], sn = cs[(ulong)t * hd + hr + f];
        query = i < hr ? qr[i] * c - qr[i + hr] * sn : qr[i] * c + qr[i - hr] * sn;
        key = i < hr ? kr[i] * c - kr[i + hr] * sn : kr[i] * c + kr[i - hr] * sn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kr[i] = key;
        val = v[ki];
        if (h % (p.nh / p.nkv) == 0) {
            K[(ulong)past * kvd + i] = key;
            V[(ulong)past * kvd + i] = val;
        }
    }
    qr[i] = query * p.scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -INFINITY;
    for (uint j = i; j < len; j += nt) {
        float s = 0.f;
        if (!CROSS && j == past) {
            #pragma unroll 16
            for (uint d4 = 0; d4 < hd / 4; d4++) s += dot(kv[d4], qv[d4]);
        } else {
            device const float4* row = (device const float4*)(K + (ulong)j * kvd);
            #pragma unroll 16
            for (uint d4 = 0; d4 < hd / 4; d4++) s += dot(row[d4], qv[d4]);
        }
        sc[j] = s;
        mx = max(mx, s);
    }
    mx = simd_max(mx);
    if (lane == 0) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red[0];
    for (uint j = 1; j < nsg; j++) mx = max(mx, red[j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.f;
    for (uint j = i; j < len; j += nt) {
        float e = exp(sc[j] - mx);
        sc[j] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (lane == 0) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.f;
    for (uint j = 0; j < nsg; j++) sum += red[j];
    const float inv = 1.0f / sum;

    // Keep the weighted sum in key order, ending with the current value on a self step.
    float a = 0.f;
    #pragma unroll 16
    for (uint j = 0; j < past; j++) a += sc[j] * V[(ulong)j * kvd + i];
    if (!CROSS) a += sc[past] * val;
    out[qi] = a * inv;
}

kernel void cd_self(device const float* q [[buffer(0)]], device float* kc [[buffer(1)]], device float* vc [[buffer(2)]],
                    device float* out [[buffer(3)]], device const uint4* meta [[buffer(4)]], constant CDA& p [[buffer(5)]],
                    device const float* qn [[buffer(6)]], device const float* kn [[buffer(7)]], device const float* cs [[buffer(8)]],
                    device const float* k [[buffer(9)]], device const float* v [[buffer(10)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sc[CD_MAXK], red[16];
    threadgroup float4 qv[64], kv[64];
    cd_attn<false>(q, kc, vc, out, meta, p, qn, kn, cs, k, v, tg, i, sg, lane, sc, qv, kv, red);
}

kernel void cd_cross(device const float* q [[buffer(0)]], device float* kc [[buffer(1)]], device float* vc [[buffer(2)]],
                     device float* out [[buffer(3)]], device const uint4* meta [[buffer(4)]], constant CDA& p [[buffer(5)]],
                     device const float* qn [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sc[CD_MAXK], red[8];
    threadgroup float4 qv[64];
    cd_attn<true>(q, kc, vc, out, meta, p, qn, nullptr, nullptr, nullptr, nullptr, tg, i, sg, lane, sc, qv, nullptr, red);
}
