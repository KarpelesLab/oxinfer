// Whole UNet passes on SIMD-group matrices (Apple GPUs before M5). Reuses the
// padded layouts, normalization, scaling and output indexing of metal_unet.metal.
// One 64 x 64 tile per threadgroup, four 32 x 32 products. Each lane owns two
// tokens of one output in each 8 x 8 submatrix.
inline uint us_row(uint lane) { return 4 * (lane / 16) + (lane % 8) / 2; }
inline uint us_col(uint lane) { return 4 * ((lane / 8) % 2) + 2 * (lane % 2); }

template <bool GATE>
inline void us_product(device const ushort* w, device const half* x, constant UG& p, uint o0, uint t0,
                       uint lane, thread simdgroup_float8x8* c) {
#pragma unroll
    for (int j = 0; j < 16; ++j) c[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (uint tap = 0; tap < p.taps; ++tap) {
        device const half* a = x + (ulong)(int(t0) + p.off[tap]) * p.cin;
        for (uint k = 0; k < p.cin; k += 8) {
            simdgroup_half8x8 b[4], v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint o = o0 + us_row(lane) + (GATE ? (i % 2) * 8 + (i / 2) * p.n_out : i * 8);
                device const ushort* wp = w + (ulong)o * p.ldw + tap * p.cin + k + us_col(lane);
                half2 h = half2(as_type<float2>(uint2(ushort2(*(device const packed_ushort2*)wp)) << 16));
                b[i].thread_elements()[0] = h.x;
                b[i].thread_elements()[1] = h.y;
                simdgroup_load(v[i], a + (ulong)i * 8 * p.cin + k, p.cin, ulong2(0, 0), true);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(c[4*i+j], b[i], v[j], c[4*i+j]);
        }
    }
}

kernel void un_sg_gemm(device const ushort* w [[buffer(0)]], device const half* x [[buffer(1)]], device float* y [[buffer(2)]],
                       device const float* bias [[buffer(3)]], constant UG& p [[buffer(4)]], device const float* addb [[buffer(5)]],
                       device const uint* amax [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint o0 = (tg % p.nct) * 64 + (sg % 2) * 32, t0 = p.r0 + (tg / p.nct) * 64 + (sg / 2) * 32;
    if (o0 >= p.n_out || t0 >= p.r_end) return;
    simdgroup_float8x8 c[16];
    us_product<false>(w, x, p, o0, t0, lane, c);
    float inv = p.scaled ? 1.0f / un_scale(amax[0]) : 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint o = o0 + us_row(lane) + i * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint r = t0 + us_col(lane) + (j / 2) * 8 + j % 2;
            if (o < p.n_out && r < p.r_end)
                un_store(p, o, r, c[4*i+j/2].thread_elements()[j%2] * inv, y, bias, addb);
        }
    }
}

// Q/K/V projections share the input, with separate weights, biases and destinations.
// p._p selects half output. A nonzero padded width requests a residual in padded layout.
kernel void un_sg_lean(device const ushort* w [[buffer(0)]], device const half* x [[buffer(1)]], device void* y [[buffer(2)]],
                       device const float* bias [[buffer(3)]], constant UG& p [[buffer(4)]], device const float* addb [[buffer(5)]],
                       device const ushort* w1 [[buffer(8)]], device const ushort* w2 [[buffer(9)]], device void* y1 [[buffer(10)]],
                       device void* y2 [[buffer(11)]], device const float* b1 [[buffer(12)]], device const float* b2 [[buffer(13)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint o0 = (tg.x % p.nct) * 64 + (sg % 2) * 32, t0 = (tg.x / p.nct) * 64 + (sg / 2) * 32;
    if (o0 >= p.n_out || t0 >= p.r_end) return;
    if (tg.y == 1) { w = w1; y = y1; bias = b1; }
    if (tg.y == 2) { w = w2; y = y2; bias = b2; }
    simdgroup_float8x8 c[16];
    us_product<false>(w, x, p, o0, t0, lane, c);
    uint dst = t0;
    if (p.g.w) {
        uint n = p.g.h * p.g.w, b = t0 / n, pix = t0 - n * b;
        dst = un_prow(p.g, b, pix / p.g.w, pix % p.g.w);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint o = o0 + us_row(lane) + i * 8;
        if (o >= p.n_out) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint r = us_col(lane) + (j / 2) * 8 + j % 2;
            if (t0 + r >= p.r_end) continue;
            ulong off = (ulong)(dst + r) * p.ldy + o;
            float v = c[4*i+j/2].thread_elements()[j%2];
            if (p.add) v += addb[off];
            if (p.has_bias) v += bias[o];
            if (p._p) ((device half*)y)[off] = half(v);
            else ((device float*)y)[off] = v;
        }
    }
}

// Each SIMD-group owns 16 values and their 16 gates, fused before writing.
kernel void un_gemm_geglu(device const ushort* w [[buffer(0)]], device const half* x [[buffer(1)]], device half* y [[buffer(2)]],
                          device const float* bias [[buffer(3)]], constant UG& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint o0 = tg.x * 32 + (sg % 2) * 16, t0 = tg.y * 64 + (sg / 2) * 32;
    if (o0 >= p.n_out || t0 >= p.r_end) return;
    simdgroup_float8x8 c[16];
    us_product<true>(w, x, p, o0, t0, lane, c);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint o = o0 + us_row(lane) + i * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint r = t0 + us_col(lane) + (j / 2) * 8 + j % 2;
            if (r >= p.r_end) continue;
            float v = c[4*i+j/2].thread_elements()[j%2];
            float g = c[8+4*i+j/2].thread_elements()[j%2];
            if (p.has_bias) { v += bias[o]; g += bias[p.n_out + o]; }
            y[(ulong)r * p.ldy + o] = half(v * (0.5f * g * (1.0f + un_erf(g * M_SQRT1_2_F))));
        }
    }
}

// One SIMD-group owns eight queries and streams 16 keys at a time. Four lanes
// cover one row of each score matrix (lanes differing by bits 0 and 3). Keep
// its softmax and weighted output in registers. As on the matrix units, scale
// the probabilities before converting to half and divide out the scale last.
template <int D, int DV>
inline void us_flash(device const half* q, device const half* k, device const half* v, device half* out,
                     constant UFA& p, uint3 tg, uint sg, uint lane) {
    uint ld = p.heads * D;
    uint h = tg.y / (D / DV), vc = (tg.y % (D / DV)) * DV;
    uint q0 = tg.x * 32 + sg * 8;
    if (q0 >= p.tq) return;
    q += (ulong)(p.qs * tg.z + q0) * ld + h * D;
    k += (ulong)(p.ks * tg.z) * ld + h * D;
    v += (ulong)(p.ks * tg.z) * ld + h * D + vc;
    simdgroup_float8x8 acc[DV / 8];
#pragma unroll
    for (int j = 0; j < DV / 8; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    float m = -INFINITY, z = 0.f;
    for (uint kb = 0; kb < p.tk; kb += 16) {
        simdgroup_float8x8 score[2] = {make_filled_simdgroup_matrix<float, 8, 8>(0.f), make_filled_simdgroup_matrix<float, 8, 8>(0.f)};
        for (uint d = 0; d < D; d += 8) {
            simdgroup_half8x8 qa, kt;
            simdgroup_load(qa, q + d, ld);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                simdgroup_load(kt, k + (ulong)(kb + 8*i) * ld + d, ld, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(score[i], qa, kt, score[i]);
            }
        }
        float bm = -INFINITY, s[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint key = kb + (i/2)*8 + us_col(lane) + i%2;
            s[i] = key < p.tk ? score[i/2].thread_elements()[i%2] * (p.scale * M_LOG2E_F) : -INFINITY;
            bm = max(bm, s[i]);
        }
        bm = max(bm, simd_shuffle_xor(bm, 1));
        bm = max(bm, simd_shuffle_xor(bm, 8));
        float mn = bm > m + UN_LAZY ? bm : m;
        float alpha = exp2(m - mn), sum = 0.f;
        simdgroup_half8x8 prob[2];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float e = exp2(s[i] - mn);
            prob[i/2].thread_elements()[i%2] = half(e * UN_PSCALE);
            sum += e;
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        z = z * alpha + sum;
        m = mn;
#pragma unroll
        for (int j = 0; j < DV / 8; ++j) {
            acc[j].thread_elements()[0] *= alpha;
            acc[j].thread_elements()[1] *= alpha;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                simdgroup_half8x8 vt;
                simdgroup_load(vt, v + (ulong)(kb + i*8) * ld + j*8, ld);
                if (kb + i*8 + us_row(lane) >= p.tk) {
                    vt.thread_elements()[0] = 0.h;
                    vt.thread_elements()[1] = 0.h;
                }
                simdgroup_multiply_accumulate(acc[j], prob[i], vt, acc[j]);
            }
        }
    }
    uint row = q0 + us_row(lane);
    if (row >= p.tq) return;
    float inv = 1.f / (z * UN_PSCALE);
#pragma unroll
    for (int i = 0; i < DV / 4; ++i) {
        uint d = vc + (i/2)*8 + us_col(lane) + i%2;
        if (d < p.dh) out[(ulong)(p.qs * tg.z + row) * p.o_ld + h * p.dh + d] = half(acc[i/2].thread_elements()[i%2] * inv);
    }
}
#define UN_SG_FLASH(D, DV) \
kernel void un_flash##D(device const half* q [[buffer(0)]], device const half* k [[buffer(1)]], device const half* v [[buffer(2)]], \
                        device half* o [[buffer(3)]], constant UFA& p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    us_flash<D, DV>(q, k, v, o, p, tg, sg, lane); }
UN_SG_FLASH(48, 48) UN_SG_FLASH(64, 64) UN_SG_FLASH(80, 80) UN_SG_FLASH(96, 96)
UN_SG_FLASH(128, 128) UN_SG_FLASH(160, 160) UN_SG_FLASH(512, 128)
