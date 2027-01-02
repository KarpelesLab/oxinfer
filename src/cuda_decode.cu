// Single-token decode kernels (`cuda_decode.rs`), compiled with CUDA_COMMON. Ports of the Metal
// decode kernels (`metal_decode.metal`): same arithmetic per op, warps for SIMD-groups.
// `sp` points at the step's parameters on the device: sp[0] = the token's position.

// Build the common graph kernels once, then only the attention kernels
// for the head widths a model uses. Attention and its output reduction
// share the KV row layout and split rule.

__device__ __forceinline__ float dsig(float v) { return 1.0f / (1.0f + expf(-v)); }
// GELU (tanh form) as a g sigmoid(2 t), which is 0.5 g (1 + tanh t) without its cancellation for
// negative g, and without tanhf, which `--use_fast_math` makes the hardware's approximation
// (about 5e-4): the CPU's form (`kernels::gelu_tanh`). With 0.5 g (1 + tanhf t), the keys and
// values of Gemma 4 26B-A4B's steps were 6e-6 of their largest from the CPU's after one layer
// (9e-7 with this form, the CPU's 6e-7) and a distribution up to 0.5 in KL (docs/gemma-4-26b.md).
__device__ __forceinline__ float dgelu(float a) {
    float t = 0.7978845608f * (a + 0.044715f * a * a * a);
    return a / (1.0f + expf(-2.0f * t));
}
// tanh to a few 1e-7 (tanhf under `--use_fast_math` is the hardware's approximation).
__device__ __forceinline__ float dtanh(float x) {
    float a = fabsf(x);
    if (a < 0.02f) return x * (1.f - x * x * (1.f / 3.f));
    float e = expf(-2.f * a);
    return copysignf((1.f - e) / (1.f + e), x);
}
// Sum over the block (every thread calls it; blockDim a multiple of 32, at most 1024).
__device__ __forceinline__ float dblock_sum(float v, float* red) {
    v = warp_sum(v);
    unsigned int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float t = 0.f;
    for (unsigned int i = 0; i < nw; i++) t += red[i];
    return t;
}

#if !ATTN_WIDTH
// ---- Matrix-vector products. Weight formats: 0 bf16, 1 Q8 (f32 scale per 32), 2 Q4 (f16 scale per
// 32, value (q - 8) * d), 3 affine Q4 (plus a bf16 offset per group of gk blocks), 4 f32. A row is
// read in 16-byte chunks (8, 16 or 32 values; f32: 32 bytes, 8 values); rows are 16-byte aligned
// (n_in % 32 == 0), bf16 ones 8-byte aligned at least. Every kernel sums a chunk with `WC::dot` and adds the chunks of a lane in order
// with explicit roundings, so the single- and multi-token kernels give the same bits.
struct DW { const unsigned char* q; const unsigned char* s; const unsigned short* o; unsigned int gpr; unsigned int gk; };

__device__ __forceinline__ void x8(const float* x, unsigned int i, float* v) {
    if ((((size_t)(x + i)) & 15) == 0) {
        float4 a = *(const float4*)(x + i), b = *(const float4*)(x + i + 4);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
        for (int j = 0; j < 8; j++) v[j] = x[i + j];
    }
}
__device__ __forceinline__ float bfl(unsigned int u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bfh(unsigned int u) { return __uint_as_float(u & 0xffff0000u); }

// Values per chunk of a format.
template <int F> struct CH { static constexpr unsigned int N = F == 0 || F == 4 ? 8 : (F == 1 ? 16 : 32); };

// One chunk of one row, loaded (and for Q4 unpacked) once, dotted with any number of x chunks.
template <int F> struct WC;
template <> struct WC<0> {
    uint4 u;
    // (A matrix 8 bytes off 16, a streamed safetensors file's read in place where its header
    // leaves the data so: the same 16 bytes as two 8-byte loads. Every row of a matrix lies as
    // its start, n_in % 32 == 0, so a warp takes one side.)
    __device__ __forceinline__ void load(DW w, unsigned int row, unsigned int c, unsigned int n_in) {
        const unsigned char* p = w.q + (size_t)row * n_in * 2 + (size_t)c * 16;
        if ((((size_t)w.q) & 15) == 0) {
            u = *(const uint4*)p;
        } else {
            uint2 a = ((const uint2*)p)[0], b = ((const uint2*)p)[1];
            u = make_uint4(a.x, a.y, b.x, b.y);
        }
    }
    __device__ __forceinline__ float dot(const float* v) const {
        return bfl(u.x) * v[0] + bfh(u.x) * v[1] + bfl(u.y) * v[2] + bfh(u.y) * v[3] + bfl(u.z) * v[4] + bfh(u.z) * v[5] +
               bfl(u.w) * v[6] + bfh(u.w) * v[7];
    }
};
template <> struct WC<4> {
    float4 a, b;
    __device__ __forceinline__ void load(DW w, unsigned int row, unsigned int c, unsigned int n_in) {
        const float4* p = (const float4*)(w.q + (size_t)row * n_in * 4);
        a = p[2 * c];
        b = p[2 * c + 1];
    }
    __device__ __forceinline__ float dot(const float* v) const {
        return a.x * v[0] + a.y * v[1] + a.z * v[2] + a.w * v[3] + b.x * v[4] + b.y * v[5] + b.z * v[6] + b.w * v[7];
    }
};
template <> struct WC<1> {
    uint4 u;
    float d;
    __device__ __forceinline__ void load(DW w, unsigned int row, unsigned int c, unsigned int n_in) {
        u = ((const uint4*)(w.q + (size_t)row * n_in))[c];
        d = ((const float*)w.s)[(size_t)row * (n_in / 32) + c / 2];
    }
    __device__ __forceinline__ float dot(const float* v) const {
        unsigned int ws[4] = { u.x, u.y, u.z, u.w };
        float s = 0.f;
        for (int k = 0; k < 4; k++) {
            unsigned int q = ws[k];
            s += (float)(signed char)(q & 255) * v[4 * k] + (float)(signed char)((q >> 8) & 255) * v[4 * k + 1] +
                 (float)(signed char)((q >> 16) & 255) * v[4 * k + 2] + (float)(signed char)(q >> 24) * v[4 * k + 3];
        }
        return __fmul_rn(s, d);
    }
};
// A Q4 block: 16 bytes of nibbles kept packed, value i of the low half (i < 16) the low nibble
// of byte i, of the high half its high nibble. A nibble becomes a float with a bit trick (exact:
// 2^23 + n minus 2^23) instead of a conversion, a quarter of the throughput.
__device__ __forceinline__ float q4lo(const uint4& u, int i) {
    unsigned int w = i < 4 ? u.x : i < 8 ? u.y : i < 12 ? u.z : u.w;
    return __uint_as_float(0x4b000000u | ((w >> (8 * (i & 3))) & 15)) - 8388608.f;
}
__device__ __forceinline__ float q4hi(const uint4& u, int i) {
    unsigned int w = i < 4 ? u.x : i < 8 ? u.y : i < 12 ? u.z : u.w;
    return __uint_as_float(0x4b000000u | ((w >> (8 * (i & 3) + 4)) & 15)) - 8388608.f;
}
// The sum of a block's 32 values, in the order every Q4 kernel takes it.
__device__ __forceinline__ float q4sx(const float* v) {
    float sx = 0.f;
    for (int i = 0; i < 16; i++) sx += v[i] + v[16 + i];
    return sx;
}
template <int AFF> struct WCQ4 {
    uint4 u;
    float d, m;
    __device__ __forceinline__ void load(DW w, unsigned int row, unsigned int b, unsigned int n_in) {
        u = ((const uint4*)(w.q + (size_t)row * (n_in / 2)))[b];
        d = f16f(((const unsigned short*)w.s)[(size_t)row * (n_in / 32) + b]);
        m = AFF ? bf16f(w.o[(size_t)row * w.gpr + b / w.gk]) : 0.f;
    }
    // One step of the nibbles' dot (value i of each half), as every Q4 kernel takes it.
    __device__ __forceinline__ float step(float dq, int i, float v0, float v1) const {
        return __fmaf_rn(q4hi(u, i), v1, __fmaf_rn(q4lo(u, i), v0, dq));
    }
    // The block's result from its nibbles' dot and the sum of its values.
    __device__ __forceinline__ float fin(float dq, float sx) const {
        float r = __fmul_rn(d, __fsub_rn(dq, __fmul_rn(8.f, sx)));
        return AFF ? __fadd_rn(r, __fmul_rn(m, sx)) : r;
    }
    // v: the block's 32 values (low nibbles take the first 16).
    __device__ __forceinline__ float dot(const float* v) const {
        float dq = 0.f;
        for (int i = 0; i < 16; i++) dq = step(dq, i, v[i], v[16 + i]);
        return fin(dq, q4sx(v));
    }
};
template <> struct WC<2> : WCQ4<0> {};
template <> struct WC<3> : WCQ4<1> {};

// Bytes from p asked into L2, a 128-byte line per lane at a time (a warp's weight rows while its
// kernel waits for the grids before it, `PDL_WAIT`).
// (`DPREFETCH` 0, an integrated device's module: nothing; see `pdl_kernels` in `cuda_decode.rs`.)
#ifndef DPREFETCH
#define DPREFETCH 1
#endif
__device__ __forceinline__ void dprefetch(const unsigned char* p, size_t bytes, unsigned int lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && DPREFETCH
    for (size_t o = (size_t)lane * 128; o < bytes; o += 32 * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(p + o));
#endif
}

template <int F>
__device__ __forceinline__ void xload(const float* x, unsigned int c, float* v) {
    for (unsigned int i = 0; i < CH<F>::N; i += 8) x8(x, c * CH<F>::N + i, v + i);
}

// This lane's part of row . x (one row; the MoE kernels).
template <int F>
__device__ __forceinline__ float rowdot(DW w, unsigned int row, const float* x, unsigned int n_in, unsigned int lane) {
    float a = 0.f;
    for (unsigned int c = lane; c < n_in / CH<F>::N; c += 32) {
        float v[CH<F>::N];
        xload<F>(x, c, v);
        WC<F> wc;
        wc.load(w, row, c, n_in);
        a = __fadd_rn(a, wc.dot(v));
    }
    return a;
}

// mode: 0 store, 1 add, 2 silu(a) * b, 3 gelu(a) * b, 4 add a * sigmoid(gate[0]).
__device__ __forceinline__ void dmv_out(float* y, float a, float b, unsigned int mode, const float* gate) {
    if (mode == 0) *y = a;
    else if (mode == 1) *y += a;
    else if (mode == 2) *y = a / (1.0f + expf(-a)) * b;
    else if (mode == 3) *y = dgelu(a) * b;
    else *y += a * dsig(gate[0]);
}

// DENSE_SWEEP: 0 for common kernels, 1 for Q4, 2 for affine Q4,
// 3 for GB10 BF16, 4 for GB10 Q8.
#define Q4A_PLANES 3
#define DMVK_TILE 1024
#define DMVK_NR 4
#if !DENSE_SWEEP
// One token: a warp takes NR consecutive rows, reading each x chunk once for all of them.
#define DMV_NR 4
template <int F>
__device__ __forceinline__ void dmv(DW w, DW w2, const float* x, float* y, unsigned int n_out, unsigned int n_in, unsigned int mode,
                                    const float* gate) {
    PDL_GO();
    unsigned int lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * DMV_NR;
    if (r0 >= n_out) return;
    {
        // The warp's rows asked into L2 while the grids before this one end (weights: nothing
        // before them writes them).
        size_t rb = (size_t)n_in * (F == 4 ? 4 : F == 0 ? 2 : 1) / (F == 2 || F == 3 ? 2 : 1), nr = min((unsigned int)DMV_NR, n_out - r0);
        bool pair = mode == 2 || mode == 3;
        dprefetch(w.q + r0 * rb, nr * rb, lane);
        if (pair) dprefetch(w2.q + r0 * rb, nr * rb, lane);
    }
    PDL_WAIT();
    bool pair = mode == 2 || mode == 3;
    float a[DMV_NR], b[DMV_NR];
    for (int r = 0; r < DMV_NR; r++) { a[r] = 0.f; b[r] = 0.f; }
    for (unsigned int c = lane; c < n_in / CH<F>::N; c += 32) {
        float v[CH<F>::N];
        xload<F>(x, c, v);
#pragma unroll
        for (int r = 0; r < DMV_NR; r++) {
            unsigned int row = min(r0 + r, n_out - 1);
            WC<F> wc;
            wc.load(w, row, c, n_in);
            a[r] = __fadd_rn(a[r], wc.dot(v));
            if (pair) {
                WC<F> wc2;
                wc2.load(w2, row, c, n_in);
                b[r] = __fadd_rn(b[r], wc2.dot(v));
            }
        }
    }
#pragma unroll
    for (int r = 0; r < DMV_NR; r++) {
        float av = warp_sum(a[r]), bv = pair ? warp_sum(b[r]) : 0.f;
        if (lane == 0 && r0 + r < n_out) dmv_out(y + r0 + r, av, bv, mode, gate);
    }
}
#define DMV(NAME, F) \
extern "C" __global__ void NAME(DW w, DW w2, const float* x, float* y, unsigned int n_out, unsigned int n_in, unsigned int mode, \
                                const float* gate) { dmv<F>(w, w2, x, y, n_out, n_in, mode, gate); }
DMV(dmv_bf, 0) DMV(dmv_q8, 1) DMV(dmv_q4, 2) DMV(dmv_q4a, 3) DMV(dmv_f32, 4)
// Narrow projections such as the two Gated DeltaNet gates and the expert router can
// leave most SMs idle with four output rows per warp. Use a block per row instead. Store
// one dot per chunk, then let the first warp reproduce dmv's sums in the same order.
// Mode 0 only, n_in <= 8192 (1024 chunks of 8). The host uses 256 threads per block.
template <int F>
__device__ __forceinline__ void dmv_row(DW w, const float* x, float* y, unsigned int n_in) {
    PDL_GO();
    PDL_WAIT();
    __shared__ float partial[1024];
    unsigned int row = blockIdx.x;
    for (unsigned int c = threadIdx.x; c < n_in / 8; c += 256) {
        float v[8];
        xload<F>(x, c, v);
        WC<F> wc;
        wc.load(w, row, c, n_in);
        partial[c] = wc.dot(v);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float sum = 0.f;
        for (unsigned int c = threadIdx.x; c < n_in / 8; c += 32) sum = __fadd_rn(sum, partial[c]);
        sum = warp_sum(sum);
        if (threadIdx.x == 0) y[row] = sum;
    }
}
extern "C" __global__ void dmv_row_bf(DW w, const float* x, float* y, unsigned int n_in) { dmv_row<0>(w, x, y, n_in); }
extern "C" __global__ void dmv_row_f32(DW w, const float* x, float* y, unsigned int n_in) { dmv_row<4>(w, x, y, n_in); }

// `dmv_f32` for every token of a step (prefill plans' routers): grid row j takes token j (x, y and
// gate `xs`, `ys` and `gs` floats apart), each token's sums the one-token kernel's.
extern "C" __global__ void dmv_f32_t(DW w, DW w2, const float* x, float* y, unsigned int n_out, unsigned int n_in, unsigned int mode,
                                     const float* gate, unsigned int xs, unsigned int ys, unsigned int gs) {
    size_t t = blockIdx.y;
    dmv<4>(w, w2, x + t * xs, y + t * ys, n_out, n_in, mode, gate ? gate + t * gs : gate);
}

// Several tokens (up to 8 per launch, `xs` / `ys` / `gs` floats apart): 8 warps per block, a row
// each, sharing each 1024-column tile of the tokens' inputs through shared memory; every weight
// chunk is read once for all the tokens. A tile holds a multiple of 32 chunks of every format, so a
// lane visits its chunks in the single-token kernel's order: each token's sum is that kernel's.
template <int F>
__device__ __forceinline__ void dmvk(DW w, DW w2, const float* x, unsigned int xs, float* y, unsigned int ys, unsigned int n_out,
                                     unsigned int n_in, unsigned int mode, const float* gate, unsigned int gs, unsigned int nt) {
    // One float of padding per 32: lane l's chunk starts in bank l (no conflicts for any format).
    __shared__ float xt[8][DMVK_TILE + DMVK_TILE / 32];
    unsigned int lane = threadIdx.x & 31;
    unsigned int r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * DMVK_NR;
    bool pair = mode == 2 || mode == 3;
    float a[DMVK_NR][8], b[DMVK_NR][8];
#pragma unroll
    for (int r = 0; r < DMVK_NR; r++)
#pragma unroll
        for (int t = 0; t < 8; t++) { a[r][t] = 0.f; b[r][t] = 0.f; }
    const unsigned int nch = n_in / CH<F>::N;
    for (unsigned int k0 = 0; k0 < n_in; k0 += DMVK_TILE) {
        __syncthreads();
        for (unsigned int i = threadIdx.x; i < nt * DMVK_TILE; i += blockDim.x) {
            unsigned int t = i / DMVK_TILE, k = i % DMVK_TILE;
            xt[t][k + k / 32] = k0 + k < n_in ? x[(size_t)t * xs + k0 + k] : 0.f;
        }
        __syncthreads();
        if (r0 >= n_out) continue;
        for (unsigned int cc = lane; cc < DMVK_TILE / CH<F>::N; cc += 32) {
            unsigned int c = k0 / CH<F>::N + cc;
            if (c >= nch) break;
            // The rows' chunks first, then each token's values read once for all of them.
            WC<F> wc[DMVK_NR], wc2[DMVK_NR];
#pragma unroll
            for (int r = 0; r < DMVK_NR; r++) {
                unsigned int row = min(r0 + r, n_out - 1);
                wc[r].load(w, row, c, n_in);
                if (pair) wc2[r].load(w2, row, c, n_in);
            }
#pragma unroll
            for (unsigned int t = 0; t < 8; t++) {
                if (t >= nt) break;
                float v[CH<F>::N];
                const float* xv = &xt[t][cc * CH<F>::N + cc * CH<F>::N / 32];
#pragma unroll
                for (unsigned int i = 0; i < CH<F>::N; i++) v[i] = xv[i];
#pragma unroll
                for (int r = 0; r < DMVK_NR; r++) {
                    a[r][t] = __fadd_rn(a[r][t], wc[r].dot(v));
                    if (pair) b[r][t] = __fadd_rn(b[r][t], wc2[r].dot(v));
                }
            }
        }
    }
    if (r0 >= n_out) return;
#pragma unroll
    for (int r = 0; r < DMVK_NR; r++)
#pragma unroll
        for (unsigned int t = 0; t < 8; t++) {
            if (t >= nt) break;
            float av = warp_sum(a[r][t]), bv = pair ? warp_sum(b[r][t]) : 0.f;
            if (lane == 0 && r0 + r < n_out) dmv_out(y + (size_t)t * ys + r0 + r, av, bv, mode, gate + (size_t)t * gs);
        }
}
#define DMVK(NAME, F) \
extern "C" __global__ void NAME(DW w, DW w2, const float* x, unsigned int xs, float* y, unsigned int ys, unsigned int n_out, \
                                unsigned int n_in, unsigned int mode, const float* gate, unsigned int gs, unsigned int nt) { \
    dmvk<F>(w, w2, x, xs, y, ys, n_out, n_in, mode, gate, gs, nt); }
DMVK(dmvk_bf, 0) DMVK(dmvk_q8, 1)
// `dmvk` in f32 over every token of a step (prefill plans' routers): grid row g takes tokens 8 g
// to 8 g + 7 of the t, each weight chunk read once for them; each token's sums `dmv_f32`'s.
extern "C" __global__ void dmvk_f32_t(DW w, DW w2, const float* x, unsigned int xs, float* y, unsigned int ys, unsigned int n_out,
                                      unsigned int n_in, unsigned int mode, const float* gate, unsigned int gs, unsigned int t) {
    size_t t0 = (size_t)blockIdx.y * 8;
    dmvk<4>(w, w2, x + t0 * xs, xs, y + t0 * ys, ys, n_out, n_in, mode, gate + t0 * gs, gs, min(8u, t - (unsigned int)t0));
}

#endif // !DENSE_SWEEP

#if __CUDA_ARCH__ == 1210 && DENSE_SWEEP != 2
// GB10 native projections and float routers. Reduce up to 32
// scores together. Keep the same order of additions as warp_sum by
// exchanging the half the partner needs, one float at a time.
template <int N>
__device__ __forceinline__ float dmv_sum(float* z, unsigned lane) {
#pragma unroll
    for (int d = 16; d; d >>= 1) {
#pragma unroll
        for (int j = 0; j < d && j < N; j++) {
            float u = z[j], v = N > d ? z[j + d] : u;
            float send = (lane & d) ? u : v;
            float keep = (lane & d) ? v : u;
            z[j] = keep + __shfl_xor_sync(0xffffffffu, send, d);
        }
    }
    return z[0];
}

// The same chunks and the same sum as dmv<F>. Input widths are
// multiples of 256 for floats, 512 for Q8 and 1024 for Q4. Each warp
// computes NR rows for NT tokens, including both matrices of a pair.
template <int F, int NR, int NT, int BW, bool PAIR = false>
__device__ __forceinline__ void dmv_tiled(DW w, const float* x, unsigned xs, float* y, unsigned ys, unsigned no, unsigned ni,
                                           unsigned t, DW w2 = {}, unsigned mode = 0, const float* gate = nullptr, unsigned gs = 0) {
    static_assert(NT * NR == 8 || NT * NR == 16 || NT * NR % 32 == 0);
    // Keep at most 32 KiB of input per block. Smaller groups load
    // the next tile while the current one is consumed.
    constexpr int N = CH<F>::N, PARTS = N / 4, STRIDE = 32 * N;
    // For 16 Q4 tokens the inputs occupy 64 KiB. Keep the weights
    // in registers for both halves of the batch and stage eight
    // sessions at a time.
    constexpr int PASSES = NT * STRIDE > 8192 ? 2 : 1, GROUP = NT / PASSES;
    constexpr int NB = GROUP * STRIDE == 8192 ? 1 : 2;
    __shared__ float4 tile[NB][GROUP][PARTS][32];
    unsigned lane = threadIdx.x & 31;
    unsigned row = (blockIdx.x * (BW / 32) + (threadIdx.x >> 5)) * NR;
    unsigned t0 = blockIdx.y * NT, nt = min((unsigned)NT, t - t0);
    x += (size_t)t0 * xs;
    y += (size_t)t0 * ys;
    float a[NT * NR] = {}, b[NT * NR] = {};
    const bool aligned = ((((size_t)x) | ((size_t)xs * 4)) & 15) == 0;
    auto stage = [&](unsigned i, unsigned pass) {
#pragma unroll
        for (unsigned j = threadIdx.x; j < GROUP * (STRIDE / 4); j += BW) {
            // Store the float4 vectors in separate planes. XOR the
            // lane index so eight adjacent writers cover all 32 banks.
            unsigned tok = j / (STRIDE / 4), col = j % (STRIDE / 4), part = col % PARTS;
            float4* dst = &tile[i % NB][tok][part][(col / PARTS) ^ (part * (8 / PARTS))];
            const float* src = x + (size_t)min(pass * GROUP + tok, nt - 1) * xs + i * STRIDE + col * 4;
            if (F == 4 || aligned) {
                unsigned addr = (unsigned)__cvta_generic_to_shared(dst);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
            } else {
                *dst = make_float4(src[0], src[1], src[2], src[3]);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if (NB == 2) stage(0, 0);
#pragma unroll 1
    for (unsigned i = 0; i < ni / STRIDE; i++) {
        if (NB == 1 && PASSES == 1) {
            __syncthreads();
            stage(i, 0);
        }
        WC<F> wc[NR], wc2[NR];
#pragma unroll
        for (int r = 0; r < NR; r++) {
            wc[r].load(w, min(row + r, no - 1), i * 32 + lane, ni);
            if (PAIR) wc2[r].load(w2, min(row + r, no - 1), i * 32 + lane, ni);
        }
#pragma unroll 1
        for (int pass = 0; pass < PASSES; pass++) {
            if (PASSES > 1) {
                __syncthreads();
                stage(i, pass);
            }
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (NB == 2 && i + 1 < ni / STRIDE) stage(i + 1, 0);
#pragma unroll
            for (int j = 0; j < GROUP; j++) {
                if (((F == 1 && !PAIR) || (F == 2 && (!PAIR || NT == 8))) && (unsigned)(pass * GROUP + j) >= nt) break;
                float q[N];
#pragma unroll
                for (int g = 0; g < PARTS; g++) {
                    float4 v = tile[i % NB][j][g][lane ^ (g * (8 / PARTS))];
                    q[4 * g] = v.x;
                    q[4 * g + 1] = v.y;
                    q[4 * g + 2] = v.z;
                    q[4 * g + 3] = v.w;
                }
#pragma unroll
                for (int r = 0; r < NR; r++) {
                    // Keep the accumulator indices constant so they
                    // stay in registers even with two input tiles.
#pragma unroll
                    for (int p = 0; p < PASSES; p++) {
                        if (p == pass) {
                            int k = (p * GROUP + j) * NR + r;
                            a[k] = __fadd_rn(a[k], wc[r].dot(q));
                            if (PAIR) b[k] = __fadd_rn(b[k], wc2[r].dot(q));
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int base = 0; base < NT * NR; base += 32) {
        float av = dmv_sum<NT * NR>(a + base, lane);
        float bv = PAIR ? dmv_sum<NT * NR>(b + base, lane) : 0.f;
        unsigned tok = (base + lane) / NR, r = row + lane % NR;
        if (tok < nt && r < no) {
            float* dst = y + (size_t)tok * ys + r;
            if constexpr (F == 4) *dst = av;
            else dmv_out(dst, av, bv, mode, mode == 4 ? gate + (size_t)tok * gs : nullptr);
        }
    }
}

#if !DENSE_SWEEP
extern "C" __global__ void __launch_bounds__(256, 2) droute16(const float* w, const float* x, unsigned xs, float* y, unsigned ys,
                                                              unsigned no, unsigned ni, unsigned t) {
    dmv_tiled<4, 4, 16, 256>({(const unsigned char*)w}, x, xs, y, ys, no, ni, t);
}
extern "C" __global__ void __launch_bounds__(128, 4) droute8(const float* w, const float* x, unsigned xs, float* y, unsigned ys,
                                                             unsigned no, unsigned ni, unsigned t) {
    dmv_tiled<4, 2, 8, 128>({(const unsigned char*)w}, x, xs, y, ys, no, ni, t);
}
#else
#define DMVB(NAME, F, NT, NR, PAIR) \
extern "C" __global__ void NAME(DW w, DW w2, const float* x, unsigned xs, float* y, unsigned ys, unsigned no, unsigned ni, \
                                unsigned mode, const float* gate, unsigned gs, unsigned nt) { \
    dmv_tiled<F, NR, NT, 256, PAIR>(w, x, xs, y, ys, no, ni, nt, w2, mode, gate, gs); \
}
#if DENSE_SWEEP == 1
DMVB(dmvk4p_tiled_q4, 2, 4, 2, true)
DMVB(dmvk8_q4, 2, 8, 4, false)   DMVB(dmvk8p_q4, 2, 8, 2, true)
DMVB(dmvk16_q4, 2, 16, 4, false) DMVB(dmvk16p_q4, 2, 16, 2, true)
#elif DENSE_SWEEP == 4
DMVB(dmvk2_q8, 1, 2, 4, false)   DMVB(dmvk2p_q8, 1, 2, 4, true)
DMVB(dmvk4_q8, 1, 4, 4, false)   DMVB(dmvk4p_q8, 1, 4, 4, true)
DMVB(dmvk8_q8, 1, 8, 4, false)   DMVB(dmvk8p_q8, 1, 8, 2, true)
DMVB(dmvk16_q8, 1, 16, 4, false) DMVB(dmvk16p_q8, 1, 16, 2, true)
#else
DMVB(dmvk2_bf, 0, 2, 4, false)   DMVB(dmvk2p_bf, 0, 2, 4, true)
DMVB(dmvk4_bf, 0, 4, 4, false)   DMVB(dmvk4p_bf, 0, 4, 4, true)
DMVB(dmvk8_bf, 0, 8, 4, false)   DMVB(dmvk8p_bf, 0, 8, 4, true)
DMVB(dmvk16_bf, 0, 16, 4, false) DMVB(dmvk16p_bf, 0, 16, 2, true)
DMVB(dmvk32_bf, 0, 32, 4, false) DMVB(dmvk32p_bf, 0, 32, 2, true)
#endif
#endif
#endif

#if DENSE_SWEEP == 1 || DENSE_SWEEP == 2
// The Q4 formats over up to TM tokens (`dmvk<TM>_q4`, `dmvk<TM>_q4a`; `dmvk`'s blocks of 8
// warps of 4 rows and its tiles of 1024 values of every token). A lane takes one block of 32
// values per tile and row, the single-token kernel's blocks in its order. The tile keeps each
// block of a token in 36 floats (32 and 4 of padding), so a lane reads its block's values 4 at a
// time without bank conflicts, each once for all its rows; each nibble is unpacked once for all
// the tokens, and a lane loads its next weights before the tile's barrier. Per token every op of
// `WCQ4::dot` in its order, the sum of the values included: each token's sums are the
// single-token kernel's.
#define DMVK4_B 36
template <int AFF, int TM, bool PAIR>
__device__ __forceinline__ void dmvk_q4_body(DW w, DW w2, const float* x, unsigned int xs, float* y, unsigned int ys, unsigned int n_out,
                                        unsigned int n_in, unsigned int mode, const float* gate, unsigned int gs, unsigned int nt) {
    // Two tiles: the next one fills (`cp.async`) while this one is read; one with 8 tokens.
    constexpr int NB = TM <= 4 ? 2 : 1;
    __shared__ __align__(16) float xt[NB][TM][(DMVK_TILE / 32) * DMVK4_B];
    const unsigned int lane = threadIdx.x & 31;
    const unsigned int r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * DMVK_NR;
    const bool pair = PAIR;
    float a[DMVK_NR][TM], b[DMVK_NR][TM];
#pragma unroll
    for (int r = 0; r < DMVK_NR; r++)
#pragma unroll
        for (int t = 0; t < TM; t++) { a[r][t] = 0.f; b[r][t] = 0.f; }
    const unsigned int nch = n_in / 32;
    // (Rows of x 16-byte aligned: the tile read 4 values at a time.)
    const bool al = ((((size_t)x) | ((size_t)xs * 4)) & 15) == 0;
    // This tile's weights, and the next tile's, loaded before this tile's values are used.
    WCQ4<AFF> wc[2][DMVK_NR], wn[2][DMVK_NR];
    auto wload = [&](WCQ4<AFF>(&d)[2][DMVK_NR], unsigned int c) {
        if (r0 < n_out && c < nch) {
#pragma unroll
            for (int r = 0; r < DMVK_NR; r++) {
                d[0][r].load(w, min(r0 + r, n_out - 1), c, n_in);
                if (pair) d[1][r].load(w2, min(r0 + r, n_out - 1), c, n_in);
            }
        }
    };
    // Tile k0 into buffer `buf`: aligned rows copied without registers, else through them.
    auto fill = [&](unsigned int k0, int buf) {
        for (unsigned int i = threadIdx.x; i < nt * (DMVK_TILE / 4); i += blockDim.x) {
            const unsigned int t = i / (DMVK_TILE / 4), k = 4 * (i % (DMVK_TILE / 4));
            const float* src = x + (size_t)t * xs + k0 + k;
            float* dst = &xt[buf][t][(k / 32) * DMVK4_B + k % 32];
            if (k0 + k >= n_in) {
                *(float4*)dst = make_float4(0.f, 0.f, 0.f, 0.f);
            } else if (al) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned int)__cvta_generic_to_shared(dst)), "l"(src));
            } else {
                *(float4*)dst = make_float4(src[0], src[1], src[2], src[3]);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    wload(wc, lane);
    if (NB == 2) fill(0, 0);
    for (unsigned int k0 = 0, it = 0; k0 < n_in; k0 += DMVK_TILE, it++) {
        const unsigned int c = k0 / 32 + lane;
        const bool on = r0 < n_out && c < nch;
        const int cur = NB == 2 ? (int)(it & 1) : 0;
        if (NB == 2) {
            // The next tile on its way, this one landed (every thread's copies, then the barrier).
            if (k0 + DMVK_TILE < n_in) {
                fill(k0 + DMVK_TILE, cur ^ 1);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
        } else {
            __syncthreads();
            fill(k0, 0);
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        wload(wn, c + DMVK_TILE / 32);
#pragma unroll
        for (int m = 0; m < 2; m++) {
            if (!on) break;
            if (m == 1 && !pair) break;
            float dq[DMVK_NR][TM], sx[TM];
#pragma unroll
            for (int t = 0; t < TM; t++) {
                sx[t] = 0.f;
#pragma unroll
                for (int r = 0; r < DMVK_NR; r++) dq[r][t] = 0.f;
            }
            // Values 4g .. 4g + 3 of each half.
#pragma unroll
            for (int g = 0; g < 4; g++) {
                float lo[DMVK_NR][4], hi[DMVK_NR][4];
#pragma unroll
                for (int r = 0; r < DMVK_NR; r++)
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        lo[r][j] = q4lo(wc[m][r].u, 4 * g + j);
                        hi[r][j] = q4hi(wc[m][r].u, 4 * g + j);
                    }
#pragma unroll
                for (int t = 0; t < TM; t++) {
                    if ((unsigned int)t >= nt) break;
                    const float4 p = *(const float4*)&xt[cur][t][lane * DMVK4_B + 4 * g];
                    const float4 q = *(const float4*)&xt[cur][t][lane * DMVK4_B + 16 + 4 * g];
                    const float v0[4] = {p.x, p.y, p.z, p.w}, v1[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                    for (int j = 0; j < 4; j++) {
#pragma unroll
                        for (int r = 0; r < DMVK_NR; r++) dq[r][t] = __fmaf_rn(hi[r][j], v1[j], __fmaf_rn(lo[r][j], v0[j], dq[r][t]));
                        sx[t] += v0[j] + v1[j];
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < TM; t++) {
                if ((unsigned int)t >= nt) break;
#pragma unroll
                for (int r = 0; r < DMVK_NR; r++) {
                    float v = wc[m][r].fin(dq[r][t], sx[t]);
                    if (m) b[r][t] = __fadd_rn(b[r][t], v);
                    else a[r][t] = __fadd_rn(a[r][t], v);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < 2; m++)
#pragma unroll
            for (int r = 0; r < DMVK_NR; r++) wc[m][r] = wn[m][r];
        // (Every warp done with this tile before the next iteration fills its buffer again.)
        if (NB == 2) __syncthreads();
    }
    if (r0 >= n_out) return;
#pragma unroll
    for (int r = 0; r < DMVK_NR; r++)
#pragma unroll
        for (int t = 0; t < TM; t++) {
            if ((unsigned int)t >= nt) break;
            float av = warp_sum(a[r][t]), bv = pair ? warp_sum(b[r][t]) : 0.f;
            if (lane == 0 && r0 + r < n_out) dmv_out(y + (size_t)t * ys + r0 + r, av, bv, mode, gate + (size_t)t * gs);
        }
}
// `dmvk<TM>_<fmt>` the single matrices (modes 0, 1 and 4), `dmvk<TM>p_<fmt>` the pairs (2, 3).
#define DMVK4(PRE, FMT, AFF, TM) \
extern "C" __global__ void PRE##_##FMT(DW w, DW w2, const float* x, unsigned int xs, float* y, unsigned int ys, unsigned int n_out, \
                                       unsigned int n_in, unsigned int mode, const float* gate, unsigned int gs, unsigned int nt) { \
    dmvk_q4_body<AFF, TM, false>(w, w2, x, xs, y, ys, n_out, n_in, mode, gate, gs, nt); } \
extern "C" __global__ void PRE##p_##FMT(DW w, DW w2, const float* x, unsigned int xs, float* y, unsigned int ys, unsigned int n_out, \
                                        unsigned int n_in, unsigned int mode, const float* gate, unsigned int gs, unsigned int nt) { \
    dmvk_q4_body<AFF, TM, true>(w, w2, x, xs, y, ys, n_out, n_in, mode, gate, gs, nt); }
#if DENSE_SWEEP == 1
DMVK4(dmvk, q4, 0, 8) DMVK4(dmvk4, q4, 0, 4) DMVK4(dmvk2, q4, 0, 2)
#else
DMVK4(dmvk, q4a, 1, 8) DMVK4(dmvk4, q4a, 1, 4) DMVK4(dmvk2, q4a, 1, 2)
#endif
#endif

#if !DENSE_SWEEP
// t rows of n floats, `ss` floats apart, into consecutive rows (inputs kept for a replay).
extern "C" __global__ void dcopy_rows(const float* src, unsigned int ss, float* dst, unsigned int n, unsigned int t) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i < n && r < t) dst[(size_t)r * n + i] = src[(size_t)r * ss + i];
}

// ---- MoE experts of one token: `tab[e]` is expert e's weights; `sel` holds k ids (uint bits)
// then k weights. Pair: grid (rows, k) computes act[s] = act(gate_e x) * (up_e x) (fused: the up
// rows at r2off of the same matrix, tab2 == tab); sum: y (+)= sum_s weight_s * (down_e act[s]).
template <int F>
__device__ __forceinline__ void dmvx_pair(const DW* tab, const DW* tab2, const float* x, float* act, unsigned int inter,
                                          unsigned int h, unsigned int r2off, unsigned int gelu, const float* sel, unsigned int bx) {
    unsigned int lane = threadIdx.x & 31, row = bx * (blockDim.x >> 5) + (threadIdx.x >> 5), s = blockIdx.y;
    if (row >= inter) return;
    unsigned int e = __float_as_uint(sel[s]);
    float a = warp_sum(rowdot<F>(tab[e], row, x, h, lane));
    float b = warp_sum(rowdot<F>(tab2[e], row + r2off, x, h, lane));
    if (lane != 0) return;
    // gelu 2: the raw gate then up outputs (2 inter per slot), for LoRA updates (`dxlora_act`).
    if (gelu == 2) {
        act[(size_t)s * 2 * inter + row] = a;
        act[(size_t)s * 2 * inter + inter + row] = b;
    } else {
        // gelu 3: relu(gate)^2 (Nemotron-H's experts; the up product, of the same row, is not used).
        float r = fmaxf(a, 0.f);
        act[(size_t)s * inter + row] = gelu == 3 ? r * r : (gelu ? dgelu(a) : a / (1.0f + expf(-a))) * b;
    }
}
template <int F, int UNROLL = 1>
__device__ __forceinline__ void dmvx_sum(const DW* tab, const float* act, float* y, unsigned int h, unsigned int inter, unsigned int k,
                                         unsigned int add, const float* sel, unsigned int bx) {
    unsigned int lane = threadIdx.x & 31, row = bx * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= h) return;
    float acc = 0.f;
#pragma unroll UNROLL
    for (unsigned int s = 0; s < k; s++) {
        unsigned int e = __float_as_uint(sel[s]);
        acc += sel[k + s] * rowdot<F>(tab[e], row, act + (size_t)s * inter, inter, lane);
    }
    acc = warp_sum(acc);
    if (lane == 0) { if (add) y[row] += acc; else y[row] = acc; }
}
#define DMVX(NAME, F) \
extern "C" __global__ void NAME##_pair(const DW* tab, const DW* tab2, const float* x, float* act, unsigned int inter, unsigned int h, \
                                       unsigned int r2off, unsigned int gelu, const float* sel) { \
    dmvx_pair<F>(tab, tab2, x, act, inter, h, r2off, gelu, sel, blockIdx.x); } \
extern "C" __global__ void NAME##_sum(const DW* tab, const float* act, float* y, unsigned int h, unsigned int inter, unsigned int k, \
                                      unsigned int add, const float* sel) { dmvx_sum<F>(tab, act, y, h, inter, k, add, sel, blockIdx.x); }
DMVX(dmvx_bf, 0) DMVX(dmvx_q8, 1) DMVX(dmvx_q4, 2) DMVX(dmvx_q4a, 3)

// On GB10 keep one strip of an expert's weights in L2 while all tokens
// visit it. Each block still computes four rows for a single token.
extern "C" __global__ void dmvxt_bf_pair(const DW* tab, const DW* tab2, const float* x, float* act, unsigned int inter, unsigned int h,
                                        unsigned int r2off, unsigned int gelu, const float* sel, unsigned int xs, unsigned int as,
                                        unsigned int ss) {
    size_t t = blockIdx.x / 4;
    unsigned int bx = blockIdx.z * 4 + blockIdx.x % 4;
    dmvx_pair<0>(tab, tab2, x + t * xs, act + t * as, inter, h, r2off, gelu, sel + t * ss, bx);
}
extern "C" __global__ void dmvxt_bf_sum(const DW* tab, const float* act, float* y, unsigned int h, unsigned int inter,
                                       unsigned int k, unsigned int add, const float* sel, unsigned int as, unsigned int ys,
                                       unsigned int ss) {
    size_t t = blockIdx.y;
    unsigned int bx = blockIdx.z * gridDim.x + blockIdx.x;
    // Overlap reads of the next slots while preserving the lane's slot order.
    dmvx_sum<0, 4>(tab, act + t * as, y + t * ys, h, inter, k, add, sel + t * ss, bx);
}

// ---- Top k of n router logits (ties to the lower index), softmax over the chosen, times
// scale[id] if `has_scale` is 1: ids (uint bits) then weights into `sel`. One block, a thread per
// logit. has_scale 2: sigmoid routing, the k largest sigmoid(logit) + scale[id] (the selection
// bias), weighted by their sigmoid(logit) renormalized over the k, times scale[n]. Plus 4 (softmax
// routing): the softmax over all n logits, not renormalized over the k (Qwen3 MoE's
// norm_topk_prob false; the sum in index order, as the CPU's `route_softmax`).
__device__ __forceinline__ void dtopk_body(const float* logits, float* sel, unsigned int n, unsigned int k, unsigned int mode,
                                           const float* scale) {
    unsigned int has_scale = mode & 3u;
    __shared__ float bv[32];
    __shared__ unsigned int bi[32];
    __shared__ float chosen[64];
    unsigned int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nw = (blockDim.x + 31) >> 5;
    float v = tid < n ? logits[tid] : -__uint_as_float(0x7f800000u);
    if (has_scale == 2u && tid < n) v = 1.f / (1.f + expf(-v)) + scale[tid];
    for (unsigned int j = 0; j < k; j++) {
        float m = warp_max(v);
        unsigned int idx = v == m ? tid : 0xffffffffu;
        for (int o = 16; o > 0; o >>= 1) idx = min(idx, __shfl_xor_sync(0xffffffffu, idx, o));
        if (lane == 0) { bv[w] = m; bi[w] = idx; }
        __syncthreads();
        float best = bv[0];
        unsigned int bidx = bi[0];
        for (unsigned int i = 1; i < nw; i++) if (bv[i] > best || (bv[i] == best && bi[i] < bidx)) { best = bv[i]; bidx = bi[i]; }
        if (tid == bidx) v = -__uint_as_float(0x7f800000u);
        if (tid == 0) { sel[j] = __uint_as_float(bidx); chosen[j] = best; }
        __syncthreads();
    }
    if (tid == 0 && has_scale == 2u) {
        float s = 0.f;
        for (unsigned int j = 0; j < k; j++) { float e = 1.f / (1.f + expf(-logits[__float_as_uint(sel[j])])); chosen[j] = e; s += e; }
        for (unsigned int j = 0; j < k; j++) sel[k + j] = chosen[j] / s * scale[n];
    } else if (tid == 0) {
        float m = chosen[0], s = 0.f;
        for (unsigned int j = 0; j < k; j++) { float e = expf(chosen[j] - m); chosen[j] = e; s += e; }
        if (mode & 4u) {
            s = 0.f;
            for (unsigned int i = 0; i < n; i++) s += expf(logits[i] - m);
        }
        for (unsigned int j = 0; j < k; j++) sel[k + j] = chosen[j] / s * (has_scale ? scale[__float_as_uint(sel[j])] : 1.f);
    }
}
extern "C" __global__ void dtopk(const float* logits, float* sel, unsigned int n, unsigned int k, unsigned int has_scale,
                                 const float* scale) {
    dtopk_body(logits, sel, n, k, has_scale, scale);
}
// `dtopk` for every token of a step: block j takes token j (logits and sel `ls` and `ss` floats apart).
extern "C" __global__ void dtopk_t(const float* logits, float* sel, unsigned int n, unsigned int k, unsigned int has_scale,
                                   const float* scale, unsigned int ls, unsigned int ss) {
    size_t t = blockIdx.x;
    dtopk_body(logits + t * ls, sel + t * ss, n, k, has_scale, scale);
}

// ---- RMSNorm of rows of n: out (+)= x' * rsqrt(mean(x'^2) + eps) * w, x' = x * pre. A block per row.
// `ws`: floats between consecutive rows' weights (0: one weight vector for every row).
struct DNP { unsigned int n; float eps; unsigned int has_w; unsigned int add; unsigned int x_stride; unsigned int o_stride; float pre; unsigned int ws; };
// The sum over a row of n of (x pre)^2, each thread's values in the order of `i = threadIdx.x; i <
// n; i += blockDim.x`: rows of up to 8 values a thread loaded at once (one wait for their loads
// rather than one a value), the same products and sums as the loop's, which longer rows take.
__device__ __forceinline__ float dsq_sum(const float* xr, unsigned int n, float pre) {
    constexpr unsigned int NPT = 8;
    float s = 0.f;
    if (n <= NPT * blockDim.x) {
        float xv[NPT];
#pragma unroll
        for (unsigned int r = 0; r < NPT; r++) {
            unsigned int i = threadIdx.x + r * blockDim.x;
            xv[r] = i < n ? xr[i] : 0.f;
        }
#pragma unroll
        for (unsigned int r = 0; r < NPT; r++)
            if (threadIdx.x + r * blockDim.x < n) {
                float v = xv[r] * pre;
                s += v * v;
            }
        return s;
    }
    for (unsigned int i = threadIdx.x; i < n; i += blockDim.x) { float v = xr[i] * pre; s += v * v; }
    return s;
}
__device__ __forceinline__ void dnorm_body(const float* x, float* out, const float* w, DNP p) {
    PDL_GO();
    PDL_WAIT();
    __shared__ float red[32];
    w += (size_t)blockIdx.x * p.ws;
    const float* xr = x + (size_t)blockIdx.x * p.x_stride;
    float* o = out + (size_t)blockIdx.x * p.o_stride;
    float s = dsq_sum(xr, p.n, p.pre);
    float k = rsqrtf(dblock_sum(s, red) / (float)p.n + p.eps);
    for (unsigned int i = threadIdx.x; i < p.n; i += blockDim.x) {
        float v = xr[i] * p.pre * k;
        if (p.has_w) v *= w[i];
        if (p.add) o[i] += v; else o[i] = v;
    }
}
extern "C" __global__ void dnorm(const float* x, float* out, const float* w, DNP p) { dnorm_body(x, out, w, p); }
// `dnorm` of rows per token (grid (rows, tokens)) for every token of a step: token j's rows from
// x + j xts and out + j ots, each row's arithmetic the one-token kernel's.
extern "C" __global__ void dnorm_rt(const float* x, float* out, const float* w, DNP p, unsigned int xts, unsigned int ots) {
    dnorm_body(x + (size_t)blockIdx.y * xts, out + (size_t)blockIdx.y * ots, w, p);
}
// A warp's 32 values (v, lane `lane`) rounded to int8 for the ggml module's int8 matvecs, as its
// `dq8_x` rounds a block (operation for operation: both modules are compiled alike): 32 bytes at
// q, (d, d sum q) at *d.
__device__ __forceinline__ void dq8_round32(float v, unsigned int lane, unsigned char* q, float2* d) {
    float amax = warp_max(fabsf(v));
    float inv = amax > 0.f ? __fdiv_rn(127.f, amax) : 0.f;
    int qi = (int)roundf(__fmul_rn(v, inv));
    int qs = __reduce_add_sync(0xffffffffu, qi);
    unsigned int by = (unsigned int)(qi & 255) << (8 * (lane & 3));
    by |= __shfl_xor_sync(0xffffffffu, by, 1);
    by |= __shfl_xor_sync(0xffffffffu, by, 2);
    if ((lane & 3) == 0) ((unsigned int*)q)[lane >> 2] = by;
    if (lane == 0) {
        float dd = __fdiv_rn(amax, 127.f);
        *d = make_float2(dd, __fmul_rn(dd, (float)qs));
    }
}
// The prompt path also checks every value as dq8_t does, so a
// non-finite row still declines the step.
__device__ __forceinline__ void dq8_checked(float v, size_t i, unsigned char* q, float2* d, unsigned int* flag) {
    dq8_round32(v, i & 31, q + (i & ~(size_t)31), d + i / 32);
    if ((__float_as_uint(v) & 0x7fffffffu) >= 0x7f800000u) *flag = 1u;
}
// The hyper-connection write of Qwen4-Exp and the next mixer's
// four per-stream norms. A block handles one stream of width 2048.
// Same updates as dew_one(kind 5), then dnorm_rt's 1024-thread sum.
extern "C" __global__ void dhc_norm(const float* y, const float* inj, float* x, float* out, const float* w, float eps,
                                    unsigned int ys, unsigned int is, unsigned int xs, unsigned int os,
                                    unsigned char* q, float2* d, unsigned int* flag) {
    PDL_GO();
    PDL_WAIT();
    __shared__ float red[32];
    unsigned int i = threadIdx.x;
    size_t t = blockIdx.y, r = blockIdx.x, off = r * 2048 + i;
    y += t * ys + i;
    x += t * xs + off;
    out += t * os + off;
    w += off;
    float g = 2.f * dsig(inj[t * is + r] * 0.25f);
    float a = x[0] + g * y[0];
    float b = x[1024] + g * y[1024];
    x[0] = a;
    x[1024] = b;
    float s = 0.f;
    s += a * a;
    s += b * b;
    float k = rsqrtf(dblock_sum(s, red) / 2048.f + eps);
    float u = a * k * w[0], v = b * k * w[1024];
    out[0] = u;
    out[1024] = v;
    if (q) {
        // Also make the next GEMM's contiguous int8 rows, as dq8_t.
        dq8_checked(u, t * 8192 + off, q, d, flag);
        dq8_checked(v, t * 8192 + off + 1024, q, d, flag);
    }
}
// `dnorm` (p.add 0) and the int8 rounding of its row that the next matvec takes (`dq8_x` of the
// ggml module, operation for operation: both modules are compiled alike) in one launch: grid
// (blocks of blockDim / 32 rounding blocks of 32, tokens), the block as wide as `dnorm`'s, so that
// every block sums the squares as `dnorm` does (the same threads, the same order) and has its
// factor's bits; then a warp per block of 32 writes its values (the norm's bits) to `out` and
// rounds them to xq / xd (rows of n bytes and n / 32 scale pairs per token).
extern "C" __global__ void dnorm_q8(const float* x, float* out, const float* w, DNP p, unsigned int xts, unsigned int ots,
                                    unsigned char* xq, float2* xd) {
    PDL_GO();
    PDL_WAIT();
    __shared__ float red[32];
    const float* xr = x + (size_t)blockIdx.y * xts;
    float* o = out + (size_t)blockIdx.y * ots;
    float s = dsq_sum(xr, p.n, p.pre);
    float k = rsqrtf(dblock_sum(s, red) / (float)p.n + p.eps);
    unsigned int lane = threadIdx.x & 31, nb = p.n / 32;
    unsigned int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= nb) return;
    unsigned int i = 32 * b + lane;
    float v = xr[i] * p.pre * k;
    if (p.has_w) v *= w[i];
    o[i] = v;
    dq8_round32(v, lane, xq + (size_t)blockIdx.y * p.n + 32 * b, xd + (size_t)blockIdx.y * nb + b);
}

// The f16 rows of the fast GEMMs' inputs: v times the GEMM's input scale `sc` (a power of two, 1
// unless the plan measured that input out of f16's range: `dhalf_t`), clamped to f16's range so
// that a step past it stays finite. A value past the range sets *flag (the step is declined) and
// raises *top (that GEMM's largest scaled magnitude, as bits) for the host to pick the scale.
__device__ __forceinline__ float dh_in(float v, float sc) { return fminf(fmaxf(v * sc, -65504.f), 65504.f); }
__device__ __forceinline__ void dh_flag(unsigned int top, unsigned int* flag, unsigned int* top_out) {
    if (top >= 0x47000000u) {
        *flag = 1u;
        if (top_out) atomicMax(top_out, top);
    }
}

// `dnorm` (a row per block) that also writes its rows as f16 for the next GEMM (`xh`, rows of
// p.n halves, the values `dhalf_t` would make of them) and sets *flag as `dhalf_t` does.
extern "C" __global__ void dnorm_h(const float* x, float* out, const float* w, DNP p, unsigned short* xh, unsigned int* flag, float sc,
                                   unsigned int* top_out) {
    __shared__ float red[32];
    const float* xr = x + (size_t)blockIdx.x * p.x_stride;
    float* o = out + (size_t)blockIdx.x * p.o_stride;
    unsigned short* h = xh + (size_t)blockIdx.x * p.n;
    float s = dsq_sum(xr, p.n, p.pre);
    float k = rsqrtf(dblock_sum(s, red) / (float)p.n + p.eps);
    unsigned int top = 0u;
    for (unsigned int i = threadIdx.x; i < p.n; i += blockDim.x) {
        float v = xr[i] * p.pre * k;
        if (p.has_w) v *= w[i];
        if (p.add) v += o[i];
        o[i] = v;
        unsigned short hv;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hv) : "f"(dh_in(v, sc)));
        h[i] = hv;
        top = max(top, __float_as_uint(v * sc) & 0x7fffffffu);
    }
    dh_flag(top, flag, top_out);
}

// ---- x = (x + rmsnorm(y) * wy) * scale, then with has_next out = rmsnorm(x) * wn. One block.
__device__ __forceinline__ void dadd_norm_body(const float* y, float* x, float* out, const float* wy, const float* wn, unsigned int n,
                                               float eps, float scale, unsigned int has_next) {
    __shared__ float red[32];
    // Rows of up to 8 values a thread: their values loaded at once into registers, so that each
    // pass waits for its loads once rather than once a value (the same values, sums and order:
    // the same bits). Muse Glimmer's 6656 at 1024 threads: 3.5 -> 3.1 us a launch back to back.
    constexpr unsigned int NPT = 8;
    if (n <= NPT * blockDim.x) {
        float yv[NPT], xv[NPT];
#pragma unroll
        for (unsigned int r = 0; r < NPT; r++) {
            unsigned int i = threadIdx.x + r * blockDim.x;
            yv[r] = i < n ? y[i] : 0.f;
            xv[r] = i < n ? x[i] : 0.f;
        }
        float s = 0.f;
#pragma unroll
        for (unsigned int r = 0; r < NPT; r++)
            if (threadIdx.x + r * blockDim.x < n) s += yv[r] * yv[r];
        float k = rsqrtf(dblock_sum(s, red) / (float)n + eps);
        float s2 = 0.f;
#pragma unroll
        for (unsigned int r = 0; r < NPT; r++) {
            unsigned int i = threadIdx.x + r * blockDim.x;
            if (i < n) {
                float v = (xv[r] + yv[r] * k * wy[i]) * scale;
                x[i] = v;
                xv[r] = v;
                s2 += v * v;
            }
        }
        if (!has_next) return;
        float k2 = rsqrtf(dblock_sum(s2, red) / (float)n + eps);
#pragma unroll
        for (unsigned int r = 0; r < NPT; r++) {
            unsigned int i = threadIdx.x + r * blockDim.x;
            if (i < n) out[i] = xv[r] * k2 * wn[i];
        }
        return;
    }
    float s = 0.f;
    for (unsigned int i = threadIdx.x; i < n; i += blockDim.x) s += y[i] * y[i];
    float k = rsqrtf(dblock_sum(s, red) / (float)n + eps);
    float s2 = 0.f;
    for (unsigned int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = (x[i] + y[i] * k * wy[i]) * scale;
        x[i] = v;
        s2 += v * v;
    }
    if (!has_next) return;
    float k2 = rsqrtf(dblock_sum(s2, red) / (float)n + eps);
    for (unsigned int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * k2 * wn[i];
}
extern "C" __global__ void dadd_norm(const float* y, float* x, float* out, const float* wy, const float* wn, unsigned int n, float eps,
                                     float scale, unsigned int has_next) {
    dadd_norm_body(y, x, out, wy, wn, n, eps, scale, has_next);
}
// `dadd_norm` for every token of a step: block j takes token j (y, x and out rows `ys`, `xs` and
// `os` floats apart), each token's arithmetic the one-token kernel's.
extern "C" __global__ void dadd_norm_t(const float* y, float* x, float* out, const float* wy, const float* wn, unsigned int n, float eps,
                                       float scale, unsigned int has_next, unsigned int ys, unsigned int xs, unsigned int os) {
    size_t t = blockIdx.x;
    dadd_norm_body(y + t * ys, x + t * xs, out + t * os, wy, wn, n, eps, scale, has_next);
}

// ---- Affine Q4 (the INT4 release's codes with an offset per group: a weight is (q - 8) d + m, m a
// bf16 term per group of `group` values) in prefill plans: the GEMMs of the plain Q4 kernels take
// the (q - 8) d part (`K_OQ4`), and these add the offsets' part, y += M S with S the sums of the
// step's rows over each group (`dq4a_sums`: block (group, token)) and M the n_out x gpr offsets
// (`dq4a_fix`: 256 outputs by 16 tokens a block, gpr up to 256).
extern "C" __global__ void dq4a_sums(const float* x, unsigned int xs, float* s, unsigned int group, unsigned int gpr) {
    __shared__ float red[32];
    unsigned int g = blockIdx.x, t = blockIdx.y;
    const float* xr = x + (size_t)t * xs + (size_t)g * group;
    float v = 0.f;
    for (unsigned int i = threadIdx.x; i < group; i += blockDim.x) v += xr[i];
    v = dblock_sum(v, red);
    if (threadIdx.x == 0) s[(size_t)t * gpr + g] = v;
}
extern "C" __global__ void __launch_bounds__(256) dq4a_fix(const float* s, float* y, unsigned int ys, const unsigned short* off,
                                                           unsigned int n_out, unsigned int gpr, unsigned int rows) {
    __shared__ float ss[16 * 256];
    unsigned int t0 = blockIdx.y * 16, nt = min(16u, rows - t0);
    for (unsigned int i = threadIdx.x; i < 16 * gpr; i += 256) ss[i] = i < nt * gpr ? s[(size_t)t0 * gpr + i] : 0.f;
    __syncthreads();
    unsigned int r = blockIdx.x * 256 + threadIdx.x;
    if (r >= n_out) return;
    float acc[16];
#pragma unroll
    for (int t = 0; t < 16; t++) acc[t] = 0.f;
    const unsigned short* orow = off + (size_t)r * gpr;
    for (unsigned int g = 0; g < gpr; g++) {
        float o = __uint_as_float((unsigned int)orow[g] << 16);
#pragma unroll
        for (int t = 0; t < 16; t++) acc[t] = fmaf(o, ss[t * gpr + g], acc[t]);
    }
    for (unsigned int t = 0; t < nt; t++) y[(size_t)(t0 + t) * ys + r] += acc[t];
}

// ---- Affine Q4 in decode plans on int8 rows of x, as the CPU's decode kernels take it: the
// (q - 8) d part over x rounded to int8 per block of 32 in np planes (the CPU's `ActPlanes`, two
// for a dense model: plane 0 `dq8_x`'s rounding, each further one the residual of those before
// it rounded the same way), the offsets' part over x's own sums (the CPU's `QAct::fsums`), each
// block's value sum_p d xd_p (sum (q - 8) xq_p) + m (sum x), the blocks of a lane in order, then
// the warp's sum.
// `dq8a_x`: rows of x (`xs` floats apart) as int8 (n bytes a row a plane, plane p `qs` bytes
// after plane p - 1) and (d, sum of the block's values) per block of 32 (plane p `ds` pairs after
// plane p - 1; the sum in each); grid ((n / 32) / 8, rows), 256 threads.
// A warp's 32 values (v, lane `lane`) as `dq8a_x` rounds a block: its np planes' 32 bytes at q
// (plane p qs bytes after plane p - 1), their (d, sum of the values) at *d (ds pairs apart).
__device__ __forceinline__ void dq8a_round32(float v, unsigned int lane, unsigned char* q, float2* d, unsigned int np, size_t qs, size_t ds) {
    float sx = warp_sum(v);
    for (unsigned int p = 0; p < np; p++) {
        float amax = warp_max(fabsf(v));
        float inv = amax > 0.f ? __fdiv_rn(127.f, amax) : 0.f;
        int qi = (int)roundf(__fmul_rn(v, inv));
        unsigned int by = (unsigned int)(qi & 255) << (8 * (lane & 3));
        by |= __shfl_xor_sync(0xffffffffu, by, 1);
        by |= __shfl_xor_sync(0xffffffffu, by, 2);
        if ((lane & 3) == 0) ((unsigned int*)(q + p * qs))[lane >> 2] = by;
        float dd = __fdiv_rn(amax, 127.f);
        if (lane == 0) d[p * ds] = make_float2(dd, sx);
        // (Not fused: the residual of the value the plane stands for, d q rounded to f32.)
        v = __fsub_rn(v, __fmul_rn(dd, (float)qi));
    }
}
extern "C" __global__ void __launch_bounds__(256) dq8a_x(const float* x, unsigned int n, unsigned int xs, unsigned char* xq, float2* xd,
                                                         unsigned int np, size_t qs, size_t ds) {
    PDL_GO();
    PDL_WAIT();
    const float* r = x + (size_t)blockIdx.y * xs;
    unsigned int lane = threadIdx.x & 31, nb = n / 32;
    unsigned int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= nb) return;
    dq8a_round32(r[32 * b + lane], lane, xq + (size_t)blockIdx.y * n + 32 * b, xd + (size_t)blockIdx.y * nb + b, np, qs, ds);
}
// `dnorm_q8` for the affine Q4 matvecs (`dnorm_q8a`): the norm's rows rounded as `dq8a_x` rounds
// them, in np planes, in the same launch (its values the norm's, the rounding's operations
// `dq8a_x`'s).
extern "C" __global__ void dnorm_q8a(const float* x, float* out, const float* w, DNP p, unsigned int xts, unsigned int ots,
                                     unsigned char* xq, float2* xd, unsigned int np, size_t qs, size_t ds) {
    PDL_GO();
    PDL_WAIT();
    __shared__ float red[32];
    const float* xr = x + (size_t)blockIdx.y * xts;
    float* o = out + (size_t)blockIdx.y * ots;
    float s = dsq_sum(xr, p.n, p.pre);
    float k = rsqrtf(dblock_sum(s, red) / (float)p.n + p.eps);
    unsigned int lane = threadIdx.x & 31, nb = p.n / 32;
    unsigned int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= nb) return;
    unsigned int i = 32 * b + lane;
    float v = xr[i] * p.pre * k;
    if (p.has_w) v *= w[i];
    o[i] = v;
    dq8a_round32(v, lane, xq + (size_t)blockIdx.y * p.n + 32 * b, xd + (size_t)blockIdx.y * nb + b, np, qs, ds);
}
#elif DENSE_SWEEP == 2
// One block of 32 of an affine Q4 row: its codes less 8 as int8 (four a word, in the values'
// order), its scale and its group's offset term.
struct WQ4A {
    int w[8];
    float d, m;
    __device__ __forceinline__ void load(const DW& wt, unsigned int row, unsigned int b, unsigned int n_in) {
        uint4 u = ((const uint4*)(wt.q + (size_t)row * (n_in / 2)))[b];
        const unsigned int ws[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            w[k] = (int)__vsub4(ws[k] & 0x0f0f0f0fu, 0x08080808u);
            w[k + 4] = (int)__vsub4((ws[k] >> 4) & 0x0f0f0f0fu, 0x08080808u);
        }
        d = f16f(((const unsigned short*)wt.s)[(size_t)row * (n_in / 32) + b]);
        m = bf16f(wt.o[(size_t)row * wt.gpr + b / wt.gk]);
    }
    // Plane p's part (xv its block's 32 integers, xd its scale).
    __device__ __forceinline__ float part(const int* xv, float xd) const {
        int acc = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) acc = __dp4a(w[j], xv[j], acc);
        return __fmul_rn(__fmul_rn(d, xd), (float)acc);
    }
};
// The matvecs (`dmvq_q4a`, pairs `dmvqp_q4a`; mode as `dmv`'s, 0 to 3) over `dq8a_x`'s rows
// (n_in bytes and n_in / 32 pairs a token): NT 1 a grid row per token, RW rows a warp; else
// (`dmvqt_q4a`, `dmvqpt_q4a`) up to NT tokens in one sweep of the weights, the tokens' rows of x
// through shared memory 32 blocks at a time. Each row's sums are the same operations in the same
// order in all of them, so the same bits.
#ifndef Q4AT_ROWS
#define Q4AT_ROWS 2
#endif
// (bx: the block's place among the matrix's; the kernels of three matrices give each its blocks.)
template <bool PAIR, int NT, int RW>
__device__ __forceinline__ void dmvq_q4a_body(DW w, DW w2, const unsigned char* xq, const float2* xd, float* y, unsigned int n_in,
                                              unsigned int n_out, unsigned int ys, unsigned int mode, unsigned int nt, unsigned int np,
                                              size_t qs, size_t ds, unsigned int bx) {
    if constexpr (NT == 1) {
        xq += (size_t)blockIdx.y * n_in;
        xd += (size_t)blockIdx.y * (n_in / 32);
        y += (size_t)blockIdx.y * ys;
    }
    const size_t tq = n_in, td = n_in / 32;
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned int r0 = (bx * (blockDim.x >> 5) + warp) * RW;
    bool live = r0 < n_out;
    if (live) {
        // The warp's rows (their codes) asked into L2 while the grids before this one end (on a
        // discrete card: `pdl_kernels`; weights: nothing before them writes them).
        size_t rb = n_in / 2, nr = min((unsigned int)RW, n_out - r0);
        dprefetch(w.q + r0 * rb, nr * rb, lane);
        if (PAIR) dprefetch(w2.q + r0 * rb, nr * rb, lane);
    }
    PDL_WAIT();
    if (NT == 1 && !live) return;
    unsigned int nb = n_in / 32;
    float a[2][RW][NT];
#pragma unroll
    for (int i = 0; i < RW; i++)
#pragma unroll
        for (int t = 0; t < NT; t++) a[0][i][t] = a[1][i][t] = 0.f;
    // (The sweeps' rows of x in shared memory, plane by plane: [plane][token][word][lane].)
    __shared__ int4 sx[NT == 1 ? 1 : Q4A_PLANES * NT][2][32];
    __shared__ float2 su[NT == 1 ? 1 : Q4A_PLANES * NT][32];
    for (unsigned int c = 0; c < nb; c += 32) {
        unsigned int b = c + lane;
        if constexpr (NT > 1) {
            for (unsigned int i = threadIdx.x; i < np * NT * 64; i += blockDim.x) {
                unsigned int pt = i >> 6, p = pt / NT, t = pt % NT, lb = (i >> 1) & 31, j = i & 1;
                if (t < nt && c + lb < nb) sx[pt][j][lb] = ((const int4*)(xq + p * qs + (size_t)t * tq + 32 * (c + lb)))[j];
            }
            for (unsigned int i = threadIdx.x; i < np * NT * 32; i += blockDim.x) {
                unsigned int pt = i >> 5, p = pt / NT, t = pt % NT, lb = i & 31;
                if (t < nt && c + lb < nb) su[pt][lb] = xd[p * ds + (size_t)t * td + c + lb];
            }
            __syncthreads();
        }
        if (live && b < nb) {
            WQ4A q[2][RW];
#pragma unroll
            for (int i = 0; i < RW; i++) {
                unsigned int row = min(r0 + i, n_out - 1);
                q[0][i].load(w, row, b, n_in);
                if constexpr (PAIR) q[1][i].load(w2, row, b, n_in);
            }
#pragma unroll
            for (int t = 0; t < NT; t++) {
                if ((unsigned int)t < nt) {
                    float s[2][RW];
                    float fs = 0.f;
                    for (unsigned int p = 0; p < np; p++) {
                        int4 x0, x1;
                        float2 u;
                        if constexpr (NT == 1) {
                            const int4* xr = (const int4*)(xq + p * qs + 32 * b);
                            x0 = xr[0], x1 = xr[1];
                            u = xd[p * ds + b];
                        } else {
                            x0 = sx[p * NT + t][0][lane], x1 = sx[p * NT + t][1][lane];
                            u = su[p * NT + t][lane];
                        }
                        fs = u.y;
                        const int xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                        for (int i = 0; i < RW; i++) {
                            float v0 = q[0][i].part(xv, u.x), v1 = PAIR ? q[1][i].part(xv, u.x) : 0.f;
                            s[0][i] = p ? __fadd_rn(s[0][i], v0) : v0;
                            if constexpr (PAIR) s[1][i] = p ? __fadd_rn(s[1][i], v1) : v1;
                        }
                    }
#pragma unroll
                    for (int i = 0; i < RW; i++) {
                        a[0][i][t] = __fadd_rn(a[0][i][t], __fadd_rn(s[0][i], __fmul_rn(q[0][i].m, fs)));
                        if constexpr (PAIR) a[1][i][t] = __fadd_rn(a[1][i][t], __fadd_rn(s[1][i], __fmul_rn(q[1][i].m, fs)));
                    }
                }
            }
        }
        if constexpr (NT > 1) __syncthreads();
    }
    if (!live) return;
#pragma unroll
    for (int t = 0; t < NT; t++) {
        if ((unsigned int)t >= nt) break;
#pragma unroll
        for (int i = 0; i < RW; i++) {
            float av = warp_sum(a[0][i][t]), bv = PAIR ? warp_sum(a[1][i][t]) : 0.f;
            if (lane == 0 && r0 + i < n_out) dmv_out(y + (size_t)t * ys + r0 + i, av, bv, mode, nullptr);
        }
    }
}
#define DMVQ_Q4A(NAME, PAIR, NT, RW)                                                                                            \
    extern "C" __global__ void __launch_bounds__(256) NAME(DW w, DW w2, const unsigned char* xq, const float2* xd, float* y,      \
                                                           unsigned int n_in, unsigned int n_out, unsigned int ys,               \
                                                           unsigned int mode, unsigned int nt, unsigned int np, size_t qs,      \
                                                           size_t ds) {                                                          \
        PDL_GO();                                                                                                                \
        dmvq_q4a_body<PAIR, NT, RW>(w, w2, xq, xd, y, n_in, n_out, ys, mode, nt, np, qs, ds, blockIdx.x);                       \
    }
// Rows a warp of the one-token kernels (`q4a1_rows` in `cuda_decode.rs`): each row's sums are the
// same whatever it is.
#ifndef Q4A1_ROWS
#define Q4A1_ROWS 1
#endif
DMVQ_Q4A(dmvq_q4a, false, 1, Q4A1_ROWS) DMVQ_Q4A(dmvqp_q4a, true, 1, Q4A1_ROWS) DMVQ_Q4A(dmvqt_q4a, false, 8, Q4AT_ROWS)
DMVQ_Q4A(dmvqpt_q4a, true, 8, Q4AT_ROWS)
// Up to three matvecs over one x in one launch (`dmvq3_q4a`, sweeps `dmvq3t_q4a`: the q / k / v of
// a layer, stores): the grid's blocks are the three's blocks in turn (n2 0: two), each block's
// sums its own launch's.
#define DMVQ3_Q4A(NAME, NT, RW)                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256) NAME(DW w0, DW w1, DW w2, const unsigned char* xq, const float2* xd,       \
                                                           float* y0, float* y1, float* y2, unsigned int n_in, unsigned int n0,  \
                                                           unsigned int n1, unsigned int n2, unsigned int ys0, unsigned int ys1, \
                                                           unsigned int ys2, unsigned int nt, unsigned int np, size_t qs,       \
                                                           size_t ds) {                                                          \
        PDL_GO();                                                                                                                \
        unsigned int rpb = (blockDim.x >> 5) * RW, b0 = (n0 + rpb - 1) / rpb, b1 = (n1 + rpb - 1) / rpb, b = blockIdx.x;        \
        if (b < b0)                                                                                                              \
            dmvq_q4a_body<false, NT, RW>(w0, w0, xq, xd, y0, n_in, n0, ys0, 0, nt, np, qs, ds, b);                               \
        else if (b < b0 + b1)                                                                                                    \
            dmvq_q4a_body<false, NT, RW>(w1, w1, xq, xd, y1, n_in, n1, ys1, 0, nt, np, qs, ds, b - b0);                          \
        else                                                                                                                     \
            dmvq_q4a_body<false, NT, RW>(w2, w2, xq, xd, y2, n_in, n2, ys2, 0, nt, np, qs, ds, b - b0 - b1);                     \
    }
DMVQ3_Q4A(dmvq3_q4a, 1, Q4A1_ROWS) DMVQ3_Q4A(dmvq3t_q4a, 8, Q4AT_ROWS)

#endif
#endif

#if !DENSE_SWEEP
// ---- Attention inputs of the token: blocks nh query heads, then nkv key heads, then nkv value
// heads, a thread per dimension. Keys and values go to the caches at sp[0] and to kout / vout.
// ring: the cache is a ring of that many rows (position p at row p % ring), 0: a row per position.
// kvh: the caches hold half rows (1, `gpu_kv=f16`), q8 ones (2, `gpu_kv=q8`), else f32 ones.
struct DQP { unsigned int nh, nkv, hd, half_rot, q_stride, k_off, v_off, interleaved, has_qn, has_kn, v_norm, v_from_k; float eps; unsigned int ring, kvh, _p; };
// The cache row of position p (`ring` of DQP / DAP).
__device__ __forceinline__ size_t kv_row(unsigned int p, unsigned int ring) { return ring ? p % ring : p; }
// ---- The caches' rows as f32 (`float`) or half (`unsigned short`, `gpu_kv=f16`): a value is
// written rounded to nearest (clamped to half's finite range, as Metal's `kv_store`; the host's
// uploads round alike, `kv_to_half` in `cuda_decode.rs`) and read widened exactly.
__device__ __forceinline__ float kv_h2f(unsigned short h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}
__device__ __forceinline__ unsigned short kv_f2h(float v) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(fminf(fmaxf(v, -65504.f), 65504.f)));
    return h;
}
// Four consecutive values from c (16-byte aligned for f32 rows, 8 for half ones).
__device__ __forceinline__ float4 kv_ld4(const float* c) { return *(const float4*)c; }
__device__ __forceinline__ float4 kv_ld4(const unsigned short* c) {
    uint2 u = *(const uint2*)c;
    return make_float4(kv_h2f((unsigned short)(u.x & 0xffffu)), kv_h2f((unsigned short)(u.x >> 16)),
                       kv_h2f((unsigned short)(u.y & 0xffffu)), kv_h2f((unsigned short)(u.y >> 16)));
}
// The two halves of a word, widened.
__device__ __forceinline__ float2 kv_h2(unsigned int u) { return make_float2(kv_h2f((unsigned short)(u & 0xffffu)), kv_h2f((unsigned short)(u >> 16))); }
// N consecutive values from c (N 2, 4 or a multiple of 8; aligned to N values, to 4 for f32 rows
// of 4 or more), widened.
template <int N> __device__ __forceinline__ void kv_ldn(const float* c, float* v) {
    if constexpr (N % 4 == 0) {
        for (int i = 0; i < N / 4; i++) {
            float4 f = ((const float4*)c)[i];
            v[4 * i] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
        }
    } else {
        for (int d = 0; d < N; d++) v[d] = c[d];
    }
}
template <int N> __device__ __forceinline__ void kv_ldn(const unsigned short* c, float* v) {
    if constexpr (N % 8 == 0) {
        for (int i = 0; i < N / 8; i++) {
            uint4 u = ((const uint4*)c)[i];
            float2 a = kv_h2(u.x), b = kv_h2(u.y), e = kv_h2(u.z), f = kv_h2(u.w);
            v[8 * i] = a.x; v[8 * i + 1] = a.y; v[8 * i + 2] = b.x; v[8 * i + 3] = b.y;
            v[8 * i + 4] = e.x; v[8 * i + 5] = e.y; v[8 * i + 6] = f.x; v[8 * i + 7] = f.y;
        }
    } else if constexpr (N == 4) {
        uint2 u = *(const uint2*)c;
        float2 a = kv_h2(u.x), b = kv_h2(u.y);
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else {
        float2 a = kv_h2(*(const unsigned int*)c);
        v[0] = a.x; v[1] = a.y;
    }
}
// ---- q8 rows (`gpu_kv=q8`, `kv_q8.rs`): a head row (a position's values of one KV head) is HD int8
// codes, then HD / 32 half scales, then zeros up to a multiple of 8 bytes (`kv_qb`); the host's q8
// caches hold the same bytes. A block of 32 values has the scale d = half(amax / 127) (clamped to
// half's range) and the codes rint(x / d) clamped to +-127 (zeros where d is not positive), both
// divisions IEEE (`__fdiv_rn`, whatever --use_fast_math does to `/`), as the host's
// `kv_q8::quant_rows`: a row the host quantizes from a step's f32 rows holds the device's bits. A
// value reads back as code * d, exact in f32.
__host__ __device__ constexpr unsigned int kv_qb(unsigned int hd) { return (hd + hd / 16 + 7) / 8 * 8; }
// The head row of cache row r and KV head kvh of a cache of KT rows (f32, half, or q8 bytes).
template <typename KT>
__device__ __forceinline__ const KT* kv_head(const KT* c, size_t r, unsigned int nkv, unsigned int kvh, unsigned int hd) {
    return c + (r * nkv + kvh) * (sizeof(KT) == 1 ? kv_qb(hd) : hd);
}
__device__ __forceinline__ float kv_q2f(unsigned int b) { return (float)(int)(signed char)(b & 0xffu); }
// N values of a head row from column c (N 2, 4 or a multiple of 8, within a block of 32 for q8;
// aligned to N values, to 4 for f32 rows of 4 or more), widened: `kv_ldn` for f32 and half rows,
// code times scale for q8 ones.
template <int N, typename KT>
__device__ __forceinline__ void kv_ldr(const KT* row, unsigned int c, unsigned int hd, float* v) {
    if constexpr (sizeof(KT) == 1) {
        const unsigned char* q = (const unsigned char*)row + c;
        float d = kv_h2f(((const unsigned short*)((const unsigned char*)row + hd))[c >> 5]);
        if constexpr (N % 8 == 0) {
            for (int i = 0; i < N / 8; i++) {
                uint2 u = ((const uint2*)q)[i];
                for (int j = 0; j < 4; j++) {
                    v[8 * i + j] = kv_q2f(u.x >> (8 * j)) * d;
                    v[8 * i + 4 + j] = kv_q2f(u.y >> (8 * j)) * d;
                }
            }
        } else if constexpr (N == 4) {
            unsigned int u = *(const unsigned int*)q;
            for (int j = 0; j < 4; j++) v[j] = kv_q2f(u >> (8 * j)) * d;
        } else {
            unsigned int u = *(const unsigned short*)q;
            v[0] = kv_q2f(u) * d;
            v[1] = kv_q2f(u >> 8) * d;
        }
    } else {
        kv_ldn<N>(row + c, v);
    }
}
// Dimension i's value v of a q8 head row (a thread per dimension, whole warps over blocks of 32:
// the block's largest magnitude by shuffles).
__device__ __forceinline__ void kv_q8_put(unsigned char* row, unsigned int hd, unsigned int i, float v) {
    float a = fabsf(v);
    for (unsigned int w = 16; w >= 1; w >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, w));
    unsigned short dh = kv_f2h(__fdiv_rn(a, 127.f));
    float d = kv_h2f(dh);
    float q = d > 0.f ? fminf(fmaxf(rintf(__fdiv_rn(v, d)), -127.f), 127.f) : 0.f;
    row[i] = (unsigned char)(signed char)(int)q;
    if ((i & 31u) == 0) ((unsigned short*)(row + hd))[i >> 5] = dh;
    // (The padding past the scales stays as the copy was made: zeros.)
}
// Dimension i's value v of head hh at cache row r into a cache of f32 rows (fmt 0), half rows (1) or
// q8 rows (2; every lane of the warp storing its dimension).
__device__ __forceinline__ void kv_put(void* c, size_t r, unsigned int nkv, unsigned int hh, unsigned int hd, unsigned int i, float v,
                                       unsigned int fmt) {
    size_t at = r * nkv + hh;
    if (fmt == 2) kv_q8_put((unsigned char*)c + at * kv_qb(hd), hd, i, v);
    else if (fmt == 1) ((unsigned short*)c)[at * hd + i] = kv_f2h(v);
    else ((float*)c)[at * hd + i] = v;
}
#if !ATTN_WIDTH
extern "C" __global__ void dqk_rope(const float* qkv, float* qo, void* kc, void* vc, float* kout, float* vout, const float* qn,
                                    const float* kn, const float* cs, const unsigned int* sp, DQP p) {
    PDL_GO();
    PDL_WAIT();
    __shared__ float buf[512];
    __shared__ float red[32];
    unsigned int h = blockIdx.x, i = threadIdx.x, hd = p.hd, pos = sp[0];
    unsigned int kind = h < p.nh ? 0 : (h < p.nh + p.nkv ? 1 : 2);
    unsigned int hh = kind == 0 ? h : (kind == 1 ? h - p.nh : h - p.nh - p.nkv);
    float v = kind == 0 ? qkv[hh * p.q_stride + i]
            : (kind == 1 || p.v_from_k) ? qkv[p.k_off + hh * hd + i] : qkv[p.v_off + hh * hd + i];
    bool norm = kind == 0 ? p.has_qn != 0 : (kind == 1 ? p.has_kn != 0 : p.v_norm != 0);
    if (norm) {
        float s = dblock_sum(v * v, red);
        v = v * rsqrtf(s / (float)hd + p.eps);
        if (kind == 0) v *= qn[i];
        else if (kind == 1) v *= kn[i];
    }
    if (kind == 2) {
        kv_put(vc, kv_row(pos, p.ring), p.nkv, hh, hd, i, v, p.kvh);
        vout[hh * hd + i] = v;
        return;
    }
    buf[i] = v;
    __syncthreads();
    unsigned int hr = p.half_rot;
    if (i < 2 * hr) {
        if (p.interleaved) {
            unsigned int j = i / 2;
            float c = cs[j], s = cs[hr + j];
            float x1 = buf[2 * j], x2 = buf[2 * j + 1];
            v = (i % 2 == 0) ? x1 * c - x2 * s : x2 * c + x1 * s;
        } else {
            unsigned int j = i % hr;
            float c = cs[j], s = cs[hr + j];
            float x1 = buf[j], x2 = buf[j + hr];
            v = (i < hr) ? x1 * c - x2 * s : x2 * c + x1 * s;
        }
    }
    if (kind == 0) qo[hh * hd + i] = v;
    else {
        kv_put(kc, kv_row(pos, p.ring), p.nkv, hh, hd, i, v, p.kvh);
        kout[hh * hd + i] = v;
    }
}

// A step's new keys and values (the f32 rows of `kout` / `vout`) as the device's copies hold them
// (`kv_put`: half or q8 head rows, f32 rows as they are), for host caches of the copies' formats:
// fewer bytes down and nothing to round on the host, the bits the copies have. One entry per cache:
// its keys' and values' rows (t tokens of nkv head rows of hd), its format, and the bytes a token of
// the caches before it packs to (`at`): cache c's keys from t at, its values after them. grid
// (caches, 2 t nkv: a head row each, keys first), a thread per dimension (whole warps, as `dqk_rope`'s
// blocks: q8 rows' scales by shuffles over blocks of 32).
struct DKP { const float* k; const float* v; unsigned int at, nkv, hd, fmt; };
extern "C" __global__ void dkv_pack(const DKP* tab, unsigned char* out, unsigned int t) {
    const DKP e = tab[blockIdx.x];
    unsigned int r = blockIdx.y, i = threadIdx.x, n = t * e.nkv, hd = e.hd;
    if (r >= 2 * n || i >= hd) return;
    unsigned int part = r / n, j = r % n;
    float v = (part ? e.v : e.k)[(size_t)j * hd + i];
    unsigned int rb = e.fmt == 2 ? kv_qb(hd) : hd * (e.fmt == 1 ? 2 : 4);
    unsigned char* row = out + (size_t)t * e.at + ((size_t)part * n + j) * rb;
    if (e.fmt == 2) {
        kv_q8_put(row, hd, i, v);
        // (The padding past the scales: zeros, as the host's rows have it.)
        if (i < rb - hd - hd / 16) row[hd + hd / 16 + i] = 0;
    } else if (e.fmt == 1) ((unsigned short*)row)[i] = kv_f2h(v);
    else ((float*)row)[i] = v;
}

#endif
// ---- Attention of one query per head over cache positions lo .. len - 1 (len = sp[0] + 1, lo from
// the window). A block of 8 warps per (G query heads sharing a KV head, chunk of keys); warp w
// takes blocks of 32 keys (`dattn_body`).
// Long contexts split over up to 64 chunks (partials combined by dattn_combine); the split is
// derived from len on the device, so the launch does not depend on the position.
// sp = [position, first position of the step, tokens of the step, index in the step]. block: 1 a
// DSpark draft block (every token sees the cached positions before the step, the last `window` if
// set, and the step's tokens), 2 causal within the block, 8 the window before each token's own
// position rather than the step's first (DFlash-2's rows).
// block 4: QSA (`Op::AttendSel`, Qwen4-Exp): window is the block size r and _q the blocks kept; past
// _q complete blocks the keys are the len positions listed at idx (`dqsa_topk`), else all.
// ring: as DQP's.
// tile: `dattng_body`'s chunks (whole tiles of 32 keys), `attn_split`.
// splits: grid height and partials per head, bounded by the window or QSA budget.
struct DAP { unsigned int nh, nkv, window, has_gate, g_stride, block; float scale; unsigned int _q, ring, tile, splits; };
// Whether the keys are the positions listed (QSA): then len is their count and lo 0.
__device__ __forceinline__ bool attn_split(const unsigned int* sp, DAP p, unsigned int& len, unsigned int& lo,
                                           unsigned int& chunk, unsigned int& nsplit) {
    unsigned int window = p.window;
    bool listed = false;
    if (p.block & 4) {
        len = sp[0] + 1;
        lo = 0;
        unsigned int r = p.window, nb = len / r;
        if (nb > p._q) {
            len = p._q * r + len - nb * r;
            listed = true;
        }
    } else if (p.block & 1) {
        unsigned int pos0 = sp[1], at = (p.block & 8) ? pos0 + sp[3] + 1 : pos0;
        lo = window != 0 && at > window ? at - window : 0;
        len = (p.block & 2) ? pos0 + sp[3] + 1 : pos0 + sp[2];
    } else {
        len = sp[0] + 1;
        lo = window != 0 && len > window ? len - window : 0;
    }
    unsigned int n = len - lo;
    // (`p.tile`: `dattng_body`'s chunks, whole tiles of 32 keys: one tile each up to 1024 keys,
    // at least two past them.)
    if (p.tile) chunk = max(n <= 1024 ? 32u : 64u, (((n + 63) / 64) + 31) / 32 * 32);
    else chunk = max(256u, (((n + 63) / 64) + 255) / 256 * 256);
    nsplit = (n + chunk - 1) / chunk;
    return listed;
}
#if ATTN_WIDTH
// From how many keys (len - lo) a block scores its keys a row of lanes each (`dattn_body`'s long
// path: whole rows read at once) rather than a lane each: fixed per row type and device, so the
// path is a function of the position alone and a step's tokens, batched rows and chains take a
// one-token step's (measured: Qwen3-8B's heads, RTX 5080 and GB10, `cuda::tests::dattn_bench`).
// q8 rows take the f32 rows' (`dattnq_body` reads both paths equally fast): the f32 kernel's bits.
#if DPREFETCH
#ifndef DATTN_LONG_F32
#define DATTN_LONG_F32 2048u
#endif
#ifndef DATTN_LONG_F16
#define DATTN_LONG_F16 8192u
#endif
#ifndef DATTN_LONG_Q8
#define DATTN_LONG_Q8 DATTN_LONG_F32
#endif
#else
// (An integrated device's module, `DPREFETCH` 0: the GB10.)
#ifndef DATTN_LONG_F32
#define DATTN_LONG_F32 1024u
#endif
#ifndef DATTN_LONG_F16
#define DATTN_LONG_F16 1024u
#endif
#ifndef DATTN_LONG_Q8
#define DATTN_LONG_Q8 DATTN_LONG_F32
#endif
#endif
// ---- `dattn_body` over q8 rows (`dattnq_*`, `dattntq_*`, `dattnrq_*`, heads up to 256): the f32
// kernel's arithmetic (its scores, softmax, sums and their order on either path, from the f32
// rows' threshold: the f32 kernel's bits over the widened values), the rows staged in shared
// memory. Each warp copies the rows it is to read by `cp.async`, in pieces of P rows (about 1 KB),
// into a ring of NP pieces of its own: its keys' pieces, then its values', block of 32 after block
// of 32, a piece copied each time one is read. Heads up to 128 score their keys a lane a key from
// the ring on both paths (the long path's partial dots summed in its shuffles' tree, without the
// shuffles). `dattn_body` reading q8 rows where they lie had a round's row pieces in flight (272
// bytes at heads of 128) and reached 473 of the RTX 5080's 960 GB/s at 32k positions; this, 706
// (`cuda::tests::dattn_bench`).
template <int D> struct Q8R {
    static constexpr unsigned int HD = D * 32, RB = kv_qb(HD), U = RB / 8;
    static constexpr unsigned int P = HD <= 64 ? 16 : HD <= 128 ? 8 : HD <= 256 ? 4 : 2, PPB = 32 / P, NP = 5;
    // Whether short ranges (a lane a key, the whole row) read their keys from the ring too (their
    // block's PPB pieces at once): heads up to 128.
    static constexpr bool SHORT = PPB < NP;
    static constexpr unsigned int SLOT = P * RB;
};
// (Two blocks an SM: their rings fill 91 of the 100 KB of shared memory an SM has. Heads of 512 keep
// `dattn_body_x` (its `Q8X` path), two query heads a block as f32 and half rows (`attn_grp` in
// `cuda_decode.rs`).)
// (`DQ8_L2PF`: `dattnq_body` asks its rows' lines into L2 whole before copying them; on the
// GB10, whose module is `DPREFETCH` 0: on the RTX 5080 it cost 0.5-1%.)
#ifndef DQ8_L2PF
#define DQ8_L2PF (!DPREFETCH)
#endif
// (`Q8X_L2PF`: `dattn_body_x` over q8 rows of 512 asks lines of its rows into L2 whole where two
// or more KV heads interleave their rows: the GB10's module, as `DQ8_L2PF`.)
#ifndef Q8X_L2PF
#define Q8X_L2PF (!DPREFETCH)
#endif
#define DQ8LB_2 __launch_bounds__(256, 2)
#define DQ8LB_4 __launch_bounds__(256, 2)
#define DQ8LB_8 __launch_bounds__(256, 2)
#define DQ8LB_16
template <unsigned int N> __device__ __forceinline__ void q8_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
template <int D, int G>
__device__ __forceinline__ void dattnq_body(const float* q, const unsigned char* kc, const unsigned char* vc, float* out, const float* gate,
                                            float* part, const unsigned int* sp, DAP p) {
    PDL_GO();
    PDL_WAIT();
    using Q = Q8R<D>;
    constexpr unsigned int HD = D * 32, RB = Q::RB, U = Q::U, P = Q::P, PPB = Q::PPB, SLOT = Q::SLOT, NP = Q::NP;
    constexpr int S = D == 4 ? 2 : 1, DL = D * S;
    constexpr unsigned int DK = HD / 32 > 8 ? HD / 32 : 8, LK = HD / DK, R = 32 / LK;
    static_assert(P % R == 0 && P % S == 0, "pieces of whole rounds");
    __shared__ float sm[16];
    __shared__ __align__(16) unsigned char ring[8][NP * SLOT];
    __shared__ __align__(16) float qs[G * HD];
    unsigned int len, lo, chunk, nsplit;
    attn_split(sp, p, len, lo, chunk, nsplit);
    unsigned int split = blockIdx.y;
    if (split >= nsplit) return;
    bool rows = len - lo >= DATTN_LONG_Q8;
    unsigned int tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
    unsigned int sub = lane / (32 / S), li = lane % (32 / S), kg = lane / LK, kl = lane % LK;
    unsigned int h0 = blockIdx.x * G, kvh = h0 / (p.nh / p.nkv);
    const float NEG = -__uint_as_float(0x7f800000u);
    unsigned int j0 = lo + split * chunk, j1 = min(len, j0 + chunk);
    // The warp's pieces in order: per block of 32 keys (base j0 + 32 sg + 256 k), its keys' PPB
    // pieces (unless a short range reads its keys where they lie), then its values'.
    bool kring = rows || Q::SHORT;
    unsigned int per = kring ? 2 * PPB : PPB;
    unsigned char* wr = ring[sg];
    unsigned int ns = 0;
    auto issue = [&]() {
        unsigned int s = ns++;
        unsigned int k = s / per, w = s % per;
        unsigned int base = j0 + sg * 32 + k * 256;
        if (base < j1) {
            const unsigned char* c = kring && w < PPB ? kc : vc;
            unsigned int pc = kring && w >= PPB ? w - PPB : w;
            unsigned char* dst = wr + (s % NP) * SLOT;
#if DQ8_L2PF
            // The whole 128-byte lines of the piece's rows asked into L2 before their copies (NL a
            // row at most; a line holding any byte of the row, so never past its allocation). A
            // head row is 136 of every 1088 bytes at heads of 128 and 8 KV heads: its first and
            // last lines are shared with the next KV heads' blocks, and the GB10's L2 filled such
            // lines from memory a part at a time, 193 GB/s at 32k positions with the ring's copies
            // alone (rows of 128 bytes, or each block's rows contiguous: 231). Asked whole first,
            // the kernel reads 226 GB/s (the half rows' kernel: 235). Asking further ahead (the
            // next pieces' lines) or after the copies, or the split's rows by a block a slice,
            // was slower.
            {
                constexpr unsigned int NL = (RB + 127) / 128 + 1;
                static_assert(P * NL <= 32, "a lane a line");
                unsigned int r = lane / NL, j = base + pc * P + r;
                if (r < P && j < j1) {
                    size_t ra = (size_t)kv_head(c, kv_row(j, p.ring), p.nkv, kvh, HD), la = (ra & ~(size_t)127) + 128 * (lane % NL);
                    if (la < ra + RB) asm volatile("prefetch.global.L2 [%0];" ::"l"(la));
                }
            }
#endif
            for (unsigned int u = lane; u < P * U; u += 32) {
                unsigned int r = u / U, x = u % U, j = base + pc * P + r;
                if (j < j1) {
                    const unsigned char* src = kv_head(c, kv_row(j, p.ring), p.nkv, kvh, HD) + 8 * x;
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"((unsigned int)__cvta_generic_to_shared(dst + r * RB + 8 * x)),
                                 "l"(src) : "memory");
                }
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    for (unsigned int i = 0; i < NP; i++) issue();
    // Piece number nc (the oldest not released) and the ones after it.
    unsigned int nc = 0;
    auto slot = [&](unsigned int i) -> const unsigned char* { return wr + ((nc + i) % NP) * SLOT; };
    auto release = [&](unsigned int n) {
        __syncwarp();
        for (unsigned int i = 0; i < n; i++) issue();
        nc += n;
    };
    for (unsigned int i = tid; i < G * HD; i += 256) qs[i] = q[h0 * HD + i] * p.scale;
    __syncthreads();
    float o[G][DL], m[G], l[G];
    for (int g = 0; g < G; g++) {
        m[g] = NEG;
        l[g] = 0.f;
        for (int d = 0; d < DL; d++) o[g][d] = 0.f;
    }
    for (unsigned int base = j0 + sg * 32; base < j1; base += 8 * 32) {
        unsigned int j = base + lane;
        float s[G];
        for (int g = 0; g < G; g++) s[g] = NEG;
        if (Q::SHORT && rows) {
            // The long path's arithmetic a lane a key: the LK partial dots of DK dimensions, summed
            // in the tree the shuffles of `dattn_body` sum them in (lanes i and i + LK / 2 first).
            q8_wait<NP - PPB>();
            __syncwarp();
            if (j < j1) {
                const unsigned char* kr = slot(lane / P) + (lane % P) * RB;
                float pp[G][LK / 2];
#pragma unroll
                for (unsigned int c = 0; c < LK; c++) {
                    float kk[DK];
                    kv_ldr<DK>(kr, c * DK, HD, kk);
                    for (int g = 0; g < G; g++) {
                        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
                        for (unsigned int i = 0; i < DK / 4; i++) {
                            float4 q4 = ((const float4*)(qs + g * HD + c * DK))[i];
                            acc.x = fmaf(kk[4 * i], q4.x, acc.x); acc.y = fmaf(kk[4 * i + 1], q4.y, acc.y);
                            acc.z = fmaf(kk[4 * i + 2], q4.z, acc.z); acc.w = fmaf(kk[4 * i + 3], q4.w, acc.w);
                        }
                        float x = (acc.x + acc.y) + (acc.z + acc.w);
                        if (c < LK / 2) pp[g][c] = x;
                        else pp[g][c - LK / 2] += x;
                    }
                }
                for (int g = 0; g < G; g++) {
#pragma unroll
                    for (unsigned int w = LK / 4; w >= 1; w >>= 1)
                        for (unsigned int i = 0; i < w; i++) pp[g][i] += pp[g][i + w];
                    s[g] = pp[g][0];
                }
            }
            release(PPB);
        } else if (rows) {
#pragma unroll 1
            for (unsigned int pc = 0; pc < PPB; pc++) {
                q8_wait<NP - 1>();
                __syncwarp();
                const unsigned char* sl = slot(0);
#pragma unroll 1
                for (unsigned int r = pc * (P / R); r < (pc + 1) * (P / R); r++) {
                    unsigned int jr = base + r * R + kg;
                    float pg[G];
                    for (int g = 0; g < G; g++) pg[g] = 0.f;
                    if (jr < j1) {
                        float kk[DK];
                        kv_ldr<DK>(sl + (r * R + kg - pc * P) * RB, kl * DK, HD, kk);
                        for (int g = 0; g < G; g++) {
                            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
                            for (unsigned int i = 0; i < DK / 4; i++) {
                                float4 q4 = ((const float4*)(qs + g * HD + kl * DK))[i];
                                acc.x = fmaf(kk[4 * i], q4.x, acc.x); acc.y = fmaf(kk[4 * i + 1], q4.y, acc.y);
                                acc.z = fmaf(kk[4 * i + 2], q4.z, acc.z); acc.w = fmaf(kk[4 * i + 3], q4.w, acc.w);
                            }
                            pg[g] = (acc.x + acc.y) + (acc.z + acc.w);
                        }
                    }
                    for (int g = 0; g < G; g++) {
                        float x = pg[g];
                        for (unsigned int w = LK / 2; w >= 1; w >>= 1) x += __shfl_xor_sync(0xffffffffu, x, w);
                        x = __shfl_sync(0xffffffffu, x, (lane % R) * LK);
                        if (lane / R == r && j < j1) s[g] = x;
                    }
                }
                release(1);
            }
        } else {
            const unsigned char* kr = nullptr;
            if constexpr (Q::SHORT) {
                q8_wait<NP - PPB>();
                __syncwarp();
                kr = slot(lane / P) + (lane % P) * RB;
            } else {
                kr = kv_head(kc, kv_row(j, p.ring), p.nkv, kvh, HD);
            }
            if (j < j1) {
                float4 acc[G];
                for (int g = 0; g < G; g++) acc[g] = make_float4(0.f, 0.f, 0.f, 0.f);
                for (unsigned int d0 = 0; d0 < HD / 8; d0++) {
                    float kk[8];
                    kv_ldr<8>(kr, 8 * d0, HD, kk);
                    for (unsigned int e = 0; e < 2; e++) {
                        unsigned int d = d0 * 2 + e;
                        float4 k4 = make_float4(kk[4 * e], kk[4 * e + 1], kk[4 * e + 2], kk[4 * e + 3]);
                        for (int g = 0; g < G; g++) {
                            float4 q4 = ((const float4*)(qs + g * HD))[d];
                            acc[g].x = fmaf(k4.x, q4.x, acc[g].x); acc[g].y = fmaf(k4.y, q4.y, acc[g].y);
                            acc[g].z = fmaf(k4.z, q4.z, acc[g].z); acc[g].w = fmaf(k4.w, q4.w, acc[g].w);
                        }
                    }
                }
                for (int g = 0; g < G; g++) s[g] = (acc[g].x + acc[g].y) + (acc[g].z + acc[g].w);
            }
            if constexpr (Q::SHORT) release(PPB);
        }
        float e[G];
        for (int g = 0; g < G; g++) {
            float mn = fmaxf(m[g], warp_max(s[g]));
            float a = expf(m[g] - mn);
            e[g] = j < j1 ? expf(s[g] - mn) : 0.f;
            l[g] = l[g] * a + warp_sum(e[g]);
            for (int d = 0; d < DL; d++) o[g][d] *= a;
            m[g] = mn;
        }
        unsigned int nb = min(32u, j1 - base);
#pragma unroll 1
        for (unsigned int pc = 0; pc < PPB; pc++) {
            q8_wait<NP - 1>();
            __syncwarp();
            const unsigned char* sl = slot(0);
            unsigned int te = min(nb, (pc + 1) * P);
#pragma unroll
            for (unsigned int t0 = pc * P; t0 < (pc + 1) * P; t0 += S) {
                if (t0 >= te) break;
                unsigned int t = t0 + sub;
                float v[DL];
                if (t < nb) {
                    kv_ldr<DL>(sl + (t - pc * P) * RB, li * DL, HD, v);
                } else {
                    for (int d = 0; d < DL; d++) v[d] = 0.f;
                }
                for (int g = 0; g < G; g++) {
                    float et = __shfl_sync(0xffffffffu, e[g], t);
                    for (int d = 0; d < DL; d++) o[g][d] = fmaf(et, v[d], o[g][d]);
                }
            }
            release(1);
        }
    }
    if constexpr (S > 1) {
        for (int g = 0; g < G; g++)
            for (int d = 0; d < DL; d++)
                for (int w = 16; w >= 32 / S; w >>= 1) o[g][d] += __shfl_xor_sync(0xffffffffu, o[g][d], w);
    }
    // (The warps' sums go where their rings were: every copy landed, none issued after.)
    q8_wait<0>();
    __syncwarp();
    for (int g = 0; g < G; g++) {
        unsigned int h = h0 + g;
        if (lane == 0) { sm[sg] = m[g]; sm[8 + sg] = l[g]; }
        if (sub == 0)
            for (int d = 0; d < DL; d++) ((float*)ring[sg])[li * DL + d] = o[g][d];
        __syncthreads();
        float M = sm[0];
        for (unsigned int s = 1; s < 8; s++) M = fmaxf(M, sm[s]);
        float L = 0.f;
        for (unsigned int s = 0; s < 8; s++) L += sm[s] == NEG ? 0.f : sm[8 + s] * expf(sm[s] - M);
        for (unsigned int i = tid; i < HD; i += 256) {
            float acc = 0.f;
            for (unsigned int s = 0; s < 8; s++) if (sm[s] != NEG) acc += ((const float*)ring[s])[i] * expf(sm[s] - M);
            if (nsplit > 1) {
                float* pp = part + ((size_t)h * p.splits + split) * (HD + 2);
                pp[i] = acc;
                if (i == 0) { pp[HD] = M; pp[HD + 1] = L; }
                continue;
            }
            float r = acc / L;
            if (p.has_gate) r *= dsig(gate[h * p.g_stride + i]);
            out[h * HD + i] = r;
        }
        __syncthreads();
    }
}
// The 128-byte lines of the q8 rows of positions j .. j + n - 1 (below j1) of KV head kvh asked
// into L2 whole (`Q8X_L2PF`), a lane a line: each row's first and last lines (EDGE), the ones it
// shares with the rows of the KV heads beside it, or all of them (a row of 544 bytes: 6 at most).
template <bool EDGE, typename KT, typename AT>
__device__ __forceinline__ void q8x_pf(const KT* c, AT at, unsigned int j, unsigned int n, unsigned int j1, unsigned int nkv,
                                       unsigned int kvh, unsigned int hd, unsigned int lane) {
    constexpr unsigned int NL = EDGE ? 2 : 6;
    if (!Q8X_L2PF || nkv < 2) return;
    for (unsigned int u = lane; u < n * NL; u += 32) {
        unsigned int r = u / NL, jr = j + r, x = u % NL;
        if (jr < j1) {
            size_t ra = (size_t)kv_head(c, at(jr), nkv, kvh, hd), la;
            if (EDGE) la = x == 0 ? ra & ~(size_t)127 : (ra + kv_qb(hd) - 1) & ~(size_t)127;
            else la = (ra & ~(size_t)127) + 128 * x;
            if (la < ra + kv_qb(hd)) asm volatile("prefetch.global.L2 [%0];" ::"l"(la));
        }
    }
}
// SEL: QSA's list of positions `idx` (block 4 of `DAP`). KT: the caches' rows (`kv_ld`).
//
// Each warp takes blocks of 32 keys. Scores: short ranges (fewer than DATTN_LONG_* keys) have lane
// t score key t over the whole row (no exchange between lanes; each load instruction reads 32
// rows, which the L1 then serves piece by piece); long ones read the rows whole, LK lanes a key
// (DK dimensions a lane, R keys a round), the partial dots summed by shuffles and handed to lane t
// for key t. That keeps a long range's reads at the memory's rate (the lane-a-key reads reached
// 165 of the GB10's 240 GB/s and 545 of the RTX 5080's 870 at 32k f32 rows; the rounds stay a
// loop: unrolled, the code alone slowed the short path by 10-20%). Values: S keys an instruction
// (2 at head dimension 128: 16-byte loads of half rows), lane l of each of the S sub-warps owning
// DL dimensions, the sub-warps' sums added at the end.
template <int D, int G, bool SEL = false, typename KT = float>
__device__ __forceinline__ void dattn_body_x(const float* q, const KT* kc, const KT* vc, float* out, const float* gate, float* part,
                                           const unsigned int* sp, DAP p, const unsigned int* idx = nullptr) {
    PDL_GO();
    PDL_WAIT();
    constexpr unsigned int HD = D * 32;
    constexpr int S = D == 4 ? 2 : 1, DL = D * S;
    constexpr unsigned int DK = HD / 32 > 8 ? HD / 32 : 8, LK = HD / DK, R = 32 / LK;
    __shared__ float sm[16];
    __shared__ float so[8 * HD];
    __shared__ __align__(16) float qs[G * HD];
    unsigned int len, lo, chunk, nsplit;
    bool listed = attn_split(sp, p, len, lo, chunk, nsplit);
    // The position of key j (of lo .. len).
    auto at = [&](unsigned int j) -> size_t { return SEL && listed ? idx[j] : kv_row(j, p.ring); };
    unsigned int split = blockIdx.y;
    if (split >= nsplit) return;
    bool rows = len - lo >= (sizeof(KT) == 1 ? DATTN_LONG_Q8 : sizeof(KT) == 2 ? DATTN_LONG_F16 : DATTN_LONG_F32);
    unsigned int tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
    unsigned int sub = lane / (32 / S), li = lane % (32 / S), kg = lane / LK, kl = lane % LK;
    unsigned int h0 = blockIdx.x * G, kvh = h0 / (p.nh / p.nkv);
    const float NEG = -__uint_as_float(0x7f800000u);
    for (unsigned int i = tid; i < G * HD; i += 256) qs[i] = q[h0 * HD + i] * p.scale;
    __syncthreads();
    float o[G][DL], m[G], l[G];
    for (int g = 0; g < G; g++) {
        m[g] = NEG;
        l[g] = 0.f;
        for (int d = 0; d < DL; d++) o[g][d] = 0.f;
    }
    unsigned int j0 = lo + split * chunk, j1 = min(len, j0 + chunk);
    // q8 rows of 512 (`Q8X`): on the long path each lane's 16 codes (one 16-byte load) and their
    // scale are loaded 4 keys at once before the 4 are scored, and the value rounds take 8 keys
    // an unrolled pass, not 4. One row a warp in flight held the kernel at 122 GB/s on the GB10
    // (`ncu`: warps stalled on their loads, half the bytes of each 32-byte sector a load
    // instruction moved); with the next key loaded ahead and two heads a block (`attn_grp`), 300
    // -> 199 us a layer at 32k (8/1, `dattn_bench`), 4 keys at once 194. Where KV heads
    // interleave their rows (2 KV heads: Gemma 4's global layers), the GB10 filled the lines a
    // row shares with the next KV head's from memory a part at a time, as at heads of 128
    // (`DQ8_L2PF`): there each block of keys and values asks those lines into L2 whole first,
    // all of the value rows' lines where 4 blocks or more read them (16 query heads on 2), which
    // was faster there and slower at 8 on 2 (`q8x_pf`); 32k 8/2 331 -> 319 us, 16/2 387 -> 351.
    // The same products and sums in the same order: the f32 kernel's bits.
    constexpr bool Q8X = sizeof(KT) == 1 && HD == 512;
    for (unsigned int base = j0 + sg * 32; base < j1; base += 8 * 32) {
        unsigned int j = base + lane;
        float s[G];
        for (int g = 0; g < G; g++) s[g] = NEG;
        if (Q8X && rows) {
            // (DK = 16, LK = 32, R = 1: a key a round, lane kl its dimensions 16 kl ...; KB keys'
            // codes and scales loaded at once, then scored. 8 at once took 163 registers.)
            constexpr unsigned int KB = 4;
#pragma unroll 1
            for (unsigned int r0 = 0; r0 < 32; r0 += KB) {
                q8x_pf<true>(kc, at, base + r0, KB, j1, p.nkv, kvh, HD, lane);
                uint4 cu[KB];
                unsigned int cs[KB];
#pragma unroll
                for (unsigned int b = 0; b < KB; b++) {
                    unsigned int jr = base + r0 + b;
                    if (jr < j1) {
                        const unsigned char* row = (const unsigned char*)kv_head(kc, at(jr), p.nkv, kvh, HD);
                        cu[b] = *(const uint4*)(row + kl * 16);
                        cs[b] = ((const unsigned short*)(row + HD))[kl >> 1];
                    } else {
                        cu[b] = make_uint4(0u, 0u, 0u, 0u);
                        cs[b] = 0u;
                    }
                }
#pragma unroll
                for (unsigned int b = 0; b < KB; b++) {
                    unsigned int r = r0 + b, jr = base + r;
                    float kk[16];
                    float d = kv_h2f((unsigned short)cs[b]);
                    for (int e = 0; e < 4; e++) {
                        kk[e] = kv_q2f(cu[b].x >> (8 * e)) * d;
                        kk[4 + e] = kv_q2f(cu[b].y >> (8 * e)) * d;
                        kk[8 + e] = kv_q2f(cu[b].z >> (8 * e)) * d;
                        kk[12 + e] = kv_q2f(cu[b].w >> (8 * e)) * d;
                    }
                    float pg[G];
                    for (int g = 0; g < G; g++) {
                        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
                        for (unsigned int i = 0; i < 4; i++) {
                            float4 q4 = ((const float4*)(qs + g * HD + kl * 16))[i];
                            acc.x = fmaf(kk[4 * i], q4.x, acc.x); acc.y = fmaf(kk[4 * i + 1], q4.y, acc.y);
                            acc.z = fmaf(kk[4 * i + 2], q4.z, acc.z); acc.w = fmaf(kk[4 * i + 3], q4.w, acc.w);
                        }
                        pg[g] = jr < j1 ? (acc.x + acc.y) + (acc.z + acc.w) : 0.f;
                    }
                    // (Every lane ends with the same sums: the butterfly's adds commute.)
                    for (int g = 0; g < G; g++) {
                        float x = pg[g];
                        for (unsigned int w = 16; w >= 1; w >>= 1) x += __shfl_xor_sync(0xffffffffu, x, w);
                        if (lane == r && j < j1) s[g] = x;
                    }
                }
            }
        } else if (rows) {
#pragma unroll 1
            for (unsigned int r = 0; r < 32 / R; r++) {
                unsigned int jr = base + r * R + kg;
                float pg[G];
                for (int g = 0; g < G; g++) pg[g] = 0.f;
                if (jr < j1) {
                    float kk[DK];
                    kv_ldr<DK>(kv_head(kc, at(jr), p.nkv, kvh, HD), kl * DK, HD, kk);
                    for (int g = 0; g < G; g++) {
                        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
                        for (unsigned int i = 0; i < DK / 4; i++) {
                            float4 q4 = ((const float4*)(qs + g * HD + kl * DK))[i];
                            acc.x = fmaf(kk[4 * i], q4.x, acc.x); acc.y = fmaf(kk[4 * i + 1], q4.y, acc.y);
                            acc.z = fmaf(kk[4 * i + 2], q4.z, acc.z); acc.w = fmaf(kk[4 * i + 3], q4.w, acc.w);
                        }
                        pg[g] = (acc.x + acc.y) + (acc.z + acc.w);
                    }
                }
                // Lane t takes key t's score: round t / R, the lanes of group t % R.
                for (int g = 0; g < G; g++) {
                    float x = pg[g];
                    for (unsigned int w = LK / 2; w >= 1; w >>= 1) x += __shfl_xor_sync(0xffffffffu, x, w);
                    x = __shfl_sync(0xffffffffu, x, (lane % R) * LK);
                    if (lane / R == r && j < j1) s[g] = x;
                }
            }
        } else if (j < j1) {
            const KT* kr = kv_head(kc, at(j), p.nkv, kvh, HD);
            float4 acc[G];
            for (int g = 0; g < G; g++) acc[g] = make_float4(0.f, 0.f, 0.f, 0.f);
            // (Half and q8 rows: 8 values a load, taken 4 at a time in the f32 rows' order.)
            constexpr unsigned int KS = sizeof(KT) <= 2 ? 8 : 4;
            for (unsigned int d0 = 0; d0 < HD / KS; d0++) {
                float kk[KS];
                if constexpr (KS == 8) {
                    kv_ldr<8>(kr, 8 * d0, HD, kk);
                } else {
                    float4 k4 = kv_ld4(kr + 4 * d0);
                    kk[0] = k4.x; kk[1] = k4.y; kk[2] = k4.z; kk[3] = k4.w;
                }
                for (unsigned int e = 0; e < KS / 4; e++) {
                    unsigned int d = d0 * (KS / 4) + e;
                    float4 k4 = make_float4(kk[4 * e], kk[4 * e + 1], kk[4 * e + 2], kk[4 * e + 3]);
                    for (int g = 0; g < G; g++) {
                        float4 q4 = ((const float4*)(qs + g * HD))[d];
                        acc[g].x = fmaf(k4.x, q4.x, acc[g].x); acc[g].y = fmaf(k4.y, q4.y, acc[g].y);
                        acc[g].z = fmaf(k4.z, q4.z, acc[g].z); acc[g].w = fmaf(k4.w, q4.w, acc[g].w);
                    }
                }
            }
            for (int g = 0; g < G; g++) s[g] = (acc[g].x + acc[g].y) + (acc[g].z + acc[g].w);
        }
        float e[G];
        for (int g = 0; g < G; g++) {
            float mn = fmaxf(m[g], warp_max(s[g]));
            float a = expf(m[g] - mn);
            e[g] = j < j1 ? expf(s[g] - mn) : 0.f;
            l[g] = l[g] * a + warp_sum(e[g]);
            for (int d = 0; d < DL; d++) o[g][d] *= a;
            m[g] = mn;
        }
        unsigned int nb = min(32u, j1 - base);
        constexpr int VU = Q8X ? 8 : 4;
        if (Q8X && rows) {
            if (p.nh / p.nkv >= 8) q8x_pf<false>(vc, at, base, nb, base + nb, p.nkv, kvh, HD, lane);
            else q8x_pf<true>(vc, at, base, nb, base + nb, p.nkv, kvh, HD, lane);
        }
#pragma unroll VU
        for (unsigned int t0 = 0; t0 < nb; t0 += S) {
            unsigned int t = t0 + sub;
            float v[DL];
            if (t < nb) {
                kv_ldr<DL>(kv_head(vc, at(base + t), p.nkv, kvh, HD), li * DL, HD, v);
            } else {
                for (int d = 0; d < DL; d++) v[d] = 0.f;
            }
            for (int g = 0; g < G; g++) {
                float et = __shfl_sync(0xffffffffu, e[g], t);
                for (int d = 0; d < DL; d++) o[g][d] = fmaf(et, v[d], o[g][d]);
            }
        }
    }
    if constexpr (S > 1) {
        for (int g = 0; g < G; g++)
            for (int d = 0; d < DL; d++)
                for (int w = 16; w >= 32 / S; w >>= 1) o[g][d] += __shfl_xor_sync(0xffffffffu, o[g][d], w);
    }
    for (int g = 0; g < G; g++) {
        unsigned int h = h0 + g;
        if (lane == 0) { sm[sg] = m[g]; sm[8 + sg] = l[g]; }
        if (sub == 0)
            for (int d = 0; d < DL; d++) so[sg * HD + li * DL + d] = o[g][d];
        __syncthreads();
        float M = sm[0];
        for (unsigned int s = 1; s < 8; s++) M = fmaxf(M, sm[s]);
        float L = 0.f;
        for (unsigned int s = 0; s < 8; s++) L += sm[s] == NEG ? 0.f : sm[8 + s] * expf(sm[s] - M);
        for (unsigned int i = tid; i < HD; i += 256) {
            float acc = 0.f;
            for (unsigned int s = 0; s < 8; s++) if (sm[s] != NEG) acc += so[s * HD + i] * expf(sm[s] - M);
            if (nsplit > 1) {
                float* pp = part + ((size_t)h * p.splits + split) * (HD + 2);
                pp[i] = acc;
                if (i == 0) { pp[HD] = M; pp[HD + 1] = L; }
                continue;
            }
            float r = acc / L;
            if (p.has_gate) r *= dsig(gate[h * p.g_stride + i]);
            out[h * HD + i] = r;
        }
        __syncthreads();
    }
}
// (`dattnq_body` for q8 rows.)
template <int D, int G, bool SEL = false, typename KT = float>
__device__ __forceinline__ void dattn_body(const float* q, const KT* kc, const KT* vc, float* out, const float* gate, float* part,
                                           const unsigned int* sp, DAP p, const unsigned int* idx = nullptr) {
    if constexpr (sizeof(KT) == 1 && D <= 8) dattnq_body<D, G>(q, kc, vc, out, gate, part, sp, p);
    else dattn_body_x<D, G, SEL, KT>(q, kc, vc, out, gate, part, sp, p, idx);
}
#if ATTN_WIDTH == 128 && ATTN_KV == 16
// ---- One query per head over a cache of half rows for a whole GQA group of 16 query heads on one KV
// head of 128 dimensions (`dattng_4`, `dattntg_4`, `dattnrg_4`; `p.tile`, whose chunks are
// whole tiles of 32 keys: `attn_split`). A block of 8 warps per (KV head,
// chunk): the chunk's key and value rows are copied into shared memory a tile of 32 keys at a
// time (`cp.async`, the next tile while this one is read), so each row is read from memory once
// for the 16 heads (`dattn_body` reads it once per block of G = 4 heads, and its blocks of 32
// keys are a warp's, whose scores and products stall on their loads: 461 GB/s at 131072 keys on
// an RTX PRO 6000). Warp w takes heads 2w and 2w + 1 over every key of the chunk: a lane a key
// for the scores (the products and sums of `dattn_body`'s short path, the same score bits), the
// online softmax a tile at a time, then a lane per 8 dimensions of one of the two heads for the
// values (half a warp a head), keys in order. Its partials and outputs are `dattn_body`'s
// (`dattn_combine` combines them), and every kernel of the family (one token, a step's tokens,
// batched rows) runs this body: the same bits for a query whatever the launch.
#define DG_TK 32u
#define DG_LD 136u
__device__ __forceinline__ void dg_cp16(void* dst, const void* src, bool fill) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned int)__cvta_generic_to_shared(dst)), "l"(src),
                 "r"(fill ? 16u : 0u)
                 : "memory");
}
__device__ __forceinline__ void dattng_body(const float* q, const unsigned short* kc, const unsigned short* vc, float* out, const float* gate,
                                            float* part, const unsigned int* sp, DAP p) {
    PDL_GO();
    PDL_WAIT();
    constexpr unsigned int HD = 128, G = 16;
    __shared__ __align__(16) unsigned short ks[2][DG_TK * DG_LD];
    __shared__ __align__(16) unsigned short vs[2][DG_TK * DG_LD];
    __shared__ __align__(16) float qs[G * HD];
    __shared__ float es[8][2][DG_TK];
    unsigned int len, lo, chunk, nsplit;
    attn_split(sp, p, len, lo, chunk, nsplit);
    unsigned int split = blockIdx.y;
    if (split >= nsplit) return;
    unsigned int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    unsigned int h0 = blockIdx.x * G, kvh = h0 / (p.nh / p.nkv);
    const float NEG = -__uint_as_float(0x7f800000u);
    unsigned int j0 = lo + split * chunk, j1 = min(len, j0 + chunk), nt = (j1 - j0 + DG_TK - 1) / DG_TK;
    // Tile t's rows into buffer b: 32 rows of 16 chunks of 16 bytes, each of the 256 threads two
    // of the keys' and two of the values' (rows past the chunk zero-filled).
    auto fetch = [&](unsigned int t, unsigned int b) {
#pragma unroll
        for (unsigned int c = tid; c < DG_TK * 16; c += 256) {
            unsigned int r = c >> 4, x = c & 15, j = j0 + t * DG_TK + r;
            bool in = j < j1;
            size_t row = kv_row(in ? j : j0, p.ring);
            dg_cp16(&ks[b][r * DG_LD + 8 * x], kv_head(kc, row, p.nkv, kvh, HD) + 8 * x, in);
            dg_cp16(&vs[b][r * DG_LD + 8 * x], kv_head(vc, row, p.nkv, kvh, HD) + 8 * x, in);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    fetch(0, 0);
    if (nt > 1) fetch(1, 1);
    for (unsigned int i = tid; i < G * HD; i += 256) qs[i] = q[h0 * HD + i] * p.scale;
    const unsigned int ha = 2 * w, sel = lane >> 4, dd = (lane & 15) * 8;
    float m[2] = {NEG, NEG}, l[2] = {0.f, 0.f}, o[8];
#pragma unroll
    for (int d = 0; d < 8; d++) o[d] = 0.f;
    for (unsigned int t = 0; t < nt; t++) {
        unsigned int b = t & 1;
        if (t + 1 < nt) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        // Scores of key `lane` of the tile for heads ha and ha + 1: `dattn_body`'s short path.
        const unsigned short* kr = &ks[b][lane * DG_LD];
        float4 acc[2];
        for (int g = 0; g < 2; g++) acc[g] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
        for (unsigned int d0 = 0; d0 < HD / 8; d0++) {
            uint4 u = *(const uint4*)(kr + 8 * d0);
            const unsigned int uw[4] = {u.x, u.y, u.z, u.w};
            float kk[8];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                kk[2 * e] = kv_h2f((unsigned short)(uw[e] & 0xffffu));
                kk[2 * e + 1] = kv_h2f((unsigned short)(uw[e] >> 16));
            }
#pragma unroll
            for (unsigned int e = 0; e < 2; e++) {
                unsigned int d = d0 * 2 + e;
                float4 k4 = make_float4(kk[4 * e], kk[4 * e + 1], kk[4 * e + 2], kk[4 * e + 3]);
#pragma unroll
                for (int g = 0; g < 2; g++) {
                    float4 q4 = ((const float4*)(qs + (ha + g) * HD))[d];
                    acc[g].x = fmaf(k4.x, q4.x, acc[g].x); acc[g].y = fmaf(k4.y, q4.y, acc[g].y);
                    acc[g].z = fmaf(k4.z, q4.z, acc[g].z); acc[g].w = fmaf(k4.w, q4.w, acc[g].w);
                }
            }
        }
        bool valid = j0 + t * DG_TK + lane < j1;
        float a[2];
#pragma unroll
        for (int g = 0; g < 2; g++) {
            float sc = valid ? (acc[g].x + acc[g].y) + (acc[g].z + acc[g].w) : NEG;
            float mn = fmaxf(m[g], warp_max(sc));
            a[g] = expf(m[g] - mn);
            float e = valid ? expf(sc - mn) : 0.f;
            l[g] = l[g] * a[g] + warp_sum(e);
            m[g] = mn;
            es[w][g][lane] = e;
        }
        __syncwarp();
        // The values: lane `lane` takes dimensions dd .. dd + 7 of head ha + sel, keys in order.
        float al = sel ? a[1] : a[0];
#pragma unroll
        for (int d = 0; d < 8; d++) o[d] *= al;
        const float* er = es[w][sel];
#pragma unroll 8
        for (unsigned int k = 0; k < DG_TK; k++) {
            float e = er[k];
            uint4 u = *(const uint4*)(&vs[b][k * DG_LD + dd]);
            const unsigned int uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int x = 0; x < 4; x++) {
                o[2 * x] = fmaf(e, kv_h2f((unsigned short)(uw[x] & 0xffffu)), o[2 * x]);
                o[2 * x + 1] = fmaf(e, kv_h2f((unsigned short)(uw[x] >> 16)), o[2 * x + 1]);
            }
        }
        __syncthreads();
        if (t + 2 < nt) fetch(t + 2, b);
    }
    unsigned int h = h0 + ha + sel;
    float mh = sel ? m[1] : m[0], lh = sel ? l[1] : l[0];
    if (nsplit > 1) {
        float* pp = part + ((size_t)h * p.splits + split) * (HD + 2);
#pragma unroll
        for (int d = 0; d < 8; d++) pp[dd + d] = o[d];
        if ((lane & 15) == 0) {
            pp[HD] = mh;
            pp[HD + 1] = lh;
        }
        return;
    }
#pragma unroll
    for (int d = 0; d < 8; d++) {
        float r = o[d] / lh;
        if (p.has_gate) r *= dsig(gate[h * p.g_stride + dd + d]);
        out[h * HD + dd + d] = r;
    }
}
extern "C" __global__ void __launch_bounds__(256) dattng_4(const float* q, const unsigned short* kc, const unsigned short* vc, float* out,
                                                           const float* gate, float* part, const unsigned int* sp, DAP p) {
    dattng_body(q, kc, vc, out, gate, part, sp, p);
}
extern "C" __global__ void __launch_bounds__(256) dattntg_4(const float* q, const unsigned short* kc, const unsigned short* vc, float* out,
                                                            const float* gate, float* part, const unsigned int* sp, DAP p, unsigned int qs,
                                                            unsigned int os, unsigned int gs) {
    size_t t = blockIdx.z;
    dattng_body(q + t * qs, kc, vc, out + t * os, gate + t * gs, part + t * p.nh * p.splits * (128 + 2), sp + 4 * t, p);
}
extern "C" __global__ void __launch_bounds__(256) dattnrg_4(const float* q, const unsigned long long* kvt, float* out, const float* gate,
                                                            float* part, const unsigned int* sp, DAP p, unsigned int qs, unsigned int os,
                                                            unsigned int gs) {
    size_t t = blockIdx.z;
    dattng_body(q + t * qs, (const unsigned short*)kvt[2 * t], (const unsigned short*)kvt[2 * t + 1], out + t * os, gate + t * gs,
                part + t * p.nh * p.splits * (128 + 2), sp + 4 * t, p);
}
#endif
// (`dattnh_*`, `dattnth_*`, `dattnrh_*`: the same over caches of half rows, `gpu_kv=f16`; `dattnq_*`,
// `dattntq_*`, `dattnrq_*` over q8 rows, `gpu_kv=q8`.)
#define DATTN_K(NAME, KT, D, G, LB) \
extern "C" __global__ void LB NAME##_##D##_##G(const float* q, const KT* kc, const KT* vc, float* out, const float* gate, float* part, \
                                            const unsigned int* sp, DAP p) { dattn_body<D, G, false, KT>(q, kc, vc, out, gate, part, sp, p); }
// Each graph uses one cache format per attention op. Instantiate only the
// matching entry points. Sparse attention always reads f32, GQA-16 uses half.
#if ATTN_KV == 32
#define ATTN_FORMAT(F, H, Q) F
#define ATTN_SPARSE(K) K
#elif ATTN_KV == 16
#define ATTN_FORMAT(F, H, Q) H
#define ATTN_SPARSE(K)
#elif ATTN_KV == 8
#define ATTN_FORMAT(F, H, Q) Q
#define ATTN_SPARSE(K)
#else
#error Unsupported ATTN_KV
#endif
#define DATTN(D, G) ATTN_FORMAT( \
    DATTN_K(dattn, float, D, G, ), \
    DATTN_K(dattnh, unsigned short, D, G, ), \
    DATTN_K(dattnq, unsigned char, D, G, DQ8LB_##D))
// (Heads of 512 two to a block over f32 and half rows: a key or value row's registers then serve
// both heads, and a KV head's rows are read by half as many blocks.)
#if ATTN_WIDTH == 64
#define DATTN_GROUPS(K) K(2, 1) K(2, 2) K(2, 4) K(2, 8)
#elif ATTN_WIDTH == 128
#define DATTN_GROUPS(K) K(4, 1) K(4, 2) K(4, 4)
#elif ATTN_WIDTH == 256
#define DATTN_GROUPS(K) K(8, 1) K(8, 2)
#elif ATTN_WIDTH == 512
#define DATTN_GROUPS(K) K(16, 1) K(16, 2)
#endif
DATTN_GROUPS(DATTN)
// QSA's attention (`Op::AttendSel`): over the positions `dqsa_topk` listed at idx, or all of them
// while every block fits the budget.
#define DATTNS(D, G) \
extern "C" __global__ void dattns_##D##_##G(const float* q, const float* kc, const float* vc, float* out, const float* gate, float* part, \
                                            const unsigned int* sp, DAP p, const unsigned int* idx) { \
    dattn_body<D, G, true>(q, kc, vc, out, gate, part, sp, p, idx); }
// `dattns_*` for every token of a step: grid (head groups, 64 chunks, tokens), as `dattnt_*`, with the
// token's list of positions `is` apart.
#define DATTNST(D, G) \
extern "C" __global__ void dattnst_##D##_##G(const float* q, const float* kc, const float* vc, float* out, const float* gate, float* part, \
                                             const unsigned int* sp, DAP p, const unsigned int* idx, unsigned int qs, unsigned int os, \
                                             unsigned int gs, unsigned int is) { \
    size_t t = blockIdx.z; \
    dattn_body<D, G, true>(q + t * qs, kc, vc, out + t * os, gate + t * gs, part + t * p.nh * p.splits * (D * 32 + 2), sp + 4 * t, p, \
                           idx + t * is); }
// The same over batched sessions. Row t reads its own cache and list of positions.
#define DATTNSR(D, G) \
extern "C" __global__ void dattnsr_##D##_##G(const float* q, const unsigned long long* kvt, float* out, const float* gate, float* part, \
                                             const unsigned int* sp, DAP p, const unsigned int* idx, unsigned int qs, unsigned int os, \
                                             unsigned int gs, unsigned int is) { \
    size_t t = blockIdx.z; \
    dattn_body<D, G, true>(q + t * qs, (const float*)kvt[2 * t], (const float*)kvt[2 * t + 1], out + t * os, gate + t * gs, \
                           part + t * p.nh * p.splits * (D * 32 + 2), sp + 4 * t, p, idx + t * is); }
#if ATTN_KV == 32
#if ATTN_WIDTH == 512
DATTNS(16, 1) DATTNST(16, 1) DATTNSR(16, 1)
#else
DATTN_GROUPS(DATTNS)
DATTN_GROUPS(DATTNST)
DATTN_GROUPS(DATTNSR)
#endif
#endif

#else // !ATTN_WIDTH
// ---- Qwen4-Exp's QSA indexer (`Op::QsaKey`, `Op::QsaSelect`; ports of `metal_qsa.metal`'s), one
// token per launch at position sp[0].
// Keys: one block of d threads (thread i owns dimension i). The raw key goes to key row pos of the
// one-head cache (and kout); value row pos (and vout) gets, when the token completes a block of r,
// the block's pooled key (the mean of its raw keys, RMS-normed with w, rotated with the cos / sin
// of the block's first position at cs), else zeros.
struct DQK { unsigned int d, r, half_rot, _p; float eps, inv_r; unsigned int _q[2]; };
__device__ __forceinline__ void dqsa_key_body(const float* k, float* kc, float* vc, float* kout, float* vout, const float* w,
                                              const float* cs, const unsigned int* sp, DQK p) {
    __shared__ float m[1024];
    __shared__ float red[32];
    unsigned int i = threadIdx.x, d = p.d, pos = sp[0];
    float kv = k[i];
    kc[(size_t)pos * d + i] = kv;
    kout[i] = kv;
    float out = 0.f;
    if ((pos + 1) % p.r == 0) {
        // The block's earlier raw keys (this thread's dimension of each), in order.
        float s = 0.f;
        for (unsigned int q = pos + 1 - p.r; q < pos; q++) s += kc[(size_t)q * d + i];
        s += kv;
        s *= p.inv_r;
        float rs = rsqrtf(dblock_sum(s * s, red) / (float)d + p.eps);
        m[i] = (s * rs) * w[i];
        __syncthreads();
        out = m[i];
        unsigned int hr = p.half_rot;
        if (i < 2 * hr) {
            unsigned int c = i % hr;
            float co = cs[c], si = cs[hr + c], x1 = m[c], x2 = m[c + hr];
            out = i < hr ? x1 * co - x2 * si : x2 * co + x1 * si;
        }
    }
    vc[(size_t)pos * d + i] = out;
    vout[i] = out;
}
extern "C" __global__ void dqsa_key(const float* k, float* kc, float* vc, float* kout, float* vout, const float* w, const float* cs,
                                    const unsigned int* sp, DQK p) {
    dqsa_key_body(k, kc, vc, kout, vout, w, cs, sp, p);
}
// In a batched step session t owns its cache and contributes just one token.
extern "C" __global__ void dqsa_key_r(const float* k, const unsigned long long* kvt, float* kout, float* vout, const float* w,
                                      const float* cs, const unsigned int* sp, DQK p, unsigned int ks, unsigned int os, unsigned int css) {
    size_t t = blockIdx.y;
    dqsa_key_body(k + t * ks, (float*)kvt[2 * t], (float*)kvt[2 * t + 1], kout + t * os, vout + t * os, w, cs + t * css, sp + 4 * t, p);
}
// `dqsa_key` for every token of a multi-token step (grid y: token j at position sp[4 j], the step's
// first at sp[4 j + 1]; k rows `ks` floats apart, kout / vout rows `os`, RoPE rows `css`): a block's
// raw keys from the step are read from the input rows, those before it from the cache, so that
// each token's arithmetic is its one-token launch's.
extern "C" __global__ void dqsa_key_t(const float* k, float* kc, float* vc, float* kout, float* vout, const float* w, const float* cs,
                                      const unsigned int* sp, DQK p, unsigned int ks, unsigned int os, unsigned int css) {
    __shared__ float m[1024];
    __shared__ float red[32];
    size_t t = blockIdx.y;
    unsigned int i = threadIdx.x, d = p.d, pos = sp[4 * t], start = sp[4 * t + 1];
    float kv = k[t * ks + i];
    kc[(size_t)pos * d + i] = kv;
    kout[t * os + i] = kv;
    float out = 0.f;
    if ((pos + 1) % p.r == 0) {
        float s = 0.f;
        for (unsigned int q = pos + 1 - p.r; q < pos; q++) s += q >= start ? k[(size_t)(q - start) * ks + i] : kc[(size_t)q * d + i];
        s += kv;
        s *= p.inv_r;
        float rs = rsqrtf(dblock_sum(s * s, red) / (float)d + p.eps);
        m[i] = (s * rs) * w[i];
        __syncthreads();
        out = m[i];
        unsigned int hr = p.half_rot;
        const float* c = cs + t * css;
        if (i < 2 * hr) {
            unsigned int e = i % hr;
            float co = c[e], si = c[hr + e], x1 = m[e], x2 = m[e + hr];
            out = i < hr ? x1 * co - x2 * si : x2 * co + x1 * si;
        }
    }
    vc[(size_t)pos * d + i] = out;
    vout[t * os + i] = out;
}

// Block scores: past `top` complete blocks (nb = (pos + 1) / r), every block of 256 threads norms and
// rotates the nh queries of d (cs: the token's own angles), then thread b scores block b against its
// pooled key (value row b r + r - 1): per head the 8-accumulator dot of `crate::kernels::dot`, relu,
// summed over the heads, times scale. Grid: enough blocks for the most blocks scored.
struct DQS { unsigned int nh, d, half_rot, r, top; float eps, scale; unsigned int _p; };
// Most indexer heads of `dqsa_score`'s staged keys (more: each thread reads its own key).
#define QSA_SC_HEADS 8
__device__ __forceinline__ void dqsa_score_body(const float* q, const float* vc, const float* w, float* sc, const float* cs,
                                                const unsigned int* sp, DQS p) {
    __shared__ float qn[1024];
    __shared__ float qr[32];
    unsigned int nb = (sp[0] + 1) / p.r;
    if (nb <= p.top || blockIdx.x * blockDim.x >= nb) return;
    unsigned int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    unsigned int d = p.d, n = p.nh * d, hr = p.half_rot;
    for (unsigned int h = warp; h < p.nh; h += nw) {
        float ss = 0.f;
        for (unsigned int a = lane; a < d; a += 32) {
            float v = q[h * d + a];
            ss += v * v;
        }
        ss = warp_sum(ss);
        if (lane == 0) qr[h] = rsqrtf(ss / (float)d + p.eps);
    }
    __syncthreads();
    for (unsigned int i = tid; i < n; i += blockDim.x) {
        unsigned int h = i / d, c = i % d;
        float v = (q[i] * qr[h]) * w[c];
        if (c < 2 * hr) {
            unsigned int e = c % hr;
            float co = cs[e], si = cs[hr + e];
            float x1 = (q[h * d + e] * qr[h]) * w[e], x2 = (q[h * d + e + hr] * qr[h]) * w[e + hr];
            v = c < hr ? x1 * co - x2 * si : x2 * co + x1 * si;
        }
        qn[i] = v;
    }
    __syncthreads();
    unsigned int b = blockIdx.x * blockDim.x + tid;
    float s = 0.f;
    // (A block of a few keys, the last of a short context, reads them as below: staging them would
    // cost more.)
    if (p.nh <= QSA_SC_HEADS && blockDim.x <= 256 && d % 32 == 0 && nb - blockIdx.x * blockDim.x >= blockDim.x / 2) {
        // The block's keys come through shared memory 32 dimensions at a time, each warp loading
        // whole rows (a thread reading its own key from memory took a cache line per lane per
        // load), and every head's 8 partial sums run over the dimensions in order: the same sums
        // as below, bit for bit.
        __shared__ float kt[32 * 257];
        float acc[QSA_SC_HEADS][8];
#pragma unroll
        for (int h = 0; h < QSA_SC_HEADS; h++)
#pragma unroll
            for (int l = 0; l < 8; l++) acc[h][l] = 0.f;
        unsigned int b0 = blockIdx.x * blockDim.x;
        for (unsigned int a0 = 0; a0 < d; a0 += 32) {
            __syncthreads();
            for (unsigned int rr = warp; rr < blockDim.x; rr += nw) {
                unsigned int bb = b0 + rr;
                kt[lane * 257 + rr] = bb < nb ? vc[((size_t)bb * p.r + p.r - 1) * d + a0 + lane] : 0.f;
            }
            __syncthreads();
#pragma unroll
            for (int h = 0; h < QSA_SC_HEADS; h++) {
                if ((unsigned int)h >= p.nh) break;
#pragma unroll
                for (unsigned int a = 0; a < 32; a += 8)
#pragma unroll
                    for (unsigned int l = 0; l < 8; l++)
                        acc[h][l] = __fadd_rn(acc[h][l], __fmul_rn(qn[h * d + a0 + a + l], kt[(a + l) * 257 + tid]));
            }
        }
#pragma unroll
        for (int h = 0; h < QSA_SC_HEADS; h++) {
            if ((unsigned int)h >= p.nh) break;
            float dt = 0.f;
#pragma unroll
            for (int l = 0; l < 8; l++) dt = __fadd_rn(dt, acc[h][l]);
            s = __fadd_rn(s, fmaxf(dt, 0.f));
        }
        if (b < nb) sc[b] = s * p.scale;
        return;
    }
    if (b >= nb) return;
    const float* kb = vc + ((size_t)b * p.r + p.r - 1) * d;
    for (unsigned int h = 0; h < p.nh; h++) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (unsigned int a = 0; a < d; a += 8)
            for (unsigned int l = 0; l < 8; l++) acc[l] = __fadd_rn(acc[l], __fmul_rn(qn[h * d + a + l], kb[a + l]));
        float dt = 0.f;
        for (unsigned int l = 0; l < 8; l++) dt = __fadd_rn(dt, acc[l]);
        s = __fadd_rn(s, fmaxf(dt, 0.f));
    }
    sc[b] = s * p.scale;
}
extern "C" __global__ void dqsa_score(const float* q, const float* vc, const float* w, float* sc, const float* cs, const unsigned int* sp,
                                      DQS p) {
    dqsa_score_body(q, vc, w, sc, cs, sp, p);
}
// One token per session, with its own pooled keys and scores.
extern "C" __global__ void dqsa_score_r(const float* q, const unsigned long long* kvt, const float* w, float* sc, const float* cs,
                                        const unsigned int* sp, DQS p, unsigned int qs, unsigned int ss, unsigned int css) {
    size_t t = blockIdx.y;
    dqsa_score_body(q + t * qs, (const float*)kvt[2 * t + 1], w, sc + t * ss, cs + t * css, sp + 4 * t, p);
}
// `dqsa_score` for every token of a step (grid y: token j; q, sc and the RoPE rows `qs`, `ss` and
// `css` floats apart), after `dqsa_key_t` pooled the blocks the step's tokens end.
extern "C" __global__ void dqsa_score_t(const float* q, const float* vc, const float* w, float* sc, const float* cs, const unsigned int* sp,
                                        DQS p, unsigned int qs, unsigned int ss, unsigned int css) {
    size_t t = blockIdx.y;
    dqsa_score_body(q + t * qs, vc, w, sc + t * ss, cs + t * css, sp + 4 * t, p);
}

#if __CUDA_ARCH__ == 1210
// GB10, four indexer heads of 128. Assign eight lanes to each key
// so even a few hundred pooled keys can use many blocks. Each lane
// keeps one of the original eight partial sums per head. The grid
// still covers the plan's full capacity in strides of 32 keys.
__device__ __forceinline__ void dqsa_score4_body(const float* q, const float* vc, const float* w, float* sc, const float* cs,
                                                 const unsigned int* sp, DQS p) {
    unsigned int nb = (sp[0] + 1) / p.r;
    if (nb <= p.top || blockIdx.x * 32 >= nb) return;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, hr = p.half_rot;
    __shared__ float qn[4][128];
    if (warp < 4) {
        const float* x = q + warp * 128;
        float sum = 0.f;
#pragma unroll
        for (unsigned int i = lane; i < 128; i += 32) sum += x[i] * x[i];
        float norm = rsqrtf(warp_sum(sum) / 128.f + p.eps);
#pragma unroll
        for (unsigned int a = lane; a < 128; a += 32) {
            float v = (x[a] * norm) * w[a];
            if (a < 2 * hr) {
                unsigned int e = a < hr ? a : a - hr;
                float co = cs[e], si = cs[hr + e];
                float x1 = (x[e] * norm) * w[e], x2 = (x[e + hr] * norm) * w[e + hr];
                v = a < hr ? x1 * co - x2 * si : x2 * co + x1 * si;
            }
            qn[warp][a] = v;
        }
    }
    __syncthreads();
    unsigned int sub = lane & 7;
    for (unsigned int b0 = blockIdx.x * 32; b0 < nb; b0 += gridDim.x * 32) {
        unsigned int b = b0 + tid / 8;
        // The last valid key supplies any spare lanes in the last block.
        const float* key = vc + ((size_t)(min(b, nb - 1) + 1) * p.r - 1) * 128;
        float acc[4] = {};
#pragma unroll 4
        for (unsigned int i = 0; i < 128; i += 8) {
            float k = key[i + sub];
#pragma unroll
            for (int h = 0; h < 4; h++)
                acc[h] = __fadd_rn(acc[h], __fmul_rn(qn[h][i + sub], k));
        }
        // Preserve the order of the scalar sums, including the ReLU
        // on each head before adding it to the score.
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            float dot = 0.f;
#pragma unroll
            for (int l = 0; l < 8; l++)
                dot = __fadd_rn(dot, __shfl_sync(0xffffffffu, acc[h], l, 8));
            s = __fadd_rn(s, fmaxf(dot, 0.f));
        }
        if (sub == 0 && b < nb) sc[b] = s * p.scale;
    }
}
extern "C" __global__ void dqsa_score4(const float* q, const float* vc, const float* w, float* sc, const float* cs, const unsigned int* sp,
                                       DQS p) {
    dqsa_score4_body(q, vc, w, sc, cs, sp, p);
}
extern "C" __global__ void dqsa_score4_r(const float* q, const unsigned long long* kvt, const float* w, float* sc, const float* cs,
                                         const unsigned int* sp, DQS p, unsigned int qs, unsigned int ss, unsigned int css) {
    size_t t = blockIdx.y;
    dqsa_score4_body(q + t * qs, (const float*)kvt[2 * t + 1], w, sc + t * ss, cs + t * css, sp + 4 * t, p);
}
extern "C" __global__ void dqsa_score4_t(const float* q, const float* vc, const float* w, float* sc, const float* cs,
                                         const unsigned int* sp, DQS p, unsigned int qs, unsigned int ss, unsigned int css) {
    size_t t = blockIdx.y;
    dqsa_score4_body(q + t * qs, vc, w, sc + t * ss, cs + t * css, sp + 4 * t, p);
}
#endif

// Qwen4's four indexer heads of 128. Sixteen queries share 64
// transposed pooled keys. Each warp normalizes its own query and each
// lane keeps the eight ordered partial sums for two of the keys.
extern "C" __global__ void dqsa_score_tile(const float* q, const float* vc, const float* w, float* sc, const float* cs,
                                           const unsigned int* sp, DQS p, unsigned int qs, unsigned int ss,
                                           unsigned int css, unsigned int t) {
    constexpr int T = 16, M = 2, B = 32 * M;
    __shared__ float keys[128][B + 1];
    __shared__ float qn[T][128];
    const unsigned int b0 = blockIdx.x * B, j0 = blockIdx.y * T;
    const unsigned int last = j0 + T <= t ? j0 + T - 1 : t - 1;
    const unsigned int lim = (sp[4 * last] + 1) / p.r;
    if (lim <= p.top || b0 >= lim) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int r = warp; r < B; r += T) {
#pragma unroll
        for (int a = lane; a < 128; a += 32) {
            keys[a][r] = b0 + r < lim ? vc[((size_t)(b0 + r + 1) * p.r - 1) * 128 + a] : 0.f;
        }
    }
    __syncthreads();
    unsigned int j = j0 + warp;
    if (j >= t) return;
    unsigned int nb = (sp[j * 4] + 1) / p.r;
    if (nb <= p.top || b0 >= nb) return;
    q += (size_t)j * qs;
    cs += (size_t)j * css;
    const unsigned int hr = p.half_rot;
    float s[M] = {};
#pragma unroll
    for (int h = 0; h < 4; h++) {
        const float* x = q + h * 128;
        float sum = 0.f;
#pragma unroll
        for (int a = lane; a < 128; a += 32)
            sum += x[a] * x[a];
        float norm = rsqrtf(warp_sum(sum) / 128.f + p.eps);
        __syncwarp();
#pragma unroll
        for (unsigned int a = lane; a < 128; a += 32) {
            float v = (x[a] * norm) * w[a];
            if (a < 2 * hr) {
                unsigned int e = a < hr ? a : a - hr;
                float co = cs[e], si = cs[hr + e];
                float x1 = (x[e] * norm) * w[e], x2 = (x[e + hr] * norm) * w[e + hr];
                v = a < hr ? x1 * co - x2 * si : x2 * co + x1 * si;
            }
            qn[warp][a] = v;
        }
        __syncwarp();
        float acc[M][8] = {};
#pragma unroll
        for (int a = 0; a < 128; a += 8) {
#pragma unroll
            for (int l = 0; l < 8; l++) {
                float v = qn[warp][a + l];
#pragma unroll
                for (int m = 0; m < M; m++) {
                    acc[m][l] = __fadd_rn(acc[m][l], __fmul_rn(v, keys[a + l][m * 32 + lane]));
                }
            }
        }
#pragma unroll
        for (int m = 0; m < M; m++) {
            float dot = 0.f;
#pragma unroll
            for (int l = 0; l < 8; l++)
                dot = __fadd_rn(dot, acc[m][l]);
            s[m] = __fadd_rn(s[m], fmaxf(dot, 0.f));
        }
    }
#pragma unroll
    for (int m = 0; m < M; m++) {
        unsigned int b = b0 + m * 32 + lane;
        if (b < nb) sc[(size_t)j * ss + b] = s[m] * p.scale;
    }
}

// Order-preserving key of a score (-0 as +0: the CPU path's comparison has them equal).
__device__ __forceinline__ unsigned int qsa_order(float s) {
    unsigned int b = __float_as_uint(s);
    if (b == 0x80000000u) b = 0;
    return (b & 0x80000000u) != 0 ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ unsigned int warp_excl(unsigned int v, unsigned int lane) {
    unsigned int x = v;
    for (unsigned int o = 1; o < 32; o <<= 1) {
        unsigned int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    return x - v;
}
// The positions attended (u32 at sel), past `top` complete blocks: the top blocks of the nb scores,
// ties to the lower block (the CPU path's order), in block order, r positions each, then the
// incomplete tail up to pos. One block of up to 1024 threads: a radix select (8 bits a pass) finds T,
// the key of the top-th best block, and how many blocks keyed T are taken (`need`, the lowest ones);
// thread t then takes from its chunk of blocks those keyed above T, and those keyed T while fewer than
// `need` blocks before took one.
__device__ __forceinline__ void dqsa_topk_body(const float* sc, unsigned int* sel, const unsigned int* sp, unsigned int top,
                                               unsigned int r) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned int sh[3];
    __shared__ unsigned int tot[2][32];
    unsigned int pos = sp[0], nb = (pos + 1) / r;
    if (nb <= top) return;
    unsigned int tid = threadIdx.x, nt = blockDim.x, lane = tid & 31, wid = tid >> 5;
    unsigned int prefix = 0, mask = 0, need = top;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (unsigned int i = tid; i < 256; i += nt) hist[i] = 0;
        __syncthreads();
        for (unsigned int b = tid; b < nb; b += nt) {
            unsigned int k = qsa_order(sc[b]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        // A lane totals eight bins in descending order. The first warp
        // scans the totals and just the winning lane examines its bins.
        if (wid == 0) {
            unsigned int acc = 0;
#pragma unroll
            for (unsigned int j = 0; j < 8; j++)
                acc += hist[255 - 8 * lane - j];
            unsigned int before = warp_excl(acc, lane);
            if (before < need && need <= before + acc) {
                unsigned int digit = 255 - 8 * lane;
                for (unsigned int j = 0; j < 8; j++, digit--) {
                    unsigned int c = hist[digit];
                    if (before + c >= need) {
                        sh[0] = prefix | (digit << shift);
                        sh[1] = need - before;
                        sh[2] = before + c == need;
                        break;
                    }
                    before += c;
                }
            }
        }
        __syncthreads();
        prefix = sh[0];
        need = sh[1];
        // The entire boundary bin belongs to the result. Its lowest
        // possible key suffices as T. Every exact T ties within that bin.
        if (sh[2]) break;
        mask |= 255u << shift;
        __syncthreads();
    }
    unsigned int T = prefix;
    unsigned int ch = (nb + nt - 1) / nt;
    unsigned int lo = min(nb, tid * ch), hi = min(nb, lo + ch);
    unsigned int ngt = 0, neq = 0;
    for (unsigned int b = lo; b < hi; b++) {
        unsigned int k = qsa_order(sc[b]);
        ngt += k > T ? 1u : 0u;
        neq += k == T ? 1u : 0u;
    }
    unsigned int gx = warp_excl(ngt, lane), ex = warp_excl(neq, lane);
    if (lane == 31) {
        tot[0][wid] = gx + ngt;
        tot[1][wid] = ex + neq;
    }
    __syncthreads();
    for (unsigned int s = 0; s < wid; s++) {
        gx += tot[0][s];
        ex += tot[1][s];
    }
    unsigned int o = gx + min(ex, need);
    unsigned int er = ex;
    for (unsigned int b = lo; b < hi; b++) {
        unsigned int k = qsa_order(sc[b]);
        bool take = k > T || (k == T && er < need);
        if (k == T) er++;
        if (take) {
            for (unsigned int j = 0; j < r; j++) sel[o * r + j] = b * r + j;
            o++;
        }
    }
    unsigned int tail = nb * r;
    for (unsigned int q = tail + tid; q <= pos; q += nt) sel[top * r + q - tail] = q;
}
extern "C" __global__ void dqsa_topk(const float* sc, unsigned int* sel, const unsigned int* sp, unsigned int top, unsigned int r) {
    dqsa_topk_body(sc, sel, sp, top, r);
}
// `dqsa_topk` for every token of a step: block j takes token j (scores and positions `ss` and
// `sels` apart).
extern "C" __global__ void dqsa_topk_t(const float* sc, unsigned int* sel, const unsigned int* sp, unsigned int top, unsigned int r,
                                       unsigned int ss, unsigned int sels) {
    size_t t = blockIdx.x;
    dqsa_topk_body(sc + t * ss, sel + t * sels, sp + 4 * t, top, r);
}

// ---- Qwen4-Exp's n-gram gate (`Op::PleGate`): block s (of the hc streams of n): a = k_s . q_s /
// sqrt(n), then out[s n + i] = sigmoid(sign(a) sqrt(max(|a|, 1e-6))) * v[i].
__device__ __forceinline__ void dple_gate_body(const float* k, const float* q, const float* v, float* out, unsigned int n) {
    __shared__ float red[32];
    unsigned int s = blockIdx.x;
    const float* ks = k + (size_t)s * n;
    const float* qs = q + (size_t)s * n;
    float acc = 0.f;
    for (unsigned int i = threadIdx.x; i < n; i += blockDim.x) acc += ks[i] * qs[i];
    float a = dblock_sum(acc, red) * (1.0f / sqrtf((float)n));
    float m = sqrtf(fmaxf(fabsf(a), 1e-6f));
    float g = a > 0.f ? m : (a < 0.f ? -m : 0.f);
    float sg = dsig(g);
    float* o = out + (size_t)s * n;
    for (unsigned int i = threadIdx.x; i < n; i += blockDim.x) o[i] = sg * v[i];
}
extern "C" __global__ void dple_gate(const float* k, const float* q, const float* v, float* out, unsigned int n) {
    dple_gate_body(k, q, v, out, n);
}
// `dple_gate` for every token of a step: grid (hc, tokens), rows `ks`, `qs`, `vs`, `os` floats apart.
extern "C" __global__ void dple_gate_t(const float* k, const float* q, const float* v, float* out, unsigned int n, unsigned int ks,
                                       unsigned int qs, unsigned int vs, unsigned int os) {
    size_t t = blockIdx.y;
    dple_gate_body(k + t * ks, q + t * qs, v + t * vs, out + t * os, n);
}
// ---- A looped Qwen4's pass blend (`Op::LoopBlend`): block s (of the hc streams of n), with rms(x)
// = sqrt(mean of x^2 + eps) over the stream: out[i] = ca[i] a[i] (+ cu[i] u[i] rms(a) / rms(u) with
// u) + cv[i] v[i] rms(a) / rms(v), coef [ca | cu | cv] or [ca | cv] (hc n each). out may be a.
__device__ __forceinline__ void dloop_blend_body(const float* a, const float* u, const float* v, float* out, const float* coef,
                                                 unsigned int n, unsigned int has_u, float eps) {
    __shared__ float red[32];
    size_t w = (size_t)gridDim.x * n, o = (size_t)blockIdx.x * n;
    float sa = 0.f, su = 0.f, sv = 0.f;
    for (unsigned int i = threadIdx.x; i < n; i += blockDim.x) {
        float x = a[o + i], z = v[o + i];
        sa += x * x;
        sv += z * z;
        if (has_u) {
            float y = u[o + i];
            su += y * y;
        }
    }
    float ra = sqrtf(dblock_sum(sa, red) / (float)n + eps);
    float fv = ra / sqrtf(dblock_sum(sv, red) / (float)n + eps);
    float fu = has_u ? ra / sqrtf(dblock_sum(su, red) / (float)n + eps) : 0.f;
    const float* cv = coef + (has_u ? 2 : 1) * w;
    for (unsigned int i = threadIdx.x; i < n; i += blockDim.x) {
        size_t k = o + i;
        float r = coef[k] * a[k];
        if (has_u) r += coef[w + k] * u[k] * fu;
        out[k] = r + cv[k] * v[k] * fv;
    }
}
extern "C" __global__ void dloop_blend(const float* a, const float* u, const float* v, float* out, const float* coef, unsigned int n,
                                       unsigned int has_u, float eps) {
    dloop_blend_body(a, u, v, out, coef, n, has_u, eps);
}
// `dloop_blend` for every token of a step: grid (hc, tokens), rows `as`, `us`, `vs`, `os` apart.
extern "C" __global__ void dloop_blend_t(const float* a, const float* u, const float* v, float* out, const float* coef, unsigned int n,
                                         unsigned int has_u, float eps, unsigned int as, unsigned int us, unsigned int vs, unsigned int os) {
    size_t t = blockIdx.y;
    dloop_blend_body(a + t * as, u + t * us, v + t * vs, out + t * os, coef, n, has_u, eps);
}
// `Op::BlockConv`, DFlash-2's convolution over a draft block's rows: grid (blocks of n, rows), row
// `r0 + blockIdx.y` of `out` from that row of `x` and the `taps - 1` before it in the step (rows
// `xs`, `ks`, `os` floats apart), each product and sum rounded once in the host's order
// (`Dspark::conv`).
extern "C" __global__ void dblock_conv(const float* x, const float* k, const float* base, float* out, unsigned int n,
                                       unsigned int taps, unsigned int group, unsigned int xs, unsigned int ks, unsigned int os,
                                       unsigned int r0) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int r = r0 + blockIdx.y;
    if (c >= n) return;
    const float* kr = k + (size_t)r * ks + c / group;
    unsigned int groups = n / group;
    float acc = __fmul_rn(x[(size_t)r * xs + c], base[c] + kr[0]);
    for (unsigned int t = 1; t < taps && t <= r; t++)
        acc = __fadd_rn(acc, __fmul_rn(base[t * n + c] + kr[t * groups], x[(size_t)(r - t) * xs + c]));
    out[(size_t)r * os + c] = acc;
}
extern "C" __global__ void dattn_combine(const float* part, float* out, const float* gate, const unsigned int* sp, DAP p, unsigned int hd) {
    PDL_GO();
    PDL_WAIT();
    unsigned int len, lo, chunk, nsplit;
    attn_split(sp, p, len, lo, chunk, nsplit);
    if (nsplit <= 1) return;
    const float NEG = -__uint_as_float(0x7f800000u);
    unsigned int h = blockIdx.x;
    const float* ph = part + (size_t)h * p.splits * (hd + 2);
    // The chunks' maxima, sums and factors loaded and computed once a chunk, in parallel (each
    // chunk's factor the same expression of the same values, the sums in chunk order: the same
    // bits as a thread's loop over the chunks); the loop over them a dimension takes then loads
    // its partials only, several at once.
    __shared__ float cm[64], cl[64], cw[64];
    for (unsigned int s = threadIdx.x; s < nsplit; s += blockDim.x) {
        cm[s] = ph[s * (hd + 2) + hd];
        cl[s] = ph[s * (hd + 2) + hd + 1];
    }
    __syncthreads();
    float M = NEG;
    for (unsigned int s = 0; s < nsplit; s++) M = fmaxf(M, cm[s]);
    for (unsigned int s = threadIdx.x; s < nsplit; s += blockDim.x) cw[s] = expf(cm[s] - M);
    __syncthreads();
    float L = 0.f;
    for (unsigned int s = 0; s < nsplit; s++)
        if (cm[s] != NEG) L += cl[s] * cw[s];
    for (unsigned int i = threadIdx.x; i < hd; i += blockDim.x) {
        float acc = 0.f;
#pragma unroll 8
        for (unsigned int s = 0; s < nsplit; s++)
            if (cm[s] != NEG) acc += ph[s * (hd + 2) + i] * cw[s];
        float r = acc / L;
        if (p.has_gate) r *= dsig(gate[h * p.g_stride + i]);
        out[h * hd + i] = r;
    }
}

// ---- Gated DeltaNet: causal depthwise conv (kernel kc) with SiLU, a thread per channel; the state
// [kc - 1][dim] holds the earlier inputs (oldest first) and shifts in this one.
// `bias` (null: none; Mamba-2's convolution has one): silu(sum + bias).
// The state is read from `si` and written to `so` (the same buffer but in greedy chains, whose
// passes alternate between two copies: `cuda_chain.rs`).
__device__ __forceinline__ void dgdn_conv_body(const float* x, float* out, const float* si, float* so, const float* w, unsigned int dim,
                                               unsigned int kc, const float* bias) {
    PDL_GO();
    PDL_WAIT();
    unsigned int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= dim) return;
    float xv = x[ch];
    float s = 0.f;
    for (unsigned int j = 0; j + 1 < kc; j++) s += w[ch * kc + j] * si[j * dim + ch];
    s += w[ch * kc + kc - 1] * xv;
    if (bias) s += bias[ch];
    out[ch] = s / (1.0f + expf(-s));
    for (unsigned int j = 0; j + 2 < kc; j++) so[j * dim + ch] = si[(j + 1) * dim + ch];
    so[(kc - 2) * dim + ch] = xv;
}
extern "C" __global__ void dgdn_conv(const float* x, float* out, const float* si, float* so, const float* w, unsigned int dim,
                                     unsigned int kc, const float* bias) {
    dgdn_conv_body(x, out, si, so, w, dim, kc, bias);
}
// `dgdn_conv` for the rows of a batched step (grid (blocks, rows)): row t's x and out `xs`, `os`
// floats apart, on its own session's state `stt[t]`.
extern "C" __global__ void dgdn_conv_r(const float* x, float* out, float* const* stt, const float* w, unsigned int dim, unsigned int kc,
                                       unsigned int xs, unsigned int os, const float* bias) {
    size_t t = blockIdx.y;
    dgdn_conv_body(x + t * xs, out + t * os, stt[t], stt[t], w, dim, kc, bias);
}

// ---- Mamba-2's selective state update (`Op::Mamba2`), a block per head and 8 of its rows, a warp
// per row r of the head's [hd, ns] state, a lane every 32nd state column (ns a multiple of 32, at
// most 256): dt = softplus(dt_raw + dt_bias) clamped, S <- exp(dt a) S + (dt x_r) B, y_r = S_r . C,
// out = (y + d x_r) silu(z). The tokens of a step in order, the row in the warp's registers
// between them; the products and sums are explicit, so a token has the same bits whether it runs
// alone or among others. cst: a[nh], d[nh], dt_bias[nh]. The strides: floats between tokens.
struct DM2 { unsigned int nh, hd, ng, ns; float dt_min, dt_max; };
extern "C" __global__ void dmamba2_t(const float* xbc, const float* z, const float* dtr, float* out, float* st, const float* cst, DM2 p,
                                     unsigned int nt, unsigned int xs, unsigned int zs, unsigned int ds, unsigned int os) {
    unsigned int h = blockIdx.x, r = blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= p.hd) return;
    unsigned int g = h / (p.nh / p.ng), inner = p.nh * p.hd, nc = p.ns / 32;
    size_t base = ((size_t)h * p.hd + r) * p.ns + lane;
    float s[8];
    for (unsigned int i = 0; i < nc; i++) s[i] = st[base + 32 * i];
    float a = cst[h], dd = cst[p.nh + h], db = cst[2 * p.nh + h];
    for (size_t t = 0; t < nt; t++) {
        const float* xb = xbc + t * xs;
        const float* B = xb + inner + g * p.ns;
        const float* C = xb + inner + (p.ng + g) * p.ns;
        float zz = __fadd_rn(dtr[t * ds + h], db);
        float dt = fminf(fmaxf(zz > 20.f ? zz : logf(1.f + expf(zz)), p.dt_min), p.dt_max);
        float da = expf(__fmul_rn(dt, a));
        float xv = xb[h * p.hd + r];
        float dx = __fmul_rn(dt, xv);
        float y = 0.f;
        for (unsigned int i = 0; i < nc; i++) {
            float v = __fmaf_rn(dx, B[lane + 32 * i], __fmul_rn(s[i], da));
            s[i] = v;
            y = __fmaf_rn(v, C[lane + 32 * i], y);
        }
        y = warp_sum(y);
        if (lane == 0) {
            float gz = z[t * zs + h * p.hd + r];
            out[t * os + h * p.hd + r] = __fmul_rn(__fmaf_rn(dd, xv, y), gz / (1.0f + expf(-gz)));
        }
    }
    for (unsigned int i = 0; i < nc; i++) st[base + 32 * i] = s[i];
}
// The gated delta rule for one token, a block per value head; thread (part, j) keeps rows 32 part ..
// 32 part + 31 of column j of the head's [hdk, hdv] state in registers. Then the gated RMSNorm.
// cst: decay_coef[nv], dt_bias[nv], norm_w[hdv]. flags: 1 tiled heads, 2 sigmoid output gate.
struct DGR { unsigned int nk, nv, key_dim, flags; float eps, qscale; unsigned int hdk, hdv; };
__device__ __forceinline__ float dtg_sum(float v, unsigned int n, float* red) {
    // sum of v over threads 0 .. n - 1 (n a multiple of 32); every thread calls it
    unsigned int tid = threadIdx.x;
    if (tid < n) { float s = warp_sum(v); if ((tid & 31) == 0) red[tid >> 5] = s; }
    __syncthreads();
    float t = 0.f;
    for (unsigned int i = 0; i < n / 32; i++) t += red[i];
    __syncthreads();
    return t;
}
// The state is read from `state` and written to `so` (the same buffer but in greedy chains).
__device__ __forceinline__ void dgdn_rule_body(const float* c, const float* z, const float* b, const float* a, float* out,
                                               const float* state, float* so, const float* cst, DGR p) {
    PDL_GO();
    PDL_WAIT();
    __shared__ float qs[256], ks[256], red[1024], red2[32];
    unsigned int hv = blockIdx.x, tid = threadIdx.x;
    unsigned int hdk = p.hdk, hdv = p.hdv, np = hdk / 32;
    unsigned int hk = (p.flags & 1u) ? hv % p.nk : hv / (p.nv / p.nk);
    unsigned int part = tid / hdv, j = tid % hdv;
    float q = 0.f, k = 0.f;
    if (tid < hdk) {
        q = c[hk * hdk + tid];
        k = c[p.key_dim + hk * hdk + tid];
        qs[tid] = q;
        ks[tid] = k;
    }
    float qinv = 1.0f / sqrtf(dtg_sum(q * q, hdk, red2) + 1e-6f) * p.qscale;
    float kinv = 1.0f / sqrtf(dtg_sum(k * k, hdk, red2) + 1e-6f);
    float beta = 1.0f / (1.0f + expf(-b[hv]));
    float ga = a[hv] + cst[p.nv + hv];
    float spl = ga > 20.f ? ga : logf(1.0f + expf(ga));
    float decay = expf(cst[hv] * spl);
    const float* S = state + (size_t)hv * hdk * hdv + part * 32 * hdv + j;
    float* So = so + (size_t)hv * hdk * hdv + part * 32 * hdv + j;
    float s[32];
    float kv = 0.f;
    for (unsigned int d = 0; d < 32; d++) {
        s[d] = S[d * hdv] * decay;
        kv += s[d] * (ks[part * 32 + d] * kinv);
    }
    red[part * hdv + j] = kv;
    __syncthreads();
    float kvm = 0.f;
    for (unsigned int i = 0; i < np; i++) kvm += red[i * hdv + j];
    float delta = (c[2 * p.key_dim + hv * hdv + j] - kvm) * beta;
    float o = 0.f;
    for (unsigned int d = 0; d < 32; d++) {
        s[d] += (ks[part * 32 + d] * kinv) * delta;
        o += s[d] * (qs[part * 32 + d] * qinv);
        So[d * hdv] = s[d];
    }
    __syncthreads();
    red[part * hdv + j] = o;
    __syncthreads();
    float ov = 0.f;
    if (tid < hdv)
        for (unsigned int i = 0; i < np; i++) ov += red[i * hdv + j];
    float r = rsqrtf(dtg_sum(ov * ov, hdv, red2) / (float)hdv + p.eps);
    if (tid < hdv) {
        float zz = z[hv * hdv + j];
        out[hv * hdv + j] = ov * r * cst[2 * p.nv + j] * ((p.flags & 2u) ? dsig(zz) : zz / (1.0f + expf(-zz)));
    }
}
extern "C" __global__ void dgdn_rule(const float* c, const float* z, const float* b, const float* a, float* out, const float* si,
                                     float* so, const float* cst, DGR p) {
    dgdn_rule_body(c, z, b, a, out, si, so, cst, p);
}
// `dgdn_rule` for the rows of a batched step (grid (value heads, rows)): row t's operands `cs`,
// `zs`, `bs`, `as`, `os` floats apart, on its own session's state `stt[t]`.
extern "C" __global__ void dgdn_rule_r(const float* c, const float* z, const float* b, const float* a, float* out, float* const* stt,
                                       const float* cst, DGR p, unsigned int cs, unsigned int zs, unsigned int bs, unsigned int as,
                                       unsigned int os) {
    size_t t = blockIdx.y;
    dgdn_rule_body(c + t * cs, z + t * zs, b + t * bs, a + t * as, out + t * os, stt[t], stt[t], cst, p);
}

// ---- out = act(g) * u (SiLU, or tanh GELU).
extern "C" __global__ void dglu(const float* g, const float* u, float* out, unsigned int n, unsigned int gelu) {
    PDL_GO();
    PDL_WAIT();
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = g[i];
    out[i] = (gelu ? dgelu(a) : a / (1.0f + expf(-a))) * u[i];
}

// ---- Elementwise: kind 0 a * p0, 1 tanh(a / p0) * p0, 2 (a * p0 + b * p1) * p2, 3 silu(a * p0);
// Qwen4-Exp's hyper-connections (`Op::HcPre`, `Op::HcPost`): 4 the read, out[i] = (sum_s sigmoid(a[s n
// + i]) b[s n + i]) * p1 over p0 streams, 5 the write, out[i] += a[i % m] * 2 sigmoid(b[i / m] * p1)
// for m = p0 (n = streams * m); 7 a gated add, out[i] += sigmoid(b[0]) * a[i] (a GGUF matvec's
// `LinMode::AddGated`). The sums in the CPU path's order.
// 8: the values an NVFP4 kernel reads of `a` (`Ew::Nvfp4Act`, `crate::glimmer::nvfp4_act`, bit
// for bit: every product and quotient rounded once, whatever the compiler's options), p0 = gs.
__device__ __forceinline__ float dbf16(float v) {
    unsigned int u = __float_as_uint(v);
    return __uint_as_float((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}
// The E4M3 value nearest to `t` in [0, 448] (ties to the even mantissa).
__device__ __forceinline__ float de4m3_round(float t) {
    if (t < 0.015625f) return rintf(__fmul_rn(t, 512.f)) * 0.001953125f;
    unsigned int e = __float_as_uint(t) >> 23;
    float m = rintf(__fmul_rn(t, __uint_as_float((257u - e) << 23)));
    return __fmul_rn(m, __uint_as_float((e - 3u) << 23));
}
__device__ __forceinline__ float dnvfp4_act(const float* a, unsigned int i, float gs) {
    // A block of 16 is a half warp. Its lanes already have all
    // the values for its maximum. The last block can end at lane 15.
    float x = a[i];
    x = x != x ? 0.f : dbf16(x);
    float mx = fabsf(x);
    unsigned int mask = 0xffffu << (i & 16);
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(mask, mx, o));
    float t = __fmul_rn(__fmul_rn(mx, 0.16666667163372040f), gs);
    float sf = de4m3_round(t > 448.f ? 448.f : t);
    if (sf == 0.f) return 0.f;
    float av = fabsf(__fmul_rn(x, __fdiv_rn(gs, sf)));
    unsigned int c = (av > 0.25f) + (av >= 0.75f) + (av > 1.25f) + (av >= 1.75f) + (av > 2.5f) + (av >= 3.5f) + (av > 5.f);
    float q = c < 4 ? 0.5f * (float)c : c == 4 ? 2.f : c == 5 ? 3.f : c == 6 ? 4.f : 6.f;
    float r = dbf16(__fmul_rn(q, __fdiv_rn(sf, gs)));
    return __uint_as_float(__float_as_uint(r) | (__float_as_uint(x) & 0x80000000u));
}
__device__ __forceinline__ void dew_one(const float* a, const float* b, float* out, unsigned int n, unsigned int kind, float p0, float p1,
                                        float p2, unsigned int i) {
    if (kind == 4) {
        unsigned int hc = (unsigned int)p0;
        float s = 0.f;
        for (unsigned int j = 0; j < hc; j++) s += dsig(a[j * n + i]) * b[j * n + i];
        out[i] = s * p1;
        return;
    }
    if (kind == 5) {
        unsigned int m = (unsigned int)p0, s = i / m;
        out[i] += (2.0f * dsig(b[s] * p1)) * a[i - s * m];
        return;
    }
    if (kind == 7) {
        out[i] += dsig(b[0]) * a[i];
        return;
    }
    if (kind == 8) {
        out[i] = dnvfp4_act(a, i, p0);
        return;
    }
    if (kind == 9) {
        // relu(a)^2 (Nemotron-H's MLPs).
        float r = fmaxf(a[i], 0.f);
        out[i] = r * r;
        return;
    }
    float v = a[i];
    if (kind == 0) out[i] = v * p0;
    else if (kind == 1) out[i] = dtanh(v / p0) * p0;
    else if (kind == 2) out[i] = (v * p0 + b[i] * p1) * p2;
    else { float u = v * p0; out[i] = u / (1.0f + expf(-u)); }
}
// Kind 10 (`Op::Fold` of ComfyUI's ConvRot): out = the normalized regular Hadamard transform of a
// over each group of 256 values (`crate::hadamard::fwht_regular`); a block of 256 threads per
// group, n a multiple of 256.
__device__ __forceinline__ void dew_fold256(const float* a, float* out, unsigned int i) {
    __shared__ float s[256];
    unsigned int t = threadIdx.x;
    s[t] = a[i];
    __syncthreads();
    for (unsigned int h = 1; h < 256; h *= 4) {
        if (t < 64) {
            unsigned int base = (t / h) * 4 * h + t % h;
            float x0 = s[base], x1 = s[base + h], x2 = s[base + 2 * h], x3 = s[base + 3 * h];
            float u = x0 + x1 + x2 + x3;
            s[base] = u - 2.f * x3, s[base + h] = u - 2.f * x2, s[base + 2 * h] = u - 2.f * x1, s[base + 3 * h] = u - 2.f * x0;
        }
        __syncthreads();
    }
    out[i] = s[t] * 0.0625f;
}
extern "C" __global__ void dew(const float* a, const float* b, float* out, unsigned int n, unsigned int kind, float p0, float p1, float p2) {
    PDL_GO();
    PDL_WAIT();
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (kind == 10) {
        dew_fold256(a, out, i);
        return;
    }
    if (i >= n) return;
    dew_one(a, b, out, n, kind, p0, p1, p2, i);
}

// ---- Runtime LoRA updates (crate::lora, `Op::Lora`; each token's sums as the Metal kernels'; grid
// z is the token of a multi-token step, its rows `t*` floats further).
// Partial sums of u = A x over chunks of 1024 inputs: block c * r + k writes u[c * r + k].
extern "C" __global__ void dlora_down(const float* a, const float* x, float* u, unsigned int n_in, unsigned int r, unsigned int tx,
                                      unsigned int tu) {
    __shared__ float red[32];
    x += (size_t)blockIdx.z * tx;
    u += (size_t)blockIdx.z * tu;
    unsigned int k = blockIdx.x % r, c = blockIdx.x / r;
    unsigned int i0 = c * 1024, i1 = min(i0 + 1024, n_in);
    const float* ar = a + (size_t)k * n_in;
    float s = 0.f;
    for (unsigned int i = i0 + threadIdx.x; i < i1; i += blockDim.x) s += ar[i] * x[i];
    s = dblock_sum(s, red);
    if (threadIdx.x == 0) u[blockIdx.x] = s;
}
// y[o] += g sum_k u_k S[sc[k]] bt[k, o], u_k the sum of component k's chunks in order (g: the
// sigmoid of *gate, or 1).
extern "C" __global__ void dlora_up(const float* bt, const unsigned int* sc, const float* str, const float* u, float* y,
                                    const float* gate, unsigned int r, unsigned int nch, unsigned int n_out, unsigned int has_gate,
                                    unsigned int tu, unsigned int ty, unsigned int tg) {
    __shared__ float us[256];
    u += (size_t)blockIdx.z * tu;
    y += (size_t)blockIdx.z * ty;
    gate += (size_t)blockIdx.z * tg;
    for (unsigned int k = threadIdx.x; k < r && k < 256; k += blockDim.x) {
        float v = 0.f;
        for (unsigned int c = 0; c < nch; c++) v += u[c * r + k];
        us[k] = v * str[sc[k]];
    }
    __syncthreads();
    unsigned int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out || r > 256) return;
    float acc = 0.f;
    for (unsigned int k = 0; k < r; k++) acc += us[k] * bt[(size_t)k * n_out + o];
    if (has_gate) acc *= dsig(gate[0]);
    y[o] += acc;
}

#if __CUDA_ARCH__ == 1210
// Eight rank components by eight prompt rows per block. Keep dlora_down's
// four FMAs per thread and its two reductions in the same order. The input
// has whole chunks of 1024 and the rank is a multiple of eight.
extern "C" __global__ void dlora_down8(const float* a, const float* x, float* u, unsigned int n_in, unsigned int r,
                                       unsigned int tx, unsigned int tu, unsigned int rows) {
    __shared__ float red[8][64];
    unsigned int t0 = blockIdx.z * 8, k0 = blockIdx.x * 8, col = blockIdx.y * 1024 + threadIdx.x;
    a += (size_t)k0 * n_in + col;
    x += (size_t)t0 * tx + col;
    u += (size_t)t0 * tu + blockIdx.y * r + k0;
    float acc[8][8] = {};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float av[8], xv[8];
#pragma unroll
        for (int j = 0; j < 8; j++) av[j] = a[j * n_in + i * 256];
#pragma unroll
        for (int t = 0; t < 8; t++) xv[t] = t0 + t < rows ? x[t * tx + i * 256] : 0.f;
#pragma unroll
        for (int t = 0; t < 8; t++)
#pragma unroll
            for (int j = 0; j < 8; j++) acc[t][j] += av[j] * xv[t];
    }
#pragma unroll
    for (int t = 0; t < 8; t++) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float v = warp_sum(acc[t][j]);
            if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5][t * 8 + j] = v;
        }
    }
    __syncthreads();
    unsigned int t = threadIdx.x / 8;
    if (t < 8 && t0 + t < rows) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) v += red[w][threadIdx.x];
        u[t * tu + threadIdx.x % 8] = v;
    }
}

// Reuse each B coefficient over eight prompt rows. Chunk order, strength
// indices, rank order and optional gate are the same as in dlora_up.
extern "C" __global__ void dlora_up8(const float* bt, const unsigned int* sc, const float* str, const float* u, float* y,
                                     const float* gate, unsigned int r, unsigned int nch, unsigned int n_out, unsigned int has_gate,
                                     unsigned int tu, unsigned int ty, unsigned int tg, unsigned int rows) {
    __shared__ float us[8][256];
    unsigned int t0 = blockIdx.z * 8;
    u += (size_t)t0 * tu;
    y += (size_t)t0 * ty;
    for (unsigned int i = threadIdx.x; i < 8 * r; i += blockDim.x) {
        unsigned int t = i / r, k = i % r;
        float v = 0.f;
        if (t0 + t < rows)
            for (unsigned int c = 0; c < nch; c++) v += u[t * tu + c * r + k];
        us[t][k] = v * str[sc[k]];
    }
    __syncthreads();
    unsigned int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    float acc[8] = {};
#pragma unroll 8
    for (unsigned int k = 0; k < r; k++) {
        float b = bt[(size_t)k * n_out + o];
#pragma unroll
        for (int t = 0; t < 8; t++) acc[t] += us[t][k] * b;
    }
#pragma unroll
    for (int t = 0; t < 8; t++) {
        if (t0 + t >= rows) break;
        // Round the gate product before the residual, as in dlora_up.
        if (has_gate) acc[t] = __fmul_rn(acc[t], dsig(gate[(size_t)(t0 + t) * tg]));
        y[t * ty + o] += acc[t];
    }
}

#endif

// Routed experts (`Experts::lora`): stacks [n_exp, r, ...]; `sel` holds the k ids then weights.
// Grid z is the token of a multi-token step: its rows `t*` floats further (0 for one token).
// u[s, c] = A_e[c] . x_s (x_s = x + s * xs): block (c, s).
extern "C" __global__ void dxlora_down(const float* a, const float* x, float* u, const float* sel, unsigned int n_in, unsigned int r,
                                       unsigned int xs, unsigned int tx, unsigned int tu, unsigned int ts) {
    __shared__ float red[32];
    size_t t = blockIdx.z;
    x += t * tx;
    u += t * tu;
    sel += t * ts;
    unsigned int c = blockIdx.x, s = blockIdx.y, e = __float_as_uint(sel[s]);
    const float* ar = a + ((size_t)e * r + c) * n_in;
    const float* xr = x + (size_t)s * xs;
    float v = 0.f;
    for (unsigned int i = threadIdx.x; i < n_in; i += blockDim.x) v += ar[i] * xr[i];
    v = dblock_sum(v, red);
    if (threadIdx.x == 0) u[s * r + c] = v;
}
// act[s, o] = act(g + dg) * (v + dv) from the raw pair outputs (`raw`: [k, 2 n]).
extern "C" __global__ void dxlora_act(const float* raw, const float* u, const float* bt, const unsigned int* sc, const float* str,
                                      const float* sel, float* act, unsigned int n, unsigned int r, unsigned int gelu, unsigned int traw,
                                      unsigned int tu, unsigned int ts, unsigned int tact) {
    size_t t = blockIdx.z;
    raw += t * traw;
    u += t * tu;
    sel += t * ts;
    act += t * tact;
    unsigned int o = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y, w = 2 * n;
    if (o >= n) return;
    unsigned int e = __float_as_uint(sel[s]);
    const float* b = bt + (size_t)e * r * w;
    const unsigned int* sce = sc + (size_t)e * r;
    float g = raw[(size_t)s * w + o], v = raw[(size_t)s * w + n + o];
    for (unsigned int c = 0; c < r; c++) {
        float f = u[s * r + c] * str[sce[c]];
        g += f * b[(size_t)c * w + o];
        v += f * b[(size_t)c * w + n + o];
    }
    act[(size_t)s * n + o] = (gelu ? dgelu(g) : g / (1.0f + expf(-g))) * v;
}
// y[o] += sum_s weight_s sum_c u[s, c] S[sc] bt_e[c, o].
extern "C" __global__ void dxlora_up(const float* u, const float* bt, const unsigned int* sc, const float* str, const float* sel,
                                     float* y, unsigned int n_out, unsigned int r, unsigned int k, unsigned int tu, unsigned int ts,
                                     unsigned int ty) {
    size_t t = blockIdx.z;
    u += t * tu;
    sel += t * ts;
    y += t * ty;
    unsigned int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    float acc = 0.f;
    for (unsigned int s = 0; s < k; s++) {
        unsigned int e = __float_as_uint(sel[s]);
        const float* b = bt + (size_t)e * r * n_out;
        const unsigned int* sce = sc + (size_t)e * r;
        float a = 0.f;
        for (unsigned int c = 0; c < r; c++) a += u[s * r + c] * str[sce[c]] * b[(size_t)c * n_out + o];
        acc += sel[k + s] * a;
    }
    y[o] += acc;
}

// ---- Prefill plans (`decode_plan_prefill`): the ops above over every token of a step in one
// launch. Token `j` of the step reads and writes rows `j` strides further (in floats), the
// arithmetic per token being the single-token kernel's.

// out = act(g) * u; grid (blocks of n, tokens).
extern "C" __global__ void dglu_t(const float* g, const float* u, float* out, unsigned int n, unsigned int gelu, unsigned int gs,
                                  unsigned int us, unsigned int os) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t t = blockIdx.y;
    if (i >= n) return;
    float a = g[t * gs + i];
    out[t * os + i] = (gelu ? dgelu(a) : a / (1.0f + expf(-a))) * u[t * us + i];
}

// `dglu_t` that also writes its rows as f16 for the next GEMM (`xh`, rows of n halves) and sets
// *flag, as `dnorm_h`.
extern "C" __global__ void dglu_th(const float* g, const float* u, float* out, unsigned int n, unsigned int gelu, unsigned int gs,
                                   unsigned int us, unsigned int os, unsigned short* xh, unsigned int* flag, float sc, unsigned int* top_out) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t t = blockIdx.y;
    if (i >= n) return;
    float a = g[t * gs + i];
    float v = (gelu ? dgelu(a) : a / (1.0f + expf(-a))) * u[t * us + i];
    out[t * os + i] = v;
    unsigned short hv;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hv) : "f"(dh_in(v, sc)));
    xh[t * n + i] = hv;
    dh_flag(__float_as_uint(v * sc) & 0x7fffffffu, flag, top_out);
}

// Glimmer's activation quantizer in a prompt. Keep the quantized
// floats for later readers and write the next GEMM's halves too.
extern "C" __global__ void dnvfp4_th(const float* a, float* out, unsigned int n, float gs, unsigned int as, unsigned int os,
                                      unsigned short* xh, unsigned int* flag, float sc, unsigned int* top_out) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t t = blockIdx.y;
    if (i >= n) return;
    float v = dnvfp4_act(a + t * as, i, gs);
    out[t * os + i] = v;
    unsigned short hv;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hv) : "f"(dh_in(v, sc)));
    xh[t * n + i] = hv;
    dh_flag(__float_as_uint(v * sc) & 0x7fffffffu, flag, top_out);
}

// `dew` per token; grid (blocks of n, tokens).
extern "C" __global__ void dew_t(const float* a, const float* b, float* out, unsigned int n, unsigned int kind, float p0, float p1,
                                 float p2, unsigned int as, unsigned int bs, unsigned int os) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t t = blockIdx.y;
    if (kind == 10) {
        dew_fold256(a + t * as, out + t * os, i);
        return;
    }
    if (i >= n) return;
    dew_one(a + t * as, b + t * bs, out + t * os, n, kind, p0, p1, p2, i);
}

// `dqk_rope` per token: grid (nh + 2 nkv, tokens). Token j is at position sp[4 j]; its RoPE row
// is 2 half_rot floats after the previous one's, its kout / vout rows nkv hd.
__device__ __forceinline__ void dqk_rope_t_body(const float* qkv, float* qo, void* kc, void* vc, float* kout, float* vout,
                                                const float* qn, const float* kn, const float* cs, const unsigned int* sp, DQP p,
                                                unsigned int qs, unsigned int os) {
    __shared__ float buf[512];
    __shared__ float red[32];
    size_t tok = blockIdx.y;
    qkv += tok * qs;
    qo += tok * os;
    cs += tok * 2 * p.half_rot;
    unsigned int h = blockIdx.x, i = threadIdx.x, hd = p.hd, pos = sp[4 * tok];
    size_t row = (size_t)p.nkv * hd;
    kout += tok * row;
    vout += tok * row;
    unsigned int kind = h < p.nh ? 0 : (h < p.nh + p.nkv ? 1 : 2);
    unsigned int hh = kind == 0 ? h : (kind == 1 ? h - p.nh : h - p.nh - p.nkv);
    float v = kind == 0 ? qkv[hh * p.q_stride + i]
            : (kind == 1 || p.v_from_k) ? qkv[p.k_off + hh * hd + i] : qkv[p.v_off + hh * hd + i];
    bool norm = kind == 0 ? p.has_qn != 0 : (kind == 1 ? p.has_kn != 0 : p.v_norm != 0);
    if (norm) {
        float s = dblock_sum(v * v, red);
        v = v * rsqrtf(s / (float)hd + p.eps);
        if (kind == 0) v *= qn[i];
        else if (kind == 1) v *= kn[i];
    }
    if (kind == 2) {
        kv_put(vc, kv_row(pos, p.ring), p.nkv, hh, hd, i, v, p.kvh);
        vout[hh * hd + i] = v;
        return;
    }
    buf[i] = v;
    __syncthreads();
    unsigned int hr = p.half_rot;
    if (i < 2 * hr) {
        if (p.interleaved) {
            unsigned int j = i / 2;
            float c = cs[j], s = cs[hr + j];
            float x1 = buf[2 * j], x2 = buf[2 * j + 1];
            v = (i % 2 == 0) ? x1 * c - x2 * s : x2 * c + x1 * s;
        } else {
            unsigned int j = i % hr;
            float c = cs[j], s = cs[hr + j];
            float x1 = buf[j], x2 = buf[j + hr];
            v = (i < hr) ? x1 * c - x2 * s : x2 * c + x1 * s;
        }
    }
    if (kind == 0) qo[hh * hd + i] = v;
    else {
        kv_put(kc, kv_row(pos, p.ring), p.nkv, hh, hd, i, v, p.kvh);
        kout[hh * hd + i] = v;
    }
}
extern "C" __global__ void dqk_rope_t(const float* qkv, float* qo, void* kc, void* vc, float* kout, float* vout, const float* qn,
                                      const float* kn, const float* cs, const unsigned int* sp, DQP p, unsigned int qs, unsigned int os) {
    dqk_rope_t_body(qkv, qo, kc, vc, kout, vout, qn, kn, cs, sp, p, qs, os);
}
// Batched rows (`step_rows`): token j is a sequence of its own, with its own cache (`kvt`: per
// token, the device addresses of its keys and of its values).
extern "C" __global__ void dqk_rope_r(const float* qkv, float* qo, const unsigned long long* kvt, float* kout, float* vout, const float* qn,
                                      const float* kn, const float* cs, const unsigned int* sp, DQP p, unsigned int qs, unsigned int os) {
    dqk_rope_t_body(qkv, qo, (void*)kvt[2 * blockIdx.y], (void*)kvt[2 * blockIdx.y + 1], kout, vout, qn, kn, cs, sp, p, qs, os);
}

#endif
#if ATTN_WIDTH
// `dattn_*` for a batch of tokens: grid (head groups, 64 chunks, tokens of the batch); q, out,
// gate and sp point at the batch's first token, `part` holds nh * splits * (hd + 2) floats per token
// of the batch.
#define DATTNT_K(NAME, KT, D, G, LB) \
extern "C" __global__ void LB NAME##_##D##_##G(const float* q, const KT* kc, const KT* vc, float* out, const float* gate, float* part, \
                                            const unsigned int* sp, DAP p, unsigned int qs, unsigned int os, unsigned int gs) { \
    size_t t = blockIdx.z; \
    dattn_body<D, G, false, KT>(q + t * qs, kc, vc, out + t * os, gate + t * gs, part + t * p.nh * p.splits * (D * 32 + 2), sp + 4 * t, p); }
#define DATTNT(D, G) ATTN_FORMAT( \
    DATTNT_K(dattnt, float, D, G, ), \
    DATTNT_K(dattnth, unsigned short, D, G, ), \
    DATTNT_K(dattntq, unsigned char, D, G, DQ8LB_##D))
DATTN_GROUPS(DATTNT)
// The same over batched rows: token j attends over its own cache (`kvt` as dqk_rope_r's).
#define DATTNR_K(NAME, KT, D, G, LB) \
extern "C" __global__ void LB NAME##_##D##_##G(const float* q, const unsigned long long* kvt, float* out, const float* gate, float* part, \
                                            const unsigned int* sp, DAP p, unsigned int qs, unsigned int os, unsigned int gs) { \
    size_t t = blockIdx.z; \
    dattn_body<D, G, false, KT>(q + t * qs, (const KT*)kvt[2 * t], (const KT*)kvt[2 * t + 1], out + t * os, gate + t * gs, \
                                part + t * p.nh * p.splits * (D * 32 + 2), sp + 4 * t, p); }
#define DATTNR(D, G) ATTN_FORMAT( \
    DATTNR_K(dattnr, float, D, G, ), \
    DATTNR_K(dattnrh, unsigned short, D, G, ), \
    DATTNR_K(dattnrq, unsigned char, D, G, DQ8LB_##D))
DATTN_GROUPS(DATTNR)
#else // !ATTN_WIDTH
// Q8: the head's output also rounded to int8 for the int8 matvec after it (`dq8_round32`, hd a
// multiple of 32 and blockDim of 32: a warp per block of 32), into xq / xd (the step's rows of
// nh hd bytes and nh hd / 32 scale pairs), also where the attention kernel wrote it (no split).
template <bool Q8 = false>
__device__ __forceinline__ void dattn_combine_body(const float* part, float* out, const float* gate, const unsigned int* sp, DAP p,
                                                   unsigned int hd, unsigned char* xq = nullptr, float2* xd = nullptr) {
    unsigned int len, lo, chunk, nsplit;
    attn_split(sp, p, len, lo, chunk, nsplit);
    if (Q8 && nsplit <= 1) {
        for (unsigned int i = threadIdx.x; i < hd; i += blockDim.x) {
            unsigned int o = blockIdx.x * hd + i;
            dq8_round32(out[o], threadIdx.x & 31, xq + (o & ~31u), xd + o / 32);
        }
    }
    if (nsplit <= 1) return;
    const float NEG = -__uint_as_float(0x7f800000u);
    unsigned int h = blockIdx.x;
    const float* ph = part + (size_t)h * p.splits * (hd + 2);
    // The chunks' maxima, sums and factors loaded and computed once a chunk, in parallel (each
    // chunk's factor the same expression of the same values, the sums in chunk order: the same
    // bits as a thread's loop over the chunks); the loop over them a dimension takes then loads
    // its partials only, several at once.
    __shared__ float cm[64], cl[64], cw[64];
    for (unsigned int s = threadIdx.x; s < nsplit; s += blockDim.x) {
        cm[s] = ph[s * (hd + 2) + hd];
        cl[s] = ph[s * (hd + 2) + hd + 1];
    }
    __syncthreads();
    float M = NEG;
    for (unsigned int s = 0; s < nsplit; s++) M = fmaxf(M, cm[s]);
    for (unsigned int s = threadIdx.x; s < nsplit; s += blockDim.x) cw[s] = expf(cm[s] - M);
    __syncthreads();
    float L = 0.f;
    for (unsigned int s = 0; s < nsplit; s++)
        if (cm[s] != NEG) L += cl[s] * cw[s];
    for (unsigned int i = threadIdx.x; i < hd; i += blockDim.x) {
        float acc = 0.f;
#pragma unroll 8
        for (unsigned int s = 0; s < nsplit; s++)
            if (cm[s] != NEG) acc += ph[s * (hd + 2) + i] * cw[s];
        float r = acc / L;
        if (p.has_gate) r *= dsig(gate[h * p.g_stride + i]);
        out[h * hd + i] = r;
        if constexpr (Q8) {
            unsigned int o = h * hd + i;
            dq8_round32(r, threadIdx.x & 31, xq + (o & ~31u), xd + o / 32);
        }
    }
}
// `dattn_combine` and the int8 rounding of the step's attention output for the matvec after it
// (`dattn_combine_body` with Q8): a launch fewer than the rounding's own (`dq8_x`).
extern "C" __global__ void dattn_combine_q8(const float* part, float* out, const float* gate, const unsigned int* sp, DAP p,
                                            unsigned int hd, unsigned char* xq, float2* xd) {
    PDL_GO();
    PDL_WAIT();
    dattn_combine_body<true>(part, out, gate, sp, p, hd, xq, xd);
}
// `dattn_combine_t` with the rounding: token t's rows at xq + t n, xd + t n / 32 (n = nh hd).
extern "C" __global__ void dattn_combine_tq8(const float* part, float* out, const float* gate, const unsigned int* sp, DAP p,
                                             unsigned int hd, unsigned int os, unsigned int gs, unsigned char* xq, float2* xd) {
    size_t t = blockIdx.y, n = (size_t)p.nh * hd;
    dattn_combine_body<true>(part + t * p.nh * p.splits * (hd + 2), out + t * os, gate + t * gs, sp + 4 * t, p, hd, xq + t * n,
                             xd + t * (n / 32));
}
extern "C" __global__ void dattn_combine_t(const float* part, float* out, const float* gate, const unsigned int* sp, DAP p, unsigned int hd,
                                           unsigned int os, unsigned int gs) {
    size_t t = blockIdx.y;
    dattn_combine_body(part + t * p.nh * p.splits * (hd + 2), out + t * os, gate + t * gs, sp + 4 * t, p, hd);
}

// `dgdn_conv` over nt tokens in order, a thread per channel keeping the channel's history
// (kc <= 9) in registers.
extern "C" __global__ void dgdn_conv_t(const float* x, float* out, float* st, const float* w, unsigned int dim, unsigned int kc,
                                       unsigned int nt, unsigned int xs, unsigned int os, const float* bias) {
    unsigned int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= dim) return;
    float h[8], wk[9];
    for (unsigned int j = 0; j + 1 < kc; j++) h[j] = st[j * dim + ch];
    for (unsigned int j = 0; j < kc; j++) wk[j] = w[ch * kc + j];
    for (size_t t = 0; t < nt; t++) {
        float xv = x[t * xs + ch];
        float s = 0.f;
        for (unsigned int j = 0; j + 1 < kc; j++) s += wk[j] * h[j];
        s += wk[kc - 1] * xv;
        if (bias) s += bias[ch];
        out[t * os + ch] = s / (1.0f + expf(-s));
        for (unsigned int j = 0; j + 2 < kc; j++) h[j] = h[j + 1];
        h[kc - 2] = xv;
    }
    for (unsigned int j = 0; j + 1 < kc; j++) st[j * dim + ch] = h[j];
}

// `dgdn_conv_t` with a block row per token (grid (dim / 256, nt)): a token's output takes the kc - 1
// inputs before it (from the state for the step's first tokens) and its own, in dgdn_conv's
// order, so the tokens need not run in turn. `out` must not share memory with `x`; the state is
// left as it was (`dgdn_conv_st` then moves it on).
extern "C" __global__ void dgdn_conv_p(const float* x, float* out, const float* st, const float* w, unsigned int dim, unsigned int kc,
                                       unsigned int xs, unsigned int os, const float* bias) {
    unsigned int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= dim) return;
    size_t t = blockIdx.y;
    float s = 0.f;
    for (unsigned int j = 0; j + 1 < kc; j++) {
        float h = t + j >= kc - 1 ? x[(t + j - (kc - 1)) * xs + ch] : st[(t + j) * dim + ch];
        s += w[ch * kc + j] * h;
    }
    s += w[ch * kc + kc - 1] * x[t * xs + ch];
    if (bias) s += bias[ch];
    out[t * os + ch] = s / (1.0f + expf(-s));
}
// The conv state after nt tokens: the last kc - 1 inputs (the state's own rows where nt < kc - 1).
extern "C" __global__ void dgdn_conv_st(const float* x, float* st, unsigned int dim, unsigned int kc, unsigned int nt, unsigned int xs) {
    unsigned int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= dim) return;
    for (unsigned int j = 0; j + 1 < kc; j++)
        st[j * dim + ch] = nt + j >= kc - 1 ? x[(size_t)(nt + j - (kc - 1)) * xs + ch] : st[(nt + j) * dim + ch];
}

// `dgdn_rule` over nt tokens in order: the state stays in the threads' registers between tokens
// (read once before the first, written once after the last).
__device__ __forceinline__ void dgdn_rule_t_body(const float* c, const float* z, const float* b, const float* a, float* out,
                                                 float* state, const float* cst, DGR p, unsigned int nt, unsigned int cs, unsigned int zs,
                                                 unsigned int bs, unsigned int as, unsigned int os) {
    __shared__ float qs[256], ks[256], red[1024], red2[32];
    unsigned int hv = blockIdx.x, tid = threadIdx.x;
    unsigned int hdk = p.hdk, hdv = p.hdv, np = hdk / 32;
    unsigned int hk = (p.flags & 1u) ? hv % p.nk : hv / (p.nv / p.nk);
    unsigned int part = tid / hdv, j = tid % hdv;
    float* S = state + (size_t)hv * hdk * hdv + part * 32 * hdv + j;
    float s[32];
    for (unsigned int d = 0; d < 32; d++) s[d] = S[d * hdv];
    for (size_t t = 0; t < nt; t++) {
        const float* ct = c + t * cs;
        float q = 0.f, k = 0.f;
        if (tid < hdk) {
            q = ct[hk * hdk + tid];
            k = ct[p.key_dim + hk * hdk + tid];
            qs[tid] = q;
            ks[tid] = k;
        }
        float qinv = 1.0f / sqrtf(dtg_sum(q * q, hdk, red2) + 1e-6f) * p.qscale;
        float kinv = 1.0f / sqrtf(dtg_sum(k * k, hdk, red2) + 1e-6f);
        float beta = 1.0f / (1.0f + expf(-b[t * bs + hv]));
        float ga = a[t * as + hv] + cst[p.nv + hv];
        float spl = ga > 20.f ? ga : logf(1.0f + expf(ga));
        float decay = expf(cst[hv] * spl);
        float kv = 0.f;
        for (unsigned int d = 0; d < 32; d++) {
            s[d] = s[d] * decay;
            kv += s[d] * (ks[part * 32 + d] * kinv);
        }
        red[part * hdv + j] = kv;
        __syncthreads();
        float kvm = 0.f;
        for (unsigned int i = 0; i < np; i++) kvm += red[i * hdv + j];
        float delta = (ct[2 * p.key_dim + hv * hdv + j] - kvm) * beta;
        float o = 0.f;
        for (unsigned int d = 0; d < 32; d++) {
            s[d] += (ks[part * 32 + d] * kinv) * delta;
            o += s[d] * (qs[part * 32 + d] * qinv);
        }
        __syncthreads();
        red[part * hdv + j] = o;
        __syncthreads();
        float ov = 0.f;
        if (tid < hdv)
            for (unsigned int i = 0; i < np; i++) ov += red[i * hdv + j];
        float r = rsqrtf(dtg_sum(ov * ov, hdv, red2) / (float)hdv + p.eps);
        if (tid < hdv) {
            float zz = z[t * zs + hv * hdv + j];
            out[t * os + hv * hdv + j] = ov * r * cst[2 * p.nv + j] * ((p.flags & 2u) ? dsig(zz) : zz / (1.0f + expf(-zz)));
        }
    }
    for (unsigned int d = 0; d < 32; d++) S[d * hdv] = s[d];
}
// Blocks of up to 512 threads (hdk / 32 * hdv; the registers a thread may take depend on it), or
// up to 1024.
extern "C" __global__ void __launch_bounds__(512) dgdn_rule_t(const float* c, const float* z, const float* b, const float* a, float* out,
                                                              float* state, const float* cst, DGR p, unsigned int nt, unsigned int cs,
                                                              unsigned int zs, unsigned int bs, unsigned int as, unsigned int os) {
    dgdn_rule_t_body(c, z, b, a, out, state, cst, p, nt, cs, zs, bs, as, os);
}
extern "C" __global__ void __launch_bounds__(1024) dgdn_rule_t1k(const float* c, const float* z, const float* b, const float* a, float* out,
                                                                 float* state, const float* cst, DGR p, unsigned int nt, unsigned int cs,
                                                                 unsigned int zs, unsigned int bs, unsigned int as, unsigned int os) {
    dgdn_rule_t_body(c, z, b, a, out, state, cst, p, nt, cs, zs, bs, as, os);
}

// ---- `dgdn_rule_t` in three launches, the same states bit for bit and the same outputs where
// the value head dimension is a power of two (`dgdn_rule_split_matches`; the kernels are built
// with fast math, and the output norm's mean over another dimension rounds apart in the last bit):
// what a token's update does not take from the token before it runs for every token at once,
// and the recurrence alone stays sequential, without a barrier per token.
//  - dgdn_qk_t: grid (nk, nt), hdk threads: the normed queries and keys of every token into
//    scratch rows (`ss` floats apart: nk * hdk queries, then as many keys).
//  - dgdn_bd_t: grid (nt), a thread per value head: beta and decay after them (nv each).
//  - dgdn_seq_HDK: grid (nv), hdv threads, thread j keeping column j of the head's state (HDK
//    values) in registers across the tokens; the sums over a column go in dgdn_rule's order (32
//    at a time, then the parts in turn). It leaves the raw outputs in `out`.
//  - dgdn_out_t: grid (nv, nt), hdv threads: the output norm and gate over `out` in place.
extern "C" __global__ void dgdn_qk_t(const float* c, float* sc, DGR p, unsigned int cs, unsigned int ss) {
    __shared__ float red2[32];
    unsigned int hk = blockIdx.x, tid = threadIdx.x, hdk = p.hdk;
    const float* ct = c + (size_t)blockIdx.y * cs;
    float* st = sc + (size_t)blockIdx.y * ss;
    float q = ct[hk * hdk + tid], k = ct[p.key_dim + hk * hdk + tid];
    float qinv = 1.0f / sqrtf(dtg_sum(q * q, hdk, red2) + 1e-6f) * p.qscale;
    float kinv = 1.0f / sqrtf(dtg_sum(k * k, hdk, red2) + 1e-6f);
    st[hk * hdk + tid] = q * qinv;
    st[p.key_dim + hk * hdk + tid] = k * kinv;
}
extern "C" __global__ void dgdn_bd_t(const float* b, const float* a, float* sc, const float* cst, DGR p, unsigned int bs, unsigned int as,
                                     unsigned int ss) {
    unsigned int hv = threadIdx.x;
    size_t t = blockIdx.x;
    if (hv >= p.nv) return;
    float beta = 1.0f / (1.0f + expf(-b[t * bs + hv]));
    float ga = a[t * as + hv] + cst[p.nv + hv];
    float spl = ga > 20.f ? ga : logf(1.0f + expf(ga));
    float decay = expf(cst[hv] * spl);
    float* st = sc + t * ss + 2 * p.key_dim;
    st[hv] = beta;
    st[p.nv + hv] = decay;
}
template <int HDK>
__device__ __forceinline__ void dgdn_seq_body(const float* c, const float* sc, float* out, float* state, DGR p, unsigned int nt,
                                              unsigned int cs, unsigned int ss, unsigned int os) {
    unsigned int hv = blockIdx.x, j = threadIdx.x, hdv = p.hdv;
    unsigned int hk = (p.flags & 1u) ? hv % p.nk : hv / (p.nv / p.nk);
    float* S = state + (size_t)hv * HDK * hdv + j;
    float s[HDK];
#pragma unroll
    for (int d = 0; d < HDK; d++) s[d] = S[(size_t)d * hdv];
    for (size_t t = 0; t < nt; t++) {
        const float* st = sc + t * ss;
        const float* qn = st + hk * HDK;
        const float* kn = st + p.key_dim + hk * HDK;
        float beta = st[2 * p.key_dim + hv], decay = st[2 * p.key_dim + p.nv + hv];
        float kvm = 0.f;
#pragma unroll
        for (int part = 0; part < HDK / 32; part++) {
            float kv = 0.f;
#pragma unroll
            for (int d = 0; d < 32; d++) {
                s[part * 32 + d] = s[part * 32 + d] * decay;
                kv = fmaf(s[part * 32 + d], kn[part * 32 + d], kv);
            }
            kvm += kv;
        }
        float delta = (c[t * cs + 2 * p.key_dim + hv * hdv + j] - kvm) * beta;
        float ov = 0.f;
#pragma unroll
        for (int part = 0; part < HDK / 32; part++) {
            float o = 0.f;
#pragma unroll
            for (int d = 0; d < 32; d++) {
                s[part * 32 + d] = fmaf(kn[part * 32 + d], delta, s[part * 32 + d]);
                o = fmaf(s[part * 32 + d], qn[part * 32 + d], o);
            }
            ov += o;
        }
        out[t * os + hv * hdv + j] = ov;
    }
#pragma unroll
    for (int d = 0; d < HDK; d++) S[(size_t)d * hdv] = s[d];
}
#define DGDN_SEQ(HDK) \
extern "C" __global__ void __launch_bounds__(256) dgdn_seq_##HDK(const float* c, const float* sc, float* out, float* state, DGR p, \
                                                                 unsigned int nt, unsigned int cs, unsigned int ss, unsigned int os) { \
    dgdn_seq_body<HDK>(c, sc, out, state, p, nt, cs, ss, os); }
DGDN_SEQ(32) DGDN_SEQ(64) DGDN_SEQ(128)
// `dgdn_seqw_HDK` (fast prefill plans): dgdn_seq with a warp per column of the state instead of
// a thread, lane l keeping the HDK / 32 values of key dimensions l, l + 32, ...; a column's sums
// are each lane's own values, then the lanes by shuffles, so a token takes ~50 instructions a
// thread and no barrier, and every SM has warps of it (grid (hdv / 4, nv), 128 threads). The
// sums go in another order than dgdn_rule's: its outputs and states differ in the last bits.
template <int HDK>
__device__ __forceinline__ void dgdn_seqw_body(const float* c, const float* sc, float* out, float* state, DGR p, unsigned int nt,
                                               unsigned int cs, unsigned int ss, unsigned int os) {
    constexpr int NP = HDK / 32;
    unsigned int hv = blockIdx.y, lane = threadIdx.x & 31, hdv = p.hdv;
    unsigned int j = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (j >= hdv) return;
    unsigned int hk = (p.flags & 1u) ? hv % p.nk : hv / (p.nv / p.nk);
    float* S = state + (size_t)hv * HDK * hdv + (size_t)lane * hdv + j;
    float s[NP];
#pragma unroll
    for (int i = 0; i < NP; i++) s[i] = S[(size_t)i * 32 * hdv];
    const float* qn = sc + hk * HDK + lane;
    const float* kn = qn + p.key_dim;
    const float* bd = sc + 2 * p.key_dim + hv;
    const float* v = c + 2 * p.key_dim + hv * hdv + j;
    float* o_ = out + hv * hdv + j;
    // A token's inputs (its key and query values, beta, decay, value) do not depend on the state:
    // the next token's are loaded while this one's sums run (the same arithmetic in the same
    // order, without a load's latency on the recurrence each token).
    float k[NP], q[NP], beta = 0.f, decay = 0.f, vt = 0.f;
    if (nt > 0) {
        beta = bd[0];
        decay = bd[p.nv];
        vt = v[0];
#pragma unroll
        for (int i = 0; i < NP; i++) {
            k[i] = kn[i * 32];
            q[i] = qn[i * 32];
        }
    }
    for (size_t t = 0; t < nt; t++) {
        float k2[NP], q2[NP], beta2 = 0.f, decay2 = 0.f, v2 = 0.f;
        if (t + 1 < nt) {
            size_t u = t + 1;
            beta2 = bd[u * ss];
            decay2 = bd[u * ss + p.nv];
            v2 = v[u * cs];
#pragma unroll
            for (int i = 0; i < NP; i++) {
                k2[i] = kn[u * ss + i * 32];
                q2[i] = qn[u * ss + i * 32];
            }
        }
        float kv = 0.f;
#pragma unroll
        for (int i = 0; i < NP; i++) {
            s[i] = s[i] * decay;
            kv = fmaf(s[i], k[i], kv);
        }
        float delta = (vt - warp_sum(kv)) * beta;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < NP; i++) {
            s[i] = fmaf(k[i], delta, s[i]);
            o = fmaf(s[i], q[i], o);
        }
        o = warp_sum(o);
        if (lane == 0) o_[t * os] = o;
#pragma unroll
        for (int i = 0; i < NP; i++) {
            k[i] = k2[i];
            q[i] = q2[i];
        }
        beta = beta2;
        decay = decay2;
        vt = v2;
    }
#pragma unroll
    for (int i = 0; i < NP; i++) S[(size_t)i * 32 * hdv] = s[i];
}
#define DGDN_SEQW(HDK) \
extern "C" __global__ void __launch_bounds__(128) dgdn_seqw_##HDK(const float* c, const float* sc, float* out, float* state, DGR p, \
                                                                  unsigned int nt, unsigned int cs, unsigned int ss, unsigned int os) { \
    dgdn_seqw_body<HDK>(c, sc, out, state, p, nt, cs, ss, os); }
DGDN_SEQW(32) DGDN_SEQW(64) DGDN_SEQW(128)
// `dgdn_seqb`: dgdn_seq with a block per value head and the head's state spread over hdk / 32 *
// hdv threads (thread (part, j) keeps 32 values of column j in registers), as `dgdn_rule_t`
// holds it: three barriers a token, the token's normed query and key in shared memory, the next
// token's rows prefetched. The sums go in dgdn_seq's order (its states and outputs bit for bit).
// Grid (nv), hdk / 32 * hdv threads (up to 512). With many value heads on few SMs it is the
// fastest of the three (a DGX Spark's 48: `CudaPlan`'s choice, docs/platforms.md).
__device__ __forceinline__ void dgdn_prefetch(const void* p) { asm volatile("prefetch.global.L1 [%0];" ::"l"(p)); }
__device__ __forceinline__ void dgdn_seqb_body(const float* c, const float* sc, float* out, float* state, DGR p,
                                               unsigned int nt, unsigned int cs, unsigned int ss, unsigned int os) {
    __shared__ float qs[256], ks[256], red[512], redo[512];
    unsigned int hv = blockIdx.x, tid = threadIdx.x;
    unsigned int hdk = p.hdk, hdv = p.hdv, np = hdk / 32;
    unsigned int hk = (p.flags & 1u) ? hv % p.nk : hv / (p.nv / p.nk);
    unsigned int part = tid / hdv, j = tid % hdv;
    float* S = state + (size_t)hv * hdk * hdv + (size_t)part * 32 * hdv + j;
    float s[32];
#pragma unroll
    for (int d = 0; d < 32; d++) s[d] = S[(size_t)d * hdv];
    for (size_t t = 0; t < nt; t++) {
        const float* st = sc + t * ss;
        const float* ct = c + t * cs;
        float beta = st[2 * p.key_dim + hv], decay = st[2 * p.key_dim + p.nv + hv];
        if (tid < hdk) {
            qs[tid] = st[hk * hdk + tid];
            ks[tid] = st[p.key_dim + hk * hdk + tid];
        }
        float vt = ct[2 * p.key_dim + hv * hdv + j];
        if (t + 1 < nt && (tid & 15) == 0) {
            if (tid < hdk) {
                dgdn_prefetch(st + ss + hk * hdk + tid);
                dgdn_prefetch(st + ss + p.key_dim + hk * hdk + tid);
            }
            if (tid < hdv) dgdn_prefetch(ct + cs + 2 * p.key_dim + hv * hdv + tid);
        }
        __syncthreads();
        float kv = 0.f;
#pragma unroll
        for (int d = 0; d < 32; d++) {
            s[d] = s[d] * decay;
            kv = fmaf(s[d], ks[part * 32 + d], kv);
        }
        red[part * hdv + j] = kv;
        __syncthreads();
        float kvm = 0.f;
        for (unsigned int i = 0; i < np; i++) kvm += red[i * hdv + j];
        float delta = (vt - kvm) * beta;
        float o = 0.f;
#pragma unroll
        for (int d = 0; d < 32; d++) {
            s[d] = fmaf(ks[part * 32 + d], delta, s[d]);
            o = fmaf(s[d], qs[part * 32 + d], o);
        }
        redo[part * hdv + j] = o;
        __syncthreads();
        if (tid < hdv) {
            float ov = 0.f;
            for (unsigned int i = 0; i < np; i++) ov += redo[i * hdv + j];
            out[t * os + hv * hdv + j] = ov;
        }
    }
#pragma unroll
    for (int d = 0; d < 32; d++) S[(size_t)d * hdv] = s[d];
}
extern "C" __global__ void __launch_bounds__(512) dgdn_seqb(const float* c, const float* sc, float* out, float* state, DGR p,
                                                            unsigned int nt, unsigned int cs, unsigned int ss, unsigned int os) {
    dgdn_seqb_body(c, sc, out, state, p, nt, cs, ss, os);
}
// Qwen4 and the larger Qwen3.5 models have 128 x 128 states. Known strides and four
// partial sums let the compiler unroll both reductions in the loop over tokens.
extern "C" __global__ void __launch_bounds__(512) dgdn_seqb_128(const float* c, const float* sc, float* out, float* state, DGR p,
                                                                unsigned int nt, unsigned int cs, unsigned int ss, unsigned int os) {
    p.hdk = p.hdv = 128;
    dgdn_seqb_body(c, sc, out, state, p, nt, cs, ss, os);
}
// On GB10, four blocks of 32 state columns per head. Each warp takes
// the same 32 key dimensions as a part of dgdn_seqb_128. Each lane reads
// its q and k entries two tokens ahead and shares them within the warp.
// The two reductions still sum the four parts in order.
extern "C" __global__ void __launch_bounds__(128)
    dgdn_seqb_128x32(const float* c, const float* sc, float* out, float* state, DGR p, unsigned int nt, unsigned int cs, unsigned int ss,
                     unsigned int os) {
    if (!nt) return;
    __shared__ float qs[128], ks[128], red[128], redo[128];
    unsigned int hv = blockIdx.x, tid = threadIdx.x, lane = tid & 31, part = tid >> 5;
    unsigned int hk = (p.flags & 1u) ? hv % p.nk : hv / (p.nv / p.nk);
    unsigned int j = blockIdx.y * 32 + lane;
    float* S = state + (size_t)hv * 128 * 128 + part * 32 * 128 + j;
    float s[32];
#pragma unroll
    for (int d = 0; d < 32; d++) s[d] = S[d * 128];
    const float* q = sc + hk * 128 + tid;
    const float* k = q + p.key_dim;
    const float* bd = sc + 2 * p.key_dim + hv;
    const float* v = c + 2 * p.key_dim + hv * 128 + j;
    float qt[2], kt[2], bt[2], dt[2], vt[2];
#pragma unroll
    for (unsigned int i = 0; i < 2; i++) {
        size_t t = min(i, nt - 1);
        qt[i] = q[t * ss];
        kt[i] = k[t * ss];
        bt[i] = bd[t * ss];
        dt[i] = bd[t * ss + p.nv];
        vt[i] = v[t * cs];
    }
    for (size_t t = 0; t < nt; t++) {
        qs[tid] = qt[0];
        ks[tid] = kt[0];
        float beta = bt[0], decay = dt[0], value = vt[0];
        qt[0] = qt[1]; kt[0] = kt[1]; bt[0] = bt[1]; dt[0] = dt[1]; vt[0] = vt[1];
        if (t + 2 < nt) {
            size_t next = (t + 2) * ss;
            qt[1] = q[next];
            kt[1] = k[next];
            bt[1] = bd[next];
            dt[1] = bd[next + p.nv];
            vt[1] = v[(t + 2) * cs];
        }
        __syncwarp();
        float kv = 0.f;
#pragma unroll
        for (int d = 0; d < 32; d++) {
            s[d] *= decay;
            kv = fmaf(s[d], ks[part * 32 + d], kv);
        }
        red[tid] = kv;
        __syncthreads();
        float kvm = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) kvm += red[i * 32 + lane];
        float delta = (value - kvm) * beta;
        float o = 0.f;
#pragma unroll
        for (int d = 0; d < 32; d++) {
            s[d] = fmaf(ks[part * 32 + d], delta, s[d]);
            o = fmaf(s[d], qs[part * 32 + d], o);
        }
        redo[tid] = o;
        __syncthreads();
        if (part == 0) {
            float ov = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) ov += redo[i * 32 + lane];
            out[t * os + hv * 128 + j] = ov;
        }
    }
#pragma unroll
    for (int d = 0; d < 32; d++) S[d * 128] = s[d];
}
// ---- The gated delta rule in chunks of GDN_C tokens (fast prefill plans; flash-linear-attention's
// WY / UT form). With S the head's state (hdk x hdv) before a chunk, a_t a token's decay, G_t the
// sum of log a over the chunk up to t, g_t = exp(G_t), the rule's token-by-token update
//   S_t = a_t S_(t-1) + k_t d_t^T,  d_t = beta_t (v_t - a_t S_(t-1)^T k_t),  o_t = S_t^T q_t
// unrolled over the chunk is
//   (I + A) D = beta V - diag(beta g) K S,  A[t][i] = beta_t exp(G_t - G_i) k_t . k_i (i < t)
//   so D = U - W S with U = T V, W = T diag(g) K, T = (I + A)^-1 diag(beta),
//   O = diag(g) Q S + P D,  P[t][i] = exp(G_t - G_i) q_t . k_i (i <= t),
//   S' = g_last S + (diag(exp(G_last - G)) K)^T D.
// Only the last form runs in order (a chunk after the other), as matrix products; the sums go in
// another order than the token-by-token kernels': the fast plans' outputs to rounding (the exact
// plans keep `dgdn_seq_HDK`). Every exponent is of a difference G_t - G_i with i <= t (at most 1).
//  - dgdn_ca_HDK: grid (chunks, nv), 256 threads: A and P from the chunk's normed keys and
//    queries, then T's rows by forward substitution, a thread per column of W (hdk) and U (hdv),
//    the column in registers. W, P and G go to the scratch after the token's other floats
//    (`gdn_chunk_floats` in cuda_decode.rs), U to `out`, where the outputs go after.
//  - dgdn_cb_HDK_JW: grid (hdv / JW, nv), 8 JW threads, a block per JW columns of a head's
//    state, which it keeps in shared memory through the chunks: D = U - W S and Q S in one pass
//    over S, then O = g Q S + P D into `out` and the state update.
#define GDN_C 32
__device__ __forceinline__ unsigned int gdn_wbase(DGR p) { return (2 * p.key_dim + 2 * p.nv + 3) & ~3u; }
template <int HDK>
__device__ __forceinline__ void dgdn_ca_body(const float* c, const float* a, float* sc, float* out, const float* cst, DGR p, unsigned int nt,
                                             unsigned int cs, unsigned int as, unsigned int ss, unsigned int os) {
    __shared__ float ks[GDN_C][HDK + 1], qs[GDN_C][HDK + 1], am[GDN_C][GDN_C + 1], gs[GDN_C], bs[GDN_C];
    unsigned int ch = blockIdx.x, hv = blockIdx.y, tid = threadIdx.x, hdv = p.hdv;
    unsigned int t0 = ch * GDN_C, n = min((unsigned int)GDN_C, nt - t0);
    unsigned int hk = (p.flags & 1u) ? hv % p.nk : hv / (p.nv / p.nk);
    unsigned int wb = gdn_wbase(p), pb = wb + p.nv * HDK, gb = pb + p.nv * GDN_C;
    for (unsigned int e = tid; e < GDN_C * HDK; e += blockDim.x) {
        unsigned int t = e / HDK, d = e % HDK;
        float kv = 0.f, qv = 0.f;
        if (t < n) {
            const float* st = sc + (size_t)(t0 + t) * ss;
            qv = st[hk * HDK + d];
            kv = st[p.key_dim + hk * HDK + d];
        }
        ks[t][d] = kv;
        qs[t][d] = qv;
    }
    if (tid < GDN_C) {
        float g = 0.f, beta = 0.f;
        if (tid < n) {
            size_t t = t0 + tid;
            beta = sc[t * ss + 2 * p.key_dim + hv];
            // dgdn_bd_t's decay before its exponential.
            float ga = a[t * as + hv] + cst[p.nv + hv];
            float spl = ga > 20.f ? ga : logf(1.0f + expf(ga));
            g = cst[hv] * spl;
        }
        gs[tid] = g;
        bs[tid] = beta;
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.f;
        for (int i = 0; i < GDN_C; i++) {
            acc += gs[i];
            gs[i] = acc;
        }
    }
    __syncthreads();
    if (tid < n) sc[(size_t)(t0 + tid) * ss + gb + hv] = gs[tid];
    // k_t . k_i and q_t . k_i for t in {t0, t0 + 16}, i in {i0, i0 + 16} (256 threads).
    for (unsigned int e = tid; e < GDN_C * GDN_C / 4; e += blockDim.x) {
        unsigned int t0_ = e / (GDN_C / 2), i0 = e % (GDN_C / 2);
        float kk[2][2] = {{0.f, 0.f}, {0.f, 0.f}}, qk[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll 4
        for (int d = 0; d < HDK; d++) {
            float ka = ks[t0_][d], kb = ks[t0_ + GDN_C / 2][d], qa = qs[t0_][d], qb = qs[t0_ + GDN_C / 2][d];
            float ki = ks[i0][d], kj = ks[i0 + GDN_C / 2][d];
            kk[0][0] = fmaf(ka, ki, kk[0][0]);
            kk[0][1] = fmaf(ka, kj, kk[0][1]);
            kk[1][0] = fmaf(kb, ki, kk[1][0]);
            kk[1][1] = fmaf(kb, kj, kk[1][1]);
            qk[0][0] = fmaf(qa, ki, qk[0][0]);
            qk[0][1] = fmaf(qa, kj, qk[0][1]);
            qk[1][0] = fmaf(qb, ki, qk[1][0]);
            qk[1][1] = fmaf(qb, kj, qk[1][1]);
        }
#pragma unroll
        for (int x = 0; x < 2; x++)
#pragma unroll
            for (int y = 0; y < 2; y++) {
                unsigned int t = t0_ + x * (GDN_C / 2), i = i0 + y * (GDN_C / 2);
                float f = i <= t ? expf(gs[t] - gs[i]) : 0.f;
                am[t][i] = i < t ? bs[t] * f * kk[x][y] : 0.f;
                if (t < n) sc[(size_t)(t0 + t) * ss + pb + hv * GDN_C + i] = f * qk[x][y];
            }
    }
    __syncthreads();
    // T's rows by forward substitution, a column of W or U a thread: x_t = r_t - sum_(i < t)
    // A[t][i] x_i, the sum in four parts (i modulo 4) so that a row is not one chain of t FMAs.
    for (unsigned int col = tid; col < HDK + hdv; col += blockDim.x) {
        bool w = col < HDK;
        float x[GDN_C];
#pragma unroll
        for (int t = 0; t < GDN_C; t++) {
            float r = 0.f;
            if (w)
                r = bs[t] * expf(gs[t]) * ks[t][col];
            else if (t < n)
                r = bs[t] * c[(size_t)(t0 + t) * cs + 2 * p.key_dim + hv * hdv + (col - HDK)];
            float r4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < t; i++) r4[i & 3] = fmaf(am[t][i], x[i], r4[i & 3]);
            x[t] = r - ((r4[0] + r4[1]) + (r4[2] + r4[3]));
        }
        if (w) {
#pragma unroll
            for (int t = 0; t < GDN_C; t++)
                if (t < n) sc[(size_t)(t0 + t) * ss + wb + hv * HDK + col] = x[t];
        } else {
#pragma unroll
            for (int t = 0; t < GDN_C; t++)
                if (t < n) out[(size_t)(t0 + t) * os + hv * hdv + (col - HDK)] = x[t];
        }
    }
}
#define DGDN_CA(HDK) \
extern "C" __global__ void __launch_bounds__(256, 2) dgdn_ca_##HDK(const float* c, const float* a, float* sc, float* out, const float* cst, DGR p, \
                                                                unsigned int nt, unsigned int cs, unsigned int as, unsigned int ss, unsigned int os) { \
    dgdn_ca_body<HDK>(c, a, sc, out, cst, p, nt, cs, as, ss, os); }
DGDN_CA(32) DGDN_CA(64) DGDN_CA(128)

// Dynamic shared memory of dgdn_cb_HDK_JW: `gdn_cb_shmem` in cuda_decode.rs.
// Threads: 8 JW, as 16 groups of rows by JW / 2 pairs of columns; each thread takes rows
// rg and rg + 16 of D and of Q S, and rows rg HDK / 16 .. of the state, at columns 2 cj and
// 2 cj + 1. The next chunk's rows come into registers while a chunk's products run.
template <int HDK, int JW>
__device__ __forceinline__ void dgdn_cb_body(const float* sc, float* out, float* state, DGR p, unsigned int nt, unsigned int ss, unsigned int os) {
    constexpr int LD = HDK + 4, NT = 8 * JW, RG = 16, E = HDK / RG;
    constexpr int N4 = GDN_C * HDK / 4;          // float4s of a chunk's W (or Q, or K)
    constexpr int PF = (3 * N4 + NT - 1) / NT;   // of W, Q and K a thread
    constexpr int PP = (GDN_C * GDN_C + NT - 1) / NT, PU = GDN_C * JW / NT;
    extern __shared__ __align__(16) float cb_sm[];
    float* Ss = cb_sm;                    // [HDK][JW]
    float* WQ = Ss + HDK * JW;            // [2 GDN_C][LD]: W's rows, then Q's
    float* Kc = WQ + 2 * GDN_C * LD;      // [GDN_C][LD]
    float* D = Kc + GDN_C * LD;           // [GDN_C][JW]: U, then D
    float* Pm = D + GDN_C * JW;           // [GDN_C][GDN_C + 1]
    float* Gc = Pm + GDN_C * (GDN_C + 1); // [GDN_C]: exp(G_t)
    float* Fc = Gc + GDN_C;               // [GDN_C]: exp(G_last - G_t)
    unsigned int hv = blockIdx.y, j0 = blockIdx.x * JW, tid = threadIdx.x, hdv = p.hdv;
    unsigned int hk = (p.flags & 1u) ? hv % p.nk : hv / (p.nv / p.nk);
    unsigned int wb = gdn_wbase(p), pb = wb + p.nv * HDK, gb = pb + p.nv * GDN_C;
    unsigned int cj = 2 * (tid % (JW / 2)), rg = tid / (JW / 2);
    bool j0ok = j0 + cj < hdv, j1ok = j0 + cj + 1 < hdv;
    float* S = state + (size_t)hv * HDK * hdv + j0;
    for (unsigned int e = tid; e < HDK * JW; e += NT) {
        unsigned int d = e / JW, j = e % JW;
        Ss[e] = j0 + j < hdv ? S[(size_t)d * hdv + j] : 0.f;
    }
    float4 rw[PF];
    float rp[PP], ru[PU], rg_ = 0.f, rf = 0.f;
    auto fetch = [&](unsigned int t0) {
        unsigned int n = min((unsigned int)GDN_C, nt - t0);
#pragma unroll
        for (int k = 0; k < PF; k++) {
            unsigned int e = tid + NT * k, which = e / N4, r = e % N4, t = r / (HDK / 4), d = 4 * (r % (HDK / 4));
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (e < 3 * N4 && t < n) {
                const float* st = sc + (size_t)(t0 + t) * ss;
                v = *(const float4*)(st + (which == 0 ? wb + hv * HDK : which == 1 ? hk * HDK : p.key_dim + hk * HDK) + d);
            }
            rw[k] = v;
        }
#pragma unroll
        for (int k = 0; k < PP; k++) {
            unsigned int e = tid + NT * k, t = e / GDN_C, i = e % GDN_C;
            rp[k] = e < GDN_C * GDN_C && t < n && i <= t ? sc[(size_t)(t0 + t) * ss + pb + hv * GDN_C + i] : 0.f;
        }
#pragma unroll
        for (int k = 0; k < PU; k++) {
            unsigned int e = tid + NT * k, t = e / JW, j = e % JW;
            ru[k] = t < n && j0 + j < hdv ? out[(size_t)(t0 + t) * os + hv * hdv + j0 + j] : 0.f;
        }
        if (tid < GDN_C) {
            float g = tid < n ? sc[(size_t)(t0 + tid) * ss + gb + hv] : 0.f;
            float gl = sc[(size_t)(t0 + n - 1) * ss + gb + hv];
            rg_ = expf(g);
            rf = tid < n ? expf(gl - g) : 0.f;
        }
    };
    if (nt > 0) fetch(0);
    for (unsigned int t0 = 0; t0 < nt; t0 += GDN_C) {
        unsigned int n = min((unsigned int)GDN_C, nt - t0);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < PF; k++) {
            unsigned int e = tid + NT * k, which = e / N4, r = e % N4, t = r / (HDK / 4), d = 4 * (r % (HDK / 4));
            if (e < 3 * N4) *(float4*)((which == 2 ? Kc : WQ + which * GDN_C * LD) + t * LD + d) = rw[k];
        }
#pragma unroll
        for (int k = 0; k < PP; k++) {
            unsigned int e = tid + NT * k;
            if (e < GDN_C * GDN_C) Pm[(e / GDN_C) * (GDN_C + 1) + e % GDN_C] = rp[k];
        }
#pragma unroll
        for (int k = 0; k < PU; k++) D[tid + NT * k] = ru[k];
        if (tid < GDN_C) {
            Gc[tid] = rg_;
            Fc[tid] = rf;
        }
        __syncthreads();
        if (t0 + GDN_C < nt) fetch(t0 + GDN_C);
        // D = U - W S and Q S at rows rg, rg + 16, columns cj, cj + 1.
        float aw[2][2] = {{0.f, 0.f}, {0.f, 0.f}}, aq[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll 4
        for (int d = 0; d < HDK; d += 4) {
            float2 s[4];
#pragma unroll
            for (int u = 0; u < 4; u++) s[u] = *(const float2*)(Ss + (d + u) * JW + cj);
#pragma unroll
            for (int r = 0; r < 2; r++) {
                float4 w = *(const float4*)(WQ + (rg + RG * r) * LD + d);
                float4 q = *(const float4*)(WQ + (GDN_C + rg + RG * r) * LD + d);
                aw[r][0] = fmaf(w.w, s[3].x, fmaf(w.z, s[2].x, fmaf(w.y, s[1].x, fmaf(w.x, s[0].x, aw[r][0]))));
                aw[r][1] = fmaf(w.w, s[3].y, fmaf(w.z, s[2].y, fmaf(w.y, s[1].y, fmaf(w.x, s[0].y, aw[r][1]))));
                aq[r][0] = fmaf(q.w, s[3].x, fmaf(q.z, s[2].x, fmaf(q.y, s[1].x, fmaf(q.x, s[0].x, aq[r][0]))));
                aq[r][1] = fmaf(q.w, s[3].y, fmaf(q.z, s[2].y, fmaf(q.y, s[1].y, fmaf(q.x, s[0].y, aq[r][1]))));
            }
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            unsigned int t = rg + RG * r;
            float2 u = *(const float2*)(D + t * JW + cj);
            *(float2*)(D + t * JW + cj) = make_float2(u.x - aw[r][0], u.y - aw[r][1]);
        }
        __syncthreads();
        // O = g Q S + P D.
#pragma unroll
        for (int r = 0; r < 2; r++) {
            unsigned int t = rg + RG * r;
            float g = Gc[t], o0 = aq[r][0] * g, o1 = aq[r][1] * g;
            for (unsigned int i = 0; i <= t; i++) {
                float pv = Pm[t * (GDN_C + 1) + i];
                float2 dv = *(const float2*)(D + i * JW + cj);
                o0 = fmaf(pv, dv.x, o0);
                o1 = fmaf(pv, dv.y, o1);
            }
            if (t < n) {
                float* o = out + (size_t)(t0 + t) * os + hv * hdv + j0 + cj;
                if (j0ok) o[0] = o0;
                if (j1ok) o[1] = o1;
            }
        }
        // S' = g_last S + K^T diag(exp(G_last - G)) D at rows rg E .. rg E + E - 1.
        float gl = Gc[n - 1];
        float2 sn[E];
#pragma unroll
        for (int e = 0; e < E; e++) {
            float2 v = *(const float2*)(Ss + (rg * E + e) * JW + cj);
            sn[e] = make_float2(v.x * gl, v.y * gl);
        }
        for (unsigned int i = 0; i < n; i++) {
            float f = Fc[i];
            float2 dv = *(const float2*)(D + i * JW + cj);
            dv.x *= f;
            dv.y *= f;
#pragma unroll
            for (int e = 0; e < E; e += 4) {
                float4 k = *(const float4*)(Kc + i * LD + rg * E + e);
                sn[e].x = fmaf(k.x, dv.x, sn[e].x);
                sn[e].y = fmaf(k.x, dv.y, sn[e].y);
                sn[e + 1].x = fmaf(k.y, dv.x, sn[e + 1].x);
                sn[e + 1].y = fmaf(k.y, dv.y, sn[e + 1].y);
                sn[e + 2].x = fmaf(k.z, dv.x, sn[e + 2].x);
                sn[e + 2].y = fmaf(k.z, dv.y, sn[e + 2].y);
                sn[e + 3].x = fmaf(k.w, dv.x, sn[e + 3].x);
                sn[e + 3].y = fmaf(k.w, dv.y, sn[e + 3].y);
            }
        }
        // (Every thread read S before the barrier above; each writes only its own entries.)
#pragma unroll
        for (int e = 0; e < E; e++) *(float2*)(Ss + (rg * E + e) * JW + cj) = sn[e];
    }
    __syncthreads();
    for (unsigned int e = tid; e < HDK * JW; e += NT) {
        unsigned int d = e / JW, j = e % JW;
        if (j0 + j < hdv) S[(size_t)d * hdv + j] = Ss[e];
    }
}
#define DGDN_CB(HDK, JW) \
extern "C" __global__ void __launch_bounds__(8 * JW) dgdn_cb_##HDK##_##JW(const float* sc, float* out, float* state, DGR p, unsigned int nt, \
                                                                          unsigned int ss, unsigned int os) { \
    dgdn_cb_body<HDK, JW>(sc, out, state, p, nt, ss, os); }
DGDN_CB(32, 16) DGDN_CB(32, 32) DGDN_CB(32, 64) DGDN_CB(64, 16) DGDN_CB(64, 32) DGDN_CB(64, 64) DGDN_CB(128, 16) DGDN_CB(128, 32) DGDN_CB(128, 64)
extern "C" __global__ void dgdn_out_t(const float* z, float* out, const float* cst, DGR p, unsigned int zs, unsigned int os) {
    __shared__ float red2[32];
    unsigned int hv = blockIdx.x, j = threadIdx.x, hdv = p.hdv;
    size_t t = blockIdx.y;
    float ov = out[t * os + hv * hdv + j];
    float r = rsqrtf(dtg_sum(ov * ov, hdv, red2) / (float)hdv + p.eps);
    float zz = z[t * zs + hv * hdv + j];
    out[t * os + hv * hdv + j] = ov * r * cst[2 * p.nv + j] * ((p.flags & 2u) ? dsig(zz) : zz / (1.0f + expf(-zz)));
}

// The fast prefill GEMM's input (`gemmh_K`): the step's rows (n floats each, xs apart; grid
// (blocks, tokens)) as f16 rows of n, with dguard_t's check (f16 holds up to 65504; the same
// bound as the split GEMM keeps the declined steps alike).
// `sc` and `top_out`: see `dh_in`; the GEMM multiplies its outputs by 1 / sc.
extern "C" __global__ void dhalf_t(const float* x, unsigned int n, unsigned int xs, unsigned short* xh, unsigned int* flag, float sc,
                                   unsigned int* top_out) {
    const float* r = x + (size_t)blockIdx.y * xs;
    unsigned int* o = (unsigned int*)(xh + (size_t)blockIdx.y * n);
    unsigned int top = 0u;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; 2 * i < n; i += gridDim.x * blockDim.x) {
        float a = r[2 * i] * sc, b = r[2 * i + 1] * sc;
        top = max(top, max(__float_as_uint(a) & 0x7fffffffu, __float_as_uint(b) & 0x7fffffffu));
        unsigned int h;
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h) : "f"(dh_in(a, 1.f)), "f"(dh_in(b, 1.f)));
        o[i] = h;
    }
    dh_flag(top, flag, top_out);
}

// ---- The routed experts of a prefill step grouped by expert (`COp::GExperts` in prefill plans,
// the GEMMs `gemmhx_K`). One block of 1024 threads: the entries (token t's slot s is t k + s, of
// the t tokens' choices in `sel`, rows `ss` floats apart) counted per expert, listed by expert in
// `list` (in any order within an expert: each entry's sums are its own), and the tiles of at most
// `bm` entries of one expert written to `tiles` (their count, then expert, first entry, entries).
// The experts in pieces of `per` (a split's card plan, whose slots hold a piece's weights at a
// time): piece p's tiles at `tiles + p * stride`, each list as above (one piece: `per` n_exp).
extern "C" __global__ void __launch_bounds__(1024) dmoe_group(const float* sel, unsigned int ss, unsigned int t, unsigned int k,
                                                              unsigned int n_exp, unsigned int bm, unsigned int* list,
                                                              unsigned int* tiles, unsigned int per, unsigned int stride) {
    __shared__ unsigned int cnt[1025], at[1025];
    unsigned int n = t * k;
    for (unsigned int e = threadIdx.x; e < n_exp; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (unsigned int i = threadIdx.x; i < n; i += blockDim.x) {
        unsigned int e = __float_as_uint(sel[(size_t)(i / k) * ss + i % k]);
        atomicAdd(&cnt[min(e, n_exp - 1)], 1u);
    }
    __syncthreads();
    // One warp scans the counts of entries and tiles per expert.
    // at[e] and cnt[e] become the first entry and tile of expert e,
    // with sentinels at n_exp for the last expert and piece.
    if (threadIdx.x < 32) {
        unsigned int lane = threadIdx.x, entries = 0, nt = 0;
        for (unsigned int base = 0; base < n_exp; base += 32) {
            unsigned int e = base + lane;
            unsigned int count = e < n_exp ? cnt[e] : 0;
            unsigned int blocks = (count + bm - 1) / bm;
            unsigned int x = count, y = blocks;
#pragma unroll
            for (unsigned int d = 1; d < 32; d *= 2) {
                unsigned int a = __shfl_up_sync(0xffffffffu, x, d);
                unsigned int b = __shfl_up_sync(0xffffffffu, y, d);
                if (lane >= d) x += a, y += b;
            }
            if (e < n_exp) {
                at[e] = entries + x - count;
                cnt[e] = nt + y - blocks;
            }
            entries += __shfl_sync(0xffffffffu, x, 31);
            nt += __shfl_sync(0xffffffffu, y, 31);
        }
        if (lane == 0) {
            at[n_exp] = entries;
            cnt[n_exp] = nt;
        }
    }
    __syncthreads();
    // One thread per expert. Tile indices are local to each piece.
    if (threadIdx.x < n_exp) {
        unsigned int e = threadIdx.x, p = e / per, first = p * per;
        unsigned int* tp = tiles + (size_t)p * stride;
        if (e == first) tp[0] = cnt[min(first + per, n_exp)] - cnt[first];
        unsigned int i = cnt[e] - cnt[first];
        for (unsigned int b = at[e]; b < at[e + 1]; b += bm) {
            tp[1 + 3 * i] = e;
            tp[2 + 3 * i] = b;
            tp[3 + 3 * i] = min(bm, at[e + 1] - b);
            i++;
        }
    }
    __syncthreads();
    for (unsigned int i = threadIdx.x; i < n; i += blockDim.x) {
        unsigned int e = __float_as_uint(sel[(size_t)(i / k) * ss + i % k]);
        list[atomicAdd(&at[min(e, n_exp - 1)], 1u)] = i;
    }
}
// act = act(gate) * up of every entry's raw pair (`raw`: rows of 2 n, the gate then the up), as
// f16 rows of n for the down GEMM, times the op's input scale `sc` (as `dglu_th`'s: clamped to
// f16's range, *flag and the largest value past it at `top_out`), and the f32 rows at `actf`
// when not null. Grid (blocks of n, entries).
extern "C" __global__ void dmoe_glu(const float* raw, unsigned short* acth, float* actf, unsigned int n, unsigned int gelu,
                                    unsigned int* flag, float sc, unsigned int* top_out) {
    size_t e = blockIdx.y;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = raw[e * 2 * n + i], r = fmaxf(g, 0.f);
    // (gelu 3: relu(gate)^2, the up half of the row not written.)
    float a = gelu == 3 ? r * r : (gelu ? dgelu(g) : g / (1.0f + expf(-g))) * raw[e * 2 * n + n + i];
    if (actf) actf[e * n + i] = a;
    unsigned short hv;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hv) : "f"(dh_in(a, sc)));
    acth[e * n + i] = hv;
    dh_flag(__float_as_uint(a * sc) & 0x7fffffffu, flag, top_out);
}
// `dmoe_glu` for the exact and int8 paths. Keep the f32 rows for
// multi-plane rounding or LoRA. With one plane also produce the int8
// rows here, skipping the separate dq8_t pass. n is a multiple of 32.
extern "C" __global__ void dmoe_glu_f(const float* raw, float* actf, unsigned int n, unsigned int gelu, unsigned char* q, float2* d,
                                      unsigned int* flag) {
    size_t e = blockIdx.y;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = raw[e * 2 * n + i], r = fmaxf(g, 0.f);
    float a = gelu == 3 ? r * r : (gelu ? dgelu(g) : g / (1.0f + expf(-g))) * raw[e * 2 * n + n + i];
    if (actf) actf[e * n + i] = a;
    if (q) dq8_checked(a, e * n + i, q, d, flag);
}
// y[t] (+)= inv sum_s weight_s d[t k + s] (the down GEMM's rows of h, slots in order; `inv` undoes
// the activations' scale); grid (blocks of h, tokens), y rows `ys` floats apart.
extern "C" __global__ void dmoe_comb(const float* d, const float* sel, float* y, unsigned int h, unsigned int k, unsigned int add,
                                     unsigned int ss, unsigned int ys, float inv) {
    size_t t = blockIdx.y;
    unsigned int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= h) return;
    const float* st = sel + t * ss;
    float acc = 0.f;
    for (unsigned int s = 0; s < k; s++) acc += st[k + s] * d[(t * k + s) * h + o];
    acc *= inv;
    float* out = y + t * ys + o;
    *out = add ? *out + acc : acc;
}

// ---- The GEMMs of a prefill plan take their inputs as pairs of f16 halves: sets *flag when a
// value of the step's rows (n floats each, xs apart; grid (blocks, tokens)) is 32768 or more in
// magnitude or not finite, and the host then declines the step (the CPU path runs it).
extern "C" __global__ void dguard_t(const float* x, unsigned int n, unsigned int xs, unsigned int* flag) {
    const float* r = x + (size_t)blockIdx.y * xs;
    unsigned int top = 0u;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        top = max(top, __float_as_uint(r[i]) & 0x7fffffffu);
    if (top >= 0x47000000u) *flag = 1u;
}

#endif
#if ATTN_WIDTH
// ---- Prefill attention on the tensor cores (`dfattn_D`, prefill plans' fast path): the step's
// queries (tokens j at positions sp[4 j], consecutive) attend causally over a cache (rows of
// nkv * D floats, keys at their positions; the last `window` only, if set). A 128-thread block
// takes 64 queries of one head, a warp 16 of them; key tiles of 64 (32 at head dimension 256,
// 16 at 512: the tiles' shared memory) go to shared memory as f16 (keys and values), the scores Q K^T and the products P V are f16 MMAs with f32 sums, and the
// softmax runs online in f32 (scores scaled by p.scale before the queries are rounded to f16).
// Out of the step's t tokens, query rows past t are skipped. `gate`: out *= sigmoid(gate[h
// g_stride + i]) as in dattn. Rows of q / out / gate are qs / os / gs floats apart.
__device__ __forceinline__ unsigned int fa_pack(float a, float b) {
    unsigned int r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ void fa_mma(float* c, const unsigned int* a, const unsigned int* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void fa_ldsm4(unsigned int* r, const void* p) {
    unsigned int a = (unsigned int)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void fa_ldsm4t(unsigned int* r, const void* p) {
    unsigned int a = (unsigned int)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
#define FA_Q 64
#define FA_K 64
// SEL (QSA's sparse attention over a step's tokens, `dfattns_D`): row j sees the keys of the blocks
// of r = 1 << rsh positions whose bits are set in its mw words at msk + j * mw (`dqsa_mask_t`), up
// to its own position; a tile no row of the block sees is skipped. r <= KT, both powers of two, so
// a tile's blocks are KT >> rsh bits of one word.
//
// SPLIT (`dfattnx_D`, `dfattnxs_D`: the plans of a graph with planes, whose routers turn f16's
// rounding into other experts): every operand as two f16 halves, the value rounded and what the
// rounding left (hi + lo carries 22 bits), and each product as hi hi + lo hi + hi lo (the lo lo
// term is below f32's own rounding): three MMAs where the fast kernel has one, and the tiles'
// shared memory twice (so half the keys a tile).
__device__ __forceinline__ float fa_lo(float a) {
    unsigned short h;
    float r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(a));
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return a - r;
}
// CT: the caches' rows (`kv_ld4`; half rows go to the tiles as they are, the f16 values the f32
// rows round to).
template <int D, int KT, bool SEL = false, bool SPLIT = false, typename CT = float>
__device__ __forceinline__ void dfattn_body(const float* q, const CT* kc, const CT* vc, float* out, const float* gate,
                                            const unsigned int* sp, DAP p, unsigned int t, unsigned int qs, unsigned int os, unsigned int gs,
                                            const unsigned int* msk = nullptr, unsigned int mw = 0, unsigned int rsh = 0) {
    constexpr unsigned int LD = D + 8; // halves per shared row (ldmatrix rows on distinct banks)
    constexpr int NP = SPLIT ? 2 : 1;  // the halves of an operand
    constexpr unsigned int LO = KT * LD; // where the lo halves of a tile start
    // (Head dimension 512: the tiles are past the 48 KB a block has without asking, and come
    // from dynamic shared memory, `dfattn_shmem` in `cuda.rs`.)
    constexpr bool DYN = D > 256;
    __shared__ __align__(16) unsigned short KsS[DYN ? 8 : NP * KT * LD];
    __shared__ __align__(16) unsigned short VsS[DYN ? 8 : NP * KT * LD];
    extern __shared__ __align__(16) unsigned short fa_dyn[];
    unsigned short* Ks = DYN ? fa_dyn : KsS;
    unsigned short* Vs = DYN ? fa_dyn + NP * KT * LD : VsS;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c4 = lane & 3;
    unsigned int h = blockIdx.y, kvh = h / (p.nh / p.nkv);
    unsigned int j0 = blockIdx.x * FA_Q;
    if (j0 >= t) return;
    unsigned int pos0 = sp[0];
    size_t rs = (size_t)p.nkv * D;
    // This warp's 16 queries as A fragments (D / 16 steps), scaled: rows g and g + 8.
    unsigned int qa[D / 16][4], ql[SPLIT ? D / 16 : 1][4];
    unsigned int qr0 = j0 + 16 * warp + g, qr1 = qr0 + 8;
    {
        const float* q0 = q + (size_t)min(qr0, t - 1) * qs + h * D;
        const float* q1 = q + (size_t)min(qr1, t - 1) * qs + h * D;
#pragma unroll
        for (int kk = 0; kk < D / 16; kk++) {
            unsigned int c = 16 * kk + 2 * c4;
            qa[kk][0] = fa_pack(q0[c] * p.scale, q0[c + 1] * p.scale);
            qa[kk][1] = fa_pack(q1[c] * p.scale, q1[c + 1] * p.scale);
            qa[kk][2] = fa_pack(q0[c + 8] * p.scale, q0[c + 9] * p.scale);
            qa[kk][3] = fa_pack(q1[c + 8] * p.scale, q1[c + 9] * p.scale);
            if constexpr (SPLIT) {
                ql[kk][0] = fa_pack(fa_lo(q0[c] * p.scale), fa_lo(q0[c + 1] * p.scale));
                ql[kk][1] = fa_pack(fa_lo(q1[c] * p.scale), fa_lo(q1[c + 1] * p.scale));
                ql[kk][2] = fa_pack(fa_lo(q0[c + 8] * p.scale), fa_lo(q0[c + 9] * p.scale));
                ql[kk][3] = fa_pack(fa_lo(q1[c + 8] * p.scale), fa_lo(q1[c + 9] * p.scale));
            }
        }
    }
    // Key positions this warp's rows see: [lo, pos] per row.
    unsigned int P0 = pos0 + qr0, P1 = pos0 + qr1;
    unsigned int lo0 = p.window != 0 && P0 + 1 > p.window ? P0 + 1 - p.window : 0;
    unsigned int lo1 = p.window != 0 && P1 + 1 > p.window ? P1 + 1 - p.window : 0;
    // The block's key range.
    unsigned int plast = pos0 + min(j0 + FA_Q, t) - 1, pfirst = pos0 + j0;
    unsigned int klo = p.window != 0 && pfirst + 1 > p.window ? pfirst + 1 - p.window : 0;
    klo = klo / KT * KT;
    const float NEG = -__uint_as_float(0x7f800000u);
    float m0 = NEG, m1 = NEG, l0 = 0.f, l1 = 0.f;
    float o[D / 8][4];
#pragma unroll
    for (int i = 0; i < D / 8; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    for (unsigned int k0 = klo; k0 <= plast; k0 += KT) {
        // (SEL: the tile's blocks each of the thread's two rows sees.)
        unsigned int bm0 = 0, bm1 = 0;
        if (SEL) {
            unsigned int blk = k0 >> rsh, nbits = KT >> rsh, sh = blk & 31u;
            unsigned int all = nbits >= 32 ? ~0u : (1u << nbits) - 1u;
            if (qr0 < t) bm0 = (msk[(size_t)qr0 * mw + (blk >> 5)] >> sh) & all;
            if (qr1 < t) bm1 = (msk[(size_t)qr1 * mw + (blk >> 5)] >> sh) & all;
            // (Also the barrier before the tile's keys replace the last one's.)
            if (!__syncthreads_or(bm0 | bm1)) continue;
        } else {
            __syncthreads();
        }
        // The tile's keys and values (rows past plast as zeros) as f16 (q8 rows: 8 values a
        // thread, a load of their codes and one of their scale each).
        constexpr unsigned int TV = sizeof(CT) == 1 ? 8 : 4;
        for (unsigned int i = tid; i < KT * D / TV; i += 128) {
            unsigned int r = i / (D / TV), c = TV * (i % (D / TV));
            if constexpr (sizeof(CT) == 1) {
                float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                if (k0 + r <= plast) {
                    // (Widened exactly, then rounded to f16 as f32 rows are.)
                    kv_ldr<8>(kv_head(kc, kv_row(k0 + r, p.ring), p.nkv, kvh, D), c, D, a);
                    kv_ldr<8>(kv_head(vc, kv_row(k0 + r, p.ring), p.nkv, kvh, D), c, D, b);
                }
                for (int h = 0; h < 2; h++) {
                    const float* x = a + 4 * h;
                    const float* y = b + 4 * h;
                    *(uint2*)&Ks[r * LD + c + 4 * h] = make_uint2(fa_pack(x[0], x[1]), fa_pack(x[2], x[3]));
                    *(uint2*)&Vs[r * LD + c + 4 * h] = make_uint2(fa_pack(y[0], y[1]), fa_pack(y[2], y[3]));
                    if constexpr (SPLIT) {
                        *(uint2*)&Ks[LO + r * LD + c + 4 * h] =
                            make_uint2(fa_pack(fa_lo(x[0]), fa_lo(x[1])), fa_pack(fa_lo(x[2]), fa_lo(x[3])));
                        *(uint2*)&Vs[LO + r * LD + c + 4 * h] =
                            make_uint2(fa_pack(fa_lo(y[0]), fa_lo(y[1])), fa_pack(fa_lo(y[2]), fa_lo(y[3])));
                    }
                }
            } else {
            if constexpr (sizeof(CT) == 2 && !SPLIT) {
                uint2 ku = make_uint2(0u, 0u), vu = ku;
                if (k0 + r <= plast) {
                    size_t kr = kv_row(k0 + r, p.ring) * rs + kvh * D + c;
                    ku = *(const uint2*)(kc + kr);
                    vu = *(const uint2*)(vc + kr);
                }
                *(uint2*)&Ks[r * LD + c] = ku;
                *(uint2*)&Vs[r * LD + c] = vu;
                continue;
            }
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
            if (k0 + r <= plast) {
                size_t kr = kv_row(k0 + r, p.ring) * rs + kvh * D + c;
                kv = kv_ld4(kc + kr);
                vv = kv_ld4(vc + kr);
            }
            *(uint2*)&Ks[r * LD + c] = make_uint2(fa_pack(kv.x, kv.y), fa_pack(kv.z, kv.w));
            *(uint2*)&Vs[r * LD + c] = make_uint2(fa_pack(vv.x, vv.y), fa_pack(vv.z, vv.w));
            if constexpr (SPLIT) {
                *(uint2*)&Ks[LO + r * LD + c] =
                    make_uint2(fa_pack(fa_lo(kv.x), fa_lo(kv.y)), fa_pack(fa_lo(kv.z), fa_lo(kv.w)));
                *(uint2*)&Vs[LO + r * LD + c] =
                    make_uint2(fa_pack(fa_lo(vv.x), fa_lo(vv.y)), fa_pack(fa_lo(vv.z), fa_lo(vv.w)));
            }
            }
        }
        __syncthreads();
        // Scores of the warp's 16 queries against the tile's KT keys, 8 at a time.
        float s[KT / 8][4];
#pragma unroll
        for (int nt = 0; nt < KT / 8; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < D / 16; kk++)
#pragma unroll
            for (int np = 0; np < KT / 16; np++) {
                unsigned int r = 16 * np + (lane & 7) + 8 * (lane >> 4), c = 16 * kk + 8 * ((lane >> 3) & 1);
                unsigned int b4[4];
                fa_ldsm4(b4, &Ks[r * LD + c]);
                fa_mma(s[2 * np], qa[kk], b4);
                fa_mma(s[2 * np + 1], qa[kk], b4 + 2);
                if constexpr (SPLIT) {
                    fa_mma(s[2 * np], ql[kk], b4);
                    fa_mma(s[2 * np + 1], ql[kk], b4 + 2);
                    fa_ldsm4(b4, &Ks[LO + r * LD + c]);
                    fa_mma(s[2 * np], qa[kk], b4);
                    fa_mma(s[2 * np + 1], qa[kk], b4 + 2);
                }
            }
        // Masks, then the online softmax (rows g: s[..][0..1], g + 8: s[..][2..3]).
        float mx0 = m0, mx1 = m1;
#pragma unroll
        for (int nt = 0; nt < KT / 8; nt++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                unsigned int kp = k0 + 8 * nt + 2 * c4 + e;
                if (kp > P0 || kp < lo0 || (SEL && !((bm0 >> ((kp - k0) >> rsh)) & 1u))) s[nt][e] = NEG;
                if (kp > P1 || kp < lo1 || (SEL && !((bm1 >> ((kp - k0) >> rsh)) & 1u))) s[nt][2 + e] = NEG;
                mx0 = fmaxf(mx0, s[nt][e]);
                mx1 = fmaxf(mx1, s[nt][2 + e]);
            }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        // A row with no key yet (all masked) keeps m = -inf: its factors are taken as 0.
        float a0 = mx0 == NEG ? 1.f : expf(m0 - mx0), a1 = mx1 == NEG ? 1.f : expf(m1 - mx1);
        float rs0 = 0.f, rs1 = 0.f;
        unsigned int pa[KT / 16][4], pl[SPLIT ? KT / 16 : 1][4];
#pragma unroll
        for (int nt = 0; nt < KT / 8; nt++) {
            float e0 = mx0 == NEG ? 0.f : expf(s[nt][0] - mx0), e1 = mx0 == NEG ? 0.f : expf(s[nt][1] - mx0);
            float e2 = mx1 == NEG ? 0.f : expf(s[nt][2] - mx1), e3 = mx1 == NEG ? 0.f : expf(s[nt][3] - mx1);
            rs0 += e0 + e1;
            rs1 += e2 + e3;
            unsigned int kk = nt >> 1;
            if ((nt & 1) == 0) {
                pa[kk][0] = fa_pack(e0, e1);
                pa[kk][1] = fa_pack(e2, e3);
            } else {
                pa[kk][2] = fa_pack(e0, e1);
                pa[kk][3] = fa_pack(e2, e3);
            }
            if constexpr (SPLIT) {
                pl[kk][nt & 1 ? 2 : 0] = fa_pack(fa_lo(e0), fa_lo(e1));
                pl[kk][nt & 1 ? 3 : 1] = fa_pack(fa_lo(e2), fa_lo(e3));
            }
        }
        rs0 += __shfl_xor_sync(0xffffffffu, rs0, 1);
        rs0 += __shfl_xor_sync(0xffffffffu, rs0, 2);
        rs1 += __shfl_xor_sync(0xffffffffu, rs1, 1);
        rs1 += __shfl_xor_sync(0xffffffffu, rs1, 2);
        l0 = l0 * a0 + rs0;
        l1 = l1 * a1 + rs1;
        m0 = mx0;
        m1 = mx1;
#pragma unroll
        for (int i = 0; i < D / 8; i++) {
            o[i][0] *= a0;
            o[i][1] *= a0;
            o[i][2] *= a1;
            o[i][3] *= a1;
        }
        // O += P V: V as the B operand by transposed ldmatrix (keys are its K, dimensions its N).
#pragma unroll
        for (int kk = 0; kk < KT / 16; kk++)
#pragma unroll
            for (int dp = 0; dp < D / 16; dp++) {
                unsigned int r = 16 * kk + (lane & 7) + 8 * ((lane >> 3) & 1), c = 16 * dp + 8 * (lane >> 4);
                unsigned int b4[4];
                fa_ldsm4t(b4, &Vs[r * LD + c]);
                fa_mma(o[2 * dp], pa[kk], b4);
                fa_mma(o[2 * dp + 1], pa[kk], b4 + 2);
                if constexpr (SPLIT) {
                    fa_mma(o[2 * dp], pl[kk], b4);
                    fa_mma(o[2 * dp + 1], pl[kk], b4 + 2);
                    fa_ldsm4t(b4, &Vs[LO + r * LD + c]);
                    fa_mma(o[2 * dp], pa[kk], b4);
                    fa_mma(o[2 * dp + 1], pa[kk], b4 + 2);
                }
            }
    }
    float il0 = l0 > 0.f ? 1.f / l0 : 0.f, il1 = l1 > 0.f ? 1.f / l1 : 0.f;
#pragma unroll
    for (int i = 0; i < D / 8; i++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            unsigned int d = 8 * i + 2 * c4 + e;
            if (qr0 < t) {
                float v = o[i][e] * il0;
                if (p.has_gate) v *= dsig(gate[(size_t)qr0 * gs + h * p.g_stride + d]);
                out[(size_t)qr0 * os + h * D + d] = v;
            }
            if (qr1 < t) {
                float v = o[i][2 + e] * il1;
                if (p.has_gate) v *= dsig(gate[(size_t)qr1 * gs + h * p.g_stride + d]);
                out[(size_t)qr1 * os + h * D + d] = v;
            }
        }
}
// (`dfattnh_D`, `dfattnxh_D`: the same over caches of half rows, `gpu_kv=f16`; `dfattnq_D`, `dfattnxq_D`
// over q8 rows, `gpu_kv=q8`.)
#define DFATTN_K(NAME, CT, D, KT, SPLIT) \
extern "C" __global__ void __launch_bounds__(128) NAME##_##D(const float* q, const CT* kc, const CT* vc, float* out, const float* gate, \
                                                             const unsigned int* sp, DAP p, unsigned int t, unsigned int qs, unsigned int os, \
                                                             unsigned int gs) { dfattn_body<D, KT, false, SPLIT, CT>(q, kc, vc, out, gate, sp, p, t, qs, os, gs); }
#define DFATTN(D, KT) ATTN_FORMAT( \
    DFATTN_K(dfattn, float, D, KT, false), \
    DFATTN_K(dfattnh, unsigned short, D, KT, false), \
    DFATTN_K(dfattnq, unsigned char, D, KT, false))
// (`fax_kt` in `cuda_decode.rs`: the split kernels' key tiles.)
#define DFATTNX(D, KT) ATTN_FORMAT( \
    DFATTN_K(dfattnx, float, D, KT, true), \
    DFATTN_K(dfattnxh, unsigned short, D, KT, true), \
    DFATTN_K(dfattnxq, unsigned char, D, KT, true))
// QSA's sparse attention over a step's tokens on the tensor cores (`Op::AttendSel`, fast prefill
// plans): `dfattn_D` with each row's blocks from `dqsa_mask_t`.
#define DFATTNS(D, KT) \
extern "C" __global__ void __launch_bounds__(128) dfattns_##D(const float* q, const float* kc, const float* vc, float* out, const float* gate, \
                                                              const unsigned int* sp, DAP p, unsigned int t, unsigned int qs, unsigned int os, \
                                                              unsigned int gs, const unsigned int* msk, unsigned int mw, unsigned int rsh) { \
    dfattn_body<D, KT, true>(q, kc, vc, out, gate, sp, p, t, qs, os, gs, msk, mw, rsh); }
#define DFATTNXS(D, KT) \
extern "C" __global__ void __launch_bounds__(128) dfattnxs_##D(const float* q, const float* kc, const float* vc, float* out, const float* gate, \
                                                               const unsigned int* sp, DAP p, unsigned int t, unsigned int qs, unsigned int os, \
                                                               unsigned int gs, const unsigned int* msk, unsigned int mw, unsigned int rsh) { \
    dfattn_body<D, KT, true, true>(q, kc, vc, out, gate, sp, p, t, qs, os, gs, msk, mw, rsh); }
#if ATTN_WIDTH == 64
DFATTN(64, 64) DFATTNX(64, 64) ATTN_SPARSE(DFATTNS(64, 64) DFATTNXS(64, 64))
#elif ATTN_WIDTH == 128
DFATTN(128, 64) DFATTNX(128, 32) ATTN_SPARSE(DFATTNS(128, 64) DFATTNXS(128, 32))
#elif ATTN_WIDTH == 256
DFATTN(256, 32) DFATTNX(256, 16) ATTN_SPARSE(DFATTNS(256, 32) DFATTNXS(256, 16))
#elif ATTN_WIDTH == 512
DFATTN(512, 16) DFATTNX(512, 16)
#endif
#else // !ATTN_WIDTH
// The blocks (of r = 1 << rsh positions) each token of a step attends under QSA, as bits: block j of
// the grid takes token j (position sp[4 j], its list `dqsa_topk_t` wrote at sel + j * sels), its
// mw words at msk + j * mw. Every block up to its own while at most `top` are complete (the
// attention is then causal), else the listed ones and the incomplete tail.
extern "C" __global__ void dqsa_mask_t(const unsigned int* sel, const unsigned int* sp, unsigned int* msk, unsigned int top,
                                       unsigned int rsh, unsigned int sels, unsigned int mw) {
    unsigned int j = blockIdx.x, tid = threadIdx.x;
    unsigned int pos = sp[4 * j], nb = (pos + 1) >> rsh, last = pos >> rsh;
    unsigned int* m = msk + (size_t)j * mw;
    bool dense = nb <= top;
    for (unsigned int w = tid; w < mw; w += blockDim.x) {
        unsigned int v = 0;
        if (dense && w <= (last >> 5)) v = w < (last >> 5) ? ~0u : (2u << (last & 31u)) - 1u;
        m[w] = v;
    }
    if (dense) return;
    __syncthreads();
    const unsigned int* s = sel + (size_t)j * sels;
    for (unsigned int i = tid; i < top; i += blockDim.x) {
        unsigned int b = s[i << rsh] >> rsh;
        atomicOr(&m[b >> 5], 1u << (b & 31u));
    }
    if (tid == 0 && (nb << rsh) <= pos) atomicOr(&m[nb >> 5], 1u << (nb & 31u));
}

#endif
#if ATTN_WIDTH == 64 || ATTN_WIDTH == 128
// ---- `dfattn2_D`: dfattn with the heads of a GQA group packed into one block and the key /
// value tiles streamed. A 256-thread block (8 warps of 16 query rows) takes `hb` heads that
// share a key / value head (hb in 1, 2, 4, 8, dividing the group) times 128 / hb consecutive
// queries, so one tile of 64 keys serves 128 query rows (twice dfattn's). Each tile arrives in
// f32 by cp.async into a staging buffer while the previous one is in the MMAs, then is rounded
// to f16 shared to shared (the same f16 values as dfattn). Blocks are taken longest first
// (last query tile first) so the causal tail does not run alone at the end. A warp skips the
// MMAs of tiles wholly past its last query. Dynamic shared memory: DFA2_SHM(D) bytes.
#define DFA2_SHM(D) (2 * FA_K * (D) * 4 + 2 * FA_K * ((D) + 8) * 2)
__device__ __forceinline__ void fa_cpa16(void* dst, const void* src, unsigned int n) {
    unsigned int a = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(src), "r"(n));
}
// 4 bytes (n of them read, the rest zeros), through the L1.
__device__ __forceinline__ void fa_cpa4(void* dst, const void* src, unsigned int n) {
    unsigned int a = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(a), "l"(src), "r"(n));
}
// 8 bytes (n of them read, the rest zeros), through the L1.
__device__ __forceinline__ void fa_cpa8(void* dst, const void* src, unsigned int n) {
    unsigned int a = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(a), "l"(src), "r"(n));
}
// CT unsigned short (`dfattn2h_D`, caches of half rows, `gpu_kv=f16`): the tiles arrive as they
// are into two f16 buffers taken in turn (no staging nor rounding; within DFA2_SHM(D)).
// Two q8 codes of word w (bytes picked by `sel`, 0x4140 the low two, 0x4342 the high two) times
// the scale d (half bits, twice), as the f16 pair `fa_pack` makes of the f32 products: a code
// is exact in f16 (1024 + (code + 128) less 1152, both exact) and the f16 product is the exact
// product rounded once, as the f32 one (exact) rounded to f16.
__device__ __forceinline__ unsigned int q8_h2(unsigned int w, unsigned int sel, unsigned int d) {
    unsigned int h = __byte_perm(w ^ 0x80808080u, 0x64646464u, sel), r;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(h) : "r"(h), "r"(0x64806480u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(h), "r"(d));
    return r;
}
template <int D, typename CT = float>
__device__ __forceinline__ void dfattn2_body(const float* q, const CT* kc, const CT* vc, float* out, const float* gate,
                                             const unsigned int* sp, DAP p, unsigned int t, unsigned int qs, unsigned int os,
                                             unsigned int gs, unsigned int hb) {
    constexpr unsigned int LD = D + 8;
    constexpr bool H = sizeof(CT) == 2, Q = sizeof(CT) == 1;
    extern __shared__ __align__(16) unsigned char fa2_smem[];
    float* Kf = (float*)fa2_smem;
    float* Vf = Kf + FA_K * D;
    // (q8 rows: two f16 buffer pairs taken in turn, `qb(0)` and `qb(1)` (keys, then values),
    // then the next tile's codes (keys', then values') and, per thread, the scales of its 8
    // values a pass (keys' and values' pairs, 4 bytes each).)
    auto qb = [&](unsigned int i) { return (unsigned short*)fa2_smem + i * 2 * FA_K * LD; };
    unsigned short* Ks = H || Q ? (unsigned short*)fa2_smem : (unsigned short*)(Vf + FA_K * D);
    unsigned short* Vs = Ks + FA_K * LD;
    unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c4 = lane & 3;
    // (q8 rows: a thread copies and widens D / 4 codes of one row of a tile's keys and as many of
    // its values, row qr, with the scales they need (QSC words of a row's, keys' and values'). At
    // heads of 128 (QIL), 4 chunks of 8 at columns 32 k + qc, a warp's copy reading 32 bytes
    // in a run of each of 8 rows, widened between the P V MMAs; at heads of 64 the 16 codes from column
    // qc, widened after them. The codes' rows are QS bytes apart, so that a quarter warp's
    // 16-byte reads and writes take every bank once.)
    constexpr bool QIL = D >= 128;
    constexpr unsigned int QW = D / 4, QS = D + 16, QN = QIL ? D / 32 : 1, QCW = QW / QN, QSC = QIL ? D / 64 : 1;
    unsigned int qr = 8 * warp + (lane & 7), qc = QCW * (lane >> 3);
    unsigned char* cq = (unsigned char*)qb(2);
    unsigned int* scq = (unsigned int*)(cq + 2 * FA_K * QS);
    unsigned int tq = 128 / hb, wph = 8 / hb; // queries per block, warps per head
    unsigned int h = blockIdx.y * hb + warp / wph, kvh = (blockIdx.y * hb) / (p.nh / p.nkv);
    unsigned int j0 = (gridDim.x - 1 - blockIdx.x) * tq;
    if (j0 >= t) return;
    unsigned int pos0 = sp[0];
    size_t rs = (size_t)p.nkv * D;
    unsigned int qr0 = j0 + 16 * (warp % wph) + g, qr1 = qr0 + 8;
    unsigned int qa[D / 16][4];
    {
        const float* q0 = q + (size_t)min(qr0, t - 1) * qs + h * D;
        const float* q1 = q + (size_t)min(qr1, t - 1) * qs + h * D;
#pragma unroll
        for (int kk = 0; kk < D / 16; kk++) {
            unsigned int c = 16 * kk + 2 * c4;
            qa[kk][0] = fa_pack(q0[c] * p.scale, q0[c + 1] * p.scale);
            qa[kk][1] = fa_pack(q1[c] * p.scale, q1[c + 1] * p.scale);
            qa[kk][2] = fa_pack(q0[c + 8] * p.scale, q0[c + 9] * p.scale);
            qa[kk][3] = fa_pack(q1[c + 8] * p.scale, q1[c + 9] * p.scale);
        }
    }
    unsigned int P0 = pos0 + qr0, P1 = pos0 + qr1;
    unsigned int lo0 = p.window != 0 && P0 + 1 > p.window ? P0 + 1 - p.window : 0;
    unsigned int lo1 = p.window != 0 && P1 + 1 > p.window ? P1 + 1 - p.window : 0;
    // The warp's last query position, and the first key any of its rows sees.
    unsigned int wlast = pos0 + min(j0 + 16 * (warp % wph) + 15, t - 1);
    unsigned int wfirst = pos0 + j0 + 16 * (warp % wph);
    unsigned int wlo = p.window != 0 && wfirst + 1 > p.window ? wfirst + 1 - p.window : 0;
    unsigned int plast = pos0 + min(j0 + tq, t) - 1, pfirst = pos0 + j0;
    unsigned int klo = p.window != 0 && pfirst + 1 > p.window ? pfirst + 1 - p.window : 0;
    klo = klo / FA_K * FA_K;
    // Tile k0's f32 keys and values into the staging buffers (rows past plast as zeros).
    auto fetch = [&](unsigned int k0) {
        if constexpr (H) {
            // (Into the buffer pair the MMAs do not read.)
            unsigned short* kd = Ks == (unsigned short*)fa2_smem ? Vs + FA_K * LD : (unsigned short*)fa2_smem;
            unsigned short* vd = kd + FA_K * LD;
            for (unsigned int i = tid; i < FA_K * D / 8; i += 256) {
                unsigned int r = i / (D / 8), c = 8 * (i % (D / 8));
                bool in = k0 + r <= plast;
                size_t off = in ? kv_row(k0 + r, p.ring) * rs + kvh * D + c : 0;
                fa_cpa16(kd + r * LD + c, kc + off, in ? 16u : 0u);
                fa_cpa16(vd + r * LD + c, vc + off, in ? 16u : 0u);
            }
            asm volatile("cp.async.commit_group;");
            return;
        }
        if constexpr (Q) {
            // (q8 rows: the thread's codes, 8 a copy, and its scales' words, as `qchunk` reads
            // them; rows past plast as zeros.)
            bool in = k0 + qr <= plast;
            size_t row = in ? kv_row(k0 + qr, p.ring) : 0;
            const unsigned char* kr = (const unsigned char*)kv_head(kc, row, p.nkv, kvh, D);
            const unsigned char* vr = (const unsigned char*)kv_head(vc, row, p.nkv, kvh, D);
#pragma unroll
            for (unsigned int k = 0; k < QN; k++)
#pragma unroll
                for (unsigned int e = 0; e < QCW; e += 8) {
                    unsigned int c = (QIL ? 32 * k : 0) + qc + e;
                    fa_cpa8(cq + qr * QS + c, kr + c, in ? 8u : 0u);
                    fa_cpa8(cq + (FA_K + qr) * QS + c, vr + c, in ? 8u : 0u);
                }
#pragma unroll
            for (unsigned int w = 0; w < QSC; w++) {
                unsigned int o = D + 4 * (QIL ? w : qc >> 6);
                fa_cpa4(scq + QSC * tid + w, kr + o, in ? 4u : 0u);
                fa_cpa4(scq + QSC * (256 + tid) + w, vr + o, in ? 4u : 0u);
            }
            asm volatile("cp.async.commit_group;");
            return;
        }
        for (unsigned int i = tid; i < FA_K * D / 4; i += 256) {
            unsigned int r = i / (D / 4), c = 4 * (i % (D / 4));
            bool in = k0 + r <= plast;
            size_t off = in ? kv_row(k0 + r, p.ring) * rs + kvh * D + c : 0;
            fa_cpa16(Kf + r * D + c, kc + off, in ? 16u : 0u);
            fa_cpa16(Vf + r * D + c, vc + off, in ? 16u : 0u);
        }
        asm volatile("cp.async.commit_group;");
    };
    unsigned int qdst = 0;
    // (q8 rows: the thread's chunk k of its keys and values widened into buffer pair `qdst`, in
    // f16 pairs (`q8_h2`): code times scale rounded to f16, as f32 rows are.)
    auto qchunk = [&](unsigned int k) {
        unsigned int c = (QIL ? 32 * k : 0) + qc, sh = (c & 32u) >> 1, w = QIL ? c >> 6 : 0;
        unsigned int dk = (scq[QSC * tid + w] >> sh) & 0xffffu, dv = (scq[QSC * (256 + tid) + w] >> sh) & 0xffffu;
        dk |= dk << 16;
        dv |= dv << 16;
        unsigned short* kd = qb(qdst) + qr * LD + c;
        unsigned short* vd = kd + FA_K * LD;
        const unsigned char* ks = cq + qr * QS + c;
        const unsigned char* vs = ks + FA_K * QS;
        if constexpr (QCW == 8) {
            uint2 ku = *(const uint2*)ks, vu = *(const uint2*)vs;
            *(uint4*)kd = make_uint4(q8_h2(ku.x, 0x4140u, dk), q8_h2(ku.x, 0x4342u, dk), q8_h2(ku.y, 0x4140u, dk), q8_h2(ku.y, 0x4342u, dk));
            *(uint4*)vd = make_uint4(q8_h2(vu.x, 0x4140u, dv), q8_h2(vu.x, 0x4342u, dv), q8_h2(vu.y, 0x4140u, dv), q8_h2(vu.y, 0x4342u, dv));
        } else {
#pragma unroll
            for (unsigned int e = 0; e < QCW; e += 16) {
                uint4 ku = *(const uint4*)(ks + e), vu = *(const uint4*)(vs + e);
                *(uint4*)&kd[e] = make_uint4(q8_h2(ku.x, 0x4140u, dk), q8_h2(ku.x, 0x4342u, dk), q8_h2(ku.y, 0x4140u, dk),
                                             q8_h2(ku.y, 0x4342u, dk));
                *(uint4*)&kd[e + 8] = make_uint4(q8_h2(ku.z, 0x4140u, dk), q8_h2(ku.z, 0x4342u, dk), q8_h2(ku.w, 0x4140u, dk),
                                                 q8_h2(ku.w, 0x4342u, dk));
                *(uint4*)&vd[e] = make_uint4(q8_h2(vu.x, 0x4140u, dv), q8_h2(vu.x, 0x4342u, dv), q8_h2(vu.y, 0x4140u, dv),
                                             q8_h2(vu.y, 0x4342u, dv));
                *(uint4*)&vd[e + 8] = make_uint4(q8_h2(vu.z, 0x4140u, dv), q8_h2(vu.z, 0x4342u, dv), q8_h2(vu.w, 0x4140u, dv),
                                                 q8_h2(vu.w, 0x4342u, dv));
            }
        }
    };
    auto convert = [&]() {
        if constexpr (H) {
            // (The other buffer pair, now in, is the one the MMAs read.)
            Ks = Ks == (unsigned short*)fa2_smem ? Vs + FA_K * LD : (unsigned short*)fa2_smem;
            Vs = Ks + FA_K * LD;
            return;
        }
        if constexpr (Q) {
#pragma unroll
            for (unsigned int k = 0; k < QN; k++) qchunk(k);
            return;
        }
        for (unsigned int i = tid; i < FA_K * D / 4; i += 256) {
            unsigned int r = i / (D / 4), c = 4 * (i % (D / 4));
            float4 kv = *(const float4*)(Kf + r * D + c), vv = *(const float4*)(Vf + r * D + c);
            *(uint2*)&Ks[r * LD + c] = make_uint2(fa_pack(kv.x, kv.y), fa_pack(kv.z, kv.w));
            *(uint2*)&Vs[r * LD + c] = make_uint2(fa_pack(vv.x, vv.y), fa_pack(vv.z, vv.w));
        }
    };
    const float NEG = -__uint_as_float(0x7f800000u);
    float m0 = NEG, m1 = NEG, l0 = 0.f, l1 = 0.f;
    float o[D / 8][4];
#pragma unroll
    for (int i = 0; i < D / 8; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    fetch(klo);
    asm volatile("cp.async.wait_group 0;");
    if constexpr (!Q) __syncthreads();
    convert();
    if constexpr (!Q) __syncthreads();
    if (klo + FA_K <= plast) fetch(klo + FA_K);
    for (unsigned int k0 = klo; k0 <= plast; k0 += FA_K) {
        if constexpr (Q) {
            // Tile i is in pair i & 1 once every thread is past this barrier, which also sees
            // every warp done with tile i - 1's MMAs (the other pair). Beside its own MMAs of tile
            // i (between its P V MMAs at heads of 128, after them at 64), a thread widens its part
            // of tile i + 1 into the other pair, then copies its part of tile i + 2: a barrier a
            // tile, as half rows, and widening beside the MMAs.
            __syncthreads();
            Ks = qb(((k0 - klo) / FA_K) & 1);
            Vs = Ks + FA_K * LD;
        }
        // (q8 rows: whether the thread widens its part of the next tile, and whether it has, at
        // heads of 128 between its P V MMAs.)
        // (Heads of 128 wait for the copies of tile i + 1 here, heads of 64 after their MMAs.)
        bool qnext = Q && k0 + FA_K <= plast, qdone = false;
        if (QIL && qnext) {
            asm volatile("cp.async.wait_group 0;");
            qdst = (((k0 - klo) / FA_K) + 1) & 1;
        }
        if (k0 <= wlast && k0 + FA_K > wlo) {
            float s[FA_K / 8][4];
#pragma unroll
            for (int nt = 0; nt < FA_K / 8; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < D / 16; kk++)
#pragma unroll
                for (int np = 0; np < FA_K / 16; np++) {
                    unsigned int r = 16 * np + (lane & 7) + 8 * (lane >> 4), c = 16 * kk + 8 * ((lane >> 3) & 1);
                    unsigned int b4[4];
                    fa_ldsm4(b4, &Ks[r * LD + c]);
                    fa_mma(s[2 * np], qa[kk], b4);
                    fa_mma(s[2 * np + 1], qa[kk], b4 + 2);
                }
            float mx0 = m0, mx1 = m1;
#pragma unroll
            for (int nt = 0; nt < FA_K / 8; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    unsigned int kp = k0 + 8 * nt + 2 * c4 + e;
                    if (kp > P0 || kp < lo0) s[nt][e] = NEG;
                    if (kp > P1 || kp < lo1) s[nt][2 + e] = NEG;
                    mx0 = fmaxf(mx0, s[nt][e]);
                    mx1 = fmaxf(mx1, s[nt][2 + e]);
                }
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
            float a0 = mx0 == NEG ? 1.f : expf(m0 - mx0), a1 = mx1 == NEG ? 1.f : expf(m1 - mx1);
            float rs0 = 0.f, rs1 = 0.f;
            unsigned int pa[FA_K / 16][4];
#pragma unroll
            for (int nt = 0; nt < FA_K / 8; nt++) {
                float e0 = mx0 == NEG ? 0.f : expf(s[nt][0] - mx0), e1 = mx0 == NEG ? 0.f : expf(s[nt][1] - mx0);
                float e2 = mx1 == NEG ? 0.f : expf(s[nt][2] - mx1), e3 = mx1 == NEG ? 0.f : expf(s[nt][3] - mx1);
                rs0 += e0 + e1;
                rs1 += e2 + e3;
                unsigned int kk = nt >> 1;
                if ((nt & 1) == 0) {
                    pa[kk][0] = fa_pack(e0, e1);
                    pa[kk][1] = fa_pack(e2, e3);
                } else {
                    pa[kk][2] = fa_pack(e0, e1);
                    pa[kk][3] = fa_pack(e2, e3);
                }
            }
            rs0 += __shfl_xor_sync(0xffffffffu, rs0, 1);
            rs0 += __shfl_xor_sync(0xffffffffu, rs0, 2);
            rs1 += __shfl_xor_sync(0xffffffffu, rs1, 1);
            rs1 += __shfl_xor_sync(0xffffffffu, rs1, 2);
            l0 = l0 * a0 + rs0;
            l1 = l1 * a1 + rs1;
            m0 = mx0;
            m1 = mx1;
#pragma unroll
            for (int i = 0; i < D / 8; i++) {
                o[i][0] *= a0;
                o[i][1] *= a0;
                o[i][2] *= a1;
                o[i][3] *= a1;
            }
#pragma unroll
            for (int kk = 0; kk < FA_K / 16; kk++) {
#pragma unroll
                for (int dp = 0; dp < D / 16; dp++) {
                    unsigned int r = 16 * kk + (lane & 7) + 8 * ((lane >> 3) & 1), c = 16 * dp + 8 * (lane >> 4);
                    unsigned int b4[4];
                    fa_ldsm4t(b4, &Vs[r * LD + c]);
                    fa_mma(o[2 * dp], pa[kk], b4);
                    fa_mma(o[2 * dp + 1], pa[kk], b4 + 2);
                }
                if (QIL && qnext && kk < (int)QN) qchunk(kk);
            }
            qdone = QIL && qnext;
        }
        if (Q && qnext) {
            if (!qdone) {
                if (!QIL) {
                    asm volatile("cp.async.wait_group 0;");
                    qdst = (((k0 - klo) / FA_K) + 1) & 1;
                }
                convert();
            }
            if (k0 + 2 * FA_K <= plast) fetch(k0 + 2 * FA_K);
        }
        if (!Q && k0 + FA_K <= plast) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads(); // the staged tile is in, and every warp is done with the f16 one
            convert();
            __syncthreads();
            if (k0 + 2 * FA_K <= plast) fetch(k0 + 2 * FA_K);
        }
    }
    float il0 = l0 > 0.f ? 1.f / l0 : 0.f, il1 = l1 > 0.f ? 1.f / l1 : 0.f;
#pragma unroll
    for (int i = 0; i < D / 8; i++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            unsigned int d = 8 * i + 2 * c4 + e;
            if (qr0 < t) {
                float v = o[i][e] * il0;
                if (p.has_gate) v *= dsig(gate[(size_t)qr0 * gs + h * p.g_stride + d]);
                out[(size_t)qr0 * os + h * D + d] = v;
            }
            if (qr1 < t) {
                float v = o[i][2 + e] * il1;
                if (p.has_gate) v *= dsig(gate[(size_t)qr1 * gs + h * p.g_stride + d]);
                out[(size_t)qr1 * os + h * D + d] = v;
            }
        }
}
#define DFATTN2_K(NAME, CT, D) \
extern "C" __global__ void __launch_bounds__(256) NAME##_##D(const float* q, const CT* kc, const CT* vc, float* out, const float* gate, \
                                                              const unsigned int* sp, DAP p, unsigned int t, unsigned int qs, unsigned int os, \
                                                              unsigned int gs, unsigned int hb) { dfattn2_body<D, CT>(q, kc, vc, out, gate, sp, p, t, qs, os, gs, hb); }
#define DFATTN2(D) ATTN_FORMAT( \
    DFATTN2_K(dfattn2, float, D), \
    DFATTN2_K(dfattn2h, unsigned short, D), \
    DFATTN2_K(dfattn2q, unsigned char, D))
#if ATTN_WIDTH == 64
DFATTN2(64)
#else
DFATTN2(128)
#endif
#endif
#endif // !DENSE_SWEEP
