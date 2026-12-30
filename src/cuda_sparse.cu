// Sparse multi-query attention in the host's arithmetic. The score
// and value kernels share a row of keys and values across 16 heads.
// The selection lists and the KV cache live on the host on GB10.
// For a dense prefix, positions is null and prefix is the number of
// preceding tokens (always positive). For selected rows prefix is zero.
typedef unsigned int u32;
typedef unsigned long long u64;

constexpr int HD = 256;
constexpr int HEADS = 16;
constexpr int N = 2048;

// Each warp scores a pair of query heads against 32 keys, sharing
// each load from the key tile. Run nearby queries over the same range
// of their sorted positions first to reuse keys across rows in L2.
extern "C" __global__ void sparse_scores(const float* q, const float* k, const u32* const* positions,
                                         float* scores, u32 heads, u32 prefix) {
    __shared__ float sk[32 * HD];
    __shared__ float sq[HEADS * HD];
    const u32 tid = threadIdx.x, row = blockIdx.x;
    const u32 head = row * heads + blockIdx.z * HEADS;
    const u32 count = prefix ? prefix + row + 1 : N;
    const u32 base = blockIdx.y * 32;
    if (base >= count) return;
    const u32* pos = positions ? positions[row] : nullptr;
    // Scatter the same column of different keys across all 32 banks.
    #pragma unroll
    for (u32 i = tid; i < 32 * HD; i += 256) {
        const u32 p = i / HD, index = base + p;
        const u32 key = pos ? pos[index] : index;
        sk[i ^ p] = index < count ? k[(u64)key * HD + i % HD] : 0.f;
    }
    #pragma unroll
    for (u32 i = tid; i < HEADS * HD; i += 256) sq[i] = q[head * HD + i];
    __syncthreads();
    const u32 p = tid % 32, h = tid / 32;
    if (base + p >= count) return;
    constexpr int STEP = HEADS / 2;
    float s[2] = {};
    if (pos) {
        float a[2][8] = {};
        #pragma unroll
        for (int i = 0; i < HD; i += 8) {
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                float v = sk[p * HD + ((i + j) ^ p)];
                #pragma unroll
                for (int b = 0; b < 2; b++)
                    a[b][j] = __fadd_rn(a[b][j], __fmul_rn(sq[(h + b * STEP) * HD + i + j], v));
            }
        }
        #pragma unroll
        for (int b = 0; b < 2; b++) {
            #pragma unroll
            for (int j = 0; j < 8; j++) s[b] = __fadd_rn(s[b], a[b][j]);
        }
    } else {
        // NEON dense prefill uses a single fused chain per score.
        #pragma unroll 32
        for (int i = 0; i < HD; i++) {
            float v = sk[p * HD + (i ^ p)];
            #pragma unroll
            for (int b = 0; b < 2; b++) s[b] = __fmaf_rn(sq[(h + b * STEP) * HD + i], v, s[b]);
        }
    }
    #pragma unroll
    for (int b = 0; b < 2; b++) scores[(head + h + b * STEP) * N + base + p] = s[b];
}

// kernels::fast_exp with separate rounding at every operation.
__device__ __forceinline__ float sparse_exp(float x) {
    if (isnan(x)) return x;
    x = fminf(88.f, fmaxf(-87.f, x));
    float fx = roundf(__fmul_rn(x, 1.4426950408889634f));
    float r = __fsub_rn(__fsub_rn(x, __fmul_rn(fx, 0.6933594f)), __fmul_rn(fx, -2.1219444e-4f));
    float p = __fadd_rn(0.008333334f, __fmul_rn(r, 0.0013888889f));
    p = __fadd_rn(0.041666668f, __fmul_rn(r, p));
    p = __fadd_rn(0.16666667f, __fmul_rn(r, p));
    p = __fadd_rn(0.5f, __fmul_rn(r, p));
    p = __fadd_rn(1.f, __fmul_rn(r, p));
    p = __fadd_rn(1.f, __fmul_rn(r, p));
    return __fmul_rn(__int_as_float(((int)fx + 127) << 23), p);
}

// One block per query head. Only the sum is serial, in position order,
// just as in kernels::softmax_inplace.
extern "C" __global__ void sparse_softmax(float* scores, u32 heads, u32 prefix) {
    const u32 count = prefix ? prefix + blockIdx.x / heads + 1 : N;
    __shared__ float tmp[N];
    const u32 tid = threadIdx.x;
    float* row = scores + blockIdx.x * N;
    float m = -__int_as_float(0x7f800000);
    float a[8];
    #pragma unroll
    for (u32 i = 0; i < 8; i++) {
        a[i] = tid + i * 256 < count ? row[tid + i * 256] : -__int_as_float(0x7f800000);
        m = fmaxf(m, a[i]);
    }
    for (u32 i = 16; i; i /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, i));
    if (tid % 32 == 0) tmp[tid / 32] = m;
    __syncthreads();
    #pragma unroll
    for (u32 i = 0; i < 8; i++) m = fmaxf(m, tmp[i]);
    __syncthreads();
    #pragma unroll
    for (u32 i = 0; i < 8; i++) {
        // The host exponential clamps its input, so padding must be zeroed explicitly.
        a[i] = tid + i * 256 < count ? sparse_exp(__fsub_rn(a[i], m)) : 0.f;
        tmp[tid + i * 256] = a[i];
    }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.f;
        #pragma unroll 32
        for (int i = 0; i < N; i++) sum = __fadd_rn(sum, tmp[i]);
        tmp[0] = __fdiv_rn(1.f, sum);
    }
    __syncthreads();
    float inv = tmp[0];
    #pragma unroll
    for (u32 i = 0; i < 8; i++) row[tid + i * 256] = __fmul_rn(a[i], inv);
}

// Each thread updates one column in position order across 16 heads.
// Gather the values once per row, with coalesced loads across columns.
extern "C" __global__ void sparse_values(const float* scores, const float* v, const u32* const* positions,
                                         float* out, u32 heads, u32 prefix) {
    const u32 tid = threadIdx.x, row = blockIdx.x;
    const u32 head = row * heads + blockIdx.y * HEADS;
    const u32* pos = positions ? positions[row] : nullptr;
    const u32 count = prefix ? prefix + row + 1 : N;
    __shared__ float weights[HEADS * 32];
    float o[HEADS] = {};
    for (u32 b = 0; b < count; b += 32) {
        __syncthreads();
        #pragma unroll
        for (u32 j = tid; j < HEADS * 32; j += HD)
            weights[j] = scores[(head + j / 32) * N + b + j % 32];
        __syncthreads();
        // The explicit count matters here. NVRTC 13 otherwise generates
        // a 96-register kernel on GB10 where the counted loop uses 54.
        #pragma unroll 32
        for (u32 i = 0; i < 32; i++) {
            if (b + i >= count) break;
            u32 index = pos ? pos[b + i] : b + i;
            float val = v[(u64)index * HD + tid];
            #pragma unroll
            for (int h = 0; h < HEADS; h++) {
                float weight = weights[32 * h + i];
                o[h] = pos ? __fadd_rn(o[h], __fmul_rn(weight, val)) : __fmaf_rn(weight, val, o[h]);
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < HEADS; h++) out[(head + h) * HD + tid] = o[h];
}
