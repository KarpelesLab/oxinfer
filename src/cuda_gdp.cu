// Mistral 5's GDP recurrence, three updates per token. Each group of
// eight lanes owns one value channel of a head and the corresponding
// 128-wide state. A lane holds the 16 elements of a CPU dot-product lane.
typedef unsigned int u32;
typedef unsigned long long u64;

#if __CUDA_ARCH__ == 1210
// GB10: each block handles 32 values of one head. Stage this slice
// and the four shared key/query rows of the next token while computing
// the current one. A caller can pass a subslice aligned only to float.
__device__ __forceinline__ void gdp_copy4(float* dst, const float* src) {
    if (((u64)src & 15) == 0) {
        u32 sm = (u32)__cvta_generic_to_shared(dst);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(src) : "memory");
    } else {
#pragma unroll
        for (int i = 0; i < 4; i++) dst[i] = src[i];
    }
}
#endif

extern "C" __global__ void gdp_scan(const float* mixed, const float* factors, float* state, float* out,
                                     u32 t, u32 nh, u32 update_major) {
    u32 lane = threadIdx.x & 7, h = blockIdx.y;
    u32 p = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
#if __CUDA_ARCH__ == 1210
    __shared__ __align__(16) float keys[2][4][128], values[2][4][32];
    auto load = [&](u32 ti, u32 bank) {
        const float* row = mixed + (u64)ti * nh * 704;
        u32 tid = threadIdx.x;
        if (tid < 128) {
            u32 j = tid / 32, k = (tid % 32) * 4;
            u32 u = update_major ? j * nh + h : h * 3 + j;
            gdp_copy4(&keys[bank][j][k], row + (j == 3 ? h : nh + u) * 128 + k);
        }
        if (tid < 24) {
            u32 j = tid / 8, k = (tid % 8) * 4;
            u32 u = update_major ? j * nh + h : h * 3 + j;
            gdp_copy4(&values[bank][j][k], row + nh * 512 + u * 64 + blockIdx.x * 32 + k);
        }
        if (tid < 2) gdp_copy4(&values[bank][3][tid * 4], factors + ((u64)ti * nh + h) * 8 + tid * 4);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load(0, 0);
#endif
    state += (h * 64 + p) * 128 + lane;
    float s[16];
#pragma unroll
    for (int i = 0; i < 16; i++) s[i] = state[i * 8];
    for (u32 ti = 0; ti < t; ti++) {
#if __CUDA_ARCH__ == 1210
        u32 bank = ti & 1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        // The other bank's last readers also finish before its next copy.
        __syncthreads();
        if (ti + 1 < t) load(ti + 1, bank ^ 1);
        const float* f = values[bank][3];
#else
        const float* row = mixed + (u64)ti * nh * (128 + 3 * 128 + 3 * 64);
        const float* f = factors + ((u64)ti * nh + h) * 8;
        // Bring the next keys, query, values and factors into L1 while
        // working on this token. Each eight-lane group covers 128
        // floats of one key or query and 64 values (or eight factors).
        if (t >= 128 && ti + 1 < t) {
            const float* next = row + nh * 704;
            u32 group = (threadIdx.x >> 3) & 3;
            u32 u = update_major ? group * nh + h : h * 3 + group;
            const float* k = next + (group < 3 ? nh + u : h) * 128 + lane * 16;
            const float* v = group < 3 ? next + nh * 512 + u * 64 + lane * 8 : f + nh * 8;
            asm volatile("prefetch.global.L1 [%0];" :: "l"(k));
            asm volatile("prefetch.global.L1 [%0];" :: "l"(v));
        }
#endif
        // Three normalized keys, then the normalized query.
#pragma unroll
        for (int j = 0; j < 4; j++) {
#if __CUDA_ARCH__ == 1210
            const float* k = keys[bank][j] + lane;
#else
            u32 u = update_major ? j * nh + h : h * 3 + j;
            const float* k = row + (j == 3 ? h : nh + u) * 128 + lane;
#endif
            float dot = 0.f, key[16];
#pragma unroll
            for (int i = 0; i < 16; i++) {
                if (j == 0) s[i] = __fmul_rn(s[i], f[0]);
                key[i] = __fmul_rn(k[i * 8], f[4 + j]);
                dot = __fadd_rn(dot, __fmul_rn(s[i], key[i]));
            }
            // Match kernels::dot in order, with separate rounding.
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) sum = __fadd_rn(sum, __shfl_sync(0xffffffffu, dot, i, 8));
            if (j < 3) {
#if __CUDA_ARCH__ == 1210
                float v = values[bank][j][threadIdx.x / 8];
#else
                float v = row[nh * 4 * 128 + u * 64 + p];
#endif
                float d = __fmul_rn(__fsub_rn(v, sum), f[j + 1]);
#pragma unroll
                for (int i = 0; i < 16; i++) s[i] = __fadd_rn(s[i], __fmul_rn(d, key[i]));
            } else if (lane == 0) {
                out[((u64)h * t + ti) * 64 + p] = sum;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 16; i++) state[8 * i] = s[i];
}
