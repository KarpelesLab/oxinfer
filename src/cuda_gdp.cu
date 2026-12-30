// Mistral 5's GDP recurrence, three updates per token. Each group of
// eight lanes owns one value channel of a head and the corresponding
// 128-wide state. A lane holds the 16 elements of a CPU dot-product lane.
typedef unsigned int u32;
typedef unsigned long long u64;

extern "C" __global__ void gdp_scan(const float* mixed, const float* factors, float* state, float* out,
                                     u32 t, u32 nh, u32 update_major) {
    u32 lane = threadIdx.x & 7, h = blockIdx.y;
    u32 p = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    state += (h * 64 + p) * 128 + lane;
    float s[16];
#pragma unroll
    for (int i = 0; i < 16; i++) s[i] = state[i * 8];
    for (u32 ti = 0; ti < t; ti++) {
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
        // Three normalized keys, then the normalized query.
#pragma unroll
        for (int j = 0; j < 4; j++) {
            u32 u = update_major ? j * nh + h : h * 3 + j;
            const float* k = row + (j == 3 ? h : nh + u) * 128 + lane;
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
                float v = row[nh * 4 * 128 + u * 64 + p];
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
