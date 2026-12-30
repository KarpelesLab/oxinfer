// The exact f32 router of moe::router_logits. A block produces 32 tokens
// by 32 experts. Each warp handles four tokens and each lane one expert.
typedef unsigned int u32;
typedef unsigned long long u64;

extern "C" __global__ void router_logits(const float* router, const float* x, float* out, u32 h, u32 ne, u32 t) {
    __shared__ float weights[32 * 32], inputs[32 * 32];
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const u32 e0 = blockIdx.x * 32, t0 = blockIdx.y * 32;
    float acc[4][8] = {};
    for (u32 k = 0; k < h; k += 32) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            u32 row = warp + 8 * j;
            // A warp writes one weight row but reads the same column of
            // 32 rows. XOR the column so each lane uses its own bank.
            weights[row * 32 + (lane ^ row)] = e0 + row < ne ? router[(u64)(e0 + row) * h + k + lane] : 0.f;
            inputs[row * 32 + lane] = t0 + row < t ? x[(u64)(t0 + row) * h + k + lane] : 0.f;
        }
        __syncthreads();
        // kernels::dot keeps eight partial sums, rounding products
        // separately. The caller compiles without --use_fast_math.
#pragma unroll
        for (int i = 0; i < 32; i++) {
            float w = weights[lane * 32 + (i ^ lane)];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float v = inputs[(warp + 8 * j) * 32 + i];
                acc[j][i & 7] = __fadd_rn(acc[j][i & 7], __fmul_rn(w, v));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        u32 row = t0 + warp + 8 * j;
        if (row < t && e0 + lane < ne) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) s = __fadd_rn(s, acc[j][i]);
            out[(u64)row * ne + e0 + lane] = s;
        }
    }
}
