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

#if __CUDA_ARCH__ == 1210
// GB10, aligned inputs and complete tiles. Copy the next 32 columns
// while accumulating this tile. A warp still computes the same four
// token rows, each dot in the same eight lanes of kernels::dot.
extern "C" __global__ void __launch_bounds__(256, 3)
    router_logits4(const float* router, const float* x, float* out, u32 h, u32 ne, u32 t) {
    __shared__ float4 weights[2][32][8], inputs[2][32][8];
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const u32 e0 = blockIdx.x * 32, t0 = blockIdx.y * 32;
    const auto copy = [&](u32 k, u32 bank) {
        u32 r = threadIdx.x / 8, col = threadIdx.x % 8;
        const float* w = router + (u64)(e0 + r) * h + k + col * 4;
        const float* v = x + (u64)(t0 + r) * h + k + col * 4;
        // The warp reads one column across 32 experts. XOR in units
        // of float4 so each group of eight lanes uses all 32 banks.
        u32 sw = (u32)__cvta_generic_to_shared(&weights[bank][r][col ^ (r & 7)]);
        u32 sx = (u32)__cvta_generic_to_shared(&inputs[bank][r][col]);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(sw), "l"(w) : "memory");
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(sx), "l"(v) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float a[4][8] = {};
    copy(0, 0);
    for (u32 k = 0; k < h; k += 32) {
        u32 bank = (k / 32) & 1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        // All warps have finished with the other bank before it is reused.
        __syncthreads();
        if (k + 32 < h) copy(k + 32, bank ^ 1);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float4 w = weights[bank][lane][i ^ (lane & 7)];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float4 v = inputs[bank][warp + 8 * j][i];
                int l = (i & 1) * 4;
                a[j][l + 0] = __fadd_rn(a[j][l + 0], __fmul_rn(w.x, v.x));
                a[j][l + 1] = __fadd_rn(a[j][l + 1], __fmul_rn(w.y, v.y));
                a[j][l + 2] = __fadd_rn(a[j][l + 2], __fmul_rn(w.z, v.z));
                a[j][l + 3] = __fadd_rn(a[j][l + 3], __fmul_rn(w.w, v.w));
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) s = __fadd_rn(s, a[j][i]);
        out[(u64)(t0 + warp + 8 * j) * ne + e0 + lane] = s;
    }
}
#endif
