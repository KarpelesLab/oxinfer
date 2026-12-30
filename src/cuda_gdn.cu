// Independent reductions for each query and key. Preserve the sequential host sum.
extern "C" __global__ void gdn_norm(float *c, int nk, int nv, int t, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t * nk * 2) return;
    int token = i / (2 * nk), hk = i % (2 * nk);
    float *x = c + (token * (2 * nk + nv) + hk) * 128;
    float dot = 0.f;
    #pragma unroll
    for (int k = 0; k < 128; k++)
        dot = __fadd_rn(dot, __fmul_rn(x[k], x[k]));
    float inv = __fdiv_rn(1.f, __fsqrt_rn(dot + 1e-6f));
    #pragma unroll
    for (int k = 0; k < 128; k++)
        x[k] = __fmul_rn(__fmul_rn(x[k], inv), hk < nk ? scale : 1.f);
}

// A warp owns 32 complete columns, one per lane. No partial sums or FMA.
extern "C" __global__ void __launch_bounds__(32) gdn_exact(
    const float *__restrict__ c, const float2 *__restrict__ gates,
    float *__restrict__ state, float *__restrict__ out,
    int t, int nk, int nv, int tiled
) {
    const int h = blockIdx.x / 4;
    const int d = (blockIdx.x % 4) * 32 + threadIdx.x;
    const int hk = tiled ? h % nk : h / (nv / nk);
    float v[128];
    #pragma unroll
    for (int i = 0; i < 128; i++) v[i] = state[(h * 128 + i) * 128 + d];
    for (int j = 0; j < t; j++) {
        float2 g = gates[j * nv + h];
        const float *row = c + j * (2 * nk + nv) * 128;
        const float *q = row + hk * 128;
        const float *k = q + nk * 128;
        const float value = row[(2 * nk + h) * 128 + d];
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < 128; i++) {
            v[i] = __fmul_rn(v[i], g.y);
            sum = __fadd_rn(sum, __fmul_rn(k[i], v[i]));
        }
        const float delta = __fmul_rn(__fsub_rn(value, sum), g.x);
        float y = 0.f;
        #pragma unroll
        for (int i = 0; i < 128; i++) {
            v[i] = __fadd_rn(v[i], __fmul_rn(k[i], delta));
            y = __fadd_rn(y, __fmul_rn(q[i], v[i]));
        }
        out[(j * nv + h) * 128 + d] = y;
    }
    #pragma unroll
    for (int i = 0; i < 128; i++) state[(h * 128 + i) * 128 + d] = v[i];
}
