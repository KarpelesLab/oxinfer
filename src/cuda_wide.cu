// Native dense projections on GB10. OUT outputs share 128 tokens. Walk the tokens
// first to reuse weights in L2. Each lane still accumulates K in order
// as in the dense 64 x 64 kernel (KERNEL_SRC).
typedef unsigned int u32;
typedef unsigned short u16;

// One format per lazy module. Eight consecutive inputs in a lane are
// contiguous in BF16 and Q8. In Q4, the same eight bytes hold the low
// nibbles at K and the high nibbles at K + 16.
#if defined(WIDE_BF16)
using Data = u16;
using Scale = void;
__device__ __forceinline__ void wide_expand(uint4 f, float* v) {
    u32 a[4] = {f.x, f.y, f.z, f.w};
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        v[2 * i] = __uint_as_float(a[i] << 16);
        v[2 * i + 1] = __uint_as_float(a[i] & 0xffff0000u);
    }
}
#elif defined(WIDE_Q8)
using Data = signed char;
using Scale = float;
__device__ __forceinline__ void wide_load(const Data* w, const Scale* s, size_t b, u32 k, float* v) {
    uint2 f = *(const uint2*)(w + b * 32 + k);
    u32 a[2] = {f.x, f.y};
    float d = s[b];
    #pragma unroll
    for (int i = 0; i < 8; i++) v[i] = (float)(signed char)(a[i / 4] >> (8 * (i % 4))) * d;
}
#elif defined(WIDE_Q4)
using Data = unsigned char;
using Scale = u16;
__device__ __forceinline__ void wide_load(const Data* w, const Scale* s, size_t b, u32 k, float* v) {
    uint2 f = *(const uint2*)(w + b * 16 + (k & 8));
    u32 a[2] = {f.x, f.y};
    float d = f16f(s[b]);
    #pragma unroll
    for (int i = 0; i < 8; i++)
        v[i] = (float)((int)((a[i / 4] >> (8 * (i % 4) + k / 16 * 4)) & 15) - 8) * d;
}
#endif

template <int OUT>
__device__ __forceinline__ void gemm_wide(const Data* w, const Scale* s, const float* x, float* __restrict__ y, u32 n_out, u32 n_in) {
    constexpr int WM = OUT / 64;
    constexpr int TM = 2;
#if defined(WIDE_Q8)
    constexpr int UNROLL = 16;
#else
    constexpr int UNROLL = 32;
#endif
    __shared__ __align__(16) float Ws[32][64 * WM];
    __shared__ __align__(16) float Xs[32][64 * TM];
    const u32 o0 = blockIdx.y * 64 * WM;
    const u32 t0 = blockIdx.x * 64 * TM;
    const u32 tid = threadIdx.x, tx = tid / 16, ty = tid % 16;
    const u32 lrow = tid / 4, lk = (tid % 4) * 8;
    // Four lanes store the same row at four different K offsets.
    // XOR the offsets into the row to give them different banks.
    const u32 col = lrow ^ lk;
    float acc[WM][TM][4][4] = {};
#if defined(WIDE_BF16)
    // Fetch one tile ahead while multiplying the current tile. Keep
    // the weights packed in registers until they go to shared memory.
    float4 xp[TM][2];
    uint4 wp[WM];
    auto fetch = [&](u32 b) {
        #pragma unroll
        for (int n = 0; n < TM; n++) {
            const float4* p = (const float4*)(x + (size_t)(t0 + 64 * n + lrow) * n_in + b * 32 + lk);
            xp[n][0] = p[0];
            xp[n][1] = p[1];
        }
        #pragma unroll
        for (int m = 0; m < WM; m++) {
            wp[m] = *(const uint4*)(w + (size_t)(o0 + 64 * m + lrow) * n_in + b * 32 + lk);
        }
    };
    if (n_in >= 32) fetch(0);
#endif
    for (u32 b = 0; b < n_in / 32; b++) {
        #pragma unroll
        for (int m = 0; m < WM; m++) {
            float tmp[8];
#if defined(WIDE_BF16)
            wide_expand(wp[m], tmp);
#else
            wide_load(w, s, (size_t)(o0 + 64 * m + lrow) * (n_in / 32) + b, lk, tmp);
#endif
            for (int i = 0; i < 8; i++) Ws[lk + i][64 * m + col] = tmp[i];
        }
        #pragma unroll
        for (int n = 0; n < TM; n++) {
#if defined(WIDE_BF16)
            float4 a = xp[n][0], c = xp[n][1];
#else
            const float4* p = (const float4*)(x + (size_t)(t0 + 64 * n + lrow) * n_in + b * 32 + lk);
            float4 a = p[0], c = p[1];
#endif
            float xv[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
            for (int i = 0; i < 8; i++) Xs[lk + i][64 * n + col] = xv[i];
        }
        __syncthreads();
#if defined(WIDE_BF16)
        if (b + 1 < n_in / 32) fetch(b + 1);
#endif
        #pragma unroll UNROLL
        for (int k = 0; k < 32; k++) {
            const u32 mask = k & 24;
            #pragma unroll
            for (int m = 0; m < WM; m++) {
                float4 wr = *(const float4*)&Ws[k][64 * m + ((ty * 4) ^ mask)];
                float wa[4] = { wr.x, wr.y, wr.z, wr.w };
                #pragma unroll
                for (int n = 0; n < TM; n++) {
                    float4 xr = *(const float4*)&Xs[k][64 * n + ((tx * 4) ^ mask)];
                    float xa[4] = { xr.x, xr.y, xr.z, xr.w };
                    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[m][n][i][j] += wa[i] * xa[j];
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < WM; m++) {
        #pragma unroll
        for (int n = 0; n < TM; n++) {
            for (int j = 0; j < 4; j++) {
                float* yp = y + (size_t)(t0 + 64 * n + tx * 4 + j) * n_out + o0 + 64 * m + ty * 4;
                *(float4*)yp = make_float4(acc[m][n][0][j], acc[m][n][1][j], acc[m][n][2][j], acc[m][n][3][j]);
            }
        }
    }
}

extern "C" __global__ void gemm_wide64(const Data* wp, const Scale* s, const float* x, float* y, u32 n_out, u32 n_in) {
    gemm_wide<64>(wp, s, x, y, n_out, n_in);
}
// On GB10 the BF16 tile runs one block per SM. Give the compiler
// the full register budget for the accumulators and the next tile.
#if defined(WIDE_BF16)
#define WIDE_BOUND __launch_bounds__(256, 1)
#else
#define WIDE_BOUND
#endif
extern "C" __global__ void WIDE_BOUND gemm_wide128(const Data* wp, const Scale* s, const float* x, float* y, u32 n_out, u32 n_in) {
    gemm_wide<128>(wp, s, x, y, n_out, n_in);
}
