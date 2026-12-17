// FLUX.1 / Chroma transformer passes on CUDA (`cuda_flux.rs`), compiled by NVRTC at first use
// after `minimax_h3/cuda.cu` (its flash attention, value planes and helpers) with `FLASH_BIAS`
// defined. The linear layers are the ggml GEMMs of `inkling_cuda.cu`; the kernels here are what
// sits between them, each writing the next GEMM's input rows or the attention's half planes.
// Activations are f32 on the device. A GEMM's input rows are f32 (`*_w` kernels: the split GEMM
// `gemmi_K` takes them as pairs of halves) or f16 (the fast GEMM `gemmh_K`).

// The GEMMs hold values below 32768 (f16 itself up to 65504): a value at or past that (or not
// finite) sets *flag, and the host declines the pass.
__device__ __forceinline__ u32 fx_top(float a, float b) { return max(__float_as_uint(a) & 0x7fffffffu, __float_as_uint(b) & 0x7fffffffu); }

// Values 2 i and 2 i + 1 of row `r` of a GEMM's input (rows `hs` values apart).
template <bool WIDE>
__device__ __forceinline__ void fx_put(void* rows, u64 r, u64 hs, u32 i, float a, float b) {
    if constexpr (WIDE)
        ((float2*)((float*)rows + r * hs))[i] = make_float2(a, b);
    else
        ((u32*)((u16*)rows + r * hs))[i] = pack_h2(a, b);
}

// ---- rows of x (n floats, xs apart) as input rows (hs values apart). Grid (blocks, rows).
template <bool WIDE>
__device__ __forceinline__ void fx_half_body(const float* x, u64 xs, u32 n, void* xh, u64 hs, u32* flag) {
    const float* r = x + (u64)blockIdx.y * xs;
    u32 top = 0u;
    for (u32 i = blockIdx.x * 256 + threadIdx.x; 2 * i < n; i += gridDim.x * 256) {
        float2 v = *(const float2*)(r + 2 * i);
        top = max(top, fx_top(v.x, v.y));
        fx_put<WIDE>(xh, blockIdx.y, hs, i, v.x, v.y);
    }
    if (top >= 0x47000000u) *flag = 1u;
}
extern "C" __global__ void __launch_bounds__(256) fx_half(const float* x, u64 xs, u32 n, void* xh, u64 hs, u32* flag) { fx_half_body<false>(x, xs, n, xh, hs, flag); }
extern "C" __global__ void __launch_bounds__(256) fx_half_w(const float* x, u64 xs, u32 n, void* xh, u64 hs, u32* flag) { fx_half_body<true>(x, xs, n, xh, hs, flag); }

// ---- y[r] += bias over rows of n floats (ys apart). Grid (blocks, rows).
extern "C" __global__ void __launch_bounds__(256) fx_add_bias(float* y, u64 ys, const float* bias, u32 n) {
    float* r = y + (u64)blockIdx.y * ys;
    for (u32 i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) r[i] += bias[i];
}

// ---- the layer norm without weights (eps) of each row of x (h floats, rows h apart), then
// `* (1 + scale) + shift`, as input rows (hs values apart). One block per row.
template <bool WIDE>
__device__ __forceinline__ void fx_ln_mod_body(const float* x, u32 h, const float* scale, const float* shift, float eps, void* xh, u64 hs, u32* flag) {
    __shared__ float red[256];
    u32 r = blockIdx.x, tid = threadIdx.x;
    const float* row = x + (u64)r * h;
    float s = 0.f;
    for (u32 i = tid; i < h; i += 256) s += row[i];
    float mean = block_sum256(s, red) / (float)h;
    float v = 0.f;
    for (u32 i = tid; i < h; i += 256) {
        float d = row[i] - mean;
        v += d * d;
    }
    float inv = 1.f / sqrtf(block_sum256(v, red) / (float)h + eps);
    u32 top = 0u;
    for (u32 i = tid; 2 * i < h; i += 256) {
        float2 a = *(const float2*)(row + 2 * i), sc = *(const float2*)(scale + 2 * i), sh = *(const float2*)(shift + 2 * i);
        float y0 = (a.x - mean) * inv * (1.f + sc.x) + sh.x, y1 = (a.y - mean) * inv * (1.f + sc.y) + sh.y;
        top = max(top, fx_top(y0, y1));
        fx_put<WIDE>(xh, r, hs, i, y0, y1);
    }
    if (top >= 0x47000000u) *flag = 1u;
}
extern "C" __global__ void __launch_bounds__(256) fx_ln_mod(const float* x, u32 h, const float* scale, const float* shift, float eps, void* xh, u64 hs, u32* flag) {
    fx_ln_mod_body<false>(x, h, scale, shift, eps, xh, hs, flag);
}
extern "C" __global__ void __launch_bounds__(256) fx_ln_mod_w(const float* x, u32 h, const float* scale, const float* shift, float eps, void* xh, u64 hs, u32* flag) {
    fx_ln_mod_body<true>(x, h, scale, shift, eps, xh, hs, flag);
}

// ---- x[r] += gate (y[r] + bias) over rows of n floats. Grid (blocks, rows).
extern "C" __global__ void __launch_bounds__(256) fx_resid(float* x, const float* y, const float* bias, const float* gate, u32 n) {
    float* xr = x + (u64)blockIdx.y * n;
    const float* yr = y + (u64)blockIdx.y * n;
    for (u32 i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) xr[i] += gate[i] * (yr[i] + bias[i]);
}

// GELU (tanh form) as a sigmoid(2 t): the CPU's form (`kernels::gelu_tanh`). 0.5 a (1 + tanhf(t))
// cancels for negative a, and `--use_fast_math` (these kernels' build) makes tanhf the hardware's
// approximation (about 5e-4): as the decode kernels' `dgelu` (`cuda_decode.cu`).
__device__ __forceinline__ float fx_gelu1(float a) {
    float t = 0.7978845608028654f * (a + 0.044715f * a * a * a);
    return a / (1.f + expf(-2.f * t));
}

// ---- gelu_tanh(m[r] + bias) over rows of n floats (ms apart) as input rows (hs values apart).
// Grid (blocks, rows).
template <bool WIDE>
__device__ __forceinline__ void fx_gelu_body(const float* m, u64 ms, const float* bias, u32 n, void* xh, u64 hs, u32* flag) {
    const float* r = m + (u64)blockIdx.y * ms;
    u32 top = 0u;
    for (u32 i = blockIdx.x * 256 + threadIdx.x; 2 * i < n; i += gridDim.x * 256) {
        float2 v = *(const float2*)(r + 2 * i), b = *(const float2*)(bias + 2 * i);
        float a0 = v.x + b.x, a1 = v.y + b.y;
        float g0 = fx_gelu1(a0), g1 = fx_gelu1(a1);
        top = max(top, fx_top(g0, g1));
        fx_put<WIDE>(xh, blockIdx.y, hs, i, g0, g1);
    }
    if (top >= 0x47000000u) *flag = 1u;
}
extern "C" __global__ void __launch_bounds__(256) fx_gelu(const float* m, u64 ms, const float* bias, u32 n, void* xh, u64 hs, u32* flag) { fx_gelu_body<false>(m, ms, bias, n, xh, hs, flag); }
extern "C" __global__ void __launch_bounds__(256) fx_gelu_w(const float* m, u64 ms, const float* bias, u32 n, void* xh, u64 hs, u32* flag) { fx_gelu_body<true>(m, ms, bias, n, xh, hs, flag); }

// ---- FLUX.2's SwiGLU: silu(g) * v over rows of m + bias (ms apart) holding n gate values then n
// values, as input rows of n (hs values apart). Grid (blocks, rows).
template <bool WIDE>
__device__ __forceinline__ void fx_swiglu_body(const float* m, u64 ms, const float* bias, u32 n, void* xh, u64 hs, u32* flag) {
    const float* r = m + (u64)blockIdx.y * ms;
    u32 top = 0u;
    for (u32 i = blockIdx.x * 256 + threadIdx.x; 2 * i < n; i += gridDim.x * 256) {
        float2 g = *(const float2*)(r + 2 * i), bg = *(const float2*)(bias + 2 * i);
        float2 v = *(const float2*)(r + n + 2 * i), bv = *(const float2*)(bias + n + 2 * i);
        float g0 = g.x + bg.x, g1 = g.y + bg.y;
        float y0 = g0 / (1.f + expf(-g0)) * (v.x + bv.x), y1 = g1 / (1.f + expf(-g1)) * (v.y + bv.y);
        top = max(top, fx_top(y0, y1));
        fx_put<WIDE>(xh, blockIdx.y, hs, i, y0, y1);
    }
    if (top >= 0x47000000u) *flag = 1u;
}
extern "C" __global__ void __launch_bounds__(256) fx_swiglu(const float* m, u64 ms, const float* bias, u32 n, void* xh, u64 hs, u32* flag) { fx_swiglu_body<false>(m, ms, bias, n, xh, hs, flag); }
extern "C" __global__ void __launch_bounds__(256) fx_swiglu_w(const float* m, u64 ms, const float* bias, u32 n, void* xh, u64 hs, u32* flag) { fx_swiglu_body<true>(m, ms, bias, n, xh, hs, flag); }

// ---- queries or keys as half planes: one warp per (row, head). The head's hd values of
// src (rows xs apart) plus `bias` are RMS normed (eps) with weights `w` (`w` null: as they
// are), their pairs (2 i, 2 i + 1) rotated by the angle `cs` / `sn` hold for (row0 + row, i)
// (`cs` null: not rotated); written at [head][row0 + row][hd / 2] of the planes (n rows per
// head). `lo` null: the first halves only.
extern "C" __global__ void __launch_bounds__(32) fx_qk(const float* src, u64 xs, const float* bias, const float* w, const float* cs, const float* sn, u32 hd, u32 n, u32 row0, float eps, u32* hi, u32* lo) {
    u32 row = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
    const float* v = src + (u64)row * xs + (u64)head * hd;
    const float* b = bias + (u64)head * hd;
    u32 per = hd / 32;
    float a[4];
    float s = 0.f;
    for (u32 j = 0; j < per; j++) {
        a[j] = v[lane * per + j] + b[lane * per + j];
        s += a[j] * a[j];
    }
    float r = w ? 1.f / sqrtf(warp_sum(s) / (float)hd + eps) : 1.f;
    const float* cr = cs + (u64)(row0 + row) * (hd / 2);
    const float* sr = sn + (u64)(row0 + row) * (hd / 2);
    u64 base = ((u64)head * n + row0 + row) * (hd / 2);
    for (u32 j = 0; j < per; j += 2) {
        u32 c = lane * per + j;
        float x0 = a[j] * r, x1 = a[j + 1] * r;
        if (w) x0 *= w[c], x1 *= w[c + 1];
        float o0 = x0, o1 = x1;
        if (cs) {
            float co = cr[c / 2], si = sr[c / 2];
            o0 = x0 * co - x1 * si, o1 = x1 * co + x0 * si;
        }
        if (lo)
            split_h2(o0, o1, hi[base + c / 2], lo[base + c / 2]);
        else
            hi[base + c / 2] = pack_h2(o0, o1);
    }
}

// ---- joint attention without a score matrix (`flash_body` of `minimax_h3/cuda.cu`), with the
// rank-one score bias `qb[query] * kb[key]` when `p.qb` is set. `half`: f16 operands in blocks
// of 128 queries; `split`: operands as pairs of halves, in blocks of 64.
extern "C" __global__ void __launch_bounds__(512) fx_attn_half(AttP p) { flash_body<128, 1, 128>(p, 0, p.n, 0, p.n); }
extern "C" __global__ void __launch_bounds__(256) fx_attn_split(AttP p) { flash_body<128, 3>(p, 0, p.n, 0, p.n); }
// The same over heads of 64 (Stable Diffusion 3).
extern "C" __global__ void __launch_bounds__(512) fx_attn_half64(AttP p) { flash_body<64, 1, 128>(p, 0, p.n, 0, p.n); }
extern "C" __global__ void __launch_bounds__(256) fx_attn_split64(AttP p) { flash_body<64, 3>(p, 0, p.n, 0, p.n); }
