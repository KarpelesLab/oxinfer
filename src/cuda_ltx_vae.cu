// LTX-2.5 / LTX-2.3 video VAE passes on CUDA (`cuda_ltx_vae.rs`): the rearrangements between the
// convolutions of `cuda_vae.cu`'s engine. Frames are f32 `[pixels][stride]` rows.

typedef unsigned int u32;
typedef unsigned long long u64;

// ---- depth-to-space of one input frame into output frame `i1` of its time block: output pixel
// (y p2 + i2, x p3 + i3), channel ch < c, from input pixel (y, x), channel
// ch sc + i1 st + i2 sy + i3 sx; channels c..ostride zero. Grid (blocks of pixels, channels in
// blocks of 32 threads... ): one thread per (pixel, channel).
extern "C" __global__ void __launch_bounds__(256) lv_d2s(const float* x, u32 xstride, u32 h, u32 w, u32 c, u32 sc, u32 st, u32 sy, u32 sx, u32 i1, u32 p2, u32 p3,
                                                         float* out, u32 ostride) {
    u64 i = (u64)blockIdx.x * 256 + threadIdx.x;
    u64 opix = i / ostride;
    u32 ch = (u32)(i % ostride);
    u32 ow = w * p3;
    if (opix >= (u64)h * p2 * ow) return;
    u32 oy = (u32)(opix / ow), ox = (u32)(opix % ow);
    float v = 0.f;
    if (ch < c) {
        u32 y = oy / p2, i2 = oy % p2, xx = ox / p3, i3 = ox % p3;
        v = x[((u64)y * w + xx) * xstride + ch * sc + i1 * st + i2 * sy + i3 * sx];
    }
    out[i] = v;
}

// ---- space-to-depth of frames `f0..` (the `p1` frames of one output frame, `p1` pointers; null:
// frame 0 repeated) of h x w into output frame rows of `oc` channels: output pixel (y, x),
// channel ((ch p1 + i1) p2 + i2) p3 + i3 from input pixel (y p2 + i2, x p3 + i3) of frame i1,
// channel ch (`c` input channels, rows `xstride` apart). With `group` > 0 the output is instead
// that value's channel-group mean added to `add`: out[pix][o] = add[pix][o] + mean over the
// `group` consecutive channels o group.. of the rearranged input. One thread per output value.
extern "C" __global__ void __launch_bounds__(256) lv_s2d(const float* x0, const float* x1, u32 xstride, u32 h, u32 w, u32 c, u32 p1, u32 p2, u32 p3, u32 group,
                                                         const float* add, float* out, u32 ostride, u32 oc) {
    u64 i = (u64)blockIdx.x * 256 + threadIdx.x;
    u32 oh = h / p2, ow = w / p3;
    u64 opix = i / ostride;
    u32 o = (u32)(i % ostride);
    if (opix >= (u64)oh * ow) return;
    u32 y = (u32)(opix / ow), xx = (u32)(opix % ow);
    auto val = [&](u32 k) -> float {
        u32 i3 = k % p3, i2 = (k / p3) % p2, i1 = (k / (p3 * p2)) % p1, ch = k / (p3 * p2 * p1);
        const float* f = i1 == 0 ? x0 : x1;
        return f[((u64)(y * p2 + i2) * w + xx * p3 + i3) * xstride + ch];
    };
    float v = 0.f;
    if (o < oc) {
        if (group == 0) {
            v = val(o);
        } else {
            float s = 0.f;
            for (u32 g = 0; g < group; g++) s += val(o * group + g);
            v = add[opix * ostride + o] + s / (float)group;
        }
    }
    (void)c;
    out[i] = v;
}

// ---- y = silu(y + x) over n floats (a residual block's end).
extern "C" __global__ void __launch_bounds__(256) lv_add_silu(float* y, const float* x, u64 n) {
    u64 i = (u64)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float a = y[i] + x[i];
    y[i] = a / (1.f + expf(-a));
}

// ---- `BlurDownsample` of the rational resampler (LTX-2.3's x1.5 upsampler): every channel of a
// frame (h x w, rows `stride` apart) convolved with the `kn x kn` kernel `k` at stride `s`, zero
// padding kn / 2, into oh x ow rows of the same stride (the sums in the CPU path's order: ky,
// then kx). One thread per output value.
extern "C" __global__ void __launch_bounds__(256) lv_blur(const float* x, u32 h, u32 w, u32 stride, const float* k, u32 kn, u32 s, u32 oh, u32 ow,
                                                          float* out) {
    u64 i = (u64)blockIdx.x * 256 + threadIdx.x;
    u64 opix = i / stride;
    u32 ch = (u32)(i % stride);
    if (opix >= (u64)oh * ow) return;
    int oy = (int)(opix / ow), ox = (int)(opix % ow), p = (int)(kn / 2);
    float acc = 0.f;
    for (u32 ky = 0; ky < kn; ky++) {
        int iy = oy * (int)s + (int)ky - p;
        if (iy < 0 || iy >= (int)h) continue;
        for (u32 kx = 0; kx < kn; kx++) {
            int ix = ox * (int)s + (int)kx - p;
            if (ix < 0 || ix >= (int)w) continue;
            acc += k[ky * kn + kx] * x[((u64)iy * w + ix) * stride + ch];
        }
    }
    out[i] = acc;
}

// ---- LTX's audio VAE decoder (`audio_decode`): grids of time rows x `m` mel columns, rows of
// `stride` floats per pixel. The causal 3 x 3 convolutions read their input with a zero time row
// in front (centered over it, their output rows are the reference's).
// Pixel norm (eps on the mean square) and SiLU of the npix pixels of x (c channels) into out
// after m zero pixels (that zero row). One warp per pixel.
extern "C" __global__ void __launch_bounds__(256) la_norm(const float* x, u32 stride, u32 c, u32 npix, u32 m, float eps, float* out) {
    u32 pix = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (pix >= npix + m) return;
    float* o = out + (u64)pix * stride;
    if (pix < m) {
        for (u32 i = lane; i < stride; i += 32) o[i] = 0.f;
        return;
    }
    const float* row = x + (u64)(pix - m) * stride;
    float s = 0.f;
    for (u32 i = lane; i < c; i += 32) s += row[i] * row[i];
#pragma unroll
    for (int k = 16; k > 0; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
    float inv = 1.f / sqrtf(s / (float)c + eps);
    for (u32 i = lane; i < stride; i += 32) {
        float a = i < c ? row[i] * inv : 0.f;
        o[i] = a / (1.f + expf(-a));
    }
}

// Nearest x2 upsampling of t rows x m into 2t rows x 2m (the up convolution's input: centered,
// its rows are the reference's after its first one is dropped).
extern "C" __global__ void __launch_bounds__(256) la_up(const float* x, u32 stride, u32 t, u32 m, float* out) {
    u64 i = (u64)blockIdx.x * 256 + threadIdx.x;
    u64 pix = i / stride;
    u32 c = (u32)(i % stride);
    if (pix >= (u64)(2 * t) * 2 * m) return;
    u32 r = (u32)(pix / (2 * m)), j = (u32)(pix % (2 * m));
    out[i] = x[((u64)(r / 2) * m + j / 2) * stride + c];
}
