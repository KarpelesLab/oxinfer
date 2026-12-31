// ---- The values an NVFP4 kernel reads of `a` (`Ew::Nvfp4Act`, `crate::glimmer::nvfp4_act`, bit
// for bit; p.x = gs = 1 / the activation scale): per block of 16 values, each rounded to bf16,
// the scale `e4m3(min((max * (1/6)) * gs, 448))`, then each value's nearest E2M1 code of
// `x * (gs / scale)` times `scale / gs`, rounded to bf16. n a multiple of 16, out not a.
// A library of its own (`format_kernels_src("NVFP4ACT")`), compiled when a model asks for it.
// The default math here is fast: the roundings to bf16, the tests for NaN and the comparisons
// are on bits, each product is one multiplication, and the two quotients are corrected to the
// nearest float with the exact remainder (`nv_div`), whatever the device's division does.
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
inline float nv_bf16(float v) {
    uint u = as_type<uint>(v);
    return as_type<float>((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}
// |v| rounded to bf16 as bits (0 for a NaN): the order of these bits is the values'.
inline uint nv_abs_bits(float v) {
    uint u = as_type<uint>(v) & 0x7fffffffu;
    if (u > 0x7f800000u) return 0u;
    return (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
}
// a / b (both positive, finite) rounded to nearest: the device's quotient moved by an ulp while
// the exact remainder `a - q b` (one fma) gets smaller.
inline float nv_div(float a, float b) {
    float q = a / b;
    for (uint k = 0; k < 3; k++) {
        float r = fma(-q, b, a);
        uint u = as_type<uint>(q);
        float qn = as_type<float>((as_type<uint>(r) >> 31) != 0u ? u - 1u : u + 1u);
        float rn = fma(-qn, b, a);
        if ((as_type<uint>(rn) & 0x7fffffffu) < (as_type<uint>(r) & 0x7fffffffu)) q = qn;
    }
    return q;
}
// The E4M3 value nearest to t in [0, 448] (a tie to the even mantissa).
inline float nv_e4m3(float t) {
    if (t < 0.015625f) return rint(t * 512.f) * 0.001953125f;
    uint e = as_type<uint>(t) >> 23;
    float m = rint(t * as_type<float>((257u - e) << 23));
    return m * as_type<float>((e - 3u) << 23);
}
inline float nv_act(device const float* a, uint i, float gs) {
    // dispatch_flat uses a multiple of 32 threads. XOR by 1, 2, 4
    // and 8 stays in the same 16-value block, including a last
    // block that fills only half of a SIMD-group.
    float x = a[i];
    uint xa = nv_abs_bits(x);
    uint mb = xa;
#pragma unroll
    for (ushort k = 1; k < 16; k <<= 1) mb = max(mb, simd_shuffle_xor(mb, k));
    float t = as_type<float>(mb) * 0.16666667163372040f;
    t = t * gs;
    // (An infinite or larger product: the largest scale.)
    if (as_type<uint>(t) > 0x43e00000u) t = 448.f;
    float sf = nv_e4m3(t);
    if (as_type<uint>(sf) == 0u) return 0.f;
    uint xu = as_type<uint>(x);
    // Adjacent lanes have the same scale. Even lanes compute gs / sf,
    // odd lanes sf / gs. Exchange the two correctly rounded values.
    bool odd = (i & 1u) != 0u;
    float own = nv_div(odd ? sf : gs, odd ? gs : sf);
    float other = simd_shuffle_xor(own, 1);
    float av = as_type<float>(xa) * (odd ? other : own);
    uint ab = as_type<uint>(av);
    // 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5: above a code's lower bound, a tie to the even one.
    uint c = uint(ab > 0x3e800000u) + uint(ab >= 0x3f400000u) + uint(ab > 0x3fa00000u) + uint(ab >= 0x3fe00000u)
        + uint(ab > 0x40200000u) + uint(ab >= 0x40600000u) + uint(ab > 0x40a00000u);
    float q = c < 4u ? 0.5f * float(c) : c == 4u ? 2.f : c == 5u ? 3.f : c == 6u ? 4.f : 6.f;
    float r = nv_bf16(q * (odd ? own : other));
    // (A NaN reads as +0.)
    uint sign = xa == 0u && (xu & 0x7fffffffu) > 0x7f800000u ? 0u : xu & 0x80000000u;
    return as_type<float>(as_type<uint>(r) | sign);
}
kernel void dec_nvfp4_act(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* out [[buffer(2)]],
                          constant float4& p [[buffer(3)]], constant uint& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    out[i] = nv_act(a, i, p.x);
}
// Several tokens (grid y): ts = strides of a, b, out.
kernel void dec_nvfp4_act_t(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* out [[buffer(2)]],
                            constant float4& p [[buffer(3)]], constant uint& n [[buffer(4)]], constant uint4& ts [[buffer(5)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x, t = gid.y;
    if (i >= n) return;
    (out + (ulong)t * ts.z)[i] = nv_act(a + (ulong)t * ts.x, i, p.x);
}
