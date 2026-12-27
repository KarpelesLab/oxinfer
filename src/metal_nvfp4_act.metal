// ---- The values an NVFP4 kernel reads of `a` (`Ew::Nvfp4Act`, `crate::glimmer::nvfp4_act`, bit
// for bit; p.x = gs = 1 / the activation scale): per block of 16 values, each rounded to bf16,
// the scale `e4m3(min((max * (1/6)) * gs, 448))`, then each value's nearest E2M1 code of
// `x * (gs / scale)` times `scale / gs`, rounded to bf16. n a multiple of 16, out not a.
// A library of its own (`format_kernels_src("NVFP4ACT")`), compiled when a model asks for it;
// its functions (`nv_act`, `nv_act_v`) are the decode source's, beside the AddNorm that also
// quantizes its output with them (`dec_add_norm_q`).
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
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
