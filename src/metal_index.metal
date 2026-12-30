#include <metal_stdlib>
using namespace metal;

// Like kernels::dot, round the products and the sums separately. The
// library is also compiled without fast math to keep the reduction order.
#pragma clang fp contract(off)

struct IndexDims {
    uint rows;
    uint stride;
    uint heads;
    uint positions;
};

// Each thread scores one (query, position). A group shares 32 keys
// across up to eight queries. Transpose the float4s as they come in
// so neighbouring threads read neighbouring keys at every step.
kernel void m5_index(device const packed_float4* q [[buffer(0)]],
                     device const float* w [[buffer(1)]],
                     device const packed_float4* keys [[buffer(2)]],
                     device float* out [[buffer(3)]],
                     device const uint* counts [[buffer(4)]],
                     constant IndexDims& dims [[buffer(5)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint2 threads [[threads_per_threadgroup]]) {
    uint nt = threads.x;
    uint p0 = group.y * 32;
    threadgroup float4 k[32][32];
    for (uint i = tid; i < 32 * 32; i += nt) {
        if (p0 + i / 32 < dims.positions)
            k[i % 32][i / 32] = keys[p0 * 32 + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lane = tid % 32;
    uint p = p0 + lane, row = group.x * (nt / 32) + tid / 32;
    if (row >= dims.rows || p >= counts[row]) return;

    float score = 0.0f;
    for (uint h = 0; h < dims.heads; h += 4) {
        uint head = row * dims.heads + h;
        float4 lo[4] = {}, hi[4] = {};
        #pragma unroll
        for (uint i = 0; i < 16; i++) {
            float4 a = k[2 * i][lane], b = k[2 * i + 1][lane];
            #pragma unroll
            for (uint j = 0; j < 4; j++) {
                uint offset = (head + j) * 32 + 2 * i;
                lo[j] += float4(q[offset]) * a;
                hi[j] += float4(q[offset + 1]) * b;
            }
        }
        #pragma unroll
        for (uint j = 0; j < 4; j++) {
            float4 a = lo[j], b = hi[j];
            float s = a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
            score += w[head + j] * (s > 0.0f ? s : 0.0f);
        }
    }
    out[row * dims.stride + p] = score;
}
