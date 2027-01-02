layout(push_constant) uniform P {
    uint n_out;  // row length of y (the whole matrix)
    uint n_in;
    uint row0;   // output row of this chunk's first weight row
    uint s_base; // word offset of the chunk's scales in w (Q8: f32, Q4: f16)
    uint o_base; // affine Q4: word offset of the chunk's bf16 offsets in w
    uint gpr;    // affine Q4: offsets per row
    uint gk;     // affine Q4: blocks of 32 per offset group
#ifdef ROUTED
    uint x0;     // word after the route table
    uint stride; // output row width, includes both gate and up
    uint down;   // read per-slot activations instead of per-token inputs
    uint list;   // per-expert groups of slot indices
#endif
} p;

// One chunk of whole weight rows: the values, then the scales, then the offsets, each starting
// on a word. Three storage buffers in all (the Vulkan minimum per stage is four).
layout(set = 0, binding = 0) readonly buffer W { uint w[]; };
layout(set = 0, binding = 1) readonly buffer X { float x[]; };
layout(set = 0, binding = 2) writeonly buffer Y { float y[]; };

float bf16f(uint u) { return uintBitsToFloat(u << 16); }

// Element i of an array of 16-bit values, from the word that holds it.
uint u16_at(uint word, uint i) { return (word >> ((i & 1u) * 16u)) & 0xffffu; }

float f16f(uint h) {
    uint e = (h >> 10) & 31u, m = h & 1023u, sign = (h & 0x8000u) << 16;
    if (e == 31u) return uintBitsToFloat(sign | 0x7f800000u | (m << 13));
    if (e == 0u) return uintBitsToFloat(sign | floatBitsToUint(float(m) * 5.9604644775390625e-8));
    return uintBitsToFloat(sign | ((e + 112u) << 23) | (m << 13));
}

#ifdef FMT_IQ
#include "iq.glsl"
#elif defined(FMT_GGUF)
#include "gguf.glsl"
#else
// Eight consecutive weights in a block of 32, shared by the prompt and decode kernels.
void load_w(uint row, uint k0, uint lc, out float v8[8]) {
#if defined(FMT_BF16)
    uint e = (row * p.n_in + k0 + lc * 8u) >> 1;
    for (uint j = 0u; j < 4u; j++) {
        uint u = w[e + j];
        v8[2u * j] = bf16f(u & 0xffffu);
        v8[2u * j + 1u] = bf16f(u >> 16);
    }
#elif defined(FMT_F16)
    uint e = (row * p.n_in + k0 + lc * 8u) >> 1;
    for (uint j = 0u; j < 4u; j++) {
        vec2 pair = unpackHalf2x16(w[e + j]);
        v8[2u * j] = pair.x;
        v8[2u * j + 1u] = pair.y;
    }
#elif defined(FMT_Q8)
    float d = uintBitsToFloat(w[p.s_base + row * (p.n_in >> 5) + (k0 >> 5)]);
    uint e = (row * p.n_in + k0 + lc * 8u) >> 2;
    for (uint j = 0u; j < 2u; j++) {
        uint u = w[e + j];
        for (uint i = 0u; i < 4u; i++) {
            v8[4u * j + i] = float(int(u << (24u - 8u * i)) >> 24) * d;
        }
    }
#else
    uint b = k0 >> 5;
    uint si = row * (p.n_in >> 5) + b;
    float d = f16f(u16_at(w[p.s_base + (si >> 1)], si));
#ifdef FMT_Q4A
    uint oi = row * p.gpr + b / p.gk;
    float m = bf16f(u16_at(w[p.o_base + (oi >> 1)], oi));
#endif
    // Byte j of a block holds element j in its low nibble and element j + 16 in its high one.
    uint e = (row * (p.n_in >> 1) + b * 16u + (lc & 1u) * 8u) >> 2;
    uint sh = lc < 2u ? 0u : 4u;
    for (uint j = 0u; j < 2u; j++) {
        uint u = w[e + j] >> sh;
        for (uint i = 0u; i < 4u; i++) {
            // precise: the product and the offset's addition stay two operations, as on the CPU.
            precise float v = float(int((u >> (8u * i)) & 15u) - 8) * d;
#ifdef FMT_Q4A
            v = v + m;
#endif
            v8[4u * j + i] = v;
        }
    }
#endif
}
#endif
