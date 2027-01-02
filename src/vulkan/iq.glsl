// GGUF IQ1, IQ2 and IQ3. One lane reconstructs eight values. Every chunk
// contains the original blocks followed by its format's grid at s_base.
// IQ1 and IQ2 grid entries are two words, IQ3 entries one word each.
// No 8-, 16- or 64-bit storage or integer extensions are needed.
uint byte_at(uint i) { return (w[i >> 2u] >> ((i & 3u) * 8u)) & 255u; }
uint half_at(uint i) { return u16_at(w[i >> 2u], i >> 1u); }
uint pair_at(uint i) { return half_at(i) | (half_at(i + 2u) << 16u); }

// KSIGNS_IQ2XS stores the seven bits with an eighth even-parity bit.
uint signs8(uint seven) { return seven | ((uint(bitCount(seven)) & 1u) << 7u); }
uvec2 grid8(uint idx) {
    uint a = p.s_base + 2u * idx;
    return uvec2(w[a], w[a + 1u]);
}

// With no specialization, read the GGML type from the dispatch as usual.
layout(constant_id=0) const uint weight_type = 0xffffffffu;
void load_w(uint row, uint k0, uint lc, out float v8[8]) {
    uint fmt = weight_type == 0xffffffffu ? p.gk : weight_type;
    uint block = k0 / 256u;
    uint g = (k0 / 32u) % 8u;
    uint lane = 4u * g + lc;
    uint start = row * p.gpr;
    precise float d;
    uvec2 grid;
    uint signs = 0u;
    float delta = 0.0;
    if (fmt == 19u) { // IQ1_S
        uint b = start + block * 50u;
        uint h = half_at(b + 34u + 2u * g);
        grid = grid8(byte_at(b + 2u + lane) | (((h >> (3u * lc)) & 7u) << 8u));
        d = f16f(half_at(b)) * float(1u + 2u * ((h >> 12u) & 7u));
        delta = (h & 0x8000u) == 0u ? 0.125 : -0.125;
    } else if (fmt == 29u) { // IQ1_M, scale spread across four high nibbles
        uint b = start + block * 56u;
        uint scale = (half_at(b + 48u) >> 12u) | ((half_at(b + 50u) >> 8u) & 240u)
            | ((half_at(b + 52u) >> 4u) & 3840u) | (half_at(b + 54u) & 61440u);
        uint shift = 6u * (g % 2u) + 3u * (lc / 2u);
        uint s = (half_at(b + 48u + 2u * (g / 2u)) >> shift) & 7u;
        uint h = byte_at(b + 32u + lane / 2u) >> (4u * (lane % 2u));
        grid = grid8(byte_at(b + lane) | ((h & 7u) << 8u));
        d = f16f(scale) * float(1u + 2u * s);
        delta = (h & 8u) == 0u ? 0.125 : -0.125;
    } else if (fmt == 16u) { // IQ2_XXS
        uint b = start + block * 66u;
        uint aux = pair_at(b + 6u + 8u * g);
        grid = grid8(byte_at(b + 2u + 8u * g + lc));
        signs = signs8((aux >> (7u * lc)) & 127u);
        d = f16f(half_at(b)) * (0.5 + float(aux >> 28u)) * 0.25;
    } else if (fmt == 17u || fmt == 22u) { // IQ2_XS, IQ2_S
        bool xs = fmt == 17u;
        uint b = start + block * (xs ? 74u : 82u);
        uint sc = byte_at(b + (xs ? 66u : 74u) + g);
        d = f16f(half_at(b)) * (0.5 + float((sc >> (4u * (lc / 2u))) & 15u)) * 0.25;
        if (xs) {
            uint q = half_at(b + 2u + 2u * lane);
            grid = grid8(q & 511u);
            signs = signs8(q >> 9u);
        } else {
            uint hi = (byte_at(b + 66u + g) >> (2u * lc)) & 3u;
            grid = grid8(byte_at(b + 2u + lane) | (hi << 8u));
            signs = byte_at(b + 34u + lane);
        }
    } else { // IQ3_XXS, IQ3_S
        bool xxs = fmt == 18u;
        uint b = start + block * (xxs ? 98u : 110u);
        uint q = half_at(b + 2u + 2u * lane);
        uint hi = 0u;
        if (xxs) {
            uint aux = pair_at(b + 66u + 4u * g);
            d = f16f(half_at(b)) * (0.5 + float(aux >> 28u)) * 0.5;
            signs = signs8((aux >> (7u * lc)) & 127u);
        } else {
            uint sc = byte_at(b + 106u + g / 2u) >> (4u * (g % 2u));
            d = f16f(half_at(b)) * float(1u + 2u * (sc & 15u));
            signs = byte_at(b + 74u + lane);
            hi = byte_at(b + 66u + g) >> (2u * lc);
        }
        grid = uvec2(w[p.s_base + (q & 255u) + ((hi & 1u) << 8u)],
                     w[p.s_base + (q >> 8u) + ((hi & 2u) << 7u)]);
    }
    for (uint i = 0u; i < 8u; i++) {
        uint value = (grid[i / 4u] >> (8u * (i % 4u))) & 255u;
        if (fmt == 19u || fmt == 29u) {
            v8[i] = d * (float(int(value << 24u) >> 24) + delta);
        } else {
            float x = d * float(value);
            v8[i] = (signs & (1u << i)) == 0u ? x : -x;
        }
    }
}
