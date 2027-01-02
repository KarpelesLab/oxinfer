// Raw GGUF blocks. gpr is the row stride in bytes and gk the ggml type ID.
// The file stores several odd multiples of a half word per block, including
// Q8_0 (34 bytes) and Q6_K (210 bytes). All scalar loads stay in bounds at
// the end of the final block without relying on robust buffer access.
uint u8b(uint i) { return (w[i >> 2u] >> ((i & 3u) * 8u)) & 255u; }
int i8b(uint i) { return int(u8b(i) << 24u) >> 24; }
uint u16b(uint i) { return u16_at(w[i >> 2u], i >> 1u); }
float f16b(uint i) { return f16f(u16b(i)); }

// KVALUES_IQ4NL as four packed words. A dynamically indexed array of
// sixteen integers can spill to local memory on every nibble lookup.
int iq4(uint a) {
    uint lo = a < 4u ? 0xbfad9881u : 0xf6eaddcfu;
    uint hi = a < 12u ? 0x26190d01u : 0x71594535u;
    return int((a < 8u ? lo : hi) << (24u - 8u * (a & 3u))) >> 24;
}

// See ggml::dequantize_row. Each group of eight shares its scales and bit
// offsets. Keep the product separate from the additive bias as on the host.
// With no specialization, read the GGML type from the dispatch as usual.
layout(constant_id=0) const uint weight_type = 0xffffffffu;
void load_w(uint row, uint k0, uint lc, out float v8[8]) {
    uint fmt = weight_type == 0xffffffffu ? p.gk : weight_type;
    uint start = row * p.gpr;
    uint j = lc * 8u;
    uint block32 = k0 / 32u;
    uint block256 = k0 / 256u;
    uint g = block32 % 8u; // group of 32 in a K block
    uint sub = 2u * g + lc / 2u; // group of 16
#ifdef ROUTED
    if (fmt == 30u) { // BF16 in the same resident bank layout as other GGUF types
        uint e = row * p.n_in + k0 + j;
        for (uint i = 0u; i < 8u; i++) v8[i] = bf16f(u16b(2u * (e + i)));
        return;
    }
#endif
    if (fmt <= 1u) { // F32, F16
        uint e = row * p.n_in + k0 + j;
        for (uint i = 0u; i < 8u; i++) {
            v8[i] = fmt == 0u ? uintBitsToFloat(w[e + i]) : f16b(2u * (e + i));
        }
    } else if (fmt == 39u) { // MXFP4, one E8M0 scale and 16 pairs of E2M1 nibbles
        uint b = start + block32 * 17u;
        uint e = u8b(b);
        float d = uintBitsToFloat(e < 2u ? 0x200000u << e : (e - 1u) << 23u);
        for (uint i = 0u; i < 8u; i++) {
            uint a = (u8b(b + 1u + j % 16u + i) >> (4u * (lc / 2u))) & 15u;
            // KVALUES_MXFP4 stores doubled magnitudes, the scale above is halved.
            int v = int((0xc8643210u >> (4u * (a & 7u))) & 15u);
            v8[i] = d * float(a < 8u ? v : -v);
        }
    } else if (fmt == 8u) { // Q8_0
        uint b = start + block32 * 34u;
        float d = f16b(b);
        for (uint i = 0u; i < 8u; i++) v8[i] = d * float(i8b(b + 2u + j + i));
    } else if (fmt < 8u || fmt == 20u || fmt == 23u) { // Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS
        bool five = fmt == 6u || fmt == 7u;
        bool affine = fmt == 3u || fmt == 7u;
        bool iq = fmt >= 20u;
        uint head = affine ? 4u : 2u;
        uint size = head + (five ? 20u : 16u);
        uint b = start + (fmt == 23u ? block256 * 136u : block32 * size);
        float d = f16b(b);
        float m = affine ? f16b(b + 2u) : 0.0;
        uint q = b + head + (five ? 4u : 0u);
        if (fmt == 23u) {
            uint ls = (u8b(b + 4u + g / 2u) >> (4u * (g % 2u))) & 15u;
            uint hs = (u16b(b + 2u) >> (2u * g)) & 3u;
            d *= float(int(ls | (hs << 4u)) - 32);
            q = b + 8u + g * 16u;
        }
        uint hi = five ? u8b(b + head + lc) : 0u;
        int zero = affine ? 0 : (five ? 16 : 8);
        for (uint i = 0u; i < 8u; i++) {
            uint a = (u8b(q + j % 16u + i) >> (4u * (lc / 2u))) & 15u;
            int value = iq ? iq4(a) : int(a | (((hi >> i) & 1u) << 4u)) - zero;
            precise float f = float(value) * d;
            v8[i] = f + m;
        }
    } else if (fmt == 10u || fmt == 11u) { // Q2_K, Q3_K
        bool three = fmt == 11u;
        uint b = start + block256 * (three ? 110u : 84u);
        uint q = b + (three ? 32u : 16u) + (g / 4u) * 32u + j;
        float d, m;
        if (three) {
            uint ls = (u8b(b + 96u + sub % 8u) >> (4u * (sub / 8u))) & 15u;
            uint hs = (u8b(b + 104u + sub % 4u) >> (2u * (sub / 4u))) & 3u;
            d = f16b(b + 108u) * float(int(ls | (hs << 4u)) - 32);
            m = 0.0;
        } else {
            uint sc = u8b(b + sub);
            d = f16b(b + 80u) * float(sc & 15u);
            m = f16b(b + 82u) * float(sc >> 4u);
        }
        for (uint i = 0u; i < 8u; i++) {
            int value = int((u8b(q + i) >> (2u * (g % 4u))) & 3u);
            if (three && (u8b(b + j + i) & (1u << g)) == 0u) value -= 4;
            precise float f = d * float(value);
            v8[i] = f - m;
        }
    } else if (fmt == 12u || fmt == 13u) { // Q4_K, Q5_K
        bool five = fmt == 13u;
        uint b = start + block256 * (five ? 176u : 144u);
        uint a = u8b(b + 4u + g % 4u);
        uint c = u8b(b + 8u + g % 4u);
        uint e = u8b(b + 12u + g % 4u);
        uint sc = g < 4u ? a & 63u : (e & 15u) | ((a >> 6u) << 4u);
        uint mn = g < 4u ? c & 63u : (e >> 4u) | ((c >> 6u) << 4u);
        float d = f16b(b) * float(sc);
        float m = f16b(b + 2u) * float(mn);
        uint q = b + (five ? 48u : 16u) + (g / 2u) * 32u + j;
        // Both formats have word-aligned rows and blocks. Unpack the
        // four low nibbles and optional high bits together per word.
        for (uint h = 0u; h < 2u; h++) {
            uint bits = (w[(q >> 2u) + h] >> (4u * (g % 2u))) & 0x0f0f0f0fu;
            if (five) {
                uint hi = w[((b + 16u + j) >> 2u) + h];
                bits |= ((hi >> g) & 0x01010101u) << 4u;
            }
            for (uint i = 0u; i < 4u; i++) {
                precise float f = d * float((bits >> (8u * i)) & 255u);
                v8[h * 4u + i] = f - m;
            }
        }
    } else { // Q6_K
        uint b = start + block256 * 210u;
        float d = f16b(b + 208u) * float(i8b(b + 192u + sub));
        uint q = b + (g / 4u) * 64u + (g % 2u) * 32u + j;
        uint hi = b + 128u + (g / 4u) * 32u + j;
        for (uint i = 0u; i < 8u; i++) {
            uint a = (u8b(q + i) >> (4u * ((g / 2u) % 2u))) & 15u;
            uint c = (u8b(hi + i) >> (2u * (g % 4u))) & 3u;
            v8[i] = d * float(int(a | (c << 4u)) - 32);
        }
    }
}
