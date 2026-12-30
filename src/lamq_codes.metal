#include <metal_stdlib>
using namespace metal;

// A group of eight codebook weights. Expert codes can begin at any
// byte offset, including within a packed cold-cache slot.
inline uint lq_word(device const uchar* p) {
    return as_type<uint>(*(device const packed_uchar4*)p);
}

struct Codes { float4 a; float4 b; };
template <typename TT>
inline float4 lq_lookup(TT tab, uint4 i) {
    return float4(tab[i.x], tab[i.y], tab[i.z], tab[i.w]);
}

template <typename TT>
inline Codes lq_rtr(uint k, device const uchar* q, uint rb, uint g, TT tab) {
    // The lowest 12-bit window is the group's last column. Eight
    // windows span 12 + 7*k bits, at most five bytes. Near the end
    // of a row, zero-extend without reading the next row.
    uint remaining = (g + 1u) * k;
    device const uchar* p = q + (rb - remaining);
    uint lo;
    if (remaining >= 4u) {
        lo = lq_word(p);
    } else {
        lo = uint(p[0]);
        if (remaining > 1u) lo |= uint(p[1]) << 8;
        if (remaining > 2u) lo |= uint(p[2]) << 16;
    }
    uint next = remaining > 4u ? uint(p[4]) : 0u;
    uint hi = (lo >> (4u * k)) | (next << (32u - 4u * k));
    uint4 shifts = uint4(3u, 2u, 1u, 0u) * k;
    return Codes{lq_lookup(tab, (uint4(hi) >> shifts) & 4095u),
                 lq_lookup(tab, (uint4(lo) >> shifts) & 4095u)};
}

template <typename TT>
inline Codes lq_lm(uint b, device const uchar* q, uint g, TT tab) {
    // The group occupies b bytes (4 to 8), so its first and last
    // words hold the first and last four indices respectively.
    device const uchar* p = q + g * b;
    uint lo = lq_word(p), hi = lq_word(p + b - 4u) >> (32u - 4u * b);
    uint4 shifts = uint4(0u, 1u, 2u, 3u) * b;
    uint mask = (1u << b) - 1u;
    return Codes{lq_lookup(tab, (uint4(lo) >> shifts) & mask),
                 lq_lookup(tab, (uint4(hi) >> shifts) & mask)};
}
