// DFloat11 (arXiv:2504.11651). A block decodes 4096 bytes of the
// exponent stream. Each thread owns codes *starting* in its 64 bits,
// so the final code can read up to 31 bits from the following thread.
// Descriptor and the guard bytes on the streams are in cuda_dfloat11.rs.
struct DFloat11 {
    const unsigned *bits, *positions, *root;
    const unsigned char *sm, *gaps, *lut;
    unsigned bytes, rows;
};

// Up to three symbols from an eight-bit window. Fall back to one
// when a longer code needs another lookup, or close to the ownership
// boundary where consuming the whole window could steal a symbol.
__device__ __forceinline__ unsigned entry(unsigned window, unsigned position, const unsigned *root,
                                         const unsigned char *lut, unsigned rows) {
    unsigned v = root[window >> 24];
    if (v >> 24 && position + (v >> 26) <= 64) return v;
    unsigned x = lut[window >> 24];
    #pragma unroll
    for (int shift = 16; shift >= 0; shift -= 8) {
        if (x < 240) break;
        x = lut[(256 - x) * 256 + ((window >> shift) & 255)];
    }
    // At depth four even 240..255 are exponents.
    unsigned n = lut[rows * 256 + x];
    if (!n) return 32u << 26; // skip unused padding entries
    return x | (1u << 24) | (n << 26);
}

__device__ __forceinline__ unsigned next(unsigned a, unsigned b, unsigned c, unsigned &p,
                                        const unsigned *root, const unsigned char *lut, unsigned rows) {
    unsigned w = p < 32 ? __funnelshift_l(b, a, p) : __funnelshift_l(c, b, p);
    unsigned v = entry(w, p, root, lut, rows);
    p += v >> 26;
    return v;
}

__device__ __forceinline__ unsigned emit(unsigned v, unsigned char *out, unsigned i) {
    unsigned count = (v >> 24) & 3;
    if (count >= 1) out[i] = v;
    if (count >= 2) out[i + 1] = v >> 8;
    if (count == 3) out[i + 2] = v >> 16;
    return i + count;
}

// Sign / fraction bytes and exponent bytes expanded to pairs of u16.
__device__ __forceinline__ unsigned combine(unsigned s, unsigned e) {
    return ((s & 0x00800080) << 8) | (s & 0x007f007f) | (e << 7);
}

__device__ __forceinline__ unsigned inclusive(unsigned x, unsigned lane) {
    #pragma unroll
    for (unsigned delta = 1; delta < 32; delta *= 2) {
        unsigned prev = __shfl_up_sync(0xffffffff, x, delta);
        if (lane >= delta) x += prev;
    }
    return x;
}

extern "C" __global__ void dfloat11(DFloat11 q, unsigned short *__restrict__ dst) {
    __shared__ unsigned root[256], warps[16];
    __shared__ __align__(4) unsigned char lut[18 * 256]; // root, <=16 continuations, lengths
    extern __shared__ unsigned scratch[];
    // Match alignment with q.sm so both arrays admit the same word loads.
    unsigned start = q.positions[blockIdx.x], end = q.positions[blockIdx.x + 1];
    unsigned char *exponent = reinterpret_cast<unsigned char *>(scratch) + (start & 3);
    const unsigned t = threadIdx.x, id = blockIdx.x * 512 + t;
    if (t < 256) root[t] = q.root[t];
    for (unsigned i = t; i < (q.rows + 1) * 64; i += 512)
        reinterpret_cast<unsigned *>(lut)[i] = reinterpret_cast<const unsigned *>(q.lut)[i];

    // MSB-first five-bit gaps. The last entry fits in a byte but the
    // same two-byte read is safe for all entries (one guard byte).
    unsigned j = id * 5;
    unsigned g = (q.gaps[j / 8] * 256u + q.gaps[j / 8 + 1]) >> (11 - j % 8) & 31;
    unsigned a = 0, b = 0, c = 0;
    if (id * 8 < q.bytes) {
        a = __byte_perm(q.bits[id * 2], 0, 0x0123);
        b = __byte_perm(q.bits[id * 2 + 1], 0, 0x0123);
        c = __byte_perm(q.bits[id * 2 + 2], 0, 0x0123);
    } else {
        g = 64;
    }
    __syncthreads();

    // Prefix sum of symbol counts, first in each warp then across the
    // 16 warp totals. Decode the symbols into adjacent shared segments.
    // Cache the common case in registers. Only a thread with many
    // short codes has to traverse the rest of its window twice.
    constexpr int cache = 12;
    unsigned data[cache], p = g, n = 0;
    #pragma unroll
    for (int i = 0; i < cache; i++) {
        unsigned v = p < 64 ? next(a, b, c, p, root, lut, q.rows) : 0;
        data[i] = v;
        n += (v >> 24) & 3;
    }
    unsigned tail = p;
    while (p < 64) n += (next(a, b, c, p, root, lut, q.rows) >> 24) & 3;

    unsigned lane = t % 32, warp = t / 32;
    unsigned last = inclusive(n, lane);
    if (lane == 31) warps[warp] = last;
    __syncthreads();
    if (!warp) {
        unsigned x = inclusive(lane && lane <= 16 ? warps[lane - 1] : 0, lane);
        __syncwarp();
        if (lane < 16) warps[lane] = x;
    }
    __syncthreads();
    unsigned off = warps[warp] + last - n;
    #pragma unroll
    for (int i = 0; i < cache; i++) off = emit(data[i], exponent, off);
    while (tail < 64) off = emit(next(a, b, c, tail, root, lut, q.rows), exponent, off);
    __syncthreads();

    // The final block's output bound discards any symbols from padding.
    // Split off up to three values on either side of the aligned words.
    unsigned lo = (start + 3) & ~3u, hi = end & ~3u;
    if (lo > hi) lo = hi;
    if (start + t < lo)
        dst[start + t] = combine(q.sm[start + t], exponent[t]);
    if (hi + t >= start && hi + t < end)
        dst[hi + t] = combine(q.sm[hi + t], exponent[hi + t - start]);
    for (unsigned i = lo + t * 4; i < hi; i += 512 * 4) {
        unsigned s = *reinterpret_cast<const unsigned *>(q.sm + i);
        unsigned e = *reinterpret_cast<const unsigned *>(exponent + (i - start));
        uint2 bits = {
            combine(__byte_perm(s, 0, 0x4140), __byte_perm(e, 0, 0x4140)),
            combine(__byte_perm(s, 0, 0x4342), __byte_perm(e, 0, 0x4342))
        };
        *reinterpret_cast<uint2 *>(dst + i) = bits;
    }
}
