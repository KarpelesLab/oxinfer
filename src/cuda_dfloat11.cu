// DFloat11 (arXiv:2504.11651). A block decodes 4096 bytes of the
// exponent stream. Each thread owns codes *starting* in its 64 bits,
// so the final code can read up to 31 bits from the following thread.
// Descriptor and the guard bytes on the streams are in cuda_dfloat11.rs.
struct DFloat11 {
    const unsigned *bits, *positions, *root;
    const unsigned char *sm, *gaps, *lut;
    unsigned bytes, rows;
};

// Each root entry packs up to three exponents, a two-bit symbol
// count and the number of bits to advance. A zero advance holds a
// continuation offset. The first two continuation pages get
// the same representation. Any further pages use the original LUT.
struct Tables {
    unsigned root[9][256], links[2 * 256];
    unsigned char lengths[256];
};

__device__ __forceinline__ unsigned symbol(unsigned x, unsigned n) {
    return n ? x | (1u << 24) | (n << 26) : 32u << 26; // unused padding
}

__device__ __forceinline__ unsigned link(unsigned x, unsigned n) {
    return x >= 240 ? (255 - x) * 256 : symbol(x, n);
}

__device__ __forceinline__ void prepare(Tables &table, const DFloat11 &q, unsigned t) {
    const unsigned char *lengths = q.lut + q.rows * 256;
    if (t < 256) {
        unsigned v = q.root[t], x = q.lut[t];
        // An empty fast entry denotes a link or unused padding. Link
        // offsets start at the first continuation page, after the root.
        if (!v) v = x >= 240 ? (255 - x) * 256 : 32u << 26;
        table.root[0][t] = v;
        // The final eight bits can contain the start of a code that
        // ends in the next thread. Keep it, but omit any codes starting
        // there. Preserve the full advance so this lane is then done.
        unsigned first = lengths[v & 255], second = lengths[(v >> 8) & 255];
        unsigned count = (v >> 24) & 3;
        #pragma unroll
        for (unsigned left = 1; left < 8; left++) {
            unsigned keep = first >= left ? min(1u, count) : first + second >= left ? min(2u, count) : count;
            table.root[8 - left][t] = (v & 0xfcffffffu) | (keep << 24);
        }
        // Inactive lanes can do the same lookups and emit no symbols.
        table.root[8][t] = 1u << 26;
        table.lengths[t] = lengths[t];
    }
    if (t < min(2u, q.rows - 1) * 256) {
        unsigned x = q.lut[t + 256];
        table.links[t] = link(x, lengths[x]);
    }
}

__device__ __forceinline__ unsigned entry(unsigned window, unsigned position, const Tables &table,
                                         const unsigned char *lut) {
    unsigned index = min(8u, max(56u, position) - 56u);
    unsigned v = table.root[index][window >> 24];
    if (v >> 26) return v;
    unsigned second = v + ((window >> 16) & 255);
    if (second < 512) {
        v = table.links[second];
    } else {
        unsigned x = lut[256 + second];
        v = link(x, table.lengths[x]);
    }
    if (v >> 26) return v;
    unsigned x = lut[256 + v + ((window >> 8) & 255)];
    // At depth four even 240..255 are exponents.
    if (x >= 240) x = lut[(256 - x) * 256 + (window & 255)];
    return symbol(x, table.lengths[x]);
}

__device__ __forceinline__ unsigned next(unsigned a, unsigned b, unsigned c, unsigned &p,
                                        const Tables &table, const unsigned char *lut) {
    unsigned w = p < 32 ? __funnelshift_l(b, a, p) : __funnelshift_l(c, b, p);
    unsigned v = entry(w, p, table, lut);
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

__device__ __forceinline__ uint2 expand(unsigned s, unsigned e) {
    return {
        combine(__byte_perm(s, 0, 0x4140), __byte_perm(e, 0, 0x4140)),
        combine(__byte_perm(s, 0, 0x4342), __byte_perm(e, 0, 0x4342))
    };
}

__device__ __forceinline__ unsigned inclusive(unsigned x, unsigned lane) {
    #pragma unroll
    for (unsigned delta = 1; delta < 32; delta *= 2) {
        unsigned prev = __shfl_up_sync(0xffffffff, x, delta);
        if (lane >= delta) x += prev;
    }
    return x;
}

// Target three resident blocks on recent GPUs. With an all-one-bit
// stream the dynamic scratch is larger, but the whole block (static
// and dynamic storage together) still fits in 48 KiB.
extern "C" __global__ void
#if __CUDA_ARCH__ >= 800
__launch_bounds__(512, 3)
#endif
dfloat11(DFloat11 q, unsigned short *__restrict__ dst) {
    __shared__ unsigned warps[16];
    __shared__ Tables table;
    extern __shared__ unsigned scratch[];
    // Match alignment with q.sm so both arrays admit the same word loads.
    unsigned start = q.positions[blockIdx.x], end = q.positions[blockIdx.x + 1];
    unsigned char *exponent = reinterpret_cast<unsigned char *>(scratch) + (start & 3);
    const unsigned t = threadIdx.x, id = blockIdx.x * 512 + t;
    prepare(table, q, t);

    // MSB-first five-bit gaps. The last entry fits in a byte but the
    // same two-byte read is safe for all entries (one guard byte).
    unsigned j = id * 5;
    unsigned g = (q.gaps[j / 8] * 256u + q.gaps[j / 8 + 1]) >> (11 - j % 8) & 31;
    unsigned a = 0, b = 0, c = 0;
    if (id * 8 < q.bytes) {
        uint2 pair = reinterpret_cast<const uint2 *>(q.bits)[id];
        a = __byte_perm(pair.x, 0, 0x0123);
        b = __byte_perm(pair.y, 0, 0x0123);
        c = __byte_perm(q.bits[id * 2 + 2], 0, 0x0123);
    } else {
        g = 64;
    }
    __syncthreads();

    // Prefix sum of symbol counts, first in each warp then across the
    // 16 warp totals. Decode the symbols into adjacent shared segments.
    // Cache the common case in registers. Only a thread with many
    // short codes has to traverse the rest of its window twice.
    constexpr int cache = 11;
    unsigned data[cache], p = g, n = 0;
    #pragma unroll
    for (int i = 0; i < cache; i++) {
        unsigned v = next(a, b, c, p, table, q.lut);
        // Fetch one line of sign and fraction bytes per thread while
        // the remaining lookups and the prefix sum are still in flight.
        if (i == 4 && t * 128 < end - start)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(q.sm + start + t * 128));
        data[i] = v;
        n += (v >> 24) & 3;
    }
    unsigned tail = p;
    while (p < 64) n += (next(a, b, c, p, table, q.lut) >> 24) & 3;

    unsigned lane = t % 32, warp = t / 32;
    unsigned last = inclusive(n, lane);
    if (lane == 31) warps[warp] = last;
    __syncthreads();
#if __CUDA_ARCH__ >= 800
    // Each warp can sum the preceding totals in one instruction.
    unsigned offset = __reduce_add_sync(0xffffffff, lane < warp ? warps[lane] : 0u);
#else
    if (!warp) {
        unsigned x = inclusive(lane && lane <= 16 ? warps[lane - 1] : 0, lane);
        __syncwarp();
        if (lane < 16) warps[lane] = x;
    }
    __syncthreads();
    unsigned offset = warps[warp];
#endif
    unsigned off = offset + last - n;
    #pragma unroll
    for (int i = 0; i < cache; i++) off = emit(data[i], exponent, off);
    while (tail < 64) off = emit(next(a, b, c, tail, table, q.lut), exponent, off);
    __syncthreads();

    // The final block's output bound discards any symbols from padding.
    // Split off up to three values on either side of the aligned words.
    unsigned lo = (start + 3) & ~3u, hi = end & ~3u;
    if (lo > hi) lo = hi;
    if (start + t < lo)
        dst[start + t] = combine(q.sm[start + t], exponent[t]);
    if (hi + t >= start && hi + t < end)
        dst[hi + t] = combine(q.sm[hi + t], exponent[hi + t - start]);
    // Two independent loads per lane overlap global memory latency.
    unsigned i = lo + t * 4;
    constexpr unsigned stride = 512 * 4;
    for (; i + stride < hi; i += 2 * stride) {
        unsigned s0 = *reinterpret_cast<const unsigned *>(q.sm + i);
        unsigned s1 = *reinterpret_cast<const unsigned *>(q.sm + i + stride);
        unsigned e0 = *reinterpret_cast<const unsigned *>(exponent + (i - start));
        unsigned e1 = *reinterpret_cast<const unsigned *>(exponent + (i - start + stride));
        *reinterpret_cast<uint2 *>(dst + i) = expand(s0, e0);
        *reinterpret_cast<uint2 *>(dst + i + stride) = expand(s1, e1);
    }
    if (i < hi) {
        unsigned s = *reinterpret_cast<const unsigned *>(q.sm + i);
        unsigned e = *reinterpret_cast<const unsigned *>(exponent + (i - start));
        *reinterpret_cast<uint2 *>(dst + i) = expand(s, e);
    }
}
