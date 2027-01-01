//! Dependency-free PNG writer for RGB, RGBA, masks and grayscale. The zlib stored blocks
//! use no compression and work on every target, the browser included.

// Slicing by eight lets each group use independent table lookups. Table k
// includes the effect of k trailing zero bytes on the reflected PNG CRC.
fn crc32(data: &[u8]) -> u32 {
    static TABLE: [[u32; 256]; 8] = {
        let mut t = [[0u32; 256]; 8];
        let mut i = 0;
        while i < 256 {
            let mut v = i as u32;
            let mut k = 0;
            while k < 8 {
                let mut bit = 0;
                while bit < 8 {
                    v = if v & 1 != 0 { 0xEDB8_8320 ^ (v >> 1) } else { v >> 1 };
                    bit += 1;
                }
                t[k][i] = v;
                k += 1;
            }
            i += 1;
        }
        t
    };
    let mut crc = !0u32;
    let (groups, tail) = data.as_chunks::<8>();
    for &[a, b, c, d, e, f, g, h] in groups {
        let [a, b, c, d] = (crc ^ u32::from_le_bytes([a, b, c, d])).to_le_bytes();
        crc = TABLE[7][a as usize]
            ^ TABLE[6][b as usize]
            ^ TABLE[5][c as usize]
            ^ TABLE[4][d as usize]
            ^ TABLE[3][e as usize]
            ^ TABLE[2][f as usize]
            ^ TABLE[1][g as usize]
            ^ TABLE[0][h as usize];
    }
    for &b in tail {
        crc = TABLE[0][((crc as u8) ^ b) as usize] ^ (crc >> 8);
    }
    !crc
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(&out[start..]).to_be_bytes());
}

/// Encodes `rgb` (`width * height * 3` bytes, row-major) as a PNG file.
pub fn encode_rgb(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
    encode(width, height, rgb, 3)
}

/// Encodes `rgba` (`width * height * 4` bytes, row-major, straight alpha) as a PNG file.
pub fn encode_rgba(width: usize, height: usize, rgba: &[u8]) -> Vec<u8> {
    encode(width, height, rgba, 4)
}

/// Encode a binary mask at one bit per pixel. Each row starts on a byte
/// boundary. A nonzero byte becomes a white pixel, zero becomes black.
pub fn encode_mask(width: usize, height: usize, mask: &[u8]) -> Vec<u8> {
    assert!(
        width > 0 && height > 0 && width.checked_mul(height) == Some(mask.len()),
        "pixel buffer does not match the size"
    );
    let stride = width.div_ceil(8);
    let mut png = Png::new(width, height, stride, 1, 0);
    let mut raw = Vec::with_capacity(stride);
    for row in mask.chunks_exact(width) {
        raw.clear();
        for pixels in row.chunks(8) {
            let mut byte = 0u8;
            for (bit, &p) in pixels.iter().enumerate() {
                byte |= u8::from(p != 0) << (7 - bit);
            }
            raw.push(byte);
        }
        png.row(&raw);
    }
    png.finish()
}

/// Encodes 16-bit grayscale `gray` (`width * height` values, row-major) as a PNG file.
pub fn encode_gray16(width: usize, height: usize, gray: &[u16]) -> Vec<u8> {
    assert_eq!(gray.len(), width * height, "pixel buffer does not match the size");
    let mut png = Png::new(width, height, width * 2, 16, 0);
    let mut raw = Vec::with_capacity(width * 2);
    for row in gray.chunks_exact(width) {
        raw.clear();
        raw.extend(row.iter().flat_map(|v| v.to_be_bytes()));
        png.row(&raw);
    }
    png.finish()
}

/// 8-bit truecolour (ch 3) or truecolour with alpha (ch 4).
fn encode(width: usize, height: usize, rgb: &[u8], ch: usize) -> Vec<u8> {
    assert_eq!(rgb.len(), width * height * ch, "pixel buffer does not match the size");
    let mut png = Png::new(width, height, width * ch, 8, if ch == 4 { 6 } else { 2 });
    for row in rgb.chunks_exact(width * ch) {
        png.row(row);
    }
    png.finish()
}

/// Write stored zlib blocks straight into the final IDAT. Their size is
/// known up front, so a retained PNG needs just its file size in memory.
struct Png {
    out: Vec<u8>,
    idat: usize,
    remaining: usize,
    block_left: usize,
    a: u32,
    b: u32,
}

const BLOCK: usize = u16::MAX as usize;

impl Png {
    fn new(width: usize, height: usize, stride: usize, depth: u8, colour: u8) -> Self {
        let remaining = (stride + 1) * height;
        // Two zlib header bytes, five per stored block, four for Adler-32.
        let z = 2 + remaining + 5 * remaining.div_ceil(BLOCK) + 4;
        // PNG signature, three chunk envelopes and IHDR.
        let mut out = Vec::with_capacity(8 + 3 * 12 + 13 + z);
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut ihdr = [0; 13];
        ihdr[..4].copy_from_slice(&(width as u32).to_be_bytes());
        ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
        ihdr[8] = depth;
        ihdr[9] = colour;
        chunk(&mut out, b"IHDR", &ihdr);
        out.extend_from_slice(&(z as u32).to_be_bytes());
        let idat = out.len();
        out.extend_from_slice(b"IDAT\x78\x01");
        Self {
            out,
            idat,
            remaining,
            block_left: 0,
            a: 1,
            b: 0,
        }
    }

    fn row(&mut self, row: &[u8]) {
        // Filter type 0. Block boundaries may split a row or its pixels.
        self.write(&[0]);
        self.write(row);
    }

    fn write(&mut self, mut bytes: &[u8]) {
        assert!(bytes.len() <= self.remaining);
        while !bytes.is_empty() {
            if self.block_left == 0 {
                self.block_left = self.remaining.min(BLOCK);
                let len = self.block_left as u16;
                self.out.push(u8::from(self.block_left == self.remaining));
                self.out.extend_from_slice(&len.to_le_bytes());
                self.out.extend_from_slice(&(!len).to_le_bytes());
            }
            let (part, rest) = bytes.split_at(bytes.len().min(self.block_left));
            self.out.extend_from_slice(part);
            self.block_left -= part.len();
            self.remaining -= part.len();
            bytes = rest;
            // Adler-32: up to 5552 input bytes (even all 255) fit in u32
            // before reducing the two running sums modulo 65521.
            for chunk in part.chunks(5552) {
                for &x in chunk {
                    self.a += x as u32;
                    self.b += self.a;
                }
                self.a %= 65521;
                self.b %= 65521;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        debug_assert_eq!(self.remaining, 0);
        self.out.extend_from_slice(&((self.b << 16) | self.a).to_be_bytes());
        self.out.extend_from_slice(&crc32(&self.out[self.idat..]).to_be_bytes());
        chunk(&mut self.out, b"IEND", &[]);
        self.out
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn crc_matches_the_png_spec_example() {
        // CRC of the IEND chunk type is the well-known AE 42 60 82.
        assert_eq!(super::crc32(b"IEND"), 0xAE42_6082);
    }

    // Golden IDAT checksums from the original encoder, including each
    // block header, all filter bytes, and the big-endian Adler-32.
    #[test]
    fn stored_blocks_match_across_scanline_boundaries() {
        use super::*;
        let check = |png: Vec<u8>, len: usize, crc: u32| {
            assert_eq!(png.len(), len);
            assert_eq!(png.capacity(), len);
            assert_eq!(&png[len - 16..len - 12], &crc.to_be_bytes());
        };
        // Two rows of exactly 65535 bytes. The next two cases split the pixel data.
        check(encode_gray16(32767, 2, &vec![0x1234; 32767 * 2]), 131143, 0xfa80_84fe);
        check(encode_rgb(21845, 1, &vec![255; 65535]), 65609, 0xef65_c0ad);
        let rgba = (0..320000).map(|i| i as u8).collect::<Vec<_>>();
        check(encode_rgba(40000, 2, &rgba), 320090, 0x0f37_8f84);
        check(encode_mask(9, 1, &[1, 0, 0, 0, 0, 3, 0, 0, 255]), 71, 0xd72c_dba7);
    }
}
