//! Base64 (standard and URL-safe alphabets) for inline media and API responses.

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

const DIGIT: [u8; 256] = {
    let mut table = [u8::MAX; 256];
    let mut i = 0;
    while i < ALPHABET.len() {
        table[ALPHABET[i] as usize] = i as u8;
        i += 1;
    }
    table[b'-' as usize] = 62;
    table[b'_' as usize] = 63;
    table
};

/// Decodes base64 with either alphabet. Whitespace and padding are ignored.
/// Decode full groups directly from the input to avoid a second copy of large uploads.
pub(crate) fn decode(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len().div_ceil(4) * 3);
    let mut bytes = s.as_bytes();
    while let Some((group, rest)) = bytes.split_first_chunk::<4>() {
        let [a, b, c, d] = group.map(|ch| DIGIT[ch as usize]);
        if a | b | c | d >= 64 {
            break;
        }
        out.extend_from_slice(&[a << 2 | b >> 4, b << 4 | c >> 2, c << 6 | d]);
        bytes = rest;
    }
    // A partial group, padding or a wrapped payload.
    let mut acc = 0u32;
    let mut bits = 0;
    for &ch in bytes {
        let d = DIGIT[ch as usize];
        if d >= 64 {
            if ch.is_ascii_whitespace() || ch == b'=' {
                continue;
            }
            return None;
        }
        acc = (acc << 6) | u32::from(d);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    // A single final digit does not encode a byte.
    (bits != 6).then_some(out)
}

/// Encodes with the standard alphabet and padding.
pub(crate) fn encode(bytes: &[u8]) -> String {
    let mut out = Vec::with_capacity(bytes.len().div_ceil(3) * 4);
    encode_into(bytes, &mut out);
    String::from_utf8(out).expect("base64 is ASCII")
}

/// Appends one padded base64 value to an existing output.
pub(crate) fn encode_into(bytes: &[u8], out: &mut Vec<u8>) {
    let (groups, tail) = bytes.as_chunks::<3>();
    let encode = |a: u8, b: u8, c: u8| [a >> 2, (a & 3) << 4 | b >> 4, (b & 15) << 2 | c >> 6, c & 63].map(|i| ALPHABET[i as usize]);
    for &[a, b, c] in groups {
        out.extend_from_slice(&encode(a, b, c));
    }
    if !tail.is_empty() {
        let mut last = encode(tail[0], tail.get(1).copied().unwrap_or(0), 0);
        last[tail.len() + 1..].fill(b'=');
        out.extend_from_slice(&last);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let bytes = (0..=255).collect::<Vec<u8>>();
        for len in 0..=bytes.len() {
            let text = encode(&bytes[..len]);
            assert_eq!(decode(&text).as_deref(), Some(&bytes[..len]));
            let url = text.trim_end_matches('=').replace('+', "-").replace('/', "_");
            assert_eq!(decode(&url).as_deref(), Some(&bytes[..len]));
            let mut wrapped = String::new();
            for (i, ch) in text.chars().enumerate() {
                wrapped.push(ch);
                if i % 9 == 6 {
                    wrapped.push_str("\r\n ");
                }
            }
            assert_eq!(decode(&wrapped).as_deref(), Some(&bytes[..len]));
        }
        assert_eq!(encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(encode(b"fo"), "Zm8=");
        assert_eq!(encode(b"f"), "Zg==");
        assert_eq!(decode("Zm9vY=\nm\tFy").unwrap(), b"foobar");
        for bad in ["a", "Zm9vY", "Zm9v!", "Zm9v☃", "Z!9v", "Zm9vY\tm!Fy"] {
            assert!(decode(bad).is_none(), "{bad}");
        }
    }
}
