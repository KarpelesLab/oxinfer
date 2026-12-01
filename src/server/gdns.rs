//! `g-dns.net` names: a DNS name for an IP address, `<base32 of the address>.g-dns.net`, that
//! resolves back to that address. The label is the address's bytes (4 for IPv4, 16 for IPv6) in
//! lowercase RFC 4648 base32 without padding. A certificate authority that only certifies names
//! can so certify a machine that has an address and no name of its own ([`super::acme`]).

use std::net::IpAddr;

/// The zone the names live in.
pub const ZONE: &str = "g-dns.net";

const ALPHABET: &[u8; 32] = b"abcdefghijklmnopqrstuvwxyz234567";

/// Lowercase base32 (RFC 4648) without padding.
fn base32(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(5) * 8);
    let (mut acc, mut bits) = (0u32, 0u32);
    for &b in data {
        acc = (acc << 8) | b as u32;
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(ALPHABET[((acc >> bits) & 31) as usize] as char);
        }
    }
    if bits > 0 {
        out.push(ALPHABET[((acc << (5 - bits)) & 31) as usize] as char);
    }
    out
}

/// The name of `ip` (an IPv4-mapped IPv6 address has its IPv4 address's name).
pub fn name(ip: IpAddr) -> String {
    let label = match super::tls::canonical(ip) {
        IpAddr::V4(a) => base32(&a.octets()),
        IpAddr::V6(a) => base32(&a.octets()),
    };
    format!("{label}.{ZONE}")
}

/// The address a g-dns name stands for (None: not such a name).
pub fn address(name: &str) -> Option<IpAddr> {
    let label = name
        .trim_end_matches('.')
        .to_ascii_lowercase()
        .strip_suffix(ZONE)?
        .strip_suffix('.')?
        .to_string();
    let mut bytes = Vec::new();
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in label.bytes() {
        let v = ALPHABET.iter().position(|a| *a == c)? as u32;
        acc = (acc << 5) | v;
        bits += 5;
        if bits >= 8 {
            bits -= 8;
            bytes.push((acc >> bits) as u8);
        }
    }
    // (What is left is the last character's padding: zero bits.)
    if acc & ((1 << bits) - 1) != 0 {
        return None;
    }
    match bytes.len() {
        4 if label.len() == 7 => Some(IpAddr::from(<[u8; 4]>::try_from(bytes).ok()?)),
        16 if label.len() == 26 => Some(IpAddr::from(<[u8; 16]>::try_from(bytes).ok()?)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Vectors from the bits (five at a time, `a` = 0 .. `z` = 25, `2` = 26 .. `7` = 31), each
    /// the same as another implementation of RFC 4648 gives (Python's `base64.b32encode` of
    /// the address's bytes, lowercased, the padding dropped).
    #[test]
    fn known_names() {
        let n = |s: &str| name(s.parse().unwrap());
        // a8 64 f4 fb = 10101 00001 10010 01111 01001 11110 11(000)
        assert_eq!(n("168.100.244.251"), "vbspj6y.g-dns.net");
        // a8 64 fe 00 = 10101 00001 10010 01111 11100 00000 00(000)
        assert_eq!(n("168.100.254.0"), "vbsp4aa.g-dns.net");
        // 7f 00 00 01 = 01111 11100 00000 00000 00000 00000 01(000)
        assert_eq!(n("127.0.0.1"), "p4aaaai.g-dns.net");
        assert_eq!(n("0.0.0.0"), "aaaaaaa.g-dns.net");
        assert_eq!(n("255.255.255.255"), "777777y.g-dns.net");
        // 125 zero bits, then 001(00).
        assert_eq!(n("::1"), format!("{}e.g-dns.net", "a".repeat(25)));
        // 20 01 0d b8 00 = 00100 00000 00000 10000 11011 01110 00000 00000, ten zero bytes,
        // then 01 = 00000 001(00).
        assert_eq!(n("2001:db8::1"), format!("eaaq3oaa{}ae.g-dns.net", "a".repeat(16)));
        // An IPv4-mapped address is the IPv4 address.
        assert_eq!(n("::ffff:168.100.244.251"), "vbspj6y.g-dns.net");
    }

    #[test]
    fn names_decode_back() {
        for a in [
            "168.100.244.251",
            "10.0.0.1",
            "203.0.113.7",
            "::1",
            "2001:db8::1",
            "fe80::1ff:fe23:4567:890a",
        ] {
            let ip: IpAddr = a.parse().unwrap();
            assert_eq!(address(&name(ip)), Some(ip), "{a}");
        }
        assert_eq!(address("VBSPJ6Y.G-DNS.NET."), Some("168.100.244.251".parse().unwrap()));
        for bad in [
            "example.com",
            "g-dns.net",
            ".g-dns.net",
            "vbspj6.g-dns.net",
            "vbspj6z.g-dns.net",
            "vbspj1y.g-dns.net",
            "a.vbspj6y.g-dns.net",
        ] {
            assert_eq!(address(bad), None, "{bad}");
        }
    }
}
