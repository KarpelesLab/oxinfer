//! What the operating system tells of this machine's network: its addresses, and for the
//! interface a connection leaves by, its MTU and link speed. Linux only (`/proc`, `/sys`: no
//! system call beyond reading files, so the libc-free static build has it too); elsewhere a
//! node knows the addresses its connections use and those its peers see it at.

use std::net::IpAddr;

/// An interface as far as a link's figures go.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Iface {
    pub name: String,
    /// The interface's MTU in bytes.
    pub mtu: Option<u32>,
    /// Its negotiated speed in Mb/s (None: not reported, as for Wi-Fi and virtual interfaces).
    pub speed_mbps: Option<u64>,
}

/// One line of the kernel's IPv4 routing table: a directly connected network.
#[cfg(any(target_os = "linux", target_os = "fullrust"))]
fn connected_routes() -> Vec<(String, u32, u32)> {
    let Ok(text) = std::fs::read_to_string("/proc/net/route") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 8 {
            continue;
        }
        // (Destination, gateway and mask are the address's bytes in memory order, as hex.)
        let word = |s: &str| {
            u32::from_str_radix(s, 16)
                .ok()
                .map(|x| u32::from(std::net::Ipv4Addr::from(x.to_ne_bytes())))
        };
        let (Some(dest), Some(gw), Some(mask)) = (word(f[1]), word(f[2]), word(f[7])) else {
            continue;
        };
        if gw == 0 && mask != 0 {
            out.push((f[0].to_string(), dest, mask));
        }
    }
    out
}

/// This machine's IPv4 addresses, loopback left out (Linux: the kernel's local table).
pub(crate) fn local_addrs() -> Vec<IpAddr> {
    #[cfg(any(target_os = "linux", target_os = "fullrust"))]
    {
        let Ok(text) = std::fs::read_to_string("/proc/net/fib_trie") else {
            return Vec::new();
        };
        // "|-- 10.0.0.5" followed by "/32 host LOCAL": an address of this machine.
        let mut out: Vec<IpAddr> = Vec::new();
        let mut last: Option<std::net::Ipv4Addr> = None;
        for line in text.lines() {
            let t = line.trim_start_matches([' ', '|', '+', '-']).trim();
            if let Some(ip) = t.split_whitespace().next().and_then(|a| a.parse::<std::net::Ipv4Addr>().ok())
                && line.contains("--")
            {
                last = Some(ip);
            } else if t.starts_with("/32 host LOCAL") {
                if let Some(ip) = last.take()
                    && !ip.is_loopback()
                    && !out.contains(&IpAddr::V4(ip))
                {
                    out.push(IpAddr::V4(ip));
                }
            } else {
                last = None;
            }
        }
        out
    }
    #[cfg(not(any(target_os = "linux", target_os = "fullrust")))]
    Vec::new()
}

/// The interface that holds local address `local` (Linux; None elsewhere or when not found).
pub(crate) fn iface_of(local: IpAddr) -> Option<Iface> {
    #[cfg(any(target_os = "linux", target_os = "fullrust"))]
    {
        let IpAddr::V4(v4) = local else { return None };
        let a = u32::from(v4);
        let name = connected_routes()
            .into_iter()
            .filter(|(_, dest, mask)| a & mask == *dest)
            .max_by_key(|(_, _, mask)| mask.count_ones())?
            .0;
        let read = |f: &str| std::fs::read_to_string(format!("/sys/class/net/{name}/{f}")).ok();
        let mtu = read("mtu").and_then(|s| s.trim().parse().ok());
        // (-1 or an error where the driver has no speed.)
        let speed_mbps = read("speed")
            .and_then(|s| s.trim().parse::<i64>().ok())
            .filter(|s| *s > 0)
            .map(|s| s as u64);
        Some(Iface { name, mtu, speed_mbps })
    }
    #[cfg(not(any(target_os = "linux", target_os = "fullrust")))]
    {
        let _ = local;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_what_the_system_has() {
        // Whatever the machine: no panic, no loopback, and an interface for each address found.
        for a in local_addrs() {
            assert!(!a.is_loopback());
            if let Some(i) = iface_of(a) {
                assert!(!i.name.is_empty());
            }
        }
        assert_eq!(iface_of("127.0.0.1".parse().unwrap()), None);
    }
}
