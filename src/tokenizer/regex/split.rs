//! Exact ASCII matches for common ByteLevel split patterns. GGUF
//! emits the same patterns as tokenizer.json, so both paths use these.

pub(crate) const TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub(crate) const TEKKEN_NUM3: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub(crate) const QWEN35: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub(crate) const GPT4O: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub(crate) const QWEN2: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub(crate) const MINICPM5: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub(crate) const LLAMA: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The ASCII part of the splits above. Hand any match that crosses
/// a non-ASCII byte to the full pattern, including its lookahead.
#[derive(Clone, Copy, Debug)]
pub(super) enum Ascii {
    Tekken,
    TekkenNum3,
    Gpt4o,
    Qwen,
    MiniCpm,
    Llama,
}

fn space(b: u8) -> bool {
    matches!(b, b' ' | b'\t'..=b'\r')
}

fn contraction(s: &[u8]) -> Option<usize> {
    if !s.starts_with(b"'") {
        return Some(0);
    }
    // Unicode simple case folding also matches e.g. a long s.
    if !s.iter().take(3).all(u8::is_ascii) {
        return None;
    }
    Some(match s {
        [_, b's' | b'S' | b't' | b'T' | b'm' | b'M' | b'd' | b'D', ..] => 2,
        [_, b'v' | b'V' | b'r' | b'R', b'e' | b'E', ..] | [_, b'l' | b'L', b'l' | b'L', ..] => 3,
        _ => 0,
    })
}

impl Ascii {
    pub(super) fn for_pattern(s: &str) -> Option<Self> {
        Some(match s {
            TEKKEN => Self::Tekken,
            TEKKEN_NUM3 => Self::TekkenNum3,
            GPT4O => Self::Gpt4o,
            QWEN2 | QWEN35 => Self::Qwen,
            MINICPM5 => Self::MiniCpm,
            LLAMA => Self::Llama,
            _ => return None,
        })
    }

    /// A nonempty match at the start of s, or None to run the pattern.
    pub(super) fn match_len(self, s: &[u8]) -> Option<usize> {
        let &first = s.first()?;
        if !first.is_ascii() {
            return None;
        }
        // Let the general engine enforce its limits on very long runs.
        let done = |n: usize| (n < super::MAX_STACK / 4 && s.get(n).is_none_or(u8::is_ascii)).then_some(n);
        if first.is_ascii_digit() {
            let width = match self {
                Self::Llama | Self::Gpt4o => 3,
                Self::MiniCpm => usize::MAX,
                Self::Qwen | Self::Tekken => return Some(1),
                // The VM already scans the full run for right-aligned digits.
                Self::TekkenNum3 => return None,
            };
            return done(s.iter().take(width).take_while(|b| b.is_ascii_digit()).count());
        }
        let cased = matches!(self, Self::Tekken | Self::TekkenNum3 | Self::Gpt4o);
        if !cased && first == b'\'' {
            let n = contraction(s)?;
            if n > 0 {
                return Some(n);
            }
        }

        // An optional non-letter, non-number other than CR/LF, then
        // letters. Tekken and GPT-4o stop at an uppercase after lowercase.
        let mut n = usize::from(!first.is_ascii_alphabetic());
        if !matches!(first, b'\r' | b'\n') && s.get(n).is_some_and(u8::is_ascii_alphabetic) {
            if cased {
                while s.get(n).is_some_and(u8::is_ascii_uppercase) {
                    n += 1;
                }
                while s.get(n).is_some_and(u8::is_ascii_lowercase) {
                    n += 1;
                }
                if matches!(self, Self::Gpt4o) {
                    n += contraction(&s[n..])?;
                }
            } else {
                while s.get(n).is_some_and(u8::is_ascii_alphabetic) {
                    n += 1;
                }
            }
            return done(n);
        }

        // Optional plain space, then punctuation, with attached newlines.
        let start = usize::from(first == b' ');
        n = start;
        while s.get(n).is_some_and(|&b| b.is_ascii() && !space(b) && !b.is_ascii_alphanumeric()) {
            n += 1;
        }
        if n > start {
            while s.get(n).is_some_and(|&b| matches!(b, b'\r' | b'\n') || (cased && b == b'/')) {
                n += 1;
            }
            return done(n);
        }

        // Greedy whitespace through the last newline, or all but the
        // final space before a non-space. A single space always matches.
        let mut newline = 0;
        n = 0;
        while let Some(&b) = s.get(n).filter(|&&b| space(b)) {
            n += 1;
            if matches!(b, b'\r' | b'\n') {
                newline = n;
            }
        }
        done(n)?;
        Some(if newline > 0 {
            newline
        } else if n == s.len() {
            n
        } else {
            (n - 1).max(1)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::Regex;
    use super::*;
    const PATTERNS: [&str; 7] = [QWEN2, QWEN35, LLAMA, MINICPM5, TEKKEN, TEKKEN_NUM3, GPT4O];

    #[test]
    fn ascii_splits_match_the_vm_across_unicode_boundaries() {
        let mut text =
            String::from("ISODate BIGcamelCase aAa, he's I'LL 'd 'VE 'rE ſ'ſ ſſ'R£\r\n/// \u{b}x  !\n /٣4ǁe\u{301} 1234567891\n");
        for b in 0..=127u8 {
            for c in 0..=127u8 {
                text.push(b as char);
                text.push(c as char);
                text.push(' ');
            }
        }
        let alphabet = "Aa19 !,?$\'\r\n\t\u{b}\u{c}/ éßμ京本٣ǅª\u{301}\u{2005}𝕩🤖Ŝſ"
            .chars()
            .collect::<Vec<_>>();
        let mut state = 77u32;
        for _ in 0..30_000 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            text.push(alphabet[state as usize % alphabet.len()]);
        }
        for p in PATTERNS {
            let mut re = Regex::new(p).unwrap();
            assert!(re.split.is_some());
            let ascii = re.find_iter(&text);
            re.split = None;
            let expected = re.find_iter(&text);
            assert_eq!(ascii.len(), expected.len(), "{p}");
            for (a, b) in ascii.into_iter().zip(expected) {
                assert_eq!(a, b, "{p}");
            }
        }
    }

    #[test]
    fn unrecognized_patterns_and_extreme_runs_stay_on_the_vm() {
        assert!(Regex::new(&format!("{QWEN2}|abc")).unwrap().split.is_none());
        assert!(Regex::literal(QWEN2).split.is_none());
        assert_eq!(Ascii::Qwen.match_len(&vec![b'a'; super::super::MAX_STACK / 4]), None);
        assert_eq!(Ascii::Tekken.match_len(&vec![b' '; super::super::MAX_STACK / 4]), None);
    }
}
