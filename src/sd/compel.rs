//! compel-compatible prompt weighting (<https://github.com/damian0815/compel>, version 2.5.1):
//! the prompt grammar of compel's `prompt_parser.py` and the conditioning math of its
//! `embeddings_provider.py` / `compel.py`, with the defaults of its `CompelForSD` /
//! `CompelForSDXL` wrappers, so a prompt written for diffusers + compel conditions the UNet the
//! same way here.
//!
//! Syntax (as compel reads it):
//!
//! - `word+` / `word++` / `word-` / `word--`: weight 1.1^n / 0.9^n (no space before the signs);
//!   `(a phrase)+`, `(a phrase)1.3`, `"a phrase"0.8`, `(a phrase).attend(1.3)`; nesting multiplies.
//!   Bare parentheses do not weight; `\(` / `\)` are literal parentheses.
//! - `("a cat", "a dog").blend(0.7, 0.3)`: a weighted sum of the conditionings (weights
//!   normalized to sum 1 unless the last argument is `no_normalize`).
//! - `("a cat", "a forest").and()` / `.and(1, 0.5)`: the conditionings concatenated along the
//!   tokens, each scaled away from the empty prompt's by its weight.
//! - `cat.swap(dog)` (prompt-to-prompt): compel returns the conditioning of the original text and
//!   diffusers' pipelines ignore the rest, so the original text is what conditions here too.
//! - `withLora(name, 0.5)` / `useLora(...)`: parsed and ignored, as `Compel` does.
//!
//! Weights: a token of weight `w` is `empty + (z - empty) * w`, where `z` is the encoder's output
//! and `empty` that of the empty prompt (tokens of weight 1 are left as they are). A fragment
//! with weight below 1 is also faded out: the prompt is encoded again with that fragment's tokens
//! masked out of the attention, and the two encodings are blended with weights
//! `1 : tan((1 - w) * pi / 2)`. Prompts longer than 75 tokens are split into 77-token chunks
//! (at the last `.` before the limit, else the last `,` `;` `:`, else the last word end), each
//! encoded on its own; positive and negative conditionings are padded to the same length with
//! the empty prompt's encoding. SDXL's pooled embedding is that of the raw prompt string,
//! weighting syntax included (as compel computes it).

use super::clip::{ClipText, ClipTokenizer};
use anyhow::{Result, anyhow, bail};
use std::cell::OnceCell;

/// How the prompts of a Stable Diffusion request are read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum PromptSyntax {
    /// The text as is (diffusers' own prompt encoding; 77 tokens, the rest cut).
    #[default]
    Plain,
    /// compel's weighting syntax, as `CompelForSD` / `CompelForSDXL` set it up: prompts longer
    /// than 77 tokens are encoded in several chunks (`truncate_long_prompts=False`).
    Compel,
    /// compel's syntax with `Compel`'s own default `truncate_long_prompts=True`: 77 tokens.
    CompelTruncate,
}

impl PromptSyntax {
    /// The accepted names, for messages.
    pub const NAMES: &'static str = "plain, compel, compel-truncate";

    /// From a name in [`PromptSyntax::NAMES`] (case-insensitive; `none` is `plain`).
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "plain" | "none" | "" => Self::Plain,
            "compel" => Self::Compel,
            "compel-truncate" | "compel_truncate" => Self::CompelTruncate,
            _ => return None,
        })
    }

    /// The name [`PromptSyntax::parse`] reads.
    pub fn name(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Compel => "compel",
            Self::CompelTruncate => "compel-truncate",
        }
    }

    /// Whether this is one of compel's.
    pub fn is_compel(self) -> bool {
        self != Self::Plain
    }
}

// ---- the parser ------------------------------------------------------------------------------
//
// A transcription of the pyparsing grammar of compel's `build_parser_syntax`, with pyparsing's
// semantics: ordered choice without backtracking into a choice that matched, greedy repetition,
// leading whitespace (" \n\t\r") skipped before every element except where pyparsing does not
// (inside `Combine`, `CharsNotIn`, `NotAny`, `White`). Parse actions that raise something other
// than a `ParseException` (a blend with mismatched weights, `float("abc")`) abort the whole
// parse: those are the `Err`s; a failed match is `Ok(None)`.

/// One fragment of text with its weight.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Frag {
    pub text: String,
    pub weight: f64,
}

impl Frag {
    /// compel's `Fragment(text, weight)`, which unescapes `\(`, `\)` and `\"` every time one is made.
    fn new(text: &str, weight: f64) -> Self {
        let text = if text.contains("\\\"") || text.contains("\\(") || text.contains("\\)") {
            text.replace("\\(", "(").replace("\\)", ")").replace("\\\"", "\"")
        } else {
            text.to_string()
        };
        Self { text, weight }
    }
}

/// The parse tree before flattening.
#[derive(Clone, Debug)]
enum Node {
    Frag(Frag),
    Attn(f64, Vec<Node>),
    Swap(Vec<Node>, Vec<Node>),
    Lora,
}

/// An item of a flattened prompt.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Flat {
    Frag(Frag),
    /// `.swap()`: the original and the edited fragments.
    Swap(Vec<Flat>, Vec<Flat>),
}

/// One term of a conjunction.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Part {
    Prompt(Vec<Flat>),
    /// The prompts (never with a swap), their weights, and whether they are normalized.
    Blend(Vec<Vec<Frag>>, Vec<f64>, bool),
}

/// A parsed prompt: its terms and their weights.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Conjunction {
    pub parts: Vec<Part>,
    pub weights: Vec<f64>,
}

/// An operator argument (`key=value`, a number, or a flag).
#[derive(Clone, Debug)]
enum Opt {
    KeyVal(String),
    Num(f64),
    Flag(String),
}

impl Opt {
    /// Python's `float(option[0])`.
    fn float(&self) -> Result<f64> {
        match self {
            Opt::Num(v) => Ok(*v),
            Opt::KeyVal(s) | Opt::Flag(s) => py_float(s),
        }
    }

    fn first_is(&self, s: &str) -> bool {
        matches!(self, Opt::KeyVal(k) | Opt::Flag(k) if k == s)
    }
}

/// Python's `float()` of a keyword (`[A-Za-z0-9_-]+`): `inf`, `nan`, `infinity` with a sign,
/// else a decimal number.
fn py_float(s: &str) -> Result<f64> {
    let l = s.to_ascii_lowercase();
    let (neg, body) = match l.strip_prefix('-') {
        Some(b) => (true, b),
        None => (false, l.strip_prefix('+').unwrap_or(&l)),
    };
    let v = match body {
        "inf" | "infinity" => f64::INFINITY,
        "nan" => f64::NAN,
        _ if body.starts_with(|c: char| c.is_ascii_digit() || c == '.') => body
            .parse::<f64>()
            .map_err(|_| anyhow!("could not convert string to float: {s:?}"))?,
        _ => bail!("could not convert string to float: {s:?}"),
    };
    Ok(if neg { -v } else { v })
}

/// pyparsing's default whitespace (skipped before most elements).
fn is_skip(c: char) -> bool {
    matches!(c, ' ' | '\n' | '\t' | '\r')
}

/// Python's `string.whitespace`.
fn is_py_ws(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c')
}

/// What `White()` skips before it matches (its whitespace set minus the characters it matches).
fn is_white_skip(c: char) -> bool {
    matches!(
        c,
        '\x0c' | '\u{a0}' | '\u{1680}' | '\u{180e}' | '\u{2000}'..='\u{200b}' | '\u{202f}' | '\u{205f}' | '\u{3000}'
    )
}

/// compel's syntactic characters.
fn is_syntactic(c: char) -> bool {
    matches!(c, '(' | ')' | '"' | ',' | '.' | '+' | '-' | '=')
}

/// Python's `str.isspace()` (what `\s` matches in a `re` pattern on `str`).
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\x1c'..='\x1f')
}

/// Python's `str.expandtabs()` (8 columns), which pyparsing's `parse_string` applies.
fn expandtabs(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut col = 0;
    for c in s.chars() {
        match c {
            '\t' => {
                let n = 8 - col % 8;
                out.extend(std::iter::repeat_n(' ', n));
                col += n;
            }
            '\n' | '\r' => {
                out.push(c);
                col = 0;
            }
            _ => {
                out.push(c);
                col += 1;
            }
        }
    }
    out
}

type Res<T> = Result<Option<(T, usize)>>;

/// Which grammar a quoted string's contents are parsed with.
#[derive(Clone, Copy)]
enum Inner {
    /// `fragment_including_commas_or_periods` (a quoted fragment).
    Fragment,
    /// `prompt` (a quoted prompt of a blend or conjunction).
    Prompt,
}

/// A memoized sub-parse: its result, or the message of its error.
type Memo = std::result::Result<Option<(Vec<Node>, usize)>, String>;

struct Parser {
    s: Vec<char>,
    /// Parenthesized (key 0) and quoted (1, 2) sub-parses by position: pyparsing re-parses them
    /// for every alternative that starts with one, which is exponential in the nesting depth.
    memo: std::cell::RefCell<std::collections::HashMap<(usize, u8), Memo>>,
    /// Recursion depth, bounded so a pathological prompt fails instead of overflowing the stack.
    depth: std::cell::Cell<usize>,
}

const MAX_DEPTH: usize = 256;

impl Parser {
    fn new(s: &str) -> Self {
        Self {
            s: expandtabs(s).chars().collect(),
            memo: Default::default(),
            depth: std::cell::Cell::new(0),
        }
    }

    fn at(&self, p: usize) -> Option<char> {
        self.s.get(p).copied()
    }

    fn skip(&self, mut p: usize) -> usize {
        while self.at(p).is_some_and(is_skip) {
            p += 1;
        }
        p
    }

    /// `Literal(text)` (after whitespace).
    fn lit(&self, p: usize, text: &str) -> Option<usize> {
        let mut q = self.skip(p);
        for c in text.chars() {
            if self.at(q) != Some(c) {
                return None;
            }
            q += 1;
        }
        Some(q)
    }

    fn end(&self, p: usize) -> bool {
        self.skip(p) == self.s.len()
    }

    /// `White()` at `p`: the end of the whitespace run, if there is one.
    fn white(&self, p: usize) -> Option<usize> {
        let mut q = p;
        while self.at(q).is_some_and(is_white_skip) {
            q += 1;
        }
        let start = q;
        while self.at(q).is_some_and(|c| matches!(c, ' ' | '\t' | '\r' | '\n')) {
            q += 1;
        }
        (q > start).then_some(q)
    }

    /// `non_syntax_word`: escaped syntactic characters, `+` / `-` followed by a word character,
    /// and characters that are neither whitespace nor syntactic.
    fn word(&self, p: usize) -> Option<(Node, usize)> {
        let start = self.skip(p);
        let mut q = start;
        loop {
            match (self.at(q), self.at(q + 1)) {
                (Some('\\'), Some(n)) if is_syntactic(n) => q += 2,
                (Some('+' | '-'), next) => {
                    if next.is_none_or(|n| matches!(n, ' ' | '\t' | '\r' | '\n') || is_syntactic(n)) {
                        break;
                    }
                    q += 1;
                }
                (Some(c), _) if !is_py_ws(c) && !is_syntactic(c) => q += 1,
                _ => break,
            }
        }
        (q > start).then(|| {
            let text: String = self.s[start..q].iter().collect();
            (Node::Frag(Frag::new(&text, 1.0)), q)
        })
    }

    /// `free_word`: anything up to whitespace (no whitespace skipped first).
    fn free_word(&self, p: usize) -> Option<(Node, usize)> {
        let mut q = p;
        while self.at(q).is_some_and(|c| !is_py_ws(c)) {
            q += 1;
        }
        (q > p).then(|| {
            let text: String = self.s[p..q].iter().collect();
            (Node::Frag(Frag::new(&text, 1.0)), q)
        })
    }

    /// `pyparsing_common.real | Combine(Optional("-") + Word(nums))`, as a float.
    fn number(&self, p: usize) -> Option<(f64, usize)> {
        let p = self.skip(p);
        let digits = |mut q: usize| {
            let s = q;
            while self.at(q).is_some_and(|c| c.is_ascii_digit()) {
                q += 1;
            }
            (q, q - s)
        };
        // [+-]?(?:\d+\.\d*|\.\d+)
        let q = if matches!(self.at(p), Some('+' | '-')) { p + 1 } else { p };
        let (a, na) = digits(q);
        let real_end = if na > 0 && self.at(a) == Some('.') {
            Some(digits(a + 1).0)
        } else if na == 0 && self.at(q) == Some('.') {
            let (b, nb) = digits(q + 1);
            (nb > 0).then_some(b)
        } else {
            None
        };
        if let Some(e) = real_end {
            let t: String = self.s[p..e].iter().collect();
            return t.parse().ok().map(|v| (v, e));
        }
        // -?\d+
        let q = if self.at(p) == Some('-') { p + 1 } else { p };
        let (e, n) = digits(q);
        if n == 0 {
            return None;
        }
        let t: String = self.s[p..e].iter().collect();
        t.parse().ok().map(|v| (v, e))
    }

    /// `Word(alphanums + "_-")`.
    fn keyword(&self, p: usize) -> Option<(String, usize)> {
        let p = self.skip(p);
        let mut q = p;
        while self.at(q).is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
            q += 1;
        }
        (q > p).then(|| (self.s[p..q].iter().collect(), q))
    }

    /// `QuotedString('"', esc_quote='\\"')`: the unquoted contents.
    fn quoted_raw(&self, p: usize) -> Option<(String, usize)> {
        let p = self.skip(p);
        if self.at(p) != Some('"') {
            return None;
        }
        // `"(?:\\"|[^"\n\r])*"`, leftmost-first: the first bare quote ends it; at a line break
        // or the end, the regex backtracks to the last `\"`, whose quote then closes.
        let mut q = p + 1;
        let mut last_esc = None;
        let close = loop {
            match self.at(q) {
                Some('\\') if self.at(q + 1) == Some('"') => {
                    last_esc = Some(q + 1);
                    q += 2;
                }
                Some('"') => break q,
                Some('\n' | '\r') | None => break last_esc?,
                Some(_) => q += 1,
            }
        };
        let raw: Vec<char> = self.s[p + 1..close].to_vec();
        Some((unquote(&raw).replace("\\\"", "\""), close + 1))
    }

    /// `f` at `p`, computed once per `key`.
    fn memo(&self, p: usize, key: u8, f: impl FnOnce() -> Res<Vec<Node>>) -> Res<Vec<Node>> {
        if let Some(r) = self.memo.borrow().get(&(p, key)) {
            return r.clone().map_err(|e| anyhow!(e));
        }
        let r = f();
        let m: Memo = match &r {
            Ok(v) => Ok(v.clone()),
            Err(e) => Err(format!("{e:#}")),
        };
        self.memo.borrow_mut().insert((p, key), m);
        r
    }

    /// The parse action of a quoted fragment / prompt: its contents re-parsed on their own.
    fn quoted(&self, p: usize, inner: Inner) -> Res<Vec<Node>> {
        self.memo(p, 1 + matches!(inner, Inner::Prompt) as u8, || self.quoted_uncached(p, inner))
    }

    fn quoted_uncached(&self, p: usize, inner: Inner) -> Res<Vec<Node>> {
        let Some((content, q)) = self.quoted_raw(p) else { return Ok(None) };
        let _g = self.enter()?;
        if content.trim().is_empty() {
            return Ok(Some((vec![Node::Frag(Frag::new("", 1.0))], q)));
        }
        let sub = Parser::new(&content.replace('"', "\\\""));
        sub.depth.set(self.depth.get());
        let (nodes, e) = match inner {
            Inner::Fragment => sub.fragments(0, true)?,
            Inner::Prompt => sub.prompt(0)?,
        };
        Ok(sub.end(e).then_some((nodes, q)))
    }

    /// `(` fragments `)`.
    fn paren(&self, p: usize) -> Res<Vec<Node>> {
        self.memo(p, 0, || self.paren_uncached(p))
    }

    fn paren_uncached(&self, p: usize) -> Res<Vec<Node>> {
        let Some(q) = self.lit(p, "(") else { return Ok(None) };
        let _g = self.enter()?;
        let (nodes, q) = self.fragments(q, true)?;
        Ok(self.lit(q, ")").map(|e| (nodes, e)))
    }

    fn enter(&self) -> Result<DepthGuard<'_>> {
        let d = self.depth.get() + 1;
        if d > MAX_DEPTH {
            bail!("the prompt is nested too deeply");
        }
        self.depth.set(d);
        Ok(DepthGuard(&self.depth))
    }

    /// `fragment_including_commas_or_periods` (`commas`) or `fragment_excluding_commas`.
    fn fragments(&self, mut p: usize, commas: bool) -> Result<(Vec<Node>, usize)> {
        let mut out = Vec::new();
        loop {
            let r = if let Some(q) = self.lora(p) {
                Some((vec![Node::Lora], q))
            } else if let Some((n, q)) = self.attention(p)? {
                Some((vec![n], q))
            } else if let Some((n, q)) = self.swap(p)? {
                Some((vec![n], q))
            } else if let Some(r) = self.paren(p)? {
                Some(r)
            } else if let Some(r) = self.quoted(p, Inner::Fragment)? {
                Some(r)
            } else if let Some((n, q)) = self.word(p) {
                Some((vec![n], q))
            } else if commas {
                [",", "."]
                    .iter()
                    .find_map(|t| self.lit(p, t).map(|q| (vec![Node::Frag(Frag::new(t, 1.0))], q)))
            } else {
                None
            };
            match r {
                Some((nodes, q)) => {
                    out.extend(nodes);
                    p = q;
                }
                None => return Ok((out, p)),
            }
        }
    }

    /// `potential_operator_target`: a quoted fragment, a parenthesized one, or a word.
    fn target(&self, p: usize) -> Res<Vec<Node>> {
        if let Some(r) = self.quoted(p, Inner::Fragment)? {
            return Ok(Some(r));
        }
        if let Some(r) = self.paren(p)? {
            return Ok(Some(r));
        }
        Ok(self.word(p).map(|(n, q)| (vec![n], q)))
    }

    /// `Word('+')`, `Word('-')`: the run's weight.
    fn signs(&self, p: usize) -> Option<(f64, usize)> {
        let p = self.skip(p);
        let c = self.at(p).filter(|c| matches!(c, '+' | '-'))?;
        let mut q = p;
        while self.at(q) == Some(c) {
            q += 1;
        }
        let base: f64 = if c == '+' { 1.1 } else { 0.9 };
        Some((base.powf((q - p) as f64), q))
    }

    /// `attention_weight_operator`.
    fn weight_op(&self, p: usize) -> Option<(f64, usize)> {
        self.signs(p).or_else(|| self.number(p))
    }

    /// `attention_explicit | attention_implicit`.
    fn attention(&self, p: usize) -> Res<Node> {
        // target.attend(weight)
        if let Some((t, q)) = self.target(p)?
            && let Some(q) = self.lit(q, ".attend")
            && let Some(q) = self.lit(q, "(")
            && let Some((w, q)) = self.weight_op(q)
            && let Some(q) = self.lit(q, ")")
        {
            return Ok(Some((Node::Attn(w, t), q)));
        }
        // (quoted | parenthesized) weight, no whitespace between
        let t = match self.quoted(p, Inner::Fragment)? {
            Some(r) => Some(r),
            None => self.paren(p)?,
        };
        if let Some((t, q)) = t {
            if self.white(q).is_none()
                && let Some((w, e)) = self.weight_op(q)
            {
                return Ok(Some((Node::Attn(w, t), e)));
            }
            return Ok(None);
        }
        // word+ / word-
        if let Some((n, q)) = self.word(p)
            && self.white(q).is_none()
            && let Some((w, e)) = self.signs(q)
        {
            return Ok(Some((Node::Attn(w, vec![n]), e)));
        }
        Ok(None)
    }

    /// `target.swap(replacement[, options])`.
    fn swap(&self, p: usize) -> Res<Node> {
        let _g = self.enter()?;
        let Some((t, q)) = self.target(p)? else { return Ok(None) };
        let Some(q) = self.lit(q, ".swap").and_then(|q| self.lit(q, "(")) else {
            return Ok(None);
        };
        let (edited, mut q) = self.fragments(q, false)?;
        if let Some(c) = self.lit(q, ",") {
            q = self.options(c)?.1;
        }
        let Some(q) = self.lit(q, ")") else { return Ok(None) };
        let or_empty = |v: Vec<Node>| if v.is_empty() { vec![Node::Frag(Frag::new("", 1.0))] } else { v };
        Ok(Some((Node::Swap(or_empty(t), or_empty(edited)), q)))
    }

    /// `(useLora | withLora)(name[, weight])`.
    fn lora(&self, p: usize) -> Option<usize> {
        let q = self.lit(p, "useLora").or_else(|| self.lit(p, "withLora"))?;
        let q = self.lit(q, "(")?;
        let (_, mut q) = self.keyword(q)?;
        if let Some(c) = self.lit(q, ",")
            && let Some((_, e)) = self.number(c)
        {
            q = e;
        }
        self.lit(q, ")")
    }

    /// One `option`: `key=value`, a number, or a flag.
    fn option(&self, p: usize) -> Option<(Opt, usize)> {
        if let Some((k, q)) = self.keyword(p)
            && let Some(q) = self.lit(q, "=")
            && let Some(e) = self.number(q).map(|(_, e)| e).or_else(|| self.keyword(q).map(|(_, e)| e))
        {
            return Some((Opt::KeyVal(k), e));
        }
        if let Some((v, q)) = self.number(p) {
            return Some((Opt::Num(v), q));
        }
        self.keyword(p).map(|(k, q)| (Opt::Flag(k), q))
    }

    /// `options`: a possibly empty comma-separated list.
    fn options(&self, p: usize) -> Result<(Vec<Opt>, usize)> {
        let mut out = Vec::new();
        let Some((o, mut p)) = self.option(p) else { return Ok((out, p)) };
        out.push(o);
        while let Some(c) = self.lit(p, ",")
            && let Some((o, q)) = self.option(c)
        {
            out.push(o);
            p = q;
        }
        Ok((out, p))
    }

    /// `prompt`: everything, with free words for what nothing else takes.
    fn prompt(&self, mut p: usize) -> Result<(Vec<Node>, usize)> {
        let mut out = Vec::new();
        loop {
            let r = if let Some((n, q)) = self.swap(p)? {
                Some((vec![n], q))
            } else if let Some(q) = self.lora(p) {
                Some((vec![Node::Lora], q))
            } else if let Some((n, q)) = self.attention(p)? {
                Some((vec![n], q))
            } else if let Some(r) = self.quoted(p, Inner::Fragment)? {
                Some(r)
            } else if let Some(r) = self.paren(p)? {
                Some(r)
            } else if let Some((n, q)) = self.free_word(p) {
                Some((vec![n], q))
            } else {
                self.white(p).map(|q| (Vec::new(), q))
            };
            match r {
                Some((nodes, q)) => {
                    out.extend(nodes);
                    p = q;
                }
                None => return Ok((out, p)),
            }
        }
    }

    /// `(a, "b", ...).op(options)` for `op` in `ops`: the items, the operator and its options.
    fn operator(&self, p: usize, ops: &[&str]) -> Res<(Vec<Vec<Node>>, Vec<Opt>)> {
        let Some(mut q) = self.lit(p, "(") else { return Ok(None) };
        let item = |q: usize| -> Res<Vec<Node>> {
            match self.target(q)? {
                Some(r) => Ok(Some(r)),
                None => self.quoted(q, Inner::Prompt),
            }
        };
        let mut items = Vec::new();
        let Some((first, e)) = item(q)? else { return Ok(None) };
        items.push(first);
        q = e;
        while let Some(c) = self.lit(q, ",") {
            match item(c)? {
                Some((it, e)) => {
                    items.push(it);
                    q = e;
                }
                None => break,
            }
        }
        let Some(q) = self.lit(q, ")") else { return Ok(None) };
        let Some(q) = ops.iter().find_map(|op| self.lit(q, op)) else {
            return Ok(None);
        };
        let Some(q) = self.lit(q, "(") else { return Ok(None) };
        let (opts, q) = self.options(q)?;
        Ok(self.lit(q, ")").map(|e| ((items, opts), e)))
    }

    /// A blend's parse action (compel's `Blend(...)`).
    fn blend(items: Vec<Vec<Node>>, mut opts: Vec<Opt>) -> Result<(Vec<Vec<Node>>, Vec<f64>, bool)> {
        let mut normalize = true;
        if opts.last().is_some_and(|o| o.first_is("no_normalize")) {
            normalize = false;
            opts.pop();
        }
        let weights = opts.iter().map(Opt::float).collect::<Result<Vec<_>>>()?;
        let weights = if weights.is_empty() { vec![1.0; items.len()] } else { weights };
        if weights.len() != items.len() {
            bail!("blend: {} prompts but {} weights", items.len(), weights.len());
        }
        if items.iter().flatten().any(|n| matches!(n, Node::Swap(..))) {
            bail!("blend: .swap() cannot be part of a blend");
        }
        Ok((items, weights, normalize))
    }

    /// The whole prompt (compel's `conjunction`).
    fn conjunction(&self) -> Result<Conjunction> {
        // explicit_conjunction: matched at the start, whatever follows.
        if let Some(((items, opts), _)) = self.operator(0, &[".and", ".add"])? {
            let weights = opts.iter().map(Opt::float).collect::<Result<Vec<_>>>()?;
            let weights = if weights.is_empty() { vec![1.0; items.len()] } else { weights };
            if weights.len() != items.len() {
                bail!(".and: {} prompts but {} weights", items.len(), weights.len());
            }
            return flatten(items.into_iter().map(Tree::Prompt).collect(), weights);
        }
        // implicit_conjunction: [loras] (blend | prompt) [loras] end.
        let loras = |mut p: usize| {
            while let Some(q) = self.lora(p) {
                p = q;
            }
            p
        };
        let p = loras(0);
        let (tree, p) = match self.operator(p, &[".blend"])? {
            Some(((items, opts), q)) => {
                let (items, weights, normalize) = Self::blend(items, opts)?;
                (Tree::Blend(items, weights, normalize), q)
            }
            None => {
                let (nodes, q) = self.prompt(p)?;
                (Tree::Prompt(nodes), q)
            }
        };
        let p = loras(p);
        if !self.end(p) {
            bail!("could not parse the prompt at character {} (compel syntax)", self.skip(p) + 1);
        }
        flatten(vec![tree], vec![1.0])
    }
}

struct DepthGuard<'a>(&'a std::cell::Cell<usize>);

impl Drop for DepthGuard<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() - 1);
    }
}

/// pyparsing 3.3's unquoting of a `QuotedString`: `\t` `\n` `\f` `\r` become those characters,
/// and its numeric escapes as its pattern really reads them (the `{3}` / `{2}` / `{4}` counts
/// of its f-string become literal digits): `\` + octal digit + `3` loses its backslash, `\0` is
/// NUL, `\x` + hex digit + `2` and `\u` + hex digit + `4` are that code point.
fn unquote(s: &[char]) -> String {
    let mut out = String::new();
    let mut i = 0;
    let code = |h: char, d: char| char::from_u32(u32::from_str_radix(&format!("{h}{d}"), 16).ok()?);
    while i < s.len() {
        if s[i] == '\\' && i + 1 < s.len() {
            let (n, a, b) = (s[i + 1], s.get(i + 2).copied(), s.get(i + 3).copied());
            let ws = match n {
                't' => Some('\t'),
                'n' => Some('\n'),
                'f' => Some('\x0c'),
                'r' => Some('\r'),
                _ => None,
            };
            if let Some(c) = ws {
                out.push(c);
                i += 2;
                continue;
            }
            if ('0'..='7').contains(&n) && a == Some('3') {
                out.push(n);
                out.push('3');
                i += 3;
                continue;
            }
            if n == '0' {
                out.push('\0');
                i += 2;
                continue;
            }
            if let (Some(h), Some(d)) = (a, b)
                && h.is_ascii_hexdigit()
                && ((n == 'x' && d == '2') || (n == 'u' && d == '4'))
                && let Some(c) = code(h, d)
            {
                out.push(c);
                i += 4;
                continue;
            }
        }
        out.push(s[i]);
        i += 1;
    }
    out
}

/// A conjunction term before flattening.
enum Tree {
    Prompt(Vec<Node>),
    Blend(Vec<Vec<Node>>, Vec<f64>, bool),
}

/// compel's `PromptParser.flatten`: weights multiplied down the tree, adjacent fragments of
/// equal weight joined with a space, empty terms dropped with their weights.
fn flatten(trees: Vec<Tree>, weights: Vec<f64>) -> Result<Conjunction> {
    fn walk(nodes: &[Node], scale: f64, out: &mut Vec<Flat>) {
        for n in nodes {
            match n {
                Node::Frag(f) => out.push(Flat::Frag(Frag::new(&f.text, f.weight * scale))),
                Node::Attn(w, ch) => walk(ch, scale * w, out),
                Node::Swap(o, e) => {
                    let (mut fo, mut fe) = (Vec::new(), Vec::new());
                    walk(o, scale, &mut fo);
                    walk(e, scale, &mut fe);
                    out.push(Flat::Swap(fo, fe));
                }
                Node::Lora => {}
            }
        }
    }
    fn fuse(items: Vec<Flat>) -> Vec<Flat> {
        let mut out: Vec<Flat> = Vec::new();
        for x in items {
            match x {
                Flat::Swap(o, e) => out.push(Flat::Swap(fuse(o), fuse(e))),
                Flat::Frag(f) => match out.last_mut() {
                    Some(Flat::Frag(last)) if last.weight == f.weight => {
                        *last = Frag::new(&format!("{} {}", last.text, f.text), last.weight);
                    }
                    _ => out.push(Flat::Frag(f)),
                },
            }
        }
        out
    }
    let prompt = |nodes: &[Node]| -> Option<Vec<Flat>> {
        let mut v = Vec::new();
        walk(nodes, 1.0, &mut v);
        let v = fuse(v);
        (!v.is_empty()).then_some(v)
    };
    let mut parts = Vec::new();
    let mut ws = Vec::new();
    for (t, w) in trees.iter().zip(&weights) {
        match t {
            Tree::Prompt(nodes) => {
                if let Some(v) = prompt(nodes) {
                    parts.push(Part::Prompt(v));
                    ws.push(*w);
                }
            }
            Tree::Blend(items, bw, normalize) => {
                let flat: Vec<Vec<Flat>> = items.iter().filter_map(|i| prompt(i)).collect();
                if flat.len() != bw.len() {
                    bail!("blend: {} prompts but {} weights", flat.len(), bw.len());
                }
                let mut ps = Vec::new();
                for f in flat {
                    let mut frags = Vec::new();
                    for x in f {
                        match x {
                            Flat::Frag(fr) => frags.push(fr),
                            Flat::Swap(..) => bail!("blend: .swap() cannot be part of a blend"),
                        }
                    }
                    ps.push(frags);
                }
                parts.push(Part::Blend(ps, bw.clone(), *normalize));
                ws.push(*w);
            }
        }
    }
    if parts.is_empty() {
        // compel fails on a prompt with nothing to encode (only LoRA terms): the empty prompt.
        parts.push(Part::Prompt(vec![Flat::Frag(Frag::new("", 1.0))]));
        ws.push(1.0);
    }
    Ok(Conjunction { parts, weights: ws })
}

/// Parses `prompt` as compel does (`Compel.parse_prompt_string`).
pub(crate) fn parse(prompt: &str) -> Result<Conjunction> {
    // compel's `re.sub(r',(\S)', r', \1', prompt)`.
    let chars: Vec<char> = prompt.chars().collect();
    let mut s = String::with_capacity(prompt.len() + 8);
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == ',' && i + 1 < chars.len() && !is_py_space(chars[i + 1]) {
            s.push_str(", ");
            s.push(chars[i + 1]);
            i += 2;
        } else {
            s.push(chars[i]);
            i += 1;
        }
    }
    if s.chars().all(is_py_space) {
        return Ok(Conjunction {
            parts: vec![Part::Prompt(vec![Flat::Frag(Frag::new("", 1.0))])],
            weights: vec![1.0],
        });
    }
    Parser::new(&s).conjunction()
}

/// Checks that `prompt` parses with compel's syntax (the error says where it does not).
pub fn check(prompt: &str) -> Result<()> {
    parse(prompt).map(|_| ())
}

// ---- the conditioning ------------------------------------------------------------------------

/// One text encoder as compel's `EmbeddingsProvider` drives it.
pub struct Provider<'a> {
    tok: &'a ClipTokenizer,
    text: &'a ClipText,
    /// `PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED` (SDXL) rather than
    /// `LAST_HIDDEN_STATES_NORMALIZED` (SD 1.x / 2.x).
    penultimate: bool,
    clip_skip: usize,
    /// `truncate_long_prompts`.
    truncate: bool,
    empty: OnceCell<Vec<f32>>,
}

impl<'a> Provider<'a> {
    pub fn new(tok: &'a ClipTokenizer, text: &'a ClipText, penultimate: bool, truncate: bool) -> Self {
        Self {
            tok,
            text,
            penultimate,
            clip_skip: 1,
            truncate,
            empty: OnceCell::new(),
        }
    }

    /// Width of one token's conditioning.
    pub fn dim(&self) -> usize {
        self.text.hidden
    }

    /// Tokens per chunk (77).
    fn max(&self) -> usize {
        self.tok.max_len
    }

    fn encode(&self, ids: &[u32], mask: Option<&[bool]>) -> Vec<f32> {
        self.text.hidden_states_skip(ids, mask, self.penultimate, self.clip_skip)
    }

    /// `empty_z`: the encoding of `<bos> <eos> <pad>...` (`[77, dim]`).
    pub fn empty(&self) -> &[f32] {
        self.empty.get_or_init(|| {
            let mut ids = vec![self.tok.bos, self.tok.eos];
            ids.resize(self.max(), self.tok.pad);
            self.encode(&ids, None)
        })
    }

    /// `get_token_ids(..., include_start_and_end_markers=False)` of one text.
    fn token_ids(&self, text: &str) -> Vec<u32> {
        let mut ids = self.tok.tokenize(text);
        if self.truncate {
            ids.truncate(self.max().saturating_sub(2));
        }
        ids
    }

    /// `_find_next_best_split_point` with `SplitLongTextMode.SENTENCES`: after the last `.` of
    /// the first `max_length` tokens, else the last `,` `.` `;` `:`, else the last word end.
    fn split_point(&self, ids: &[u32], max_length: usize) -> usize {
        if self.truncate || ids.len() <= max_length {
            return max_length;
        }
        let head = &ids[..max_length];
        let find = |pred: &dyn Fn(&str) -> bool| head.iter().rposition(|&id| pred(self.tok.token_str(id)));
        find(&|t| t == ".</w>")
            .or_else(|| find(&|t| matches!(t, ".</w>" | ",</w>" | ";</w>" | ":</w>")))
            .or_else(|| find(&|t| t.ends_with("</w>")))
            .map_or(max_length, |i| i + 1)
    }

    /// `get_token_ids_and_expand_weights` + `_chunk_and_pad_token_ids`: the token ids in
    /// 77-token chunks (`<bos> ... <eos> <pad>...`), one f32 weight per token, the mask.
    fn chunks(&self, texts: &[&str], weights: &[f64]) -> (Vec<u32>, Vec<f32>, Vec<bool>) {
        let (mut ids, mut ws) = (Vec::new(), Vec::new());
        for (t, &w) in texts.iter().zip(weights) {
            let t = self.token_ids(t);
            ws.extend(std::iter::repeat_n(w as f32, t.len()));
            ids.extend(t);
        }
        let max = self.max();
        let per = max - 2;
        let (mut all, mut all_w) = (Vec::new(), Vec::new());
        let mut rest = &ids[..];
        let mut rest_w = &ws[..];
        loop {
            let sp = self.split_point(rest, per).min(rest.len());
            let start = all.len();
            all.push(self.tok.bos);
            all.extend_from_slice(&rest[..sp]);
            all.push(self.tok.eos);
            all.resize(start + max, self.tok.pad);
            all_w.push(1.0);
            all_w.extend_from_slice(&rest_w[..sp]);
            all_w.resize(start + max, 1.0);
            rest = &rest[sp..];
            rest_w = &rest_w[sp..];
            if self.truncate || rest.is_empty() {
                break;
            }
        }
        let mask = vec![true; all.len()];
        (all, all_w, mask)
    }

    /// `build_weighted_embedding_tensor`: each chunk encoded (with `mask`), then each token of
    /// weight `w != 1` moved to `empty + (z - empty) * w`.
    fn weighted(&self, ids: &[u32], w: &[f32], mask: &[bool]) -> Vec<f32> {
        let (max, d) = (self.max(), self.dim());
        let mut out = Vec::with_capacity(ids.len() * d);
        for c in 0..ids.len() / max {
            let r = c * max..(c + 1) * max;
            let mut z = self.encode(&ids[r.clone()], Some(&mask[r.clone()]));
            let cw = &w[r];
            if cw.iter().any(|&x| x != 1.0) {
                let e = self.empty();
                for (i, &wi) in cw.iter().enumerate() {
                    if wi != 1.0 {
                        for (zv, &ev) in z[i * d..(i + 1) * d].iter_mut().zip(&e[i * d..(i + 1) * d]) {
                            *zv = ev + (*zv - ev) * wi;
                        }
                    }
                }
            }
            out.extend(z);
        }
        out
    }

    /// `_get_token_ranges_for_fragments`: where each fragment's tokens are in `ids` (None for a
    /// fragment without tokens).
    fn ranges(&self, ids: &[u32], texts: &[&str]) -> Result<Vec<Option<(usize, usize)>>> {
        let (max, n, tr) = (self.max(), ids.len(), self.truncate);
        let mut out = Vec::new();
        let mut start = 0usize;
        for (fi, t) in texts.iter().enumerate() {
            let f = self.token_ids(t);
            if f.is_empty() {
                out.push(None);
                continue;
            }
            if tr && start >= max - 1 {
                break;
            }
            loop {
                if start >= n - 1 {
                    if tr {
                        start = n - 1;
                        break;
                    }
                    bail!("compel: could not find the tokens of fragment {fi} ({t:?})");
                }
                if ids[start] == f[0] {
                    break;
                }
                start += 1;
            }
            let mut end = start;
            let mut k = 0;
            loop {
                if end >= n - 1 {
                    if tr {
                        end = n - 1;
                        break;
                    }
                    bail!("compel: could not find the end of fragment {fi} ({t:?})");
                }
                if ids[end] == f[k] {
                    k += 1;
                    if k == f.len() {
                        break;
                    }
                    end += 1;
                } else if !tr && [self.tok.eos, self.tok.pad, self.tok.bos].contains(&ids[end]) {
                    end += 1;
                } else {
                    bail!("compel: token sequence mismatch for fragment {fi} ({t:?})");
                }
            }
            out.push(Some((start, end)));
            start = end + 1;
        }
        Ok(out)
    }

    /// `get_embeddings_for_weighted_prompt_fragments` for one prompt: `[tokens, dim]`, tokens a
    /// multiple of 77.
    pub(crate) fn fragments(&self, frags: &[Frag]) -> Result<Vec<f32>> {
        let (texts, weights): (Vec<&str>, Vec<f64>) = if frags.is_empty() {
            (vec![""], vec![1.0])
        } else {
            frags.iter().map(|f| (f.text.as_str(), f.weight)).unzip()
        };
        let (ids, w, mask) = self.chunks(&texts, &weights);
        let base = self.weighted(&ids, &w, &mask);
        let mut embeddings = vec![base];
        let mut lerp = vec![1.0f64];
        let ranges = self.ranges(&ids, &texts)?;
        let max = self.max();
        for (i, r) in ranges.iter().enumerate() {
            let fw = weights[i];
            if fw >= 1.0 {
                continue;
            }
            // compel fails on a down-weighted fragment without tokens; it changes nothing.
            let Some((s, e)) = *r else { continue };
            let mut m = mask.clone();
            m[s..=e].iter_mut().for_each(|v| *v = false);
            if !self.truncate {
                for c in (0..m.len()).step_by(max) {
                    m[c] = true;
                    m[c + max - 1] = true;
                }
            }
            embeddings.push(self.weighted(&ids, &w, &m));
            let fw = fw.max(1e-5);
            lerp.push(((1.0 - fw) * std::f64::consts::PI / 2.0).tan());
        }
        Ok(blend(&embeddings, &lerp, true))
    }

    /// The conditioning of a parsed prompt (`build_conditioning_tensor_for_conjunction`):
    /// `[tokens, dim]`.
    pub(crate) fn conjunction(&self, c: &Conjunction) -> Result<Vec<f32>> {
        let d = self.dim();
        let mut out = Vec::new();
        for (part, &w) in c.parts.iter().zip(&c.weights) {
            let mut z = match part {
                Part::Prompt(items) => {
                    // `.swap()`: the conditioning of the original text (compel's
                    // `original_conditioning`; diffusers ignores the edit).
                    fn originals(items: &[Flat], out: &mut Vec<Frag>) {
                        for x in items {
                            match x {
                                Flat::Frag(f) => out.push(f.clone()),
                                Flat::Swap(o, _) => originals(o, out),
                            }
                        }
                    }
                    let mut frags = Vec::new();
                    originals(items, &mut frags);
                    self.fragments(&frags)?
                }
                Part::Blend(prompts, weights, normalize) => {
                    let mut zs = prompts.iter().map(|p| self.fragments(p)).collect::<Result<Vec<_>>>()?;
                    self.pad_same(&mut zs);
                    blend(&zs, weights, *normalize)
                }
            };
            if w != 1.0 {
                let e = self.padded_empty(z.len() / d);
                let w = w as f32;
                for (zv, &ev) in z.iter_mut().zip(&e) {
                    *zv = ev + (*zv - ev) * w;
                }
            }
            out.extend(z);
        }
        Ok(out)
    }

    /// `empty_z` repeated to `tokens` (a multiple of 77).
    fn padded_empty(&self, tokens: usize) -> Vec<f32> {
        let e = self.empty();
        let mut v = Vec::with_capacity(tokens * self.dim());
        for _ in 0..tokens / self.max() {
            v.extend_from_slice(e);
        }
        v
    }

    /// `pad_conditioning_tensors_to_same_length`: the shorter ones extended with `empty_z`.
    fn pad_same(&self, zs: &mut [Vec<f32>]) {
        let longest = zs.iter().map(Vec::len).max().unwrap_or(0);
        let e = self.empty();
        for z in zs.iter_mut() {
            while z.len() < longest {
                z.extend_from_slice(e);
            }
        }
    }
}

/// `apply_embedding_weights`: `sum_i z_i * w_i` (weights in f32, divided by their sum when
/// `normalize`), the `z_i` of the same length.
fn blend(zs: &[Vec<f32>], weights: &[f64], normalize: bool) -> Vec<f32> {
    let mut w: Vec<f32> = weights.iter().map(|&x| x as f32).collect();
    if normalize {
        let s: f32 = w.iter().sum();
        w.iter_mut().for_each(|x| *x /= s);
    }
    let mut out = vec![0f32; zs[0].len()];
    for (z, &wi) in zs.iter().zip(&w) {
        for (o, &v) in out.iter_mut().zip(z) {
            *o += v * wi;
        }
    }
    out
}

/// A pipeline's text encoders as compel drives them: one (SD 1.x / 2.x) or two whose outputs are
/// concatenated per token (SDXL, which also takes the pooled embedding of the second).
pub struct Encoders<'a> {
    sides: Vec<Provider<'a>>,
    pooled: Option<(&'a ClipTokenizer, &'a ClipText)>,
}

/// A prompt's conditioning: `[tokens, width]` and, for SDXL, the pooled embedding.
#[derive(Clone, Debug)]
pub struct Conditioning {
    pub ctx: Vec<f32>,
    pub tokens: usize,
    pub pooled: Option<Vec<f32>>,
}

impl<'a> Encoders<'a> {
    /// SD 1.x / 2.x: the last hidden state of the one encoder (compel's default
    /// `LAST_HIDDEN_STATES_NORMALIZED`, as `CompelForSD`).
    pub fn single(tok: &'a ClipTokenizer, text: &'a ClipText, truncate: bool) -> Self {
        Self {
            sides: vec![Provider::new(tok, text, false, truncate)],
            pooled: None,
        }
    }

    pub(super) fn with_clip_skip(mut self, clip_skip: usize) -> Self {
        self.sides[0].clip_skip = clip_skip;
        self
    }

    /// SDXL: the penultimate hidden states of both encoders and the second one's pooled
    /// embedding (`CompelForSDXL`, or `Compel` with both tokenizers / encoders,
    /// `PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED` and `requires_pooled=[False, True]`).
    pub fn xl(tok1: &'a ClipTokenizer, te1: &'a ClipText, tok2: &'a ClipTokenizer, te2: &'a ClipText, truncate: bool) -> Self {
        Self {
            sides: vec![Provider::new(tok1, te1, true, truncate), Provider::new(tok2, te2, true, truncate)],
            pooled: Some((tok2, te2)),
        }
    }

    /// Width of one token's conditioning.
    pub fn width(&self) -> usize {
        self.sides.iter().map(Provider::dim).sum()
    }

    /// The conditioning of `prompt` (compel syntax).
    pub fn encode(&self, prompt: &str) -> Result<Conditioning> {
        let c = parse(prompt)?;
        let mut zs = self.sides.iter().map(|s| s.conjunction(&c)).collect::<Result<Vec<_>>>()?;
        // CompelForSDXL pads the shorter side with its empty prompt.
        let tokens = zs.iter().zip(&self.sides).map(|(z, s)| z.len() / s.dim()).max().unwrap_or(0);
        for (z, s) in zs.iter_mut().zip(&self.sides) {
            while z.len() / s.dim() < tokens {
                z.extend_from_slice(s.empty());
            }
        }
        Ok(Conditioning {
            ctx: self.interleave(&zs, tokens),
            tokens,
            // compel's pooled embedding is that of the raw prompt string, syntax included.
            pooled: self.pooled.map(|(tok, te)| te.forward_penultimate(&tok.encode(prompt)).1),
        })
    }

    /// The per-side `[tokens, d_i]` rows side by side.
    fn interleave(&self, zs: &[Vec<f32>], tokens: usize) -> Vec<f32> {
        let mut ctx = Vec::with_capacity(tokens * self.width());
        for t in 0..tokens {
            for (z, s) in zs.iter().zip(&self.sides) {
                ctx.extend_from_slice(&z[t * s.dim()..(t + 1) * s.dim()]);
            }
        }
        ctx
    }

    /// A prompt and, when given, its negative prompt, padded to the same length (as
    /// `CompelForSDXL(prompt, negative_prompt=...)` / `CompelForSD`). With `zeros_for_empty` an
    /// empty negative prompt is all zeros (pooled embedding included): diffusers' SDXL pipeline
    /// with `force_zeros_for_empty_prompt` and no negative embeddings.
    pub fn encode_pair(&self, prompt: &str, negative: Option<&str>, zeros_for_empty: bool) -> Result<(Conditioning, Option<Conditioning>)> {
        let mut pos = self.encode(prompt)?;
        let mut neg = match negative {
            None => None,
            Some("") if zeros_for_empty => Some(Conditioning {
                ctx: vec![0.0; pos.tokens * self.width()],
                tokens: pos.tokens,
                pooled: self.pooled.map(|(_, te)| vec![0.0; te.pooled_dim()]),
            }),
            Some(n) => Some(self.encode(n)?),
        };
        if let Some(n) = &mut neg {
            let t = pos.tokens.max(n.tokens);
            self.pad(&mut pos, t);
            self.pad(n, t);
        }
        Ok((pos, neg))
    }

    /// Extends `c` to `tokens` with the empty prompt's encoding (compel's
    /// `pad_conditioning_tensors_to_same_length`).
    pub fn pad(&self, c: &mut Conditioning, tokens: usize) {
        if c.tokens >= tokens {
            return;
        }
        let max = self.sides[0].max();
        let empty: Vec<Vec<f32>> = self.sides.iter().map(|s| s.empty().to_vec()).collect();
        let e = self.interleave(&empty, max);
        while c.tokens < tokens {
            c.ctx.extend_from_slice(&e);
            c.tokens += max;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    #[cfg(has_test_data)]
    use serde_json::json;
    use std::path::{Path, PathBuf};

    #[cfg(has_test_data)]
    fn num(x: f64) -> Value {
        if x.is_nan() {
            json!("nan")
        } else if x.is_infinite() {
            json!(if x > 0.0 { "inf" } else { "-inf" })
        } else {
            json!(x)
        }
    }

    #[cfg(has_test_data)]
    fn frags_json(items: &[Flat]) -> Value {
        Value::Array(
            items
                .iter()
                .map(|x| match x {
                    Flat::Frag(f) => json!({"t": f.text, "w": num(f.weight)}),
                    Flat::Swap(o, e) => json!({"swap": [frags_json(o), frags_json(e)]}),
                })
                .collect(),
        )
    }

    /// The JSON of `tools/ref_compel.py --parse` for a parsed prompt.
    #[cfg(has_test_data)]
    fn to_json(c: &Conjunction) -> Value {
        let parts: Vec<Value> = c
            .parts
            .iter()
            .map(|p| match p {
                Part::Prompt(items) => json!({"frags": frags_json(items)}),
                Part::Blend(ps, w, norm) => json!({
                    "blend": ps.iter().map(|f| frags_json(&f.iter().cloned().map(Flat::Frag).collect::<Vec<_>>())).collect::<Vec<_>>(),
                    "bw": w.iter().map(|&x| num(x)).collect::<Vec<_>>(),
                    "norm": norm,
                }),
            })
            .collect();
        json!({"parts": parts, "weights": c.weights.iter().map(|&x| num(x)).collect::<Vec<_>>()})
    }

    /// Every prompt of a `ref_compel.py --parse` dump parses as compel parsed it.
    #[cfg(has_test_data)]
    fn check_fixture(text: &str) -> usize {
        let cases: Vec<Value> = serde_json::from_str(text).unwrap();
        let mut bad = Vec::new();
        for c in &cases {
            let prompt = c["prompt"].as_str().unwrap();
            let got = parse(prompt);
            match (&got, c.get("error")) {
                (Err(_), Some(_)) => {}
                (Ok(g), None) => {
                    let want = json!({"parts": c["parts"], "weights": c["weights"]});
                    if to_json(g) != want {
                        bad.push(format!("{prompt:?}\n  got  {}\n  want {want}", to_json(g)));
                    }
                }
                (Ok(g), Some(e)) => bad.push(format!("{prompt:?}: parsed to {} but compel fails ({e})", to_json(g))),
                (Err(e), None) => bad.push(format!("{prompt:?}: {e:#} but compel parses it")),
            }
        }
        assert!(
            bad.is_empty(),
            "{} of {} prompts differ:\n{}",
            bad.len(),
            cases.len(),
            bad[..bad.len().min(20)].join("\n")
        );
        cases.len()
    }

    #[cfg(has_test_data)]
    #[test]
    fn parses_like_compel() {
        // compel 2.5.1 (pyparsing 3.3.3) on hand-written prompts and 1000 random ones.
        let n = check_fixture(include_str!("../../tests/data/compel_parse.json"));
        assert!(n > 1000);
        // A bigger dump: OXINFER_COMPEL_PARSE=file.json.
        if let Ok(p) = std::env::var("OXINFER_COMPEL_PARSE") {
            check_fixture(&std::fs::read_to_string(p).unwrap());
        }
    }

    fn one(prompt: &str) -> Vec<(String, f64)> {
        let c = parse(prompt).unwrap();
        assert_eq!(c.parts.len(), 1);
        match &c.parts[0] {
            Part::Prompt(items) => items
                .iter()
                .map(|x| match x {
                    Flat::Frag(f) => (f.text.clone(), f.weight),
                    Flat::Swap(..) => ("<swap>".into(), 0.0),
                })
                .collect(),
            Part::Blend(..) => panic!("blend"),
        }
    }

    #[test]
    fn weights_of_each_construct() {
        let f = |t: &str, w: f64| (t.to_string(), w);
        assert_eq!(one("a cat"), vec![f("a cat", 1.0)]);
        assert_eq!(
            one("a cat++ on a mat-"),
            vec![f("a", 1.0), f("cat", 1.1f64.powf(2.0)), f("on a", 1.0), f("mat", 0.9)]
        );
        assert_eq!(one("(red cat)1.3 dog"), vec![f("red cat", 1.3), f("dog", 1.0)]);
        assert_eq!(one("((red)1.5 cat)0.5"), vec![f("red", 0.75), f("cat", 0.5)]);
        assert_eq!(one("\"a, b\"+"), vec![f("a , b", 1.1)]);
        assert_eq!(one("(cat).attend(0.7)"), vec![f("cat", 0.7)]);
        // Bare parentheses do not weight; escaped ones are text; whitespace before a weight
        // makes it text.
        assert_eq!(one("a (cat) dog"), vec![f("a cat dog", 1.0)]);
        assert_eq!(one("\\(cat\\)"), vec![f("(cat)", 1.0)]);
        assert_eq!(one("(cat) 1.3"), vec![f("cat 1.3", 1.0)]);
        // A1111's syntax is not compel's: plain text.
        assert_eq!(one("(cat:1.3)"), vec![f("cat:1 . 3", 1.0)]);
        // `.swap()` keeps both sides; loras are dropped.
        assert_eq!(one("a cat.swap(dog) withLora(x, 0.5)"), vec![f("a", 1.0), f("<swap>", 0.0)]);
        let c = parse("(\"a cat\", \"a dog\").blend(0.25, 0.75)").unwrap();
        assert_eq!(
            c.parts,
            vec![Part::Blend(
                vec![vec![Frag::new("a cat", 1.0)], vec![Frag::new("a dog", 1.0)]],
                vec![0.25, 0.75],
                true
            )]
        );
        let c = parse("(\"a cat\", \"a dog\").blend(1, 2, no_normalize)").unwrap();
        assert!(matches!(&c.parts[0], Part::Blend(_, w, false) if w == &[1.0, 2.0]));
        let c = parse("(\"a cat\", \"(a dog)0.5\").and(1, 0.4)").unwrap();
        assert_eq!(c.weights, vec![1.0, 0.4]);
        assert_eq!(c.parts[1], Part::Prompt(vec![Flat::Frag(Frag::new("a dog", 0.5))]));
    }

    #[test]
    fn parse_errors() {
        for p in [
            "(\"a\", \"b\").blend(1)",
            "(\"a\", \"b\").and(1, 2, 3)",
            "(\"a\", \"b\").blend(x, 1)",
            "(\"a\", \"b\").blend(0.5, 0.5) trailing",
            "(\"a cat.swap(dog)\", \"b\").blend(1, 1)",
            "a\x0bb",
        ] {
            assert!(parse(p).is_err(), "{p:?}");
        }
        // Unbalanced syntax is text, as in compel.
        assert_eq!(one("a (cat"), vec![("a (cat".to_string(), 1.0)]);
        // Deep nesting: memoized, so linear; past the limit an error rather than a stack overflow.
        let deep = format!("{}cat{}", "(".repeat(100), ")1.01".repeat(100));
        let t = std::time::Instant::now();
        assert!((one(&deep)[0].1 - (0..100).fold(1.0, |a, _| a * 1.01)).abs() < 1e-9);
        assert!(t.elapsed().as_secs_f64() < 2.0);
        let deeper = format!("{}cat{}", "(".repeat(400), ")".repeat(400));
        assert!(parse(&deeper).is_err());
    }

    #[test]
    fn syntax_names() {
        assert_eq!(PromptSyntax::parse("compel"), Some(PromptSyntax::Compel));
        assert_eq!(PromptSyntax::parse("Compel-Truncate"), Some(PromptSyntax::CompelTruncate));
        assert_eq!(PromptSyntax::parse("plain"), Some(PromptSyntax::Plain));
        assert_eq!(PromptSyntax::parse("a1111"), None);
        for s in [PromptSyntax::Plain, PromptSyntax::Compel, PromptSyntax::CompelTruncate] {
            assert_eq!(PromptSyntax::parse(s.name()), Some(s));
        }
    }

    /// The tiny CLIP pair of the SD 3.5 test release (byte-level BPE; 32 and 64 wide).
    pub(crate) fn tiny_clip(tag: &str) -> PathBuf {
        let dir = crate::testdir::path(&format!("compel-{tag}"));
        crate::sd3::tiny::clip_tokenizer(&dir.join("tokenizer"), "<|endoftext|>").unwrap();
        crate::sd3::tiny::clip_tokenizer(&dir.join("tokenizer_2"), "!").unwrap();
        crate::sd3::tiny::clip_encoder(&dir.join("text_encoder"), 32, "quick_gelu", 0x5d3_0001).unwrap();
        crate::sd3::tiny::clip_encoder(&dir.join("text_encoder_2"), 64, "gelu", 0x5d3_0002).unwrap();
        dir
    }

    struct Tiny {
        tok: [ClipTokenizer; 2],
        te: [ClipText; 2],
    }

    fn load(dir: &Path) -> Tiny {
        let te = |n: &str| {
            let d = dir.join(n);
            let t = super::super::ops::Tensors::open(&d.join("model.safetensors")).unwrap();
            ClipText::load(&d, t).unwrap()
        };
        Tiny {
            tok: [
                ClipTokenizer::load(&dir.join("tokenizer")).unwrap(),
                ClipTokenizer::load(&dir.join("tokenizer_2")).unwrap(),
            ],
            te: [te("text_encoder"), te("text_encoder_2")],
        }
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn embedding_math_on_a_tiny_clip() {
        crate::gpu::on_cpu(|| {
            let dir = tiny_clip("math");
            let m = load(&dir);
            let (tok, te) = (&m.tok[0], &m.te[0]);
            let p = Provider::new(tok, te, false, false);
            let d = p.dim();
            // Unweighted: diffusers' own encoding.
            let plain = te.forward(&tok.encode("a cat and a dog"));
            assert_eq!(p.fragments(&[Frag::new("a cat and a dog", 1.0)]).unwrap(), plain);
            // An all-true mask is no mask.
            let ids = tok.encode("a cat");
            assert_eq!(te.hidden_states(&ids, Some(&[true; 77]), false), te.forward(&ids));
            // Masking a key leaves the earlier positions alone (causal) and changes the later ones.
            let mut mask = [true; 77];
            mask[3] = false;
            let masked = te.hidden_states(&ids, Some(&mask), false);
            assert!(max_diff(&masked[..3 * d], &plain_rows(te, &ids, 3)) < 1e-6);
            assert!(max_diff(&masked[3 * d..4 * d], &te.forward(&ids)[3 * d..4 * d]) > 1e-3);

            // Up-weighting: the fragment's rows move away from the empty prompt's.
            let empty = p.empty().to_vec();
            let n_a = tok.tokenize("a ").len();
            let n_cat = tok.tokenize("cat").len();
            let z = p
                .fragments(&[Frag::new("a", 1.0), Frag::new("cat", 1.5), Frag::new("and a dog", 1.0)])
                .unwrap();
            for t in 0..77 {
                let r = t * d..(t + 1) * d;
                let want: Vec<f32> = if (1 + n_a..1 + n_a + n_cat).contains(&t) {
                    plain[r.clone()]
                        .iter()
                        .zip(&empty[r.clone()])
                        .map(|(&z, &e)| e + (z - e) * 1.5)
                        .collect()
                } else {
                    plain[r.clone()].to_vec()
                };
                assert_eq!(&z[r], &want[..], "token {t}");
            }

            // Down-weighting to 0.5: half way to the encoding with the fragment masked out.
            let z = p
                .fragments(&[Frag::new("a", 1.0), Frag::new("cat", 0.5), Frag::new("and a dog", 1.0)])
                .unwrap();
            let (ids, w, _) = p.chunks(&["a", "cat", "and a dog"], &[1.0, 0.5, 1.0]);
            let mut mask = vec![true; 77];
            mask[1 + n_a..1 + n_a + n_cat].iter_mut().for_each(|m| *m = false);
            let base = p.weighted(&ids, &w, &[true; 77]);
            let without = p.weighted(&ids, &w, &mask);
            let lerp = ((1.0 - 0.5f64) * std::f64::consts::PI / 2.0).tan() as f32;
            let s = 1.0 + lerp;
            let want: Vec<f32> = base.iter().zip(&without).map(|(&a, &b)| a * (1.0 / s) + b * (lerp / s)).collect();
            assert!(max_diff(&z, &want) < 1e-6);
            assert!(max_diff(&z, &base) > 1e-3);

            // A long prompt: chunks of 77, split after the last "." within 75 tokens.
            let long = format!("{}. {}", "ab ".repeat(30), "cd ".repeat(30));
            let (ids, ..) = p.chunks(&[&long], &[1.0]);
            assert_eq!(ids.len(), 2 * 77);
            assert_eq!(tok.token_str(ids[61]), ".</w>");
            assert_eq!(ids[62], tok.eos);
            assert_eq!(ids[77], tok.bos);
            let z = p.fragments(&[Frag::new(&long, 1.0)]).unwrap();
            assert_eq!(z.len(), 2 * 77 * d);
            assert_eq!(&z[..77 * d], &te.forward(&ids[..77])[..]);
            assert_eq!(&z[77 * d..], &te.forward(&ids[77..])[..]);
            // Truncated: one chunk, the first 75 tokens.
            let pt = Provider::new(tok, te, false, true);
            assert_eq!(pt.fragments(&[Frag::new(&long, 1.0)]).unwrap(), te.forward(&tok.encode(&long)));

            // Conjunctions concatenate; a weight scales away from the empty prompt.
            let c = parse("(\"a cat\", \"a dog\").and(1, 0.5)").unwrap();
            let z = p.conjunction(&c).unwrap();
            assert_eq!(z.len(), 2 * 77 * d);
            assert_eq!(&z[..77 * d], &te.forward(&tok.encode("a cat"))[..]);
            let dog = te.forward(&tok.encode("a dog"));
            let want: Vec<f32> = dog.iter().zip(&empty).map(|(&z, &e)| e + (z - e) * 0.5).collect();
            assert_eq!(&z[77 * d..], &want[..]);
            // Blends are weighted sums.
            let c = parse("(\"a cat\", \"a dog\").blend(0.25, 0.75)").unwrap();
            let z = p.conjunction(&c).unwrap();
            let cat = te.forward(&tok.encode("a cat"));
            let want: Vec<f32> = cat.iter().zip(&dog).map(|(&a, &b)| a * 0.25 + b * 0.75).collect();
            assert!(max_diff(&z, &want) < 1e-6);

            // SDXL: both encoders side by side, padded to the same length; the pooled embedding
            // is the second encoder's of the raw text.
            let enc = Encoders::xl(&m.tok[0], &m.te[0], &m.tok[1], &m.te[1], false);
            assert_eq!(enc.width(), 32 + 64);
            let mut a = enc.encode("a cat++").unwrap();
            let mut b = enc.encode(&long).unwrap();
            assert_eq!((a.tokens, b.tokens), (77, 154));
            let (_, pooled) = m.te[1].forward_penultimate(&m.tok[1].encode("a cat++"));
            assert_eq!(a.pooled.as_deref(), Some(&pooled[..]));
            enc.pad(&mut a, b.tokens);
            enc.pad(&mut b, 154);
            assert_eq!(a.ctx.len(), 154 * 96);
            let e1 = Provider::new(&m.tok[0], &m.te[0], true, false).empty().to_vec();
            assert_eq!(&a.ctx[77 * 96..77 * 96 + 32], &e1[..32]);
            std::fs::remove_dir_all(&dir).ok();
        });
    }

    /// The first `n` rows of the plain encoding of `ids`.
    fn plain_rows(te: &ClipText, ids: &[u32], n: usize) -> Vec<f32> {
        te.forward(ids)[..n * te.hidden].to_vec()
    }

    /// For `tools/ref_compel.py embed`: writes `{i}_pos.f32`, `{i}_neg.f32` (`[tokens, width]`)
    /// and their `_pooled.f32` for every case of `OXINFER_COMPEL_CASES` (`[{"prompt",
    /// "negative"}]`) with the text encoders of the diffusers folder `OXINFER_COMPEL_MODEL`
    /// (`tiny` writes and uses the tiny pair) into `OXINFER_COMPEL_OUT`
    /// (`OXINFER_COMPEL_TRUNCATE=1`: compel-truncate).
    #[test]
    #[ignore]
    fn dump_conditionings() {
        let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
        let model = var("OXINFER_COMPEL_MODEL");
        let out = PathBuf::from(var("OXINFER_COMPEL_OUT"));
        std::fs::create_dir_all(&out).unwrap();
        let dir = if model == "tiny" {
            let d = out.join("tiny");
            for (n, pad) in [("tokenizer", "<|endoftext|>"), ("tokenizer_2", "!")] {
                crate::sd3::tiny::clip_tokenizer(&d.join(n), pad).unwrap();
            }
            crate::sd3::tiny::clip_encoder(&d.join("text_encoder"), 32, "quick_gelu", 0x5d3_0001).unwrap();
            crate::sd3::tiny::clip_encoder(&d.join("text_encoder_2"), 64, "gelu", 0x5d3_0002).unwrap();
            d
        } else {
            PathBuf::from(model)
        };
        let truncate = std::env::var("OXINFER_COMPEL_TRUNCATE").is_ok_and(|v| v == "1");
        let te = |n: &str| {
            let d = dir.join(n);
            let w = ["model.safetensors", "model.fp16.safetensors"]
                .iter()
                .map(|f| d.join(f))
                .find(|p| p.exists())
                .unwrap();
            ClipText::load(&d, super::super::ops::Tensors::open(&w).unwrap()).unwrap()
        };
        let tok1 = ClipTokenizer::load(&dir.join("tokenizer")).unwrap();
        let te1 = te("text_encoder");
        let xl = dir.join("text_encoder_2").exists();
        let second = xl.then(|| (ClipTokenizer::load(&dir.join("tokenizer_2")).unwrap(), te("text_encoder_2")));
        let enc = match &second {
            Some((tok2, te2)) => Encoders::xl(&tok1, &te1, tok2, te2, truncate),
            None => Encoders::single(&tok1, &te1, truncate),
        };
        let cases: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(var("OXINFER_COMPEL_CASES")).unwrap()).unwrap();
        let write =
            |name: String, v: &[f32]| std::fs::write(out.join(name), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        for (i, c) in cases.iter().enumerate() {
            let t = std::time::Instant::now();
            match enc.encode_pair(c["prompt"].as_str().unwrap(), c["negative"].as_str(), false) {
                Ok((pos, neg)) => {
                    for (cond, name) in [(Some(pos), "pos"), (neg, "neg")] {
                        if let Some(cond) = cond {
                            write(format!("{i}_{name}.f32"), &cond.ctx);
                            write(format!("{i}_{name}_pooled.f32"), cond.pooled.as_deref().unwrap_or(&[]));
                        }
                    }
                    eprintln!("{i}: {:.2}s", t.elapsed().as_secs_f64());
                }
                Err(e) => eprintln!("{i}: {e:#}"),
            }
        }
    }
}
