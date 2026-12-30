//! Reader for PyTorch `torch.save` checkpoints (`pytorch_model.bin`, `*.pt`): a zip archive whose
//! entries are stored uncompressed, holding a pickled state dict (`<prefix>/data.pkl`) whose
//! tensors point at raw storage files (`<prefix>/data/<key>`). Nothing is unpickled beyond what
//! state dicts use, and no Python code is ever run: unknown callables are just opaque values
//! (or, through [`read_object`], their name and arguments).

use anyhow::{Context, Result, bail};
use std::collections::HashMap;

/// A tensor of the checkpoint: its dtype (safetensors spelling), shape and absolute byte range.
#[derive(Debug, Clone)]
pub struct TorchTensor {
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    /// Element strides (row-major for [`read_tensors`]; any dense permutation, e.g. a stored
    /// transpose, for [`read_tensors_dense`]).
    pub stride: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

/// True when `bytes` starts like a zip archive (as `torch.save` writes them).
pub fn is_torch_zip(bytes: &[u8]) -> bool {
    bytes.starts_with(b"PK\x03\x04")
}

fn u16_at(b: &[u8], o: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(b.get(o..o + 2).context("zip: truncated")?.try_into().unwrap()))
}
fn u32_at(b: &[u8], o: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(b.get(o..o + 4).context("zip: truncated")?.try_into().unwrap()))
}
fn u64_at(b: &[u8], o: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(b.get(o..o + 8).context("zip: truncated")?.try_into().unwrap()))
}

/// `a + b`, an error past `usize` (offsets and sizes read from the archive).
fn add(a: usize, b: u64) -> Result<usize> {
    usize::try_from(b)
        .ok()
        .and_then(|b| a.checked_add(b))
        .context("zip: offset out of range")
}

/// The archive's entries: name -> (data offset, size). Only stored (uncompressed) entries:
/// compressed ones are left out, never inflated.
fn zip_entries(b: &[u8]) -> Result<HashMap<String, (usize, usize)>> {
    // End of central directory: the last record, followed by a comment of at most 64 KiB.
    let lo = b.len().saturating_sub(22 + 65535);
    let eocd = (lo..b.len().saturating_sub(21))
        .rev()
        .find(|&i| b[i..i + 4] == [0x50, 0x4b, 0x05, 0x06])
        .context("zip: no end of central directory")?;
    let (mut count, mut cd_off) = (u16_at(b, eocd + 10)? as u64, u32_at(b, eocd + 16)? as u64);
    if count == 0xffff || cd_off == 0xffff_ffff {
        // Zip64: the locator sits right before the end record and points at the zip64 record.
        let loc = eocd.checked_sub(20).context("zip64: no locator")?;
        if b[loc..loc + 4] != [0x50, 0x4b, 0x06, 0x07] {
            bail!("zip64: bad locator");
        }
        let rec = add(0, u64_at(b, loc + 8)?)?;
        if rec.checked_add(4).and_then(|e| b.get(rec..e)) != Some(&[0x50, 0x4b, 0x06, 0x06]) {
            bail!("zip64: bad end record");
        }
        count = u64_at(b, add(rec, 32)?)?;
        cd_off = u64_at(b, add(rec, 48)?)?;
    }
    // (Each entry takes 46 bytes at least.)
    if count > (b.len() / 46) as u64 {
        bail!("zip: {count} entries in {} bytes", b.len());
    }
    let mut out = HashMap::new();
    let mut p = add(0, cd_off)?;
    for _ in 0..count {
        if p.checked_add(46).is_none_or(|e| e > b.len()) || u32_at(b, p)? != 0x0201_4b50 {
            bail!("zip: bad central directory entry");
        }
        let method = u16_at(b, p + 10)?;
        let (mut csize, mut usize_) = (u32_at(b, p + 20)? as u64, u32_at(b, p + 24)? as u64);
        let (nlen, xlen, clen) = (
            u16_at(b, p + 28)? as usize,
            u16_at(b, p + 30)? as usize,
            u16_at(b, p + 32)? as usize,
        );
        let mut local = u32_at(b, p + 42)? as u64;
        let name = String::from_utf8_lossy(b.get(p + 46..p + 46 + nlen).context("zip: truncated")?).into_owned();
        // Zip64 extra field: the 32-bit fields that overflowed, in this order.
        let mut x = p + 46 + nlen;
        let xend = x + xlen;
        while x + 4 <= xend {
            let (id, sz) = (u16_at(b, x)?, u16_at(b, x + 2)? as usize);
            let fend = (x + 4 + sz).min(xend);
            if id == 1 {
                let mut q = x + 4;
                let mut next = |v: &mut u64| -> Result<()> {
                    if *v == 0xffff_ffff {
                        if q + 8 > fend {
                            bail!("zip64: short extra field for {name}");
                        }
                        *v = u64_at(b, q)?;
                        q += 8;
                    }
                    Ok(())
                };
                next(&mut usize_)?;
                next(&mut csize)?;
                next(&mut local)?;
            }
            x += 4 + sz;
        }
        p = xend + clen;
        if method != 0 {
            continue; // compressed: never the case for tensor data written by torch.save
        }
        let l = add(0, local)?;
        if l.checked_add(30).is_none_or(|e| e > b.len()) || u32_at(b, l)? != 0x0403_4b50 {
            bail!("zip: bad local header for {name}");
        }
        let data = l + 30 + u16_at(b, l + 26)? as usize + u16_at(b, l + 28)? as usize;
        if !add(data, csize).is_ok_and(|e| e <= b.len()) {
            bail!("zip: {name} out of bounds");
        }
        let _ = usize_;
        out.insert(name, (data, csize as usize));
    }
    Ok(out)
}

#[derive(Debug, Clone)]
enum V {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Tuple(Vec<V>),
    List(Vec<V>),
    Dict(Vec<(V, V)>),
    Global(String),
    Storage(String, &'static str),
    Tensor {
        key: String,
        dtype: &'static str,
        offset: usize,
        shape: Vec<usize>,
        stride: Vec<usize>,
    },
    /// A callable that is not run: its name and the arguments it was called with.
    Call(String, Vec<V>),
    /// A `Call` whose object then got a state (BUILD): name, arguments, state.
    Built(String, Vec<V>, Box<V>),
    Mark,
    Opaque,
}

fn storage_dtype(class: &str) -> Option<&'static str> {
    Some(match class.rsplit('.').next()? {
        "FloatStorage" => "F32",
        "HalfStorage" => "F16",
        "BFloat16Storage" => "BF16",
        "DoubleStorage" => "F64",
        "LongStorage" => "I64",
        "IntStorage" => "I32",
        "ShortStorage" => "I16",
        "CharStorage" => "I8",
        "ByteStorage" => "U8",
        "BoolStorage" => "BOOL",
        _ => return None,
    })
}

fn dtype_size(d: &str) -> usize {
    match d {
        "F64" | "I64" => 8,
        "F32" | "I32" => 4,
        "F16" | "BF16" | "I16" => 2,
        _ => 1,
    }
}

fn ints(v: &V) -> Option<Vec<usize>> {
    match v {
        V::Tuple(t) | V::List(t) => t
            .iter()
            .map(|x| if let V::Int(i) = x { usize::try_from(*i).ok() } else { None })
            .collect(),
        _ => None,
    }
}

/// How deep values may nest: real checkpoints nest a few levels, and the values are walked
/// (and dropped) recursively.
const MAX_DEPTH: u32 = 512;

/// A value of the unpickler's stack, with its nesting depth and its count of values (what a
/// copy of it costs).
#[derive(Clone)]
struct Item {
    v: V,
    depth: u32,
    nodes: u64,
}

impl Item {
    fn leaf(v: V) -> Item {
        Item { v, depth: 0, nodes: 1 }
    }
    /// A container of `items`.
    fn of(items: Vec<Item>, f: impl FnOnce(Vec<V>) -> V) -> Result<Item> {
        let depth = 1 + items.iter().map(|i| i.depth).max().unwrap_or(0);
        if depth > MAX_DEPTH {
            bail!("pickle: values nested too deep");
        }
        let nodes = 1 + items.iter().map(|i| i.nodes).sum::<u64>();
        Ok(Item {
            v: f(items.into_iter().map(|i| i.v).collect()),
            depth,
            nodes,
        })
    }
    /// Counts `child` in this container.
    fn holds(&mut self, child: &Item) -> Result<()> {
        self.depth = self.depth.max(child.depth + 1);
        if self.depth > MAX_DEPTH {
            bail!("pickle: values nested too deep");
        }
        self.nodes += child.nodes;
        Ok(())
    }
}

/// Runs the pickle program and returns the unpickled object.
///
/// Memoized values are copied, not shared as Python shares them: the copies are bounded by
/// the pickle's length (a state dict copies little: storages' ids, a class name), so that a
/// pickle that appends a value to itself again and again is refused instead of doubling.
fn unpickle(p: &[u8]) -> Result<V> {
    let mut stack: Vec<Item> = Vec::new();
    let mut memo: HashMap<u32, Item> = HashMap::new();
    let mut copied = 0u64;
    let copy_budget = 65536 + p.len() as u64 / 2;
    let mut copy = |it: &Item| -> Result<Item> {
        copied += it.nodes;
        if copied > copy_budget {
            bail!("pickle: too many copies of memoized values");
        }
        Ok(it.clone())
    };
    let mut i = 0usize;
    let take = |i: &mut usize, n: usize| -> Result<&[u8]> {
        let s = i.checked_add(n).and_then(|e| p.get(*i..e)).context("pickle: truncated")?;
        *i += n;
        Ok(s)
    };
    let pop = |stack: &mut Vec<Item>| stack.pop().context("pickle: stack underflow");
    let pop_mark = |stack: &mut Vec<Item>| -> Result<Vec<Item>> {
        let m = stack.iter().rposition(|v| matches!(v.v, V::Mark)).context("pickle: no mark")?;
        let items = stack.split_off(m + 1);
        stack.pop();
        Ok(items)
    };
    loop {
        let op = *p.get(i).context("pickle: no STOP")?;
        i += 1;
        let leaf = Item::leaf;
        match op {
            0x80 => {
                take(&mut i, 1)?; // PROTO
            }
            0x95 => {
                take(&mut i, 8)?; // FRAME
            }
            b'.' => return Ok(pop(&mut stack)?.v), // STOP
            b'}' => stack.push(leaf(V::Dict(Vec::new()))),
            b']' => stack.push(leaf(V::List(Vec::new()))),
            b')' => stack.push(leaf(V::Tuple(Vec::new()))),
            0x8f => stack.push(leaf(V::List(Vec::new()))), // EMPTY_SET
            b'(' => stack.push(leaf(V::Mark)),
            b'N' => stack.push(leaf(V::None)),
            0x88 | 0x89 => stack.push(leaf(V::Bool(op == 0x88))),
            b'J' => stack.push(leaf(V::Int(i32::from_le_bytes(take(&mut i, 4)?.try_into().unwrap()) as i64))),
            b'K' => stack.push(leaf(V::Int(take(&mut i, 1)?[0] as i64))),
            b'M' => stack.push(leaf(V::Int(u16::from_le_bytes(take(&mut i, 2)?.try_into().unwrap()) as i64))),
            0x8a => {
                let n = take(&mut i, 1)?[0] as usize;
                let b = take(&mut i, n)?;
                let mut v: i64 = 0;
                for (k, &x) in b.iter().enumerate().take(8) {
                    v |= (x as i64) << (8 * k);
                }
                if n > 0 && n < 8 && b[n - 1] & 0x80 != 0 {
                    v -= 1i64 << (8 * n);
                }
                stack.push(leaf(V::Int(v)));
            }
            b'G' => {
                let b: [u8; 8] = take(&mut i, 8)?.try_into().unwrap();
                stack.push(leaf(V::Float(f64::from_be_bytes(b))));
            }
            b'X' | 0x8d | 0x8c | b'T' | b'U' | b'B' | b'C' | 0x8e => {
                let n = match op {
                    b'X' | b'T' | b'B' => u32::from_le_bytes(take(&mut i, 4)?.try_into().unwrap()) as u64,
                    0x8d | 0x8e => u64::from_le_bytes(take(&mut i, 8)?.try_into().unwrap()),
                    _ => take(&mut i, 1)?[0] as u64,
                };
                let s = take(&mut i, usize::try_from(n).unwrap_or(usize::MAX))?;
                stack.push(leaf(V::Str(String::from_utf8_lossy(s).into_owned())));
            }
            b'q' | b'r' | 0x94 => {
                let k = match op {
                    b'q' => take(&mut i, 1)?[0] as u32,
                    b'r' => u32::from_le_bytes(take(&mut i, 4)?.try_into().unwrap()),
                    _ => memo.len() as u32,
                };
                let v = copy(stack.last().context("pickle: empty stack")?)?;
                memo.insert(k, v);
            }
            b'h' | b'j' => {
                let k = match op {
                    b'h' => take(&mut i, 1)?[0] as u32,
                    _ => u32::from_le_bytes(take(&mut i, 4)?.try_into().unwrap()),
                };
                let v = copy(memo.get(&k).context("pickle: bad memo")?)?;
                stack.push(v);
            }
            b'c' => {
                let rest = &p[i..];
                let a = rest.iter().position(|&c| c == b'\n').context("pickle: bad GLOBAL")?;
                let b = rest[a + 1..].iter().position(|&c| c == b'\n').context("pickle: bad GLOBAL")?;
                let module = String::from_utf8_lossy(&rest[..a]);
                let name = String::from_utf8_lossy(&rest[a + 1..a + 1 + b]);
                i += a + b + 2;
                stack.push(leaf(V::Global(format!("{module}.{name}"))));
            }
            0x93 => {
                let name = stack.pop().map(|i| i.v);
                let module = stack.pop().map(|i| i.v);
                match (module, name) {
                    (Some(V::Str(m)), Some(V::Str(n))) => stack.push(leaf(V::Global(format!("{m}.{n}")))),
                    _ => bail!("pickle: bad STACK_GLOBAL"),
                }
            }
            b't' => {
                let items = pop_mark(&mut stack)?;
                stack.push(Item::of(items, V::Tuple)?);
            }
            0x85..=0x87 => {
                let n = (op - 0x84) as usize;
                let items = stack.split_off(stack.len().checked_sub(n).context("pickle: stack underflow")?);
                stack.push(Item::of(items, V::Tuple)?);
            }
            b'a' => {
                let v = pop(&mut stack)?;
                if let Some(top @ Item { v: V::List(_), .. }) = stack.last_mut() {
                    top.holds(&v)?;
                    if let V::List(l) = &mut top.v {
                        l.push(v.v);
                    }
                }
            }
            b'e' | 0x90 => {
                let items = pop_mark(&mut stack)?;
                if let Some(top @ Item { v: V::List(_), .. }) = stack.last_mut() {
                    for v in &items {
                        top.holds(v)?;
                    }
                    if let V::List(l) = &mut top.v {
                        l.extend(items.into_iter().map(|i| i.v));
                    }
                }
            }
            b's' => {
                let v = pop(&mut stack)?;
                let k = pop(&mut stack)?;
                if let Some(top @ Item { v: V::Dict(_), .. }) = stack.last_mut() {
                    top.holds(&k)?;
                    top.holds(&v)?;
                    if let V::Dict(d) = &mut top.v {
                        d.push((k.v, v.v));
                    }
                }
            }
            b'u' => {
                let items = pop_mark(&mut stack)?;
                if let Some(top @ Item { v: V::Dict(_), .. }) = stack.last_mut() {
                    for v in &items {
                        top.holds(v)?;
                    }
                    if let V::Dict(d) = &mut top.v {
                        let mut it = items.into_iter().map(|i| i.v);
                        while let (Some(k), Some(v)) = (it.next(), it.next()) {
                            d.push((k, v));
                        }
                    }
                }
            }
            b'b' => {
                // BUILD: an object made by a call keeps its state (an OmegaConf container's
                // content); other states (a state dict's `_metadata`) are not needed.
                let state = pop(&mut stack)?;
                if let Some(top) = stack.last_mut()
                    && matches!(top.v, V::Call(..))
                {
                    top.holds(&state)?;
                    if let V::Call(g, a) = std::mem::replace(&mut top.v, V::Opaque) {
                        top.v = V::Built(g, a, Box::new(state.v));
                    }
                }
            }
            b'Q' => {
                // Persistent id: ('storage', StorageClass, key, location, numel).
                let pid = pop(&mut stack)?.v;
                let v = match pid {
                    V::Tuple(t) if t.len() >= 3 => match (&t[1], &t[2]) {
                        (V::Global(class), V::Str(key)) => match storage_dtype(class) {
                            Some(d) => V::Storage(key.clone(), d),
                            None => bail!("pickle: unsupported storage {class}"),
                        },
                        _ => V::Opaque,
                    },
                    _ => V::Opaque,
                };
                stack.push(leaf(v));
            }
            b'R' | 0x81 => {
                let args = pop(&mut stack)?;
                let f = pop(&mut stack)?;
                let (depth, nodes) = (args.depth, args.nodes);
                let args = match args.v {
                    V::Tuple(a) => a,
                    _ => Vec::new(),
                };
                let v = match &f.v {
                    V::Global(g) if g.ends_with("_rebuild_tensor_v2") || g.ends_with("._rebuild_tensor") => match args.as_slice() {
                        [V::Storage(key, dtype), V::Int(off), size, stride, ..] => V::Tensor {
                            key: key.clone(),
                            dtype,
                            offset: usize::try_from(*off).ok().context("pickle: bad tensor offset")?,
                            shape: ints(size).context("pickle: bad tensor size")?,
                            stride: ints(stride).context("pickle: bad tensor stride")?,
                        },
                        _ => bail!("pickle: unexpected tensor arguments"),
                    },
                    V::Global(g) if g.ends_with("_rebuild_parameter") => args.into_iter().next().unwrap_or(V::Opaque),
                    V::Global(g) if g.ends_with("OrderedDict") || g == "builtins.dict" => V::Dict(Vec::new()),
                    V::Global(g) => V::Call(g.clone(), args),
                    _ => V::Opaque,
                };
                // (A parameter or a call: as deep and as large as its arguments at most.)
                let it = match &v {
                    V::Call(..) | V::Tensor { .. } => Item { v, depth, nodes },
                    V::Dict(_) | V::Opaque => leaf(v),
                    _ => Item { v, depth, nodes },
                };
                stack.push(it);
            }
            other => bail!("pickle: unsupported opcode 0x{other:02x} at {}", i - 1),
        }
    }
}

/// The tensors of a `torch.save` archive (nested dicts flatten to dotted names), with absolute
/// byte ranges into `bytes`. Tensors must be contiguous.
pub fn read_tensors(bytes: &[u8]) -> Result<Vec<(String, TorchTensor)>> {
    read_impl(bytes, false)
}

/// [`read_tensors`] that also accepts tensors stored densely in another dimension order (a
/// transposed view saved as is): their `stride` says how to index them, and `start..end` covers
/// the whole dense block.
pub fn read_tensors_dense(bytes: &[u8]) -> Result<Vec<(String, TorchTensor)>> {
    read_impl(bytes, true)
}

/// Where a pickled tensor's elements are in the archive (see [`read_tensors_dense`] for
/// `permuted`).
#[allow(clippy::too_many_arguments)]
fn locate(
    name: &str,
    key: &str,
    dtype: &'static str,
    offset: usize,
    shape: &[usize],
    stride: &[usize],
    prefix: &str,
    entries: &HashMap<String, (usize, usize)>,
    permuted: bool,
) -> Result<TorchTensor> {
    let es = dtype_size(dtype);
    if shape.len() != stride.len() {
        bail!("tensor {name}: {} strides for shape {shape:?}", stride.len());
    }
    let elems = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
    let Some(bytes) = elems.and_then(|n| n.checked_mul(es)) else {
        bail!("tensor {name}: shape {shape:?} too large");
    };
    // (Below: products of dimensions, bounded by `bytes`.)
    let mut expect = 1usize;
    let row_major = shape.iter().zip(stride).rev().all(|(d, s)| {
        let ok = *d <= 1 || *s == expect;
        expect = expect.saturating_mul(*d);
        ok
    });
    // A dense permutation: sorted by stride, each is the product of the smaller dims.
    let dense = || {
        let mut ds: Vec<(usize, usize)> = stride.iter().copied().zip(shape.iter().copied()).filter(|p| p.1 > 1).collect();
        ds.sort_unstable();
        let mut e = 1usize;
        ds.iter().all(|&(s, d)| {
            let ok = s == e;
            e = e.saturating_mul(d);
            ok
        })
    };
    if !(row_major || (permuted && dense())) {
        bail!("tensor {name} is not contiguous (stride {stride:?} for shape {shape:?})");
    }
    let (start, len) = *entries
        .get(&format!("{prefix}data/{key}"))
        .with_context(|| format!("tensor {name}: storage {key} missing"))?;
    let a = offset.checked_mul(es).and_then(|o| start.checked_add(o));
    let Some((a, b)) = a.and_then(|a| Some((a, a.checked_add(bytes)?))) else {
        bail!("tensor {name} overruns its storage");
    };
    if b > start + len {
        bail!("tensor {name} overruns its storage");
    }
    Ok(TorchTensor {
        dtype,
        shape: shape.to_vec(),
        stride: stride.to_vec(),
        start: a,
        end: b,
    })
}

/// A value of a checkpoint's pickle, for the checkpoints that carry more than a state dict (a
/// model's class name and constructor arguments beside its tensors). Callables are never run:
/// a call is its name and arguments ([`PyValue::Call`]), a class its name ([`PyValue::Global`]).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum PyValue {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<PyValue>),
    Tuple(Vec<PyValue>),
    /// In the pickle's order.
    Dict(Vec<(PyValue, PyValue)>),
    /// `module.name` of a class or function.
    Global(String),
    /// `module.name(args)` that was not evaluated (e.g. `fractions.Fraction('39/5')`).
    Call(String, Vec<PyValue>),
    /// A [`PyValue::Call`] whose object was then given a state (pickle's BUILD, as
    /// `__setstate__` would take it): an OmegaConf `DictConfig` and its `_content`.
    Built(String, Vec<PyValue>, Box<PyValue>),
    Tensor(TorchTensor),
    /// Anything else (persistent ids other than storages, objects built from a state).
    Opaque,
}

impl PyValue {
    /// The value of string key `key` of a dict.
    pub fn get(&self, key: &str) -> Option<&PyValue> {
        match self {
            PyValue::Dict(d) => d.iter().find(|(k, _)| matches!(k, PyValue::Str(s) if s == key)).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            PyValue::Str(s) => Some(s),
            _ => None,
        }
    }
    /// An int, or a bool as 0 / 1 (as Python's `int(...)`).
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            PyValue::Int(i) => Some(*i),
            PyValue::Bool(b) => Some(*b as i64),
            _ => None,
        }
    }
    /// A float, int or bool.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            PyValue::Float(f) => Some(*f),
            _ => self.as_i64().map(|i| i as f64),
        }
    }
    /// Python truthiness of the plain values (None, bools, numbers, strings, containers).
    pub fn truthy(&self) -> bool {
        match self {
            PyValue::None => false,
            PyValue::Bool(b) => *b,
            PyValue::Int(i) => *i != 0,
            PyValue::Float(f) => *f != 0.0,
            PyValue::Str(s) => !s.is_empty(),
            PyValue::List(l) | PyValue::Tuple(l) => !l.is_empty(),
            PyValue::Dict(d) => !d.is_empty(),
            _ => true,
        }
    }
    /// The items of a list or tuple.
    pub fn items(&self) -> Option<&[PyValue]> {
        match self {
            PyValue::List(l) | PyValue::Tuple(l) => Some(l),
            _ => None,
        }
    }
}

/// The whole object of a `torch.save` archive, its tensors located in `bytes` (contiguous ones
/// only). Nothing of it is executed.
pub fn read_object(bytes: &[u8]) -> Result<PyValue> {
    let entries = zip_entries(bytes)?;
    let pkl = entries
        .keys()
        .find(|k| k.ends_with("/data.pkl") || *k == "data.pkl")
        .context("torch checkpoint: no data.pkl")?
        .clone();
    let prefix = pkl.strip_suffix("data.pkl").unwrap();
    let (po, pn) = entries[&pkl];
    fn conv(v: V, prefix: &str, entries: &HashMap<String, (usize, usize)>) -> Result<PyValue> {
        let all = |l: Vec<V>| l.into_iter().map(|v| conv(v, prefix, entries)).collect::<Result<Vec<_>>>();
        Ok(match v {
            V::None => PyValue::None,
            V::Bool(b) => PyValue::Bool(b),
            V::Int(i) => PyValue::Int(i),
            V::Float(f) => PyValue::Float(f),
            V::Str(s) => PyValue::Str(s),
            V::Tuple(l) => PyValue::Tuple(all(l)?),
            V::List(l) => PyValue::List(all(l)?),
            V::Dict(d) => PyValue::Dict(
                d.into_iter()
                    .map(|(k, v)| Ok((conv(k, prefix, entries)?, conv(v, prefix, entries)?)))
                    .collect::<Result<Vec<_>>>()?,
            ),
            V::Global(g) => PyValue::Global(g),
            V::Call(g, a) => PyValue::Call(g, all(a)?),
            V::Built(g, a, st) => PyValue::Built(g, all(a)?, Box::new(conv(*st, prefix, entries)?)),
            V::Tensor {
                key,
                dtype,
                offset,
                shape,
                stride,
            } => PyValue::Tensor(locate("tensor", &key, dtype, offset, &shape, &stride, prefix, entries, false)?),
            V::Storage(..) | V::Mark | V::Opaque => PyValue::Opaque,
        })
    }
    conv(unpickle(&bytes[po..po + pn])?, prefix, &entries)
}

fn read_impl(bytes: &[u8], permuted: bool) -> Result<Vec<(String, TorchTensor)>> {
    let entries = zip_entries(bytes)?;
    let pkl = entries
        .keys()
        .find(|k| k.ends_with("/data.pkl") || *k == "data.pkl")
        .context("torch checkpoint: no data.pkl")?
        .clone();
    let prefix = pkl.strip_suffix("data.pkl").unwrap();
    let (po, pn) = entries[&pkl];
    let root = unpickle(&bytes[po..po + pn])?;
    let mut out = Vec::new();
    fn walk(
        v: &V,
        name: &str,
        prefix: &str,
        entries: &HashMap<String, (usize, usize)>,
        out: &mut Vec<(String, TorchTensor)>,
        permuted: bool,
    ) -> Result<()> {
        match v {
            V::Dict(d) => {
                for (k, v) in d {
                    if let V::Str(k) = k {
                        let n = if name.is_empty() { k.clone() } else { format!("{name}.{k}") };
                        walk(v, &n, prefix, entries, out, permuted)?;
                    }
                }
            }
            V::Tensor {
                key,
                dtype,
                offset,
                shape,
                stride,
            } => out.push((
                name.to_string(),
                locate(name, key, dtype, *offset, shape, stride, prefix, entries, permuted)?,
            )),
            _ => {}
        }
        Ok(())
    }
    walk(&root, "", prefix, &entries, &mut out, permuted)?;
    Ok(out)
}

#[cfg(all(test, has_test_data))]
mod tests {
    #[test]
    fn reads_a_torch_save_file() {
        // torch.save({'a.weight': [[1,2,3],[4,5,6]] f32, 'b': arange(4) f16, 'c': arange(10, bf16)[2:6]})
        let bytes = include_bytes!("../tests/data/tiny.pt");
        assert!(super::is_torch_zip(bytes));
        let t: std::collections::HashMap<_, _> = super::read_tensors(bytes).unwrap().into_iter().collect();
        let a = &t["a.weight"];
        assert_eq!((a.dtype, a.shape.as_slice()), ("F32", &[2usize, 3][..]));
        let av: Vec<f32> = bytes[a.start..a.end]
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(av, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = &t["b"];
        assert_eq!((b.dtype, b.end - b.start), ("F16", 8));
        let bv: Vec<f32> = bytes[b.start..b.end]
            .chunks(2)
            .map(|c| half::f16::from_le_bytes(c.try_into().unwrap()).to_f32())
            .collect();
        assert_eq!(bv, [0.0, 1.0, 2.0, 3.0]);
        let c = &t["c"];
        let cv: Vec<f32> = bytes[c.start..c.end]
            .chunks(2)
            .map(|c| half::bf16::from_le_bytes(c.try_into().unwrap()).to_f32())
            .collect();
        assert_eq!(cv, [2.0, 3.0, 4.0, 5.0]);
    }
}
