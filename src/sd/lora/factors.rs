//! Validate the shapes before reading any factor. A projection with a spatial
//! core (Tucker LoCon or LoHa) is reduced to an ordinary two-factor product.
//! Only the small input factor grows a spatial axis, never a full delta.
use super::{ROWS, Tensors, matrix_shape};
use crate::kernels::{axpy, recycle_local, scratch_local, weighted_values};
use anyhow::{Context, Result, ensure};

#[derive(Clone, Copy)]
pub(super) enum Piece {
    Up,
    Down,
    Core,
}

#[derive(Default)]
pub(super) struct Names {
    pub up: Option<String>,
    pub down: Option<String>,
    pub core: Option<String>,
}

impl Names {
    pub fn slot(&mut self, part: Piece) -> &mut Option<String> {
        match part {
            Piece::Up => &mut self.up,
            Piece::Down => &mut self.down,
            Piece::Core => &mut self.core,
        }
    }

    pub fn complete(&self) -> bool {
        self.up.is_some() && self.down.is_some()
    }

    /// LoCon stores up as [out,rank,1,1], LoHa with a core stores
    /// it transposed as [rank,out]. Ordinary low-rank pairs are [out,rank].
    pub fn shape(&self, t: &Tensors, transposed_core: bool) -> Result<Shape> {
        let down = t.shape(self.down.as_deref().context("missing down projection")?)?;
        let up = t.shape(self.up.as_deref().context("missing up projection")?)?;
        let (rank, input) = matrix_shape(&down).context("invalid down projection")?;
        let (rows, cols) = matrix_shape(&up).context("invalid up projection")?;
        let (out, inner) = if transposed_core && self.core.is_some() {
            (cols, rows)
        } else {
            (rows, cols)
        };
        ensure!(inner == rank, "incompatible projections {down:?} and {up:?}");
        let spatial = if let Some(key) = &self.core {
            let core = t.shape(key)?;
            ensure!(
                matches!(&core[..], [i,j,_,_] if *i == rank && *j == rank)
                    && matrix_shape(&core).is_some()
                    && down.get(1) == Some(&input)
                    && up.get(1) == Some(&cols),
                "invalid Tucker projections {up:?}, {down:?}, core {core:?}"
            );
            Some((core[2], core[3]))
        } else {
            None
        };
        let taps = spatial.map_or(1, |(h, w)| h * w);
        let cols = input.checked_mul(taps).context("projection width overflow")?;
        ensure!(
            rank.checked_mul(cols).is_some_and(|n| n <= isize::MAX as usize / 4),
            "projection too large"
        );
        Ok(Shape { out, cols, rank, spatial })
    }

    /// Called only after the source shapes and the corresponding base
    /// dimensions have been checked by resolve().
    pub fn load(&self, t: &Tensors, transposed_core: bool) -> Result<Product> {
        let up = t.f32(self.up.as_ref().unwrap())?;
        let down = t.f32(self.down.as_ref().unwrap())?;
        let rank = t.shape(self.down.as_ref().unwrap())?[0];
        let Some(core) = &self.core else {
            return Ok(Product { up, down, rank });
        };
        let middle = t.f32(core)?;
        let taps = middle.len() / rank / rank;
        let input = down.len() / rank;
        // D'[i,channel,tap] = sum_j T[i,j,tap] D[j,channel].
        let mut expanded = vec![0.; down.len() * taps];
        for (dst, plane) in expanded.chunks_exact_mut(input * taps).zip(middle.chunks_exact(rank * taps)) {
            for (d, kernel) in down.chunks_exact(input).zip(plane.chunks_exact(taps)) {
                for (pixel, &v) in dst.chunks_exact_mut(taps).zip(d) {
                    axpy(pixel, v, kernel);
                }
            }
        }
        let up = if transposed_core {
            let out = up.len() / rank;
            (0..up.len()).map(|i| up[i % rank * out + i / rank]).collect()
        } else {
            up
        };
        Ok(Product { up, down: expanded, rank })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Shape {
    pub out: usize,
    pub cols: usize,
    pub rank: usize,
    pub spatial: Option<(usize, usize)>,
}

impl Shape {
    pub fn fits(self, base: &[usize]) -> bool {
        matrix_shape(base) == Some((self.out, self.cols)) && self.spatial.is_none_or(|(h, w)| base.get(2..) == Some(&[h, w][..]))
    }
}

pub(super) struct Product {
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub rank: usize,
}

impl Product {
    fn tile(&self, first: usize, cols: usize, start: usize, width: usize, dst: &mut [f32]) {
        let n = dst.len() / width;
        let u = &self.up[first * self.rank..][..n * self.rank];
        weighted_values(u, &self.down[start..], cols, width, dst);
    }
}

pub(super) enum Delta {
    LowRank(Product),
    Hadamard(Product, Product),
    Kronecker(Matrix, Matrix),
}

impl Delta {
    /// For ordinary LoRA this uses the same ordered sum over rank as
    /// the scalar merge. LoHa multiplies two such sums element by element
    /// before applying the scale once.
    pub fn add(&self, first: usize, cols: usize, scale: f32, block: &mut [f32]) {
        const COLS: usize = 1280;
        let n = block.len() / cols;
        debug_assert!(n <= ROWS && block.len().is_multiple_of(cols));
        let (a, b) = match self {
            Self::Kronecker(a, b) => {
                // Each output row is one row of B repeated for each
                // column of A, multiplied by that entry of A.
                for (i, row) in block.chunks_exact_mut(cols).enumerate() {
                    let r = first + i;
                    let y = b.row(r % b.rows);
                    for (&x, dst) in a.row(r / b.rows).iter().zip(row.chunks_exact_mut(y.len())) {
                        for (w, &v) in dst.iter_mut().zip(y) {
                            *w += scale * (x * v);
                        }
                    }
                }
                return;
            }
            Self::LowRank(a) => (a, None),
            Self::Hadamard(a, b) => (a, Some(b)),
        };
        let len = n * cols.min(COLS);
        let mut buf = scratch_local(if b.is_some() { len * 2 } else { len });
        for start in (0..cols).step_by(COLS) {
            let width = COLS.min(cols - start);
            let (delta, extra) = buf.split_at_mut(n * width);
            a.tile(first, cols, start, width, delta);
            if let Some(b) = b {
                let rhs = &mut extra[..delta.len()];
                b.tile(first, cols, start, width, rhs);
                for (d, &v) in delta.iter_mut().zip(rhs.iter()) {
                    *d *= v;
                }
            }
            for (row, d) in block.chunks_exact_mut(cols).zip(delta.chunks_exact(width)) {
                axpy(&mut row[start..][..width], scale, d);
            }
        }
        recycle_local(buf);
    }
}

/// Either half of a Kronecker product may have been factored in turn.
/// The second half carries the convolution axes, when present.
#[derive(Default)]
pub(super) struct Kron {
    pub full: Option<String>,
    pub pair: Names,
}

impl Kron {
    pub fn complete(&self) -> bool {
        if self.full.is_some() {
            self.pair.down.is_none() && self.pair.up.is_none() && self.pair.core.is_none()
        } else {
            self.pair.complete()
        }
    }

    fn shape(&self, t: &Tensors) -> Result<Shape> {
        let Some(name) = &self.full else { return self.pair.shape(t, true) };
        let dims = t.shape(name)?;
        let (out, cols) = matrix_shape(&dims).context("invalid LoKr matrix")?;
        let spatial = match dims.as_slice() {
            [_, _] => None,
            [_, _, h, w] => Some((*h, *w)),
            _ => anyhow::bail!("invalid LoKr matrix {dims:?}"),
        };
        Ok(Shape {
            out,
            cols,
            spatial,
            rank: 0,
        })
    }

    pub fn combined(&self, other: &Self, t: &Tensors) -> Result<Shape> {
        let a = self.shape(t)?;
        let b = other.shape(t)?;
        ensure!(a.spatial.is_none(), "unexpected LoKr spatial axes on the first factor");
        ensure!(a.rank == 0 || b.rank == 0 || a.rank == b.rank, "inconsistent LoKr ranks");
        let out = a.out.checked_mul(b.out).context("LoKr height overflow")?;
        let cols = a.cols.checked_mul(b.cols).context("LoKr width overflow")?;
        ensure!(
            out.checked_mul(cols).is_some_and(|n| n <= isize::MAX as usize / 4),
            "LoKr matrix too large"
        );
        Ok(Shape {
            out,
            cols,
            rank: a.rank.max(b.rank),
            spatial: b.spatial,
        })
    }

    pub fn load(&self, t: &Tensors) -> Result<Matrix> {
        let s = self.shape(t)?;
        let data = if let Some(name) = &self.full {
            t.f32(name)?
        } else {
            // Materialize the small factor once, never its Kronecker product.
            let product = self.pair.load(t, true)?;
            let mut data = vec![0.; s.out * s.cols];
            let batch = ROWS.min(s.out);
            let parallel = data.len() >= 16384;
            crate::kernels::for_chunks(&mut data, batch * s.cols, parallel, |j, tile| {
                product.tile(j * batch, s.cols, 0, s.cols, tile);
            });
            data
        };
        Ok(Matrix {
            rows: s.out,
            cols: s.cols,
            data,
        })
    }
}

pub(super) struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Matrix {
    fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.cols..][..self.cols]
    }
}
