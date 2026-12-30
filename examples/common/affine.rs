//! Synthetic MLX group scales, biases and packed codes for the CPU benchmarks.

use anyhow::{Result, ensure};
use oxinfer::quant::{self, QBLOCK};

pub fn group(cols: usize) -> Result<usize> {
    let default = if cols.is_multiple_of(64) { 64 } else { QBLOCK };
    let g = std::env::var("GROUP").map_or(Ok(default), |v| v.parse::<usize>())?;
    ensure!(
        g != 0 && g.is_multiple_of(QBLOCK) && cols.is_multiple_of(g),
        "GROUP must be a positive multiple of {QBLOCK} dividing the input width"
    );
    Ok(g)
}

pub struct Sample {
    pub words: Vec<u32>,
    pub scales: Vec<u16>,
    pub biases: Vec<u16>,
    rows: usize,
    cols: usize,
    group: usize,
}

impl Sample {
    pub fn new(rows: usize, cols: usize, group: usize, seed: &mut u64) -> Self {
        let n = rows * cols;
        let mut rand = || {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*seed >> 32) as u32
        };
        let words = (0..n / 8).map(|_| rand()).collect();
        let scales = (0..n / group).map(|_| 0x3b80 + (rand() % 512) as u16).collect();
        let biases = (0..n / group).map(|_| 0xbd00 + (rand() % 512) as u16).collect();
        Self {
            words,
            scales,
            biases,
            rows,
            cols,
            group,
        }
    }

    pub fn repack(&self) -> quant::Q4Matrix {
        quant::from_mlx_q4(&self.words, &self.scales, &self.biases, self.rows, self.cols, self.group)
    }
}
