//! Convert segmentation results to original-resolution PNGs.
use super::Instance;
use anyhow::{Result, ensure};

impl Instance {
    /// Number of foreground pixels.
    pub fn area(&self) -> usize {
        self.mask.iter().filter(|&&p| p != 0).count()
    }
}

/// Combine matches into a single binary PNG. When `rgb` is supplied,
/// use the union as the alpha channel of a cutout. With no matches the
/// result is black or fully transparent.
pub fn union_png(width: usize, height: usize, matches: &[Instance], rgb: Option<&[u8]>) -> Result<Vec<u8>> {
    let pixels = width
        .checked_mul(height)
        .filter(|&n| n > 0 && n < (1usize << 29))
        .ok_or_else(|| anyhow::anyhow!("invalid mask dimensions"))?;
    ensure!(
        matches.iter().all(|m| m.mask.len() == pixels),
        "mask dimensions do not match the image"
    );
    ensure!(
        rgb.is_none_or(|x| x.len() == pixels * 3),
        "expected RGB pixels at the mask resolution"
    );
    let mut alpha = vec![0u8; pixels];
    for m in matches {
        for (a, p) in alpha.iter_mut().zip(&m.mask) {
            *a |= p;
        }
    }
    if let Some(rgb) = rgb {
        let mut rgba = Vec::with_capacity(pixels * 4);
        for (px, a) in rgb.as_chunks::<3>().0.iter().zip(alpha) {
            // Clear hidden pixels too, so the PNG cannot reveal the background.
            if a == 0 {
                rgba.extend_from_slice(&[0; 4]);
            } else {
                rgba.extend_from_slice(px);
                rgba.push(255);
            }
        }
        Ok(crate::png::encode_rgba(width, height, &rgba))
    } else {
        Ok(crate::png::encode_mask(width, height, &alpha))
    }
}
