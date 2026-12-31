//! TAEH3 over a CUDA VAE pass. The previous input of every memory
//! block stays on device. Two convolution taps concatenate it with the
//! current frame without constructing a concatenated tensor.

use super::{Backend, Conv, Result, Scale, Size, Taeh3};
use crate::cuda_vae::{DFrame, Engine, Out, Pass};

impl Taeh3 {
    pub(super) fn accelerator(&self) -> Option<&Engine> {
        crate::gpu::active()?;
        self.engine.get_or_init(|| Engine::new("OXINFER_TAEH3_GPU")).as_ref()
    }
}

impl<'p> Backend for Pass<'p, '_> {
    type Frame = DFrame<'p>;

    fn put(&self, data: Vec<f32>, channels: usize) -> Result<Self::Frame> {
        self.upload(&data, channels)
    }

    fn get(&self, x: Self::Frame, pixels: usize, channels: usize) -> Result<Vec<f32>> {
        self.download(&x, pixels, channels)
    }

    fn split(&self, x: Self::Frame, _: usize) -> [Self::Frame; 2] {
        [x.half(0), x.half(1)]
    }

    fn conv(
        &mut self,
        layer: &Conv,
        inputs: &[Option<&Self::Frame>],
        (h, w): Size,
        scale: Scale,
        add: Option<&Self::Frame>,
        relu: bool,
    ) -> Result<Self::Frame> {
        let out = match scale {
            Scale::Split => Out::Halves,
            _ if layer.cout < 32 => Out::Dense,
            _ => Out::Frame,
        };
        let stride = if scale == Scale::Down { 2 } else { 1 };
        let (mut y, a, b) = Pass::conv(self, layer, inputs, h, w, stride, scale == Scale::Up, add, out)?;
        if relu {
            self.relu(&mut y, a * b)?;
        }
        Ok(y)
    }
}
