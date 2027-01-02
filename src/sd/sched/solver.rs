use super::{Prediction, Rng, Sampler, Schedule};
use anyhow::{Result, ensure};

/// State of one image's sampling loop. Keeps only the previous denoised
/// prediction for DPM++ 2M, two for UniPC, and none for the other samplers.
pub struct Solver<'a> {
    schedule: &'a Schedule,
    sampler: Sampler,
    times: &'a [f64],
    sigmas: &'a [f64],
    expected: Option<(usize, usize)>,
    previous: Option<Vec<f32>>,
    older: Option<Vec<f32>>,
}

impl Schedule {
    /// Start a trajectory with the timesteps and sigmas from [`Self::plan_for`].
    /// The first step may be partway down the grid, as in img2img.
    pub fn solver<'a>(&'a self, sampler: Sampler, times: &'a [f64], sigmas: &'a [f64]) -> Solver<'a> {
        Solver {
            schedule: self,
            sampler,
            times,
            sigmas,
            expected: None,
            previous: None,
            older: None,
        }
    }
}

impl Solver<'_> {
    /// Advance one interval, in order. `predict(raw, timestep, sigma)` must
    /// apply [`Schedule::scale_input`] to the latent and return the guided
    /// model prediction (epsilon or v). KDPM2 calls it again at a midpoint
    /// except on the last interval. An error leaves latent and history intact.
    pub fn advance(
        &mut self,
        x: &mut [f32],
        i: usize,
        rng: &mut Rng,
        predict: &mut (impl FnMut(&[f32], f64, f64) -> Result<Vec<f32>> + ?Sized),
    ) -> Result<()> {
        ensure!(
            self.sigmas.len() == self.times.len() + 1 && i < self.times.len(),
            "invalid sampler grid or step {i}"
        );
        if let Some((index, len)) = self.expected {
            ensure!(i == index && x.len() == len, "expected step {index} with {len} latent values");
        }
        let (t, sigma, next) = (self.times[i], self.sigmas[i], self.sigmas[i + 1]);
        ensure!(
            sigma.is_finite() && sigma > next && next >= 0.,
            "noise levels must decrease at step {i} ({sigma} to {next})"
        );
        let mut model = predict(x, t, sigma)?;
        ensure!(model.len() == x.len(), "model output length differs from latent at step {i}");
        match self.sampler {
            Sampler::Ddim => self.ddim(x, &model, i),
            Sampler::Kdpm2 if next > 0. => {
                // Integrate to the log midpoint. Evaluate there, then take
                // the full step from the original x with this derivative.
                let mid = (sigma * next).sqrt();
                for (v, &xi) in model.iter_mut().zip(x.iter()) {
                    let eps = self.epsilon(xi, *v, sigma);
                    *v = (xi as f64 + (mid - sigma) * eps) as f32;
                }
                let out = predict(&model, self.schedule.timestep(mid), mid)?;
                ensure!(out.len() == x.len(), "midpoint output length differs from latent at step {i}");
                for ((xi, &xm), m) in x.iter_mut().zip(&model).zip(out) {
                    *xi = (*xi as f64 + (next - sigma) * self.epsilon(xm, m, mid)) as f32;
                }
            }
            Sampler::Dpmpp2m | Sampler::Dpmpp2mKarras | Sampler::Dpmpp2mSdeKarras | Sampler::UniPc => {
                self.multistep(x, model, i, rng);
            }
            _ => self.schedule.step(x, &model, sigma, next, self.sampler, rng),
        }
        self.expected = Some((i + 1, x.len()));
        Ok(())
    }

    /// In our coordinates x = x_0 + sigma * epsilon.
    fn epsilon(&self, x: f32, m: f32, sigma: f64) -> f64 {
        match self.schedule.prediction {
            Prediction::Epsilon => m as f64,
            Prediction::V => m as f64 / sigma.hypot(1.) + x as f64 * sigma / (1. + sigma * sigma),
        }
    }

    fn ddim(&self, x: &mut [f32], model: &[f32], i: usize) {
        let grid = &self.schedule.train_sigmas;
        let sigma = self.sigmas[i];
        // Diffusers DDIM uses an integer training stride even with trailing
        // or linspace spacing. Convert its x_prev back into coordinates for
        // the next actual UNet call (or unscaled VAE input at the end).
        let prev = (self.times[i] as usize).checked_sub(grid.len() / self.times.len());
        let last = if self.schedule.set_alpha_to_one { 0. } else { grid[0] };
        let target = prev.and_then(|j| grid.get(j).copied()).unwrap_or(last);
        let scale = self.sigmas[i + 1].hypot(1.) / target.hypot(1.);
        for (xi, &m) in x.iter_mut().zip(model) {
            let eps = self.epsilon(*xi, m, sigma);
            *xi = (scale * (*xi as f64 + (target - sigma) * eps)) as f32;
        }
    }

    fn multistep(&mut self, x: &mut [f32], mut d: Vec<f32>, i: usize, rng: &mut Rng) {
        let (sigma, next) = (self.sigmas[i], self.sigmas[i + 1]);
        for (&v, m) in x.iter().zip(&mut d) {
            *m = (v as f64 - sigma * self.epsilon(v, *m, sigma)) as f32;
        }
        if next == 0. {
            x.copy_from_slice(&d);
            return;
        }
        let uni = self.sampler == Sampler::UniPc;
        let sde = self.sampler == Sampler::Dpmpp2mSdeKarras;
        let h = (sigma / next).ln();
        let ratio = next / sigma;
        let decay = if sde { ratio * ratio } else { ratio };
        let noise = next * (1. - decay).sqrt();
        let previous = self.previous.as_deref();
        let weight = if let Some(prev) = previous {
            let h_prev = (self.sigmas[i - 1] / sigma).ln();
            if uni {
                self.correct(x, i, h_prev, prev, &d);
            }
            0.5 * h / h_prev
        } else {
            0.
        };
        // DPM++ 2M midpoint and UniP order two share the same prediction.
        // For SDE eta=1, use twice the decay exponent and add one Gaussian
        // increment per latent component on each nonterminal interval.
        for (j, v) in x.iter_mut().enumerate() {
            let mut estimate = d[j] as f64;
            if let Some(prev) = previous {
                estimate += weight * (estimate - prev[j] as f64);
            }
            let sample = decay * *v as f64 + (1. - decay) * estimate;
            *v = if sde { sample + noise * rng.normal() as f64 } else { sample } as f32;
        }
        if uni {
            self.older = self.previous.take();
        }
        self.previous = Some(d);
    }

    /// UniC-BH2 as a correction to the preceding UniP result. Subtract
    /// the predictor's 1/2 coefficient so no copy of the old x is needed.
    fn correct(&self, x: &mut [f32], i: usize, h: f64, prev: &[f32], d: &[f32]) {
        let b = (-h).exp_m1();
        let (left, right) = if self.older.is_some() {
            let r = (self.sigmas[i - 2] / self.sigmas[i - 1]).ln() / h;
            let phi = b / -h - 1.;
            let b1 = phi / b;
            let b2 = 2. * (phi / -h - 0.5) / b;
            // Solve [[1,1],[-r,1]] * rho = [b1,b2].
            let rho = (b1 - b2) / (1. + r);
            ((rho - 0.5) / r, b1 - rho)
        } else {
            (0., 0.5)
        };
        for (j, v) in x.iter_mut().enumerate() {
            let p = prev[j] as f64;
            let past = self.older.as_ref().map_or(0., |old| left * (p - old[j] as f64));
            *v = (*v as f64 - b * (past + right * (d[j] as f64 - p))) as f32;
        }
    }
}
