//! Stable Diffusion samplers over the model's training noise schedule from
//! `scheduler/scheduler_config.json`. Use [`Schedule::plan_for`] and a fresh
//! [`Schedule::solver`] per image to include multistep history and midpoint calls.

#[cfg(test)]
mod reference;
mod solver;
pub use solver::Solver;

use super::ops::Rng;
use anyhow::{Result, bail};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Sampler {
    Euler,
    EulerAncestral,
    /// Euler over "trailing" timesteps whatever the model's scheduler config says: what few-step
    /// distillations expect (SDXL-Lightning on the SDXL base model).
    EulerTrailing,
    /// Euler ancestral over "trailing" timesteps.
    EulerAncestralTrailing,
    /// Latent consistency model sampling, for a base pipeline with an LCM-LoRA.
    Lcm,
    /// DPM-Solver++(2M), deterministic midpoint method.
    Dpmpp2m,
    /// DPM-Solver++(2M) on the Karras noise schedule.
    Dpmpp2mKarras,
    /// DPM-Solver++(2M) SDE on the Karras schedule, eta = 1.
    Dpmpp2mSdeKarras,
    /// Unified predictor–corrector, order two, BH2.
    UniPc,
    /// Deterministic DDIM (eta = 0).
    Ddim,
    /// DPM2 with a second evaluation at the geometric midpoint.
    Kdpm2,
}

impl Sampler {
    /// All supported samplers, in declaration order.
    pub const ALL: &'static [Self] = &[
        Self::Euler,
        Self::EulerAncestral,
        Self::EulerTrailing,
        Self::EulerAncestralTrailing,
        Self::Lcm,
        Self::Dpmpp2m,
        Self::Dpmpp2mKarras,
        Self::Dpmpp2mSdeKarras,
        Self::UniPc,
        Self::Ddim,
        Self::Kdpm2,
    ];

    /// Accept canonical names and common UI or Diffusers spellings.
    pub fn parse(name: &str) -> Option<Self> {
        let key: String = name
            .chars()
            .filter(|c| !matches!(c, '_' | '-' | '\'' | '’') && !c.is_ascii_whitespace())
            .map(|c| if c == '+' { 'p' } else { c.to_ascii_lowercase() })
            .collect();
        Some(match key.as_str() {
            "lcm" => Self::Lcm,
            "euler" => Self::Euler,
            "eulera" | "eulerancestral" => Self::EulerAncestral,
            "eulertrailing" => Self::EulerTrailing,
            "euleratrailing" | "eulerancestraltrailing" => Self::EulerAncestralTrailing,
            "dpms" | "dpmpp" | "dpmsolverpp" | "dpmpp2m" | "dpmsolverpp2m" | "dpmsolvermultistepscheduler" => Self::Dpmpp2m,
            "dpmpp2mkarras" | "dpmsolverpp2mkarras" => Self::Dpmpp2mKarras,
            "dpmpp2msdekarras" | "dpmsolverpp2msdekarras" | "spotsdpmpp2msdekarras" => Self::Dpmpp2mSdeKarras,
            "unipc" | "unipc2" | "unipcmultistepscheduler" => Self::UniPc,
            "ddim" | "ddimscheduler" => Self::Ddim,
            "kdpm2" | "dpm2" | "kdpm2discretescheduler" => Self::Kdpm2,
            _ => return None,
        })
    }

    /// Canonical sampler names, for messages.
    pub const NAMES: &'static str =
        "euler, euler_a, euler_trailing, euler_a_trailing, lcm, dpmpp_2m, dpmpp_2m_karras, dpmpp_2m_sde_karras, unipc, ddim or kdpm2";

    /// Canonical spelling for recording a reproducible request.
    pub fn name(self) -> &'static str {
        match self {
            Self::Lcm => "lcm",
            Self::Euler => "euler",
            Self::EulerAncestral => "euler_a",
            Self::EulerTrailing => "euler_trailing",
            Self::EulerAncestralTrailing => "euler_a_trailing",
            Self::Dpmpp2m => "dpmpp_2m",
            Self::Dpmpp2mKarras => "dpmpp_2m_karras",
            Self::Dpmpp2mSdeKarras => "dpmpp_2m_sde_karras",
            Self::UniPc => "unipc",
            Self::Ddim => "ddim",
            Self::Kdpm2 => "kdpm2",
        }
    }

    fn ancestral(self) -> bool {
        matches!(self, Self::EulerAncestral | Self::EulerAncestralTrailing)
    }

    fn trailing(self) -> bool {
        matches!(self, Self::EulerTrailing | Self::EulerAncestralTrailing)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Prediction {
    Epsilon,
    V,
}

pub struct Schedule {
    /// sigma for each training timestep (index = timestep).
    train_sigmas: Vec<f64>,
    spacing: Option<String>,
    set_alpha_to_one: bool,
    // LCM-LoRA's original inference grid and discrete boundary scaling.
    lcm_steps: usize,
    lcm_scale: f64,
    steps_offset: usize,
    pub prediction: Prediction,
    /// The config names an ancestral scheduler (`EulerAncestralDiscreteScheduler`).
    pub ancestral: bool,
}

impl Schedule {
    pub fn load(path: &Path) -> Result<Self> {
        let cfg: serde_json::Value = crate::config::read_config(path)?;
        let n = cfg["num_train_timesteps"].as_u64().unwrap_or(1000) as usize;
        // (The spacings divide by n - 1; one sigma each, 1000 in every release.)
        if !(2..=1 << 20).contains(&n) {
            bail!("scheduler config: num_train_timesteps {n} is not from 2 to 2^20");
        }
        let (b0, b1) = (
            cfg["beta_start"].as_f64().unwrap_or(0.00085),
            cfg["beta_end"].as_f64().unwrap_or(0.012),
        );
        let betas: Vec<f64> = match cfg["beta_schedule"].as_str().unwrap_or("scaled_linear") {
            "scaled_linear" => (0..n)
                .map(|i| (b0.sqrt() + (b1.sqrt() - b0.sqrt()) * i as f64 / (n - 1) as f64).powi(2))
                .collect(),
            "linear" => (0..n).map(|i| b0 + (b1 - b0) * i as f64 / (n - 1) as f64).collect(),
            other => bail!("beta schedule {other} is not supported"),
        };
        let mut ac = 1.0;
        let train_sigmas = betas
            .iter()
            .map(|b| {
                ac *= 1.0 - b;
                ((1.0 - ac) / ac).sqrt()
            })
            .collect();
        let prediction = match cfg["prediction_type"].as_str().unwrap_or("epsilon") {
            "epsilon" => Prediction::Epsilon,
            "v_prediction" => Prediction::V,
            other => bail!("prediction type {other} is not supported"),
        };
        Ok(Self {
            train_sigmas,
            lcm_steps: cfg["original_inference_steps"].as_u64().unwrap_or(50).clamp(1, n as u64) as usize,
            lcm_scale: cfg["timestep_scaling"].as_f64().filter(|s| s.is_finite() && *s > 0.).unwrap_or(10.),
            // Old configs lack this key. DDIM defaults to leading, the others to linspace.
            spacing: cfg["timestep_spacing"].as_str().map(str::to_owned),
            set_alpha_to_one: cfg["set_alpha_to_one"].as_bool().unwrap_or(true),
            steps_offset: cfg["steps_offset"].as_u64().unwrap_or(0) as usize,
            prediction,
            ancestral: cfg["_class_name"].as_str().is_some_and(|c| c.contains("Ancestral")),
        })
    }

    /// Timesteps and sigmas (one extra trailing 0) for `steps` inference steps, and the noise
    /// scale of the initial latent.
    pub fn plan(&self, steps: usize) -> (Vec<f64>, Vec<f64>, f64) {
        self.plan_spaced(steps, self.spacing.as_deref().unwrap_or("linspace"))
    }

    /// The size of the distillation grid for LCM-LoRA (normally 50).
    pub fn lcm_steps(&self) -> usize {
        self.lcm_steps
    }

    /// Reject invalid requests before allocating or running a partial schedule.
    pub(crate) fn validate_steps(&self, steps: usize, sampler: Sampler) -> Result<()> {
        let n = self.train_sigmas.len();
        let limit = match sampler {
            Sampler::Lcm => self.lcm_steps(),
            Sampler::Dpmpp2m | Sampler::UniPc if self.spacing.as_deref() != Some("trailing") => n - 1,
            _ => n,
        };
        if !(1..=limit).contains(&steps) {
            bail!("{} accepts 1 to {limit} steps", sampler.name());
        }
        Ok(())
    }

    /// [`Schedule::plan`] using the requested sampling scheme. LCM uses at
    /// most [`Self::lcm_steps`] distinct steps. The pipeline rejects larger requests.
    pub fn plan_for(&self, steps: usize, sampler: Sampler) -> (Vec<f64>, Vec<f64>, f64) {
        if sampler == Sampler::Lcm {
            // Select evenly spaced indices from the descending distillation
            // grid. For 4 steps out of 50 at 1000 training steps this is
            // [999, 759, 499, 259], different from Euler's trailing spacing.
            let grid = self.lcm_steps;
            let stride = self.train_sigmas.len() / grid;
            let steps = steps.min(grid);
            let mut timesteps = Vec::with_capacity(steps);
            let mut sigmas = Vec::with_capacity(steps + 1);
            for i in 0..steps {
                let index = (i as u64 * grid as u64 / steps as u64) as usize;
                let t = (grid - index) * stride - 1;
                timesteps.push(t as f64);
                sigmas.push(self.train_sigmas[t]);
            }
            sigmas.push(0.);
            // We store x_t / sqrt(alpha_t) throughout. LCM starts with unit
            // Gaussian x_t, so scale_input must recover that same noise.
            let init = (1. + sigmas[0] * sigmas[0]).sqrt();
            return (timesteps, sigmas, init);
        }
        match sampler {
            Sampler::Dpmpp2m | Sampler::Dpmpp2mKarras | Sampler::Dpmpp2mSdeKarras | Sampler::UniPc | Sampler::Ddim => {
                self.plan_discrete(steps, sampler)
            }
            _ if sampler.trailing() => self.plan_spaced(steps, "trailing"),
            _ => self.plan(steps),
        }
    }

    // DPM-Solver and UniPC divide the grid into steps + 1 points and omit the
    // lowest one. DDIM uses steps points, including the lowest. Both start with
    // unit Gaussian noise in x_t coordinates (before dividing by sqrt(alpha)).
    fn plan_discrete(&self, steps: usize, sampler: Sampler) -> (Vec<f64>, Vec<f64>, f64) {
        let n = self.train_sigmas.len();
        let mut ts = Vec::with_capacity(steps);
        let mut sigmas = Vec::with_capacity(steps + 1);
        if matches!(sampler, Sampler::Dpmpp2mKarras | Sampler::Dpmpp2mSdeKarras) {
            // Karras et al., rho = 7. Retain continuous sigmas for the solver.
            let hi = self.train_sigmas[n - 1].powf(1. / 7.);
            let lo = self.train_sigmas[0].powf(1. / 7.);
            for i in 0..steps {
                let fraction = i as f64 / (steps.max(2) - 1) as f64;
                let sigma = (hi + fraction * (lo - hi)).powi(7);
                ts.push(self.timestep(sigma).round_ties_even());
                sigmas.push(sigma);
            }
        } else {
            let ddim = sampler == Sampler::Ddim;
            let points = steps + usize::from(!ddim);
            let spacing = self.spacing.as_deref().unwrap_or(if ddim { "leading" } else { "linspace" });
            for i in 0..steps {
                let index = points - 1 - i;
                let t = match spacing {
                    "trailing" => ((steps - i) as f64 * n as f64 / steps as f64).round_ties_even() - 1.,
                    "leading" => (index * (n / points)).saturating_add(self.steps_offset) as f64,
                    _ => (index as f64 * ((n - 1) as f64 / (points.max(2) - 1) as f64)).round_ties_even(),
                };
                let t = (t as usize).min(n - 1);
                ts.push(t as f64);
                sigmas.push(self.train_sigmas[t]);
            }
        }
        sigmas.push(0.);
        let init = sigmas[0].hypot(1.);
        (ts, sigmas, init)
    }

    /// Invert the training grid by linear interpolation in log sigma.
    fn timestep(&self, sigma: f64) -> f64 {
        let grid = &self.train_sigmas;
        let hi = grid.partition_point(|&s| s < sigma).clamp(1, grid.len() - 1);
        let lo = hi - 1;
        let frac = (sigma / grid[lo]).ln() / (grid[hi] / grid[lo]).ln();
        lo as f64 + frac.clamp(0., 1.)
    }

    fn plan_spaced(&self, steps: usize, spacing: &str) -> (Vec<f64>, Vec<f64>, f64) {
        let n = self.train_sigmas.len();
        let ts: Vec<f64> = match spacing {
            "linspace" => (0..steps)
                .map(|i| (n - 1) as f64 * (steps - 1 - i) as f64 / (steps.max(2) - 1) as f64)
                .collect(),
            "trailing" => {
                let ratio = n as f64 / steps as f64;
                (0..steps).map(|i| (n as f64 - i as f64 * ratio).round() - 1.0).collect()
            }
            _ => {
                let ratio = n / steps;
                (0..steps).rev().map(|i| (i * ratio + self.steps_offset) as f64).collect()
            }
        };
        // Linear interpolation of the training sigmas at (possibly fractional) timesteps.
        let interp = |t: f64| {
            let i = t.floor().clamp(0.0, (n - 1) as f64) as usize;
            let f = t - i as f64;
            if i + 1 < n {
                self.train_sigmas[i] * (1.0 - f) + self.train_sigmas[i + 1] * f
            } else {
                self.train_sigmas[n - 1]
            }
        };
        let mut sigmas: Vec<f64> = ts.iter().map(|&t| interp(t)).collect();
        let max = sigmas.iter().cloned().fold(0.0, f64::max);
        sigmas.push(0.0);
        let init = if spacing == "linspace" || spacing == "trailing" {
            max
        } else {
            (max * max + 1.0).sqrt()
        };
        (ts, sigmas, init)
    }

    /// Input scaling for the model at noise level `sigma`.
    pub fn scale_input(sigma: f64) -> f32 {
        (1.0 / (sigma * sigma + 1.0).sqrt()) as f32
    }

    /// One Euler or LCM step given the model output for the scaled input.
    /// For other samplers use [`Self::solver`]. A single output without the
    /// grid, history or a callback can perform only the first-order update.
    pub fn step(&self, x: &mut [f32], model_out: &[f32], sigma: f64, next: f64, sampler: Sampler, rng: &mut Rng) {
        if sampler == Sampler::Lcm {
            return self.lcm_step(x, model_out, sigma, next, || rng.normal());
        }
        let s2 = sigma * sigma;
        let (sigma_to, up) = if sampler.ancestral() {
            let up = (next * next * (s2 - next * next) / s2).max(0.0).sqrt();
            ((next * next - up * up).max(0.0).sqrt(), up)
        } else {
            (next, 0.0)
        };
        let dt = (sigma_to - sigma) as f32;
        for (xi, &m) in x.iter_mut().zip(model_out) {
            let x0 = match self.prediction {
                Prediction::Epsilon => *xi - sigma as f32 * m,
                Prediction::V => (m as f64 * (-sigma / (s2 + 1.0).sqrt()) + *xi as f64 / (s2 + 1.0)) as f32,
            };
            let d = (*xi - x0) / sigma as f32;
            *xi += d * dt;
        }
        if up > 0.0 {
            for xi in x.iter_mut() {
                *xi += rng.normal() * up as f32;
            }
        }
    }
    // diffusers LCMScheduler in our sigma coordinates. A fresh noise draw
    // follows each denoised prediction except the final one. In particular
    // the prediction is never mixed with a residual Euler derivative.
    fn lcm_step(&self, x: &mut [f32], model_out: &[f32], sigma: f64, next: f64, mut noise: impl FnMut() -> f32) {
        let timestep = self.train_sigmas.partition_point(|s| *s < sigma);
        let t = timestep as f64 * self.lcm_scale;
        let norm = t.hypot(0.5);
        let skip = (0.5 / norm).powi(2);
        let out = t / norm;
        let a = 1.0 / (1.0 + sigma * sigma).sqrt();
        // x0 = x - sigma * eps or alpha * x - sqrt(1-alpha) * v.
        let (sample, model) = match self.prediction {
            Prediction::Epsilon => (out, -out * sigma),
            Prediction::V => (out * a * a, -out * sigma * a),
        };
        let sample = (sample + skip * a) as f32;
        for (v, &m) in x.iter_mut().zip(model_out) {
            *v = sample * *v + model as f32 * m;
            if next > 0. {
                *v += next as f32 * noise();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_names() {
        assert_eq!(Sampler::parse("euler"), Some(Sampler::Euler));
        assert_eq!(Sampler::parse("euler_ancestral"), Some(Sampler::EulerAncestral));
        assert_eq!(Sampler::parse("euler_trailing"), Some(Sampler::EulerTrailing));
        assert_eq!(Sampler::parse("euler_a_trailing"), Some(Sampler::EulerAncestralTrailing));
        assert_eq!(Sampler::parse("unknown"), None);
        for alias in ["DPMS", "DPM++", "dpmpp"] {
            assert_eq!(Sampler::parse(alias), Some(Sampler::Dpmpp2m));
        }
        assert_eq!(Sampler::parse("DPM++ 2M Karras"), Some(Sampler::Dpmpp2mKarras));
        for alias in ["DPM++2MSDEKarras", "Spot's DPM++2MSDEKarras", "spots_dpmpp_2m_sde_karras"] {
            assert_eq!(Sampler::parse(alias), Some(Sampler::Dpmpp2mSdeKarras));
        }
        assert_eq!(Sampler::parse("UniPC"), Some(Sampler::UniPc));
        assert_eq!(Sampler::parse("K-DPM-2"), Some(Sampler::Kdpm2));
        for &sampler in Sampler::ALL {
            assert_eq!(Sampler::parse(sampler.name()), Some(sampler));
        }
    }

    #[test]
    fn lcm_matches_diffusers_at_each_noise_level() -> Result<()> {
        let dir = crate::testdir::TestDir::new("sd-sched-lcm");
        let cfg = dir.join("scheduler_config.json");
        std::fs::write(&cfg, r#"{"beta_schedule":"scaled_linear","beta_start":0.00085,"beta_end":0.012}"#)?;
        let mut s = Schedule::load(&cfg)?;
        let (times, sigmas, init) = s.plan_for(4, Sampler::Lcm);
        assert_eq!(times, [999., 759., 499., 259.]);
        assert_eq!(s.plan_for(1, Sampler::Lcm).0, [999.]);
        assert_eq!(s.plan_for(50, Sampler::Lcm).0.last(), Some(&19.));
        // diffusers 0.43.0 LCMScheduler with the same predictions and
        // randn_tensor stub as below. Values are in diffusers' x_t units.
        for (prediction, reference) in [
            (
                Prediction::Epsilon,
                [
                    [1.08069289, -2.81400561, -1.03141069],
                    [2.63648486, -2.34798026, -4.81200409],
                    [4.25407410, 0.03876048, -9.64117050],
                    [5.06062794, 2.56557775, -13.02769089],
                ],
            ),
            (
                Prediction::V,
                [
                    [0.23401244, 0.29386768, -0.45314646],
                    [0.38900170, 1.14561319, -1.10238945],
                    [0.47501758, 2.52009201, -1.95643783],
                    [0.23961312, 4.08964872, -2.52254057],
                ],
            ),
        ] {
            s.prediction = prediction;
            let mut x = [0.3125, -1.75, 0.2].map(|v| v * init as f32);
            for (i, expected) in reference.into_iter().enumerate() {
                let k = (i + 1) as f32;
                let prediction = [0.0625, -0.875, 0.4].map(|v| v * k);
                let mut noise = [0.25, 0.125, -0.375].into_iter();
                s.lcm_step(&mut x, &prediction, sigmas[i], sigmas[i + 1], || noise.next().unwrap() * k);
                assert_eq!(noise.len(), if i == 3 { 3 } else { 0 });
                for (sample, target) in x.iter().zip(expected) {
                    let y = *sample * Schedule::scale_input(sigmas[i + 1]);
                    assert!((y as f64 - target).abs() < 2e-5, "step {i}: {y} vs {target}");
                }
            }
        }
        Ok(())
    }
}
