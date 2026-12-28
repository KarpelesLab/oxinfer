//! The samplers' schedules (`inference/pipeline/sampler.py`, `inference_engine.py`):
//! `FlowUniPCMultistepScheduler` (Wan's flow-matching UniPC: second order, `bh2`, predicting the
//! clean sample, lower order at the last step), and the refiner's zero-SNR DDPM schedule that
//! sets how much noise the upscaled latents get.

/// `np.linspace(a, b, n)`: `a + i (b - a) / (n - 1)`, the last value `b` exactly.
fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![a];
    }
    let step = (b - a) / (n - 1) as f64;
    let mut v: Vec<f64> = (0..n).map(|i| i as f64 * step + a).collect();
    v[n - 1] = b;
    v
}

/// `FlowUniPCMultistepScheduler` with the reference's settings (`num_train_timesteps` 1000,
/// `solver_order` 2, `bh2`, `predict_x0`, `lower_order_final`, final sigma 0) after
/// `set_timesteps(steps, shift)`.
#[derive(Clone, Debug)]
pub struct UniPc {
    /// `steps + 1` sigmas (the last 0).
    pub sigmas: Vec<f32>,
    /// The integer timesteps the model is given (`sigma * 1000` truncated).
    pub timesteps: Vec<i64>,
    outputs: [Option<Vec<f32>>; 2],
    lower_order_nums: usize,
    last_sample: Option<Vec<f32>>,
    this_order: usize,
    step_index: usize,
}

const ORDER: usize = 2;

impl UniPc {
    pub fn new(steps: usize, shift: f32) -> Self {
        // `sigma_max` / `sigma_min` of the default (unshifted) training schedule, as float32.
        let sigma_max = (1.0f64 - 1.0 / 1000.0) as f32 as f64;
        let sigma_min = 0.0f64;
        let shift = shift as f64;
        let mut s: Vec<f64> = linspace(sigma_max, sigma_min, steps + 1);
        s.pop();
        let s: Vec<f64> = s.iter().map(|&x| shift * x / (1.0 + (shift - 1.0) * x)).collect();
        let timesteps = s.iter().map(|&x| (x * 1000.0) as i64).collect();
        let mut sigmas: Vec<f32> = s.iter().map(|&x| x as f32).collect();
        sigmas.push(0.0);
        Self {
            sigmas,
            timesteps,
            outputs: [None, None],
            lower_order_nums: 0,
            last_sample: None,
            this_order: 1,
            step_index: 0,
        }
    }

    pub fn steps(&self) -> usize {
        self.timesteps.len()
    }

    /// The step's `lambda = ln(alpha) - ln(sigma)` (`alpha = 1 - sigma`).
    fn lambda(&self, i: usize) -> f32 {
        let s = self.sigmas[i];
        (1.0 - s).ln() - s.ln()
    }

    /// One step from `sample` under the model's velocity `v`; returns the next sample.
    pub fn step(&mut self, v: &[f32], sample: &[f32]) -> Vec<f32> {
        let si = self.step_index;
        let sigma = self.sigmas[si];
        let x0: Vec<f32> = sample.iter().zip(v).map(|(&x, &m)| x - sigma * m).collect();
        let mut sample = sample.to_vec();
        if si > 0
            && let Some(last) = self.last_sample.take()
        {
            sample = self.corrector(&x0, &last, &sample, self.this_order);
        }
        self.outputs[0] = self.outputs[1].take();
        self.outputs[1] = Some(x0);
        let this_order = ORDER.min(self.timesteps.len() - si);
        self.this_order = this_order.min(self.lower_order_nums + 1);
        let prev = self.predictor(&sample, self.this_order);
        self.last_sample = Some(sample);
        if self.lower_order_nums < ORDER {
            self.lower_order_nums += 1;
        }
        self.step_index += 1;
        prev
    }

    /// `multistep_uni_p_bh_update`.
    fn predictor(&self, x: &[f32], order: usize) -> Vec<f32> {
        let si = self.step_index;
        let m0 = self.outputs[1].as_ref().unwrap();
        let (sigma_t, sigma_s0) = (self.sigmas[si + 1], self.sigmas[si]);
        let alpha_t = 1.0 - sigma_t;
        let h = self.lambda(si + 1) - self.lambda(si);
        let hh = -h;
        let h_phi_1 = hh.exp_m1();
        let b_h = hh.exp_m1();
        let a = sigma_t / sigma_s0;
        let c = alpha_t * h_phi_1;
        let d = alpha_t * b_h;
        let mut out: Vec<f32> = x.iter().zip(m0).map(|(&xv, &m)| a * xv - c * m).collect();
        if order == 2 {
            let m1 = self.outputs[0].as_ref().unwrap();
            let rk = (self.lambda(si - 1) - self.lambda(si)) / h;
            for ((o, &mi), &m) in out.iter_mut().zip(m1).zip(m0) {
                let d1 = (mi - m) / rk;
                *o -= d * (0.5 * d1);
            }
        }
        out
    }

    /// `multistep_uni_c_bh_update` (`this_x0`: the new step's clean-sample prediction).
    fn corrector(&self, this_x0: &[f32], last: &[f32], this: &[f32], order: usize) -> Vec<f32> {
        let si = self.step_index;
        let m0 = self.outputs[1].as_ref().unwrap();
        let (sigma_t, sigma_s0) = (self.sigmas[si], self.sigmas[si - 1]);
        let alpha_t = 1.0 - sigma_t;
        let h = self.lambda(si) - self.lambda(si - 1);
        let hh = -h;
        let h_phi_1 = hh.exp_m1();
        let b_h = hh.exp_m1();
        let mut rks = Vec::new();
        if order >= 2 {
            rks.push((self.lambda(si - 2) - self.lambda(si - 1)) / h);
        }
        rks.push(1.0f32);
        // R (order x order) and b.
        let mut h_phi_k = h_phi_1 / hh - 1.0;
        let mut fact = 1.0f32;
        let mut b = Vec::new();
        let mut r = Vec::new();
        for i in 1..=order {
            r.push(rks.iter().map(|&k| k.powi(i as i32 - 1)).collect::<Vec<f32>>());
            b.push(h_phi_k * fact / b_h);
            fact *= (i + 1) as f32;
            h_phi_k = h_phi_k / hh - 1.0 / fact;
        }
        let rhos: Vec<f32> = if order == 1 {
            vec![0.5]
        } else {
            // 2 x 2: [[1, 1], [rk, 1]] rho = b.
            let (a11, a12, a21, a22) = (r[0][0], r[0][1], r[1][0], r[1][1]);
            let det = a11 * a22 - a12 * a21;
            vec![(b[0] * a22 - a12 * b[1]) / det, (a11 * b[1] - a21 * b[0]) / det]
        };
        let a = sigma_t / sigma_s0;
        let c = alpha_t * h_phi_1;
        let d = alpha_t * b_h;
        let m1 = if order >= 2 { self.outputs[0].as_ref() } else { None };
        let rl = *rhos.last().unwrap();
        last.iter()
            .zip(m0)
            .zip(this_x0)
            .enumerate()
            .map(|(i, ((&xv, &m), &mt))| {
                let mut corr = 0.0;
                if let Some(m1) = m1 {
                    corr = rhos[0] * ((m1[i] - m) / rks[0]);
                }
                let _ = this;
                a * xv - c * m - d * (corr + rl * (mt - m))
            })
            .collect()
    }
}

/// `ZeroSNRDDPMDiscretization()(1000, do_append_zero=False, flip=True)`: the refiner's noise
/// levels (`sigma[i]` is the signal's share at index `i`, 1 down to 0).
pub fn zero_snr_sigmas() -> Vec<f32> {
    let n = 1000usize;
    let (a, b) = (0.00085f64.sqrt(), 0.0120f64.sqrt());
    let step = (b - a) / (n - 1) as f64;
    // torch.linspace (float64): from the start below the middle, from the end above it.
    let betas: Vec<f64> = (0..n)
        .map(|i| {
            let v = if i < n / 2 {
                a + step * i as f64
            } else {
                b - step * (n - 1 - i) as f64
            };
            v * v
        })
        .collect();
    let mut ac = Vec::with_capacity(n);
    let mut p = 1.0f64;
    for &bt in &betas {
        p *= 1.0 - bt;
        ac.push(p);
    }
    let mut s: Vec<f32> = ac.iter().map(|&x| (x as f32).sqrt()).collect();
    let (s0, st) = (s[0], s[n - 1]);
    for v in s.iter_mut() {
        *v -= st;
        *v *= s0 / (s0 - st);
    }
    s
}

/// The refiner's start: `latent sigma + noise sqrt(1 - sigma^2)`.
pub fn renoise(latent: &mut [f32], noise: &[f32], sigma: f32) {
    let k = (1.0 - sigma * sigma).sqrt();
    latent.iter_mut().zip(noise).for_each(|(x, &n)| *x = *x * sigma + n * k);
}

/// Classifier-free guidance: `uncond + scale (cond - uncond)`.
pub fn cfg(cond: &[f32], uncond: &[f32], scale: f32) -> Vec<f32> {
    cond.iter().zip(uncond).map(|(&c, &u)| u + scale * (c - u)).collect()
}
